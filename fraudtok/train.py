"""Training and evaluation of FraudTok: GPU token builder, piecewise-linear encoding, label masking, metrics."""
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, recall_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load, split, standardise
from model import FraudTok

dev = 'cuda' if torch.cuda.is_available() else 'cpu'


class GroupBuilder:
    """GPU version of data.group_tokens; `known` can be any subset of the training nodes."""

    def __init__(self, X, A, hops=2, grouping=True):
        self.grouping = grouping
        self.X = torch.tensor(X, device=dev)
        self.A = [torch.sparse_csr_tensor(torch.tensor(a.indptr, dtype=torch.int64), torch.tensor(a.indices, dtype=torch.int64),
                                          torch.tensor(a.data), size=a.shape).to(dev) for a in A]
        self.deg = [torch.tensor(np.asarray(a.sum(1)).ravel(), device=dev, dtype=torch.float32) for a in A]
        self.hops = hops

    @torch.no_grad()
    def __call__(self, y, known):
        X, n = self.X, self.X.shape[0]
        y = torch.as_tensor(y, device=dev)
        kn = torch.zeros(n, dtype=torch.bool, device=dev)
        kn[torch.as_tensor(known, device=dev)] = True
        masks = [(kn & (y == 1)).float(), (kn & (y == 0)).float(), (~kn).float()]
        if not self.grouping:
            masks = [torch.ones(n, device=dev)]
        out = [torch.cat([X, torch.zeros(n, 2, device=dev)], 1)]
        for a, deg in zip(self.A, self.deg):
            per_hop = [[] for _ in range(self.hops)]
            for mg in masks:
                s = a @ (X * mg[:, None]); c = a @ mg[:, None]
                per_hop[0].append((s, c[:, 0]))
                if self.hops >= 2:
                    s2 = a @ s - (deg * mg)[:, None] * X
                    c2 = (a @ c)[:, 0] - deg * mg
                    per_hop[1].append((s2, c2.clamp_min(0)))
                if self.hops >= 3:
                    # hop 3 without the i->j->i->k back-tracks is not separated; kept as a plain walk count
                    s3 = a @ s2; c3 = (a @ c2[:, None])[:, 0]
                    per_hop[2].append((s3, c3.clamp_min(0)))
            for items in per_hop:
                tot = sum(c for _, c in items)
                for s, c in items:
                    mean = s / c.clamp_min(1)[:, None]
                    out.append(torch.cat([mean, torch.log1p(c)[:, None], (c / tot.clamp_min(1))[:, None]], 1))
        return torch.stack(out, 1)


class PLE:
    """Piecewise-linear encoding of every token scalar (Gorishniy et al., NeurIPS 2022); quantile edges per
    (token position, feature) from the training nodes."""

    def __init__(self, T, tr, bins=16):
        v = T[torch.as_tensor(tr, device=dev)]                      # n_tr, n_tok, d_in
        q = torch.linspace(0, 1, bins + 1, device=dev)
        e = torch.quantile(v.permute(1, 2, 0).reshape(-1, v.shape[0]).float(), q, dim=1).T   # (n_tok*d_in), bins+1
        e, _ = torch.sort(e, 1)
        self.lo = e[:, :-1].reshape(T.shape[1], T.shape[2], bins)
        self.w = (e[:, 1:] - e[:, :-1]).clamp_min(1e-6).reshape(T.shape[1], T.shape[2], bins)
        self.bins = bins

    def __call__(self, x):
        z = ((x[..., None] - self.lo) / self.w)
        z = torch.cat([z[..., :1].clamp(max=1), z[..., 1:-1].clamp(0, 1), z[..., -1:].clamp(min=0)], -1)
        return z.reshape(x.shape[0], x.shape[1], -1)


def best_thr(y, p):
    ts = np.unique(np.quantile(p, np.linspace(0.3, 0.995, 200)))
    return max(ts, key=lambda t: f1_score(y, (p >= t).astype(int), average='macro'))


def scores(y, p, thr):
    yh = (p >= thr).astype(int)
    rec = recall_score(y, yh, average=None)
    return dict(auc=roc_auc_score(y, p), ap=average_precision_score(y, p), f1m=f1_score(y, yh, average='macro'),
                gmean=float(np.sqrt(rec[0] * rec[1])), thr=float(thr))


@torch.no_grad()
def predict(m, T, idx, bs=4096, keep=False, enc=None):
    m.eval(); out = []
    for i in range(0, len(idx), bs):
        xb = T[torch.as_tensor(idx[i:i + bs], device=dev)]
        logit, _ = m(enc(xb) if enc is not None else xb, keep)
        out.append(torch.softmax(logit.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def run(name, seed, gate='none', d=64, layers=2, heads=4, lr=1e-3, wd=1e-4, bs=512, epochs=300, patience=30,
        self_skip=True, label_mask=0.2, hops=2, type_emb=True, drop_group_stats=False, return_model=False, data=None,
        ple=16, grouping=True, train_ratio=0.4):
    """Train on one split and return test metrics. Defaults are the FraudTok settings."""
    X, y, A = data if data is not None else load(name)
    tr, va, te = split(name, y, seed, train_ratio)
    Xs = standardise(X, tr)
    gb = GroupBuilder(Xs, A, hops, grouping)
    T_full = gb(y, tr)
    if drop_group_stats:
        T_full[:, :, -2:] = 0
    enc = PLE(T_full, tr, ple) if ple else None
    d_in = T_full.shape[2] * (ple if ple else 1)
    torch.manual_seed(seed); np.random.seed(seed)
    m = FraudTok(d_in, T_full.shape[1], d=d, heads=heads, layers=layers, gate=gate,
               type_emb=type_emb, self_skip=self_skip).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    yt = torch.tensor(y, device=dev)
    w = torch.tensor([1.0, (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)], device=dev).float()
    trt = torch.tensor(tr, device=dev)
    best, state, bad, hist = -1, None, 0, []
    t0 = time.time()
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        if label_mask > 0:
            keep_idx = tr[rng.random(len(tr)) >= label_mask]
            T = gb(y, keep_idx)
            if drop_group_stats:
                T[:, :, -2:] = 0
        else:
            T = T_full
        m.train(); tot = 0.0
        perm = trt[torch.randperm(len(trt), device=dev)]
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            xb = T[b]
            logit, _ = m(enc(xb) if enc is not None else xb)
            loss = F.cross_entropy(logit, yt[b], weight=w)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        pv = predict(m, T_full, va, enc=enc)
        auc = roc_auc_score(y[va], pv)
        hist.append((ep, tot / len(tr), auc))
        if auc > best:
            best, bad = auc, 0
            state = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(state)
    pv, pt = predict(m, T_full, va, enc=enc), predict(m, T_full, te, enc=enc)
    thr = best_thr(y[va], pv)
    res = scores(y[te], pt, thr)
    res.update(val_auc=best, epochs=ep + 1, sec=time.time() - t0, n_params=sum(p.numel() for p in m.parameters()))
    if return_model:
        return res, dict(model=m, enc=enc, T=T_full, tr=tr, va=va, te=te, y=y, pt=pt, pv=pv, hist=hist)
    return res, hist
