"""Data loading, splits and label-aware neighbourhood group tokens for YelpChi and Amazon.

Token layout for one node (G = 3 groups: fraud, benign, unknown):
    token 0          : the node's own features
    token 1 + (r*K + k)*G + g : mean features of hop-(k+1) neighbours of relation r in group g,
                               with the log count and the share of that group appended.
Hop-2 sums exclude the return paths i -> j -> i, so a node never sees its own label.
"""
import os
import numpy as np
import scipy.io as sio
import scipy.sparse as sp
from sklearn.model_selection import train_test_split

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
RELS = {'yelp': ['net_rur', 'net_rtr', 'net_rsr', 'homo'],
        'amazon': ['net_upu', 'net_usu', 'net_uvu', 'homo']}
FILES = {'yelp': 'YelpChi.mat', 'amazon': 'Amazon.mat'}


def load(name):
    m = sio.loadmat(os.path.join(ROOT, FILES[name]))
    X = np.asarray(m['features'].todense(), dtype=np.float32)
    y = m['label'].ravel().astype(np.int64)
    A = []
    for r in RELS[name]:
        a = sp.csr_matrix(m[r], dtype=np.float32)
        a.setdiag(0)
        a.eliminate_zeros()
        a.data[:] = 1.0
        A.append(a)
    return X, y, A


def split(name, y, seed, train_ratio=0.4):
    """CARE-GNN / PC-GNN / GAGA protocol: stratified train, then validation:test = 1:2."""
    idx = np.arange(len(y))
    if name == 'amazon':
        idx = idx[3305:]  # the first 3,305 Amazon users carry no label
    tr, rest = train_test_split(idx, stratify=y[idx], train_size=train_ratio, random_state=seed, shuffle=True)
    va, te = train_test_split(rest, stratify=y[rest], test_size=2 / 3, random_state=seed, shuffle=True)
    return tr, va, te


def group_tokens(X, y, A, train_idx, hops=2):
    """Return tokens [N, 1 + R*hops*3, d + 2] built from training labels only."""
    n, d = X.shape
    known = np.zeros(n, dtype=bool)
    known[train_idx] = True
    masks = [(known & (y == 1)), (known & (y == 0)), ~known]
    toks = [np.concatenate([X, np.zeros((n, 2), np.float32)], 1)]
    for a in A:
        deg = np.asarray(a.sum(1)).ravel().astype(np.float32)
        for g in masks:
            mg = g.astype(np.float32)
            s1 = a @ (X * mg[:, None])
            c1 = a @ mg
            s2 = a @ s1 - (deg * mg)[:, None] * X      # remove i -> j -> i
            c2 = a @ c1 - deg * mg
            for s, c, tot in ((s1, c1, deg), (s2, c2, None)):
                if hops < 2 and tot is None:
                    continue
                c = np.maximum(c, 0)
                mean = s / np.maximum(c, 1)[:, None]
                total = tot if tot is not None else None
                toks.append((mean, c))
    # assemble with share of each group among the hop's neighbours
    out = [toks[0]]
    body = toks[1:]
    per_rel = 3 * hops
    for r in range(len(A)):
        chunk = body[r * per_rel:(r + 1) * per_rel]
        # chunk order: g0h1, g0h2, g1h1, g1h2, g2h1, g2h2
        for h in range(hops):
            items = [chunk[g * hops + h] for g in range(3)]
            tot = sum(c for _, c in items)
            for mean, c in items:
                share = c / np.maximum(tot, 1)
                out.append(np.concatenate([mean, np.log1p(c)[:, None], share[:, None]], 1).astype(np.float32))
    return np.stack(out, 1)


def standardise(X, train_idx):
    mu = X[train_idx].mean(0)
    sd = X[train_idx].std(0) + 1e-6
    return ((X - mu) / sd).astype(np.float32)
