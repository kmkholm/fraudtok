"""FraudTok: a Transformer over label-aware neighbourhood group tokens.

gate='none' (default) is FraudTok with softmax attention. gate='elem' and gate='head' are the gated attention
variants (query-dependent sigmoid gate on the attention output, elementwise or one scalar per head)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedMHA(nn.Module):
    def __init__(self, d, heads, gate='none', dropout=0.1):
        super().__init__()
        self.h, self.dk, self.gate = heads, d // heads, gate
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        if gate == 'elem':
            self.g = nn.Linear(d, d)          # one gate per head dimension
        elif gate == 'head':
            self.g = nn.Linear(d, heads)      # one scalar gate per head
        self.drop = dropout
        self.last_gate = None
        self.last_attn = None

    def forward(self, x, keep=False):
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        if keep:
            att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.dk), -1)
            self.last_attn = att.detach()
            y = att @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0)
        y = y.transpose(1, 2)                  # b, t, h, dk
        if self.gate == 'elem':
            g = torch.sigmoid(self.g(x)).view(b, t, self.h, self.dk)
            y = y * g
        elif self.gate == 'head':
            g = torch.sigmoid(self.g(x)).view(b, t, self.h, 1)
            y = y * g
        else:
            g = None
        if keep and g is not None:
            self.last_gate = g.detach()
        return self.o(y.reshape(b, t, d))


class Block(nn.Module):
    def __init__(self, d, heads, gate, dropout):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = GatedMHA(d, heads, gate, dropout)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.dp = nn.Dropout(dropout)

    def forward(self, x, keep=False):
        x = x + self.dp(self.att(self.n1(x), keep))
        return x + self.dp(self.ff(self.n2(x)))


class FraudTok(nn.Module):
    def __init__(self, d_in, n_tok, d=64, heads=4, layers=2, gate='none', dropout=0.1, type_emb=True, self_skip=True):
        super().__init__()
        self.inp = nn.Linear(d_in, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, n_tok + 1, d)) if type_emb else None
        self.blocks = nn.ModuleList([Block(d, heads, gate, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.self_skip = self_skip
        self.head = nn.Linear(2 * d if self_skip else d, 2)
        nn.init.normal_(self.cls, std=0.02)
        if self.pos is not None:
            nn.init.normal_(self.pos, std=0.02)

    def forward(self, tok, keep=False):
        h = self.inp(tok)
        h = torch.cat([self.cls.expand(len(h), -1, -1), h], 1)
        if self.pos is not None:
            h = h + self.pos
        for blk in self.blocks:
            h = blk(h, keep)
        z = self.norm(h[:, 0])
        if self.self_skip:
            z = torch.cat([z, self.norm(h[:, 1])], -1)
        return self.head(z), z
