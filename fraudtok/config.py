"""Settings of FraudTok and of the compared variants."""
FRAUDTOK = dict(gate='none', d=64, layers=2, heads=4, lr=1e-3, wd=1e-4, bs=512, epochs=300, patience=30,
                self_skip=True, ple=16, label_mask=0.2, hops=2)
GATED = {
    'gate_elem': dict(gate='elem'),      # elementwise sigmoid gate on the attention output
    'gate_head': dict(gate='head'),      # one scalar gate per head
}
ABLATIONS = {
    'no_ple': dict(ple=0),                       # linear input layer
    'no_mask': dict(label_mask=0.0),             # no label masking
    'mask40': dict(label_mask=0.4),              # masking rate 40%
    'hop1': dict(hops=1),                        # one-hop tokens only
    'no_grouping': dict(grouping=False),         # one token per relation and hop
    'no_stats': dict(drop_group_stats=True),     # mean features only
    'no_type_emb': dict(type_emb=False),         # no type embedding
}
RATIOS = [0.01, 0.05, 0.1, 0.2]
SEEDS_MAIN = list(range(10))
SEEDS_ABL = list(range(5))
