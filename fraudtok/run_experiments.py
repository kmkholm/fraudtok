"""Run all experiments: FraudTok and the gated variant on ten splits, the gate and ablation variants on five
splits, and both models with 1-20% of the labels for training. Rows are appended to results/runs.jsonl; finished
rows are skipped, so the script can be restarted.
Usage: python fraudtok/run_experiments.py [--datasets yelp amazon]
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load
from config import FRAUDTOK, GATED, ABLATIONS, RATIOS, SEEDS_MAIN, SEEDS_ABL
from train import run

ap = argparse.ArgumentParser()
ap.add_argument('--datasets', nargs='+', default=['yelp', 'amazon'])
args = ap.parse_args()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'runs.jsonl')
os.makedirs(os.path.dirname(OUT), exist_ok=True)
done = set()
if os.path.exists(OUT):
    for r in map(json.loads, open(OUT)):
        done.add((r['ds'], r['exp'], r['var'], r['ratio'], r['seed']))

jobs = []
for ds in args.datasets:
    for seed in SEEDS_MAIN:
        jobs.append((ds, 'main', 'fraudtok', 0.4, seed, dict(FRAUDTOK)))
        jobs.append((ds, 'main', 'gate_elem', 0.4, seed, dict(FRAUDTOK, **GATED['gate_elem'])))
    for seed in SEEDS_ABL:
        jobs.append((ds, 'variant', 'gate_head', 0.4, seed, dict(FRAUDTOK, **GATED['gate_head'])))
    for var, kw in ABLATIONS.items():
        for seed in SEEDS_ABL:
            jobs.append((ds, 'ablation', var, 0.4, seed, dict(FRAUDTOK, **kw)))
    for ratio in RATIOS:
        for seed in SEEDS_ABL:
            jobs.append((ds, 'ratio', 'fraudtok', ratio, seed, dict(FRAUDTOK, train_ratio=ratio)))
            jobs.append((ds, 'ratio', 'gate_elem', ratio, seed, dict(FRAUDTOK, gate='elem', train_ratio=ratio)))

print(len(jobs), 'runs,', sum(j[:5] in done for j in jobs), 'already done', flush=True)
cache = {}
for ds, exp, var, ratio, seed, kw in jobs:
    if (ds, exp, var, ratio, seed) in done:
        continue
    if ds not in cache:
        cache = {ds: load(ds)}
    r, hist = run(ds, seed, data=cache[ds], **kw)
    r.update(ds=ds, exp=exp, var=var, ratio=ratio, seed=seed, hist=hist)
    with open(OUT, 'a') as f:
        f.write(json.dumps(r) + '\n')
    print(ds, exp, var, ratio, seed, 'auc %.4f ap %.4f f1m %.4f gmean %.4f' % (r['auc'], r['ap'], r['f1m'], r['gmean']), flush=True)
