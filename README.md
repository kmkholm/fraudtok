# FraudTok

FraudTok is a Transformer for fraud detection in multi-relation graphs. Every node is described by label-aware
neighbourhood tokens: for each relation and for one-hop and two-hop neighbours, the known fraudulent, known benign
and unlabelled neighbours form separate groups, and each group is summarised by its mean features, its size and its
share of the neighbourhood. The token values are encoded with a piecewise-linear encoding fitted on the training
nodes, and a random part of the training labels is hidden at every epoch while the tokens are rebuilt (label
masking). The code also contains the gated attention variants (elementwise or head-wise sigmoid gate on the
attention output) and all ablation variants.

## Data

The YelpChi and Amazon fraud graphs prepared for CARE-GNN are used. Download `YelpChi.zip` and `Amazon.zip` from
https://github.com/YingtongDou/CARE-GNN/tree/master/data, unzip them and place `YelpChi.mat` and `Amazon.mat` in
`data/`.

## Installation

```
pip install -r requirements.txt
```

A CUDA GPU is recommended; the code falls back to the CPU.

## Usage

Train and evaluate FraudTok on one split:

```python
import sys; sys.path.insert(0, 'fraudtok')
from train import run
from config import FRAUDTOK
res, hist = run('yelp', seed=0, **FRAUDTOK)
print(res)   # auc, ap, f1m, gmean on the test nodes
```

Run all experiments (main comparison on ten splits, gated variants, ablations, reduced label ratios):

```
python fraudtok/run_experiments.py
```

Results are appended to `results/runs.jsonl`.

## Files

| File | Content |
|---|---|
| `fraudtok/data.py` | loading of the graphs and the stratified 40/20/40 splits |
| `fraudtok/model.py` | FraudTok model and the gated attention variants |
| `fraudtok/train.py` | GPU token builder, piecewise-linear encoding, label masking, training and metrics |
| `fraudtok/config.py` | settings of FraudTok and of all variants |
| `fraudtok/run_experiments.py` | fixed experiment grid |

## Author

Dr. Mohammed Tawfik, Department of Cyber Security and Cloud Computing, Faculty of Information Technology,
Ajloun National University, Jordan. ORCID 0000-0002-1227-387X.

## Licence

MIT
