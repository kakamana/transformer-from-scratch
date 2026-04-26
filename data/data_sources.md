# Data Sources — Transformer from Scratch

## Primary
| # | Source | URL | Use |
|---|--------|-----|-----|
| 1 | Synthetic sequence generator | `src/transformer_scratch/data.py` | 30,000 (input, target) pairs across copy/reverse/sort tasks |

## Reference / inspiration
| Source | URL | Use |
|--------|-----|-----|
| Vaswani et al. 2017 | https://arxiv.org/abs/1706.03762 | Architecture and notation |
| Annotated Transformer | https://nlp.seas.harvard.edu/2018/04/03/attention.html | Cross-check for forward pass |

## Reproduction
```bash
python -m transformer_scratch.data
```
Writes `data/processed/sequences.parquet` (~3 MB). Deterministic with `seed=2017`.
