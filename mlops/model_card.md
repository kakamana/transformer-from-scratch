# Model Card — Transformer from Scratch

## Intended use
Educational reproduction of Vaswani et al. 2017 with a synthetic copy/reverse/sort sequence task. Used to teach Transformer internals (scaled-dot-product attention, multi-head attention, positional encoding) and as a small demo for the `/attend` endpoint that returns attention heatmaps.

## Training data
30,000 synthetic sequence pairs across three tasks, vocabulary of 35 tokens, lengths 4-16 in train and 17-32 in length-extrapolation test. See `data/data_card.md`.

## Model family
- Production: PyTorch encoder + decoder (2 blocks each, d_model=64, 4 heads, d_ff=256).
- Notebook fallback: NumPy single-head attention (forward + hand-derived backward) plus sklearn LogisticRegression baseline.

## Metrics (held-out test, to be filled)
| Metric | Target |
|--------|--------|
| Token accuracy (copy task) | >= 99% |
| Token accuracy (reverse task) | >= 97% |
| Token accuracy (sort task) | >= 93% |
| Hand-grad vs autograd L2 | < 1e-6 |
| p95 latency (CPU, 32 tokens) | < 100 ms |

## Limitations
- Synthetic vocabulary; no real natural-language transfer.
- Length extrapolation up to 32 only; longer-context architectures (RoPE, ALiBi) are out of scope.
- Single decoder seed (greedy decoding); no beam search.

## Ethical considerations
- No PII; data is synthetic.
- The model is an educational artifact, not a deployed system.

## Retraining
- Run `python -m transformer_scratch.models` to retrain (CPU, ~5 minutes).

## Ownership
- On-call DS: Asad
