# Evaluation Plan — Transformer from Scratch

## 1. Held-out test set
- 5,000 sequences from the **length-extrapolation** range (17-32 tokens) drawn at the same task-mix ratio as training.
- 1,000 in-distribution sequences (lengths 4-16) for sanity.

## 2. Primary scorecard
| Model | Copy acc | Reverse acc | Sort acc | Mean head entropy | Latency p95 (CPU) |
|-------|----------|-------------|----------|-------------------|--------------------|
| LSTM seq2seq baseline | – | – | – | n/a | – |
| NumPy single-head (1 epoch) | – | – | – | – | – |
| PyTorch Transformer (5 epoch) | – | – | – | – | – |

## 3. Length extrapolation
Token accuracy on the 17-32 hold-out split, broken down by length bucket (17-20, 21-24, 25-28, 29-32). A graceful drop is expected; a cliff at length 16 indicates positional-encoding failure.

## 4. Gradient verification
Numerical-gradient check at the end of notebook 03 must report relative error < 1e-5 across all four parameter blocks ($W^Q, W^K, W^V, W^O$).

## 5. Attention sharpness
For each head, we compute mean entropy over a held-out batch of copy-task sequences. **Expected pattern:** at least one head should approximate the identity (entropy near 0) on the copy task because the right output token equals the input token at the same index.

## 6. Slice analysis
Token accuracy by:
- task type (copy, reverse, sort)
- input length bucket
- vocabulary subset (digits vs letters)

## 7. Robustness
- Inject 5% random token noise into the input → measure accuracy drop.
- Drop the positional encoding → confirm the model collapses to bag-of-tokens behaviour.

## 8. Deployment readiness
- [ ] Token accuracy >= 99% on copy task in-distribution
- [ ] Token accuracy >= 93% on sort task in-distribution
- [ ] NumPy hand-grad check passes
- [ ] `/attend` returns attention weights with correct shape `[heads, q_len, k_len]`
- [ ] UI heatmap renders without errors for any 4-32 token input
