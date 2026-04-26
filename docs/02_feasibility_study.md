# Feasibility Study — Transformer from Scratch

## 1. Data feasibility

### Synthetic sequence corpus
- **Generator:** `src/transformer_scratch/data.py::make_sequence_corpus`.
- **Volume:** 30,000 (input, target) sequence pairs across three tasks: copy, reverse, sort.
- **Vocabulary:** 32 symbols (digits + small letters) plus special tokens `<pad>`, `<bos>`, `<eos>`.
- **Length:** uniform 4-16 tokens for training; 17-32 held out for length-extrapolation evaluation.
- **Why synthetic:** the relationship between input and target is exact and known. We can read attention maps and confirm the model learned the right input -> output dependencies.

## 2. Technical feasibility
- **Algorithmic shortlist**
  - Production: PyTorch Transformer encoder + decoder, 2 layers each, d_model=64, 4 heads.
  - Notebook fallback: NumPy single-head scaled-dot-product attention with hand-written forward + backward; sklearn LogisticRegression as a per-position baseline classifier.
- **Compute:** CPU laptop. Full training run for the production model: ~5 minutes for 5 epochs at d_model=64.
- **Serving:** FastAPI returns the output sequence + per-head attention weights as a `[heads, query_len, key_len]` tensor encoded as nested lists.

## 3. Economic feasibility
| Line item | Monthly cost |
|-----------|--------------|
| 1x small container | ~$8 |
| Storage (model + sample data) | ~$1 |
| **Total** | **~$9 / mo** |

Educational ROI is the headline value: a public, reproducible Transformer derivation that any student can clone.

## 4. Operational feasibility
- **Retraining:** trivial — `python -m transformer_scratch.models` retrains in minutes.
- **Monitoring:** held-out length-extrapolation accuracy + attention entropy (a sharp head signals that the model has localized the right dependency).
- **Reliability:** model artifact is a single `.pt` file ~150 KB; loads in well under a second.

## 5. Ethical / legal feasibility
- **No PII:** the data is purely synthetic.
- **Attribution:** README cites Vaswani et al. 2017.
- **Educational use:** MIT-licensed reproduction.

## 6. Recommendation
**Go.** The math is well-known, the synthetic data is trivially reproducible, the compute requirement is laptop-scale, and the deliverable (a heatmap UI + a derivation notebook) is a portfolio asset that survives any framework version change.
