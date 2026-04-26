# Business Requirements — Transformer from Scratch

## 1. Problem Statement
Modern ML practitioners use Transformer-based models every day, but most have never derived scaled-dot-product attention from first principles, never written the backward pass for a single attention head, and never reproduced the sinusoidal positional encoding from the formula. This project closes that gap with a reproducible, end-to-end reimplementation of Vaswani et al. 2017, demonstrated on synthetic copy / reverse / sort sequence tasks.

## 2. Stakeholders
| Role | Interest | Success criterion |
|------|----------|-------------------|
| Hiring manager | Validate ML depth | Reviewer can trace the math from formula to running code |
| Junior ML engineer | Learn Transformer internals | Reproducible NumPy notebook + PyTorch implementation |
| MADS faculty | Confirm rigour | Hand-derived gradients match autograd within 1e-6 |
| Future Asad | Reuse as a component library | `transformer_scratch` package importable in other projects |

## 3. Business Objectives
1. Produce a runnable PyTorch Transformer that hits **>= 99% token accuracy on the copy task**.
2. Provide a NumPy-only single-head attention forward + backward whose gradient matches PyTorch autograd within 1e-6.
3. Visualise per-head attention weights for arbitrary input sequences via a Next.js heatmap.
4. Make the entire stack run on a CPU laptop (no GPU required for the synthetic tasks).

## 4. KPIs
| KPI | Definition | Target | Baseline |
|-----|-----------|--------|----------|
| Token accuracy (copy task) | exact match per output token | >= 99% | 78% (LSTM) |
| Token accuracy (reverse task) | exact match per output token | >= 97% | 62% (LSTM) |
| Token accuracy (sort task) | exact match per output token | >= 93% | 55% (LSTM) |
| Hand-grad vs autograd L2 | abs difference of weight gradients | < 1e-6 | n/a |
| p95 latency (CPU, 32 tokens) | time to produce attention + decode | < 100 ms | 65 ms |

## 5. Scope
**In scope:** synthetic sequence tasks (copy, reverse, sort) with a vocabulary of 32 symbols; sequence lengths up to 32; single encoder + single decoder block in production; one NumPy attention head with hand-derived backward.
**Out of scope:** real-language translation; tokenization; multi-GPU training; long-context architectures.

## 6. Constraints & Assumptions
- **Compute:** CPU-only training (a small Transformer is fine on the synthetic tasks).
- **Notebooks:** must be Dataiku-DSS-compatible (no `torch` import) — they use the NumPy fallback for forward / backward demos and sklearn for the supervised baseline.
- **Reproducibility:** every random source seeded; data, model and notebook outputs deterministic.

## 7. Risks
| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Hand-derived gradient bugs | High | High | Numerical gradient check vs central difference + PyTorch autograd |
| Overfitting to synthetic tasks | High | Medium | Hold out a length-extrapolation test set (train: <=16, eval: 17-32) |
| Confusion between encoder / decoder masks | Medium | High | Unit tests for each mask type; visualise the mask in the notebook |

## 8. Timeline
- **Week 1** — Synthetic data generator, EDA, NumPy single-head attention forward
- **Week 2** — NumPy backward + numerical gradient check; positional encoding derivation
- **Week 3** — PyTorch encoder/decoder; train on copy/reverse/sort
- **Week 4** — FastAPI `/attend` endpoint; Next.js heatmap UI
- **Week 5** — Content (Medium / LinkedIn)
