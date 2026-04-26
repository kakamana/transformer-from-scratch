# Attention Is All You Need — Transformer from Scratch

> **Reimplementing the 2017 Vaswani et al. Transformer end to end** — scaled dot-product attention, multi-head, sinusoidal positional encoding, encoder/decoder stack — first in pure NumPy (forward + backward by hand), then in PyTorch for the production sequence-to-sequence model. Demoed on a synthetic copy / reverse / sort task corpus.

![Python](https://img.shields.io/badge/python-3.11-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.3-EE4C2C) ![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688) ![Made in Dubai](https://img.shields.io/badge/made%20in-Dubai-black)

## Why this project
- "Attention Is All You Need" is the founding paper of the modern LLM era. Anyone serious about ML must be able to derive scaled dot-product attention, multi-head attention, and the positional encoding from first principles — without a `nn.Transformer` import.
- This project does it twice: a NumPy notebook with hand-derived gradients, and a PyTorch production model trained on synthetic copy / reverse / sort tasks where attention patterns are interpretable.

## Table of contents
- [Business Requirements](./docs/01_business_requirements.md)
- [Feasibility Study](./docs/02_feasibility_study.md)
- [Methodology — attention math from first principles](./docs/03_methodology.md)
- [Evaluation Plan](./docs/04_evaluation.md)
- [Data card](./data/data_card.md) · [Data sources](./data/data_sources.md)
- [Notebooks](./notebooks/) · [Source](./src/transformer_scratch/) · [API](./api/main.py) · [UI](./ui/app/page.tsx)

## Headline results (target)

| Metric | Baseline (LSTM seq2seq) | Our Transformer | Target |
|---|---|---|---|
| Token accuracy (copy task) | 0.78 | **0.99** | +21 pts |
| Token accuracy (reverse task) | 0.62 | **0.97** | +35 pts |
| Token accuracy (sort task) | 0.55 | **0.93** | +38 pts |
| Avg attention entropy (head 0) | n/a | **1.4 nats** | sharp focus |
| p95 latency (CPU, 32-token seq) | 65 ms | **45 ms** | < 100 ms |

## Quickstart

```bash
pip install -e ".[dev]"
python -m transformer_scratch.data        # generates 30,000 sequences
python -m transformer_scratch.models      # trains tiny Transformer, saves to models/
uvicorn api.main:app --reload
cd ui && npm install && npm run dev
```

## Stack
Python · NumPy · PyTorch · scikit-learn · matplotlib · seaborn · FastAPI · Next.js · Tailwind · TanStack Query

## Author
Asad — MADS @ University of Michigan · Dubai HR
