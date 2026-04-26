# Data Card — Transformer Sequence Tasks

## Dataset composition

| Layer | Source | Rows | Purpose |
|-------|--------|------|---------|
| Synthetic sequences | `src/transformer_scratch/data.py::make_sequence_corpus` | 30,000 (input, target) pairs | Toy tasks where the input/output dependency is exact |

## Tasks
| `task_type` | Description |
|-------------|-------------|
| `copy` | Output equals input (identity sequence task — trivial for self-attention) |
| `reverse` | Output is the reversed input |
| `sort` | Output is the input sorted lexicographically |

## Vocabulary
- 32 content symbols: digits `0-9` plus letters `a-v`.
- Special tokens: `<pad>` (0), `<bos>` (1), `<eos>` (2).
- Total vocab size: 35.

## Schema (`data/processed/sequences.parquet`)
| Field | Type | Description |
|-------|------|-------------|
| `seq_id` | int | Monotonic index 0..29,999 |
| `task_type` | str | one of {copy, reverse, sort} |
| `input_seq` | str | space-separated input tokens (without specials) |
| `target_seq` | str | space-separated target tokens (without specials) |
| `length` | int | number of tokens in the input |
| `split` | str | one of {train, val, test_id, test_ood} |

## Splits
- 24,000 train (length 4-16)
- 3,000 val (length 4-16)
- 1,000 test_id (length 4-16, in-distribution)
- 2,000 test_ood (length 17-32, length-extrapolation)

## Generator seed
`numpy.random.default_rng(seed=2017)` — chosen for the year of the paper.

## Licensing
Synthetic — MIT.
