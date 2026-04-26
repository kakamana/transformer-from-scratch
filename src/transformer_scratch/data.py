"""Synthetic sequence corpus for the Transformer-from-Scratch project.

Three tasks where the input/output dependency is exact and known:
    - copy:    output equals input
    - reverse: output is the reversed input
    - sort:    output is the input sorted lexicographically

Total: 30,000 sequence pairs by default.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW = DATA_DIR / "raw"
PROCESSED = DATA_DIR / "processed"

# Special tokens occupy the first three slots; content tokens fill the rest.
PAD, BOS, EOS = "<pad>", "<bos>", "<eos>"
SPECIAL_TOKENS = [PAD, BOS, EOS]
CONTENT_TOKENS = list("0123456789") + list("abcdefghijklmnopqrstuv")  # 32 chars
VOCAB = SPECIAL_TOKENS + CONTENT_TOKENS  # 35 tokens
TOK2ID = {t: i for i, t in enumerate(VOCAB)}
ID2TOK = {i: t for t, i in TOK2ID.items()}
VOCAB_SIZE = len(VOCAB)

TASKS = ("copy", "reverse", "sort")


def _apply_task(tokens: list[str], task: str) -> list[str]:
    if task == "copy":
        return list(tokens)
    if task == "reverse":
        return list(reversed(tokens))
    if task == "sort":
        return sorted(tokens)
    raise ValueError(f"unknown task {task!r}")


def make_sequence_corpus(
    n: int = 30_000,
    train_len_range: tuple[int, int] = (4, 16),
    ood_len_range: tuple[int, int] = (17, 32),
    seed: int = 2017,
) -> pd.DataFrame:
    """Generate `n` sequence pairs across three tasks plus a length-OOD eval split."""
    rng = np.random.default_rng(seed)
    rows = []
    n_train = int(0.80 * n)
    n_val = int(0.10 * n)
    n_test_id = int(0.034 * n)
    n_test_ood = n - n_train - n_val - n_test_id

    def emit(seq_id: int, split: str, len_range: tuple[int, int]):
        length = int(rng.integers(len_range[0], len_range[1] + 1))
        tokens = list(rng.choice(CONTENT_TOKENS, size=length, replace=True))
        task = TASKS[seq_id % 3]
        target = _apply_task(tokens, task)
        return dict(
            seq_id=seq_id,
            task_type=task,
            input_seq=" ".join(tokens),
            target_seq=" ".join(target),
            length=length,
            split=split,
        )

    seq_id = 0
    for _ in range(n_train):
        rows.append(emit(seq_id, "train", train_len_range))
        seq_id += 1
    for _ in range(n_val):
        rows.append(emit(seq_id, "val", train_len_range))
        seq_id += 1
    for _ in range(n_test_id):
        rows.append(emit(seq_id, "test_id", train_len_range))
        seq_id += 1
    for _ in range(n_test_ood):
        rows.append(emit(seq_id, "test_ood", ood_len_range))
        seq_id += 1

    return pd.DataFrame(rows)


def encode(seq: str, max_len: int) -> np.ndarray:
    """Encode a whitespace-separated content string as a left-aligned int array with <pad>."""
    ids = [TOK2ID[t] for t in seq.split()]
    if len(ids) >= max_len:
        return np.array(ids[:max_len], dtype=np.int64)
    pad_id = TOK2ID[PAD]
    return np.array(ids + [pad_id] * (max_len - len(ids)), dtype=np.int64)


def write_processed() -> Path:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df = make_sequence_corpus()
    out = PROCESSED / "sequences.parquet"
    df.to_parquet(out, index=False)
    csv_out = PROCESSED / "sequences.csv"
    df.to_csv(csv_out, index=False)
    return out


if __name__ == "__main__":
    p = write_processed()
    print(f"wrote sequences -> {p}")
