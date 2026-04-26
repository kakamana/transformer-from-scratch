"""Feature pipeline for the Transformer notebooks.

Two utilities:
    1. `build_feature_pipeline` — sklearn pipeline used in 02_features.ipynb to
       turn raw token sequences into per-position one-hot + positional features
       for the Dataiku-compatible LogisticRegression baseline.
    2. `sinusoidal_positional_encoding` — pure NumPy positional encoding from
       Vaswani et al. eq. (5) and (6).
"""
from __future__ import annotations

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import TOK2ID, VOCAB_SIZE


def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> np.ndarray:
    """Return the (seq_len, d_model) positional matrix from the paper."""
    pos = np.arange(seq_len)[:, None]
    i = np.arange(d_model)[None, :]
    angle_rates = 1.0 / np.power(10000.0, (2 * (i // 2)) / d_model)
    angle_rads = pos * angle_rates
    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(angle_rads[:, 0::2])
    pe[:, 1::2] = np.cos(angle_rads[:, 1::2])
    return pe


def expand_sequence_features(
    sequences: list[str],
    max_len: int,
    d_model: int = 16,
) -> np.ndarray:
    """Flatten each sequence into a per-token feature vector for the sklearn baseline.

    Each token is concatenated (one-hot, positional encoding) so the resulting
    matrix is (n_samples, max_len * (vocab_size + d_model)).
    """
    pe = sinusoidal_positional_encoding(max_len, d_model)
    out = np.zeros((len(sequences), max_len * (VOCAB_SIZE + d_model)), dtype=np.float32)
    for r, seq in enumerate(sequences):
        ids = [TOK2ID.get(t, 0) for t in seq.split()][:max_len]
        for j, tid in enumerate(ids):
            base = j * (VOCAB_SIZE + d_model)
            out[r, base + tid] = 1.0
            out[r, base + VOCAB_SIZE : base + VOCAB_SIZE + d_model] = pe[j]
    return out


def build_feature_pipeline() -> Pipeline:
    """Sklearn pipeline used by the Dataiku notebook fallback."""
    return Pipeline(steps=[("scaler", StandardScaler(with_mean=False))])
