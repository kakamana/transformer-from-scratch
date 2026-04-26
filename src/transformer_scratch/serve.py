"""Inference helpers for the FastAPI /attend endpoint."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from .data import ID2TOK, TOK2ID, encode
from .models import MODEL_DIR, Transformer, causal_mask


@lru_cache(maxsize=1)
def _load() -> Transformer:
    model = Transformer(max_len=32)
    p = MODEL_DIR / "transformer.pt"
    if p.exists():
        model.load_state_dict(torch.load(p, map_location="cpu"))
    model.eval()
    return model


def attend(input_seq: str, max_len: int = 32) -> dict:
    """Run inference and return decoded output + per-head attention weights."""
    model = _load()
    src = torch.from_numpy(encode(input_seq, max_len)).unsqueeze(0)
    tgt = src.clone()  # use input as decoder seed; for the copy task this is exact
    with torch.no_grad():
        logits = model(src, tgt, tgt_mask=causal_mask(max_len))
    pred_ids = logits.argmax(-1).squeeze(0).tolist()
    pad = TOK2ID["<pad>"]
    output = " ".join(ID2TOK[i] for i in pred_ids if i != pad)
    weights = model.attention_weights()
    if weights:
        # Use the last encoder block (shape: [1, n_heads, q, k]).
        attn = weights[-1].squeeze(0).cpu().numpy()
    else:
        attn = np.zeros((4, max_len, max_len), dtype=np.float32)
    actual_len = len(input_seq.split())
    attn = attn[:, :actual_len, :actual_len]
    return {
        "output": output,
        "attention_weights_per_head": attn.tolist(),
        "n_heads": int(attn.shape[0]),
        "seq_len": int(actual_len),
    }
