"""PyTorch Transformer implementation + training loop.

The notebook fallback uses NumPy attention (in `numpy_attention`) and a sklearn
LogisticRegression baseline so it runs in Dataiku without a torch import.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .data import PROCESSED, TOK2ID, VOCAB_SIZE, encode

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# 1. Pure-NumPy single-head attention (notebook-friendly)
# -----------------------------------------------------------------------------


def numpy_attention_forward(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Single-head scaled-dot-product attention, NumPy-only.

    Returns (output, attention_weights).
    """
    d_k = q.shape[-1]
    scores = q @ k.T / math.sqrt(d_k)
    if mask is not None:
        scores = np.where(mask == 0, -1e9, scores)
    scores = scores - scores.max(axis=-1, keepdims=True)
    e = np.exp(scores)
    attn = e / e.sum(axis=-1, keepdims=True)
    return attn @ v, attn


def numpy_attention_backward(
    d_out: np.ndarray,
    attn: np.ndarray,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hand-derived backward for single-head attention.

    See docs/03_methodology.md section 4 for the derivation.
    """
    d_k = q.shape[-1]
    d_v = attn.T @ d_out
    d_attn = d_out @ v.T
    # softmax row-wise jacobian: dS = A * (dA - sum(dA * A))
    sum_term = (d_attn * attn).sum(axis=-1, keepdims=True)
    d_scaled = attn * (d_attn - sum_term)
    d_scores = d_scaled / math.sqrt(d_k)
    d_q = d_scores @ k
    d_k_grad = d_scores.T @ q
    return d_q, d_k_grad, d_v


# -----------------------------------------------------------------------------
# 2. PyTorch production Transformer
# -----------------------------------------------------------------------------


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.d_k = d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.o = nn.Linear(d_model, d_model)
        self.last_attn: torch.Tensor | None = None

    def forward(
        self,
        x: torch.Tensor,
        kv: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        kv = x if kv is None else kv
        b, nq, _ = x.shape
        nk = kv.size(1)
        Q = self.q(x).view(b, nq, self.h, self.d_k).transpose(1, 2)
        K = self.k(kv).view(b, nk, self.h, self.d_k).transpose(1, 2)
        V = self.v(kv).view(b, nk, self.h, self.d_k).transpose(1, 2)
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = scores.softmax(dim=-1)
        self.last_attn = attn.detach()
        out = (attn @ V).transpose(1, 2).contiguous().view(b, nq, self.h * self.d_k)
        return self.o(out)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ff = FeedForward(d_model, d_ff)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        x = self.ln1(x + self.drop(self.attn(x, mask=src_mask)))
        x = self.ln2(x + self.drop(self.ff(x)))
        return x


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.cross_attn = MultiHeadAttention(d_model, n_heads)
        self.ff = FeedForward(d_model, d_ff)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ln3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, y, enc, tgt_mask=None, src_mask=None):
        y = self.ln1(y + self.drop(self.self_attn(y, mask=tgt_mask)))
        y = self.ln2(y + self.drop(self.cross_attn(y, kv=enc, mask=src_mask)))
        y = self.ln3(y + self.drop(self.ff(y)))
        return y


class Transformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 64,
        n_heads: int = 4,
        d_ff: int = 256,
        n_enc: int = 2,
        n_dec: int = 2,
        max_len: int = 64,
        pad_id: int = 0,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pe = PositionalEncoding(d_model, max_len=max_len)
        self.encoder = nn.ModuleList([EncoderBlock(d_model, n_heads, d_ff) for _ in range(n_enc)])
        self.decoder = nn.ModuleList([DecoderBlock(d_model, n_heads, d_ff) for _ in range(n_dec)])
        self.proj = nn.Linear(d_model, vocab_size)
        self.d_model = d_model

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.pe(self.embed(src) * math.sqrt(self.d_model))
        for blk in self.encoder:
            x = blk(x, src_mask=src_mask)
        return x

    def decode(self, tgt, enc, tgt_mask=None, src_mask=None):
        y = self.pe(self.embed(tgt) * math.sqrt(self.d_model))
        for blk in self.decoder:
            y = blk(y, enc, tgt_mask=tgt_mask, src_mask=src_mask)
        return self.proj(y)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        enc = self.encode(src, src_mask=src_mask)
        return self.decode(tgt, enc, tgt_mask=tgt_mask, src_mask=src_mask)

    def attention_weights(self) -> list[torch.Tensor]:
        """Return last-batch attention weights from each encoder block."""
        out = []
        for blk in self.encoder:
            if blk.attn.last_attn is not None:
                out.append(blk.attn.last_attn)
        return out


# -----------------------------------------------------------------------------
# 3. Dataset + training loop
# -----------------------------------------------------------------------------


class SeqDataset(Dataset):
    def __init__(self, df, max_len: int = 32):
        self.inp = [encode(s, max_len) for s in df["input_seq"]]
        self.tgt = [encode(s, max_len) for s in df["target_seq"]]
        self.max_len = max_len

    def __len__(self):
        return len(self.inp)

    def __getitem__(self, i):
        return torch.from_numpy(self.inp[i]), torch.from_numpy(self.tgt[i])


def causal_mask(n: int) -> torch.Tensor:
    return torch.tril(torch.ones(n, n)).unsqueeze(0).unsqueeze(0)


def train_transformer(
    train_df,
    val_df,
    epochs: int = 3,
    batch_size: int = 64,
    lr: float = 1e-3,
    max_len: int = 32,
) -> Transformer:
    torch.manual_seed(2017)
    model = Transformer(max_len=max_len)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    train = DataLoader(SeqDataset(train_df, max_len), batch_size=batch_size, shuffle=True)
    val = DataLoader(SeqDataset(val_df, max_len), batch_size=batch_size)
    cmask = causal_mask(max_len)
    history = []
    for ep in range(epochs):
        model.train()
        total = 0.0
        for src, tgt in train:
            opt.zero_grad()
            logits = model(src, tgt, tgt_mask=cmask)
            loss = F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE),
                tgt.reshape(-1),
                ignore_index=TOK2ID["<pad>"],
            )
            loss.backward()
            opt.step()
            total += loss.item() * src.size(0)
        train_loss = total / len(train.dataset)
        val_acc = evaluate_token_accuracy(model, val, max_len)
        history.append((train_loss, val_acc))
    model.history = history
    return model


def evaluate_token_accuracy(model: Transformer, loader: DataLoader, max_len: int) -> float:
    model.eval()
    correct, total = 0, 0
    cmask = causal_mask(max_len)
    pad = TOK2ID["<pad>"]
    with torch.no_grad():
        for src, tgt in loader:
            logits = model(src, tgt, tgt_mask=cmask)
            pred = logits.argmax(-1)
            mask = tgt != pad
            correct += ((pred == tgt) & mask).sum().item()
            total += mask.sum().item()
    return correct / max(total, 1)


def save_model(model: Transformer, name: str = "transformer.pt") -> Path:
    path = MODEL_DIR / name
    torch.save(model.state_dict(), path)
    return path


def load_model(name: str = "transformer.pt", **cfg) -> Transformer:
    model = Transformer(**cfg)
    model.load_state_dict(torch.load(MODEL_DIR / name, map_location="cpu"))
    model.eval()
    return model


if __name__ == "__main__":
    import pandas as pd

    df = pd.read_parquet(PROCESSED / "sequences.parquet")
    train = df[df["split"] == "train"].sample(2000, random_state=0)  # quick demo
    val = df[df["split"] == "val"].sample(500, random_state=0)
    model = train_transformer(train, val, epochs=2)
    p = save_model(model)
    print(f"saved -> {p}")
