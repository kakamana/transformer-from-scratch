"""FastAPI for Transformer from Scratch.

POST /attend with a sequence string; returns the model's output sequence and
per-head attention weights.
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Transformer from Scratch", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AttendRequest(BaseModel):
    sequence: str = Field(..., description="Whitespace-separated content tokens.")


class AttendResponse(BaseModel):
    output: str
    attention_weights_per_head: list[list[list[float]]]
    n_heads: int
    seq_len: int


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/attend", response_model=AttendResponse)
def attend(req: AttendRequest) -> AttendResponse:
    try:
        from transformer_scratch.serve import attend as _attend  # lazy

        result = _attend(req.sequence)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Model not trained: {exc}")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    return AttendResponse(**result)
