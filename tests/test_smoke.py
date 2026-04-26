import numpy as np
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_corpus_shape():
    from transformer_scratch.data import make_sequence_corpus

    df = make_sequence_corpus(n=300)
    assert len(df) == 300
    assert set(df["task_type"].unique()) <= {"copy", "reverse", "sort"}
    assert (df["length"] >= 4).all()


def test_numpy_attention_gradient_matches_finite_difference():
    from transformer_scratch.models import (
        numpy_attention_backward,
        numpy_attention_forward,
    )

    rng = np.random.default_rng(0)
    n, d = 5, 4
    q = rng.standard_normal((n, d))
    k = rng.standard_normal((n, d))
    v = rng.standard_normal((n, d))

    out, attn = numpy_attention_forward(q, k, v)
    d_out = np.ones_like(out)
    d_q, _, _ = numpy_attention_backward(d_out, attn, q, k, v)

    eps = 1e-4

    def loss(qx):
        oo, _ = numpy_attention_forward(qx, k, v)
        return oo.sum()

    fd = np.zeros_like(q)
    for i in range(n):
        for j in range(d):
            qp = q.copy(); qm = q.copy()
            qp[i, j] += eps; qm[i, j] -= eps
            fd[i, j] = (loss(qp) - loss(qm)) / (2 * eps)
    assert np.allclose(d_q, fd, atol=1e-3)


def test_positional_encoding_shape():
    from transformer_scratch.features import sinusoidal_positional_encoding

    pe = sinusoidal_positional_encoding(16, 32)
    assert pe.shape == (16, 32)
    # Check sin / cos invariant: column 0 is sin(0)=0 at row 0
    assert abs(pe[0, 0]) < 1e-9
