"""Shared numeric helpers.

Everything in this project is plain NumPy (float64) so every operation is visible
and the tests can check exact equalities instead of loose GPU tolerances.
"""
from __future__ import annotations

import numpy as np

NEG_INF = -np.inf


def require(condition: bool, message: str) -> None:
    """Raise ValueError with a readable message when a precondition fails."""
    if not condition:
        raise ValueError(message)


def as_array(name: str, x, ndim: int | tuple[int, ...] | None = None) -> np.ndarray:
    """Convert to a float64 array and optionally check its number of dimensions."""
    arr = np.asarray(x, dtype=np.float64)
    if ndim is not None:
        allowed = (ndim,) if isinstance(ndim, int) else ndim
        require(arr.ndim in allowed, f"{name} must have ndim in {allowed}, got shape {arr.shape}")
    require(np.all(np.isfinite(arr) | np.isneginf(arr)), f"{name} contains NaN or +inf")
    return arr


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def softmax(x, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax. Rows that are entirely -inf become all zeros."""
    x = np.asarray(x, dtype=np.float64)
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    e = np.exp(x - m)
    s = e.sum(axis=axis, keepdims=True)
    return e / np.where(s == 0.0, 1.0, s)


def sigmoid(x) -> np.ndarray:
    """Stable logistic function: 1 / (1 + e^-x)."""
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def silu(x) -> np.ndarray:
    """SiLU / Swish: x * sigmoid(x). The soft switch inside SwiGLU."""
    x = np.asarray(x, dtype=np.float64)
    return x * sigmoid(x)


def gelu(x) -> np.ndarray:
    """GELU (tanh approximation, the one GPT-2 uses)."""
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def causal_mask(t: int) -> np.ndarray:
    """Boolean (t, t) mask: True where query i may read key j (j <= i)."""
    require(isinstance(t, (int, np.integer)) and t > 0, f"sequence length must be a positive int, got {t}")
    return np.tril(np.ones((t, t), dtype=bool))


def apply_mask(scores: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    if mask is None:
        return scores
    require(mask.shape == scores.shape[-2:] or mask.shape == scores.shape,
            f"mask shape {mask.shape} does not match scores shape {scores.shape}")
    return np.where(mask, scores, NEG_INF)


def scaled_dot_product_attention(q, k, v, mask: np.ndarray | None = None):
    """Softmax attention for one head (or a batch of heads on the leading axis).

    q: (..., Tq, d)   k: (..., Tk, d)   v: (..., Tk, dv)   mask: (Tq, Tk) bool
    Returns (output (..., Tq, dv), weights (..., Tq, Tk)).
    """
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    require(q.shape[-1] == k.shape[-1], f"q and k head dims differ: {q.shape} vs {k.shape}")
    require(k.shape[-2] == v.shape[-2], f"k and v lengths differ: {k.shape} vs {v.shape}")
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(q.shape[-1])
    weights = softmax(apply_mask(scores, mask), axis=-1)
    return weights @ v, weights
