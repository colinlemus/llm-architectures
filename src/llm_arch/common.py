"""Shared numeric helpers.

Everything in this project is plain NumPy (float64) so every operation is visible
and the tests can check exact equalities instead of loose GPU tolerances.
"""
from __future__ import annotations

import numpy as np

NEG_INF = -np.inf


def require(condition: bool | np.bool_, message: str) -> None:
    """Raise ValueError with a readable message when a precondition fails."""
    if not condition:
        raise ValueError(message)


def require_int(name: str, value, min_value: int | None = None) -> int:
    """Check that a size, count or token id is a real integer (bools, floats and strings
    are refused rather than silently truncated) and optionally at least `min_value`."""
    ok = isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
    require(ok, f"{name} must be an int, got {value!r}")
    if min_value is not None:
        require(bool(value >= min_value), f"{name} must be >= {min_value}, got {value}")
    return int(value)


def as_array(name: str, x, ndim: int | tuple[int, ...] | None = None, allow_neg_inf: bool = False) -> np.ndarray:
    """Convert to a float64 array, optionally check its number of dimensions, and refuse
    values that would silently turn the maths into NaN.

    NaN and +inf are always refused. -inf is refused too unless `allow_neg_inf`: it is a
    meaningful value only for scores and logits ("this key may never be chosen"), never
    for data such as queries, keys, values or hidden states.
    """
    require(x is not None, f"{name} must be an array of real numbers, got None")
    raw = np.asarray(x)
    require(raw.dtype.kind != "c", f"{name} must be real, got complex values")
    require(raw.dtype.kind in "biufO", f"{name} must be an array of real numbers, got dtype {raw.dtype}")
    try:
        arr = raw.astype(np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an array of real numbers, got dtype {raw.dtype}") from None
    if ndim is not None:
        allowed = (ndim,) if isinstance(ndim, int) else ndim
        require(arr.ndim in allowed, f"{name} must have ndim in {allowed}, got shape {arr.shape}")
    require(not np.any(np.isnan(arr) | np.isposinf(arr)), f"{name} contains NaN or +inf")
    require(allow_neg_inf or not np.any(np.isneginf(arr)), f"{name} contains -inf (only scores and logits may)")
    return arr


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def softmax(x, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax. Rows that are entirely -inf become all zeros.

    -inf means "masked out" and is fine; NaN or +inf has no sensible answer (it would
    come out as NaN), so it is refused.
    """
    x = np.asarray(x, dtype=np.float64)
    require(not np.any(np.isnan(x) | np.isposinf(x)), "softmax input contains NaN or +inf")
    require(x.ndim > 0 and x.shape[axis] > 0, f"softmax over an empty axis (shape {x.shape}, axis {axis})")
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    e = np.exp(x - m)
    s = e.sum(axis=axis, keepdims=True)
    return e / np.where(s == 0.0, 1.0, s)


def sigmoid(x) -> np.ndarray:
    """Stable logistic function: 1 / (1 + e^-x).

    Written as e^min(x, 0) / (1 + e^-|x|): no exponent is ever positive, so nothing
    overflows, and for very negative x it stays accurate (sigmoid(-40) = 4.2e-18, not 0).
    """
    x = np.asarray(x, dtype=np.float64)
    return np.exp(np.minimum(x, 0.0)) / (1.0 + np.exp(-np.abs(x)))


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
    t = require_int("sequence length", t, 1)
    return np.tril(np.ones((t, t), dtype=bool))


def apply_mask(scores: np.ndarray, mask) -> np.ndarray:
    """Set scores to -inf where mask is False. The mask must match the scores exactly
    (no silent broadcasting of a (T,) mask into a column mask)."""
    if mask is None:
        return scores
    mask = np.asarray(mask, dtype=bool)
    require(mask.shape == scores.shape[-2:] or mask.shape == scores.shape,
            f"mask shape {mask.shape} does not match scores shape {scores.shape}")
    return np.where(mask, scores, NEG_INF)


def scaled_dot_product_attention(q, k, v, mask: np.ndarray | None = None):
    """Softmax attention for one head (or a batch of heads on the leading axis).

    q: (..., Tq, d)   k: (..., Tk, d)   v: (..., Tk, dv)   mask: (Tq, Tk) bool
    Returns (output (..., Tq, dv), weights (..., Tq, Tk)).
    """
    q, k, v = as_array("q", q), as_array("k", k), as_array("v", v)
    require(min(q.ndim, k.ndim, v.ndim) >= 2, f"q, k, v must be (..., T, d), got {q.shape}, {k.shape}, {v.shape}")
    require(q.shape[-1] == k.shape[-1], f"q and k head dims differ: {q.shape} vs {k.shape}")
    require(k.shape[-2] == v.shape[-2], f"k and v lengths differ: {k.shape} vs {v.shape}")
    require(q.shape[-1] > 0, "head dim must be > 0 (scores are scaled by 1/sqrt(head dim))")
    require(k.shape[-2] > 0, "need at least one key to attend to")
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(q.shape[-1])
    weights = softmax(apply_mask(scores, mask), axis=-1)
    return weights @ v, weights
