"""Chapter 7: trade the growing KV cache for ONE fixed-size memory.

Drop the softmax and attention becomes associative:
    o_t = sum_{s<=t} (q_t . k_s) v_s = q_t @ S_t,   where   S_t = sum_{s<=t} k_s v_s^T
S is a (d_k x d_v) matrix that never grows, no matter how long the text. Each new
token just adds its outer product. Variants differ in HOW they update S:

* Linear attention:     S = S + k v^T                           (only ever adds; gets muddy)
* Gated linear / Mamba-2: S = a_t S + k v^T                      (fade old memory by a_t)
* DeltaNet:             S = S - b k (k^T S) + b k v^T           (overwrite what key k stored)
* Gated DeltaNet:       S = a_t (I - b k k^T) S + b k v^T       (overwrite AND fade; Qwen3-Next, Qwen 3.5)
* Kimi Delta Attention: S = (I - b k k^T) diag(a_t) S + b k v^T (a separate fade per row; Kimi Linear, K3)
* Mamba-2 (SSM):        h = exp(dt A) h + dt B x^T,  y = C h    (= gated linear attention with
                                                                  q=C, k=dt*B, v=x, a=exp(dt*A))
"""
from __future__ import annotations

import numpy as np

from .common import as_array, causal_mask, require


def _qkv(q, k, v):
    q, k, v = as_array("q", q, 2), as_array("k", k, 2), as_array("v", v, 2)
    require(q.shape == k.shape and k.shape[0] == v.shape[0], "q, k must match and share length with v")
    return q, k, v


def _per_step(name, x, t):
    x = as_array(name, x, 1)
    require(x.shape == (t,), f"{name} must have one value per token")
    return x


def linear_attention_parallel(q, k, v):
    """Training form: a (T x T) causal matrix of plain dot products, no softmax."""
    q, k, v = _qkv(q, k, v)
    return ((q @ k.T) * causal_mask(q.shape[0])) @ v


def linear_attention_recurrent(q, k, v):
    """Inference form: one (d_k x d_v) state updated token by token."""
    q, k, v = _qkv(q, k, v)
    S = np.zeros((k.shape[1], v.shape[1]))
    out = np.zeros((q.shape[0], v.shape[1]))
    for t in range(q.shape[0]):
        S = S + np.outer(k[t], v[t])
        out[t] = q[t] @ S
    return out, S


def gated_linear_attention_recurrent(q, k, v, alpha):
    q, k, v = _qkv(q, k, v)
    alpha = _per_step("alpha", alpha, q.shape[0])
    S = np.zeros((k.shape[1], v.shape[1]))
    out = np.zeros((q.shape[0], v.shape[1]))
    for t in range(q.shape[0]):
        S = alpha[t] * S + np.outer(k[t], v[t])
        out[t] = q[t] @ S
    return out, S


def gated_deltanet_recurrent(q, k, v, alpha, beta):
    """S = alpha_t (S - beta_t k (k^T S)) + beta_t k v^T. Keys should be L2-normalised."""
    q, k, v = _qkv(q, k, v)
    t_len = q.shape[0]
    alpha, beta = _per_step("alpha", alpha, t_len), _per_step("beta", beta, t_len)
    S = np.zeros((k.shape[1], v.shape[1]))
    out = np.zeros((t_len, v.shape[1]))
    for t in range(t_len):
        S = alpha[t] * (S - beta[t] * np.outer(k[t], k[t] @ S)) + beta[t] * np.outer(k[t], v[t])
        out[t] = q[t] @ S
    return out, S


def kimi_delta_attention_recurrent(q, k, v, alpha, beta):
    """Like Gated DeltaNet, but alpha is a vector: every row of the memory fades at its own speed.

    alpha: (T, d_k) per-channel decay in [0, 1].
    """
    q, k, v = _qkv(q, k, v)
    t_len = q.shape[0]
    alpha = as_array("alpha", alpha, 2)
    require(alpha.shape == k.shape, "alpha must be (T, d_k)")
    beta = _per_step("beta", beta, t_len)
    S = np.zeros((k.shape[1], v.shape[1]))
    out = np.zeros((t_len, v.shape[1]))
    for t in range(t_len):
        S = alpha[t][:, None] * S
        S = S - beta[t] * np.outer(k[t], k[t] @ S) + beta[t] * np.outer(k[t], v[t])
        out[t] = q[t] @ S
    return out, S


def mamba2_scan(x, B, C, dt, A: float):
    """Selective state space (Mamba-2, scalar A per head).

    x: (T, d_v) inputs   B, C: (T, n) input/output projections   dt: (T,) step sizes > 0
    A < 0. Big dt -> forget the past and write the input strongly; dt ~ 0 -> ignore input, keep state.
    """
    x, B, C = as_array("x", x, 2), as_array("B", B, 2), as_array("C", C, 2)
    dt = _per_step("dt", dt, x.shape[0])
    require(A < 0, "A must be negative so the state decays")
    require(np.all(dt >= 0), "dt must be non-negative")
    h = np.zeros((B.shape[1], x.shape[1]))
    y = np.zeros_like(x)
    for t in range(x.shape[0]):
        h = np.exp(dt[t] * A) * h + np.outer(dt[t] * B[t], x[t])
        y[t] = C[t] @ h
    return y, h


def state_bytes(d_k: int, d_v: int, n_heads: int = 1, bytes_per_value: float = 2) -> float:
    return d_k * d_v * n_heads * bytes_per_value
