"""Chapters 9-10: Mixture of Experts.

Replace the one big MLP with many expert MLPs and a router that sends each token to
only k of them. Total parameters (memory) grow; active parameters (compute) don't.

* Mixtral (2023): 8 experts, top-2, softmax over the two chosen logits.
* Fine-grained experts (DeepSeekMoE): cut each expert into m smaller ones and pick m x
  more, same compute, but vastly more combinations, so experts can specialise.
* Shared expert: one expert every token always visits (the "front desk") so common
  knowledge is not re-learned inside every expert.
* Load balancing: an auxiliary loss (Switch Transformer) penalises uneven load but also
  pulls against next-token quality. DeepSeek V3's auxiliary-loss-free fix: a bias per
  expert, added ONLY when choosing the top-k, nudged up for idle experts and down for
  busy ones. The bias never changes how much an output counts.
* Zero experts (LongCat): experts with no weights that hand the token back unchanged,
  so easy tokens spend less compute.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

from .common import as_array, require, rng, sigmoid, softmax
from .mlp import swiglu_mlp


def make_swiglu_expert(d_model: int, hidden: int, seed: int) -> Callable[[np.ndarray], np.ndarray]:
    g = rng(seed)
    W_gate, W_up = g.normal(0, 0.2, (d_model, hidden)), g.normal(0, 0.2, (d_model, hidden))
    W_down = g.normal(0, 0.2, (hidden, d_model))
    return lambda x: swiglu_mlp(x, W_gate, W_up, W_down)


def softmax_topk_router(x, W_router, k: int):
    """Mixtral: pick the k largest logits, then softmax over just those k."""
    logits = as_array("x", x, 2) @ W_router
    require(1 <= k <= logits.shape[1], "k must be between 1 and n_experts")
    idx = np.argsort(-logits, axis=1, kind="stable")[:, :k]
    weights = softmax(np.take_along_axis(logits, idx, axis=1), axis=1)
    return idx, weights, softmax(logits, axis=1)


def sigmoid_bias_router(x, W_router, k: int, bias=None):
    """DeepSeek V3: sigmoid affinity per expert; choose top-k by (affinity + bias);
    the mixing weights use the affinities only (bias affects WHO, never HOW MUCH)."""
    scores = sigmoid(as_array("x", x, 2) @ W_router)
    n = scores.shape[1]
    require(1 <= k <= n, "k must be between 1 and n_experts")
    bias = np.zeros(n) if bias is None else as_array("bias", bias, 1)
    idx = np.argsort(-(scores + bias), axis=1, kind="stable")[:, :k]
    chosen = np.take_along_axis(scores, idx, axis=1)
    return idx, chosen / chosen.sum(axis=1, keepdims=True), scores


def moe_layer(x, experts: Sequence[Callable], idx, weights, shared_experts: Sequence[Callable] = (),
              n_zero_experts: int = 0):
    """out_t = sum_j weights[t, j] * expert_{idx[t, j]}(x_t) + sum shared(x_t).

    Expert ids >= len(experts) are zero experts: they return the input unchanged and cost no math.
    """
    x = as_array("x", x, 2)
    n_real = len(experts)
    require(np.all(idx < n_real + n_zero_experts) and np.all(idx >= 0), "expert index out of range")
    out = np.zeros_like(x)
    real_calls = np.zeros(x.shape[0], dtype=int)
    for t in range(x.shape[0]):
        for e, w in zip(idx[t], weights[t]):
            if e < n_real:
                out[t] += w * experts[e](x[t:t + 1])[0]
                real_calls[t] += 1
            else:
                out[t] += w * x[t]
        for s in shared_experts:
            out[t] += s(x[t:t + 1])[0]
            real_calls[t] += 1
    return out, dict(real_expert_calls=real_calls)


def expert_load(idx, n_experts: int) -> np.ndarray:
    return np.bincount(np.asarray(idx).ravel(), minlength=n_experts)


def switch_aux_loss(router_probs, idx, n_experts: int) -> float:
    """N * sum_i f_i * P_i  (f_i: share of picks sent to expert i, P_i: its mean router prob).
    Equals 1.0 when perfectly balanced, up to N when one expert takes everything."""
    f = expert_load(idx, n_experts) / np.asarray(idx).size
    p = np.asarray(router_probs).mean(axis=0)
    return float(n_experts * np.sum(f * p))


def update_balance_bias(bias, load, gamma: float = 0.01):
    """Aux-loss-free balancing step: overloaded experts down, idle experts up."""
    load = np.asarray(load, dtype=np.float64)
    return np.asarray(bias, dtype=np.float64) + gamma * np.sign(load.mean() - load)


def moe_param_counts(d_model: int, n_layers: int, expert_hidden: int, n_experts: int, top_k: int,
                     n_shared: int = 0, non_expert_params: int = 0) -> dict[str, int]:
    per_expert = 3 * d_model * expert_hidden
    router = n_layers * d_model * n_experts
    total = n_layers * per_expert * (n_experts + n_shared) + router + non_expert_params
    active = n_layers * per_expert * (top_k + n_shared) + router + non_expert_params
    return dict(total=total, active=active, per_expert=per_expert)


def mixtral_8x7b_param_counts() -> dict[str, int]:
    """Mixtral 8x7B: Llama-like attention (32 heads, 8 KV heads) + 8 SwiGLU experts, top-2."""
    d, L, vocab = 4096, 32, 32_000
    attention = L * (d * d + 2 * d * 1024 + d * d)
    non_expert = attention + 2 * vocab * d + L * 2 * d + d
    return moe_param_counts(d, L, 14_336, n_experts=8, top_k=2, non_expert_params=non_expert)


def expert_combinations(n_experts: int, top_k: int) -> int:
    return math.comb(n_experts, top_k)
