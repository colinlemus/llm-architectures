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

from .common import as_array, require, require_int, rng, sigmoid, softmax
from .mlp import swiglu_mlp


def make_swiglu_expert(d_model: int, hidden: int, seed: int) -> Callable[[np.ndarray], np.ndarray]:
    g = rng(seed)
    W_gate, W_up = g.normal(0, 0.2, (d_model, hidden)), g.normal(0, 0.2, (d_model, hidden))
    W_down = g.normal(0, 0.2, (hidden, d_model))
    return lambda x: swiglu_mlp(x, W_gate, W_up, W_down)


def _router_logits(x, W_router, k):
    x, W_router = as_array("x", x, 2), as_array("W_router", W_router, 2)
    require(x.shape[1] == W_router.shape[0], f"W_router must be (d_model, n_experts) with d_model = {x.shape[1]}")
    k = require_int("k", k)
    require(1 <= k <= W_router.shape[1], "k must be between 1 and n_experts")
    return x @ W_router, k


def softmax_topk_router(x, W_router, k: int):
    """Mixtral: pick the k largest logits, then softmax over just those k."""
    logits, k = _router_logits(x, W_router, k)
    idx = np.argsort(-logits, axis=1, kind="stable")[:, :k]
    weights = softmax(np.take_along_axis(logits, idx, axis=1), axis=1)
    return idx, weights, softmax(logits, axis=1)


def sigmoid_bias_router(x, W_router, k: int, bias=None):
    """DeepSeek V3: sigmoid affinity per expert; choose top-k by (affinity + bias);
    the mixing weights use the affinities only (bias affects WHO, never HOW MUCH)."""
    logits, k = _router_logits(x, W_router, k)
    scores = sigmoid(logits)
    n = scores.shape[1]
    bias = np.zeros(n) if bias is None else as_array("bias", bias, 1)
    require(bias.shape == (n,), f"bias must have one entry per expert ({n}), got {bias.shape}")
    idx = np.argsort(-(scores + bias), axis=1, kind="stable")[:, :k]
    # weights = chosen / chosen.sum(), computed from log sigmoid (= -logaddexp(0, -z)) so
    # that tiny affinities (very negative logits) cannot underflow into 0 / 0 = NaN.
    chosen_log = -np.logaddexp(0.0, -np.take_along_axis(logits, idx, axis=1))
    return idx, softmax(chosen_log, axis=1), scores


def moe_layer(x, experts: Sequence[Callable], idx, weights, shared_experts: Sequence[Callable] = (),
              n_zero_experts: int = 0):
    """out_t = sum_j weights[t, j] * expert_{idx[t, j]}(x_t) + sum shared(x_t).

    Expert ids >= len(experts) are zero experts: they return the input unchanged and cost no math.
    """
    x = as_array("x", x, 2)
    n_real = len(experts)
    n_zero_experts = require_int("n_zero_experts", n_zero_experts, 0)
    idx = np.asarray(idx)
    require(np.issubdtype(idx.dtype, np.integer), f"expert ids (idx) must be integers, got dtype {idx.dtype}")
    require(idx.ndim == 2 and idx.shape[0] == x.shape[0],
            f"idx must be (T, k) with one row per token: x has {x.shape[0]} rows, idx has shape {idx.shape}")
    weights = as_array("weights", weights, 2)
    require(weights.shape == idx.shape, f"weights must have the same shape as idx {idx.shape}, got {weights.shape}")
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
    """How many picks each expert received."""
    n_experts = require_int("n_experts", n_experts, 1)
    idx = np.asarray(idx)
    require(idx.size == 0 or np.issubdtype(idx.dtype, np.integer), f"expert ids must be integers, got dtype {idx.dtype}")
    require(idx.size == 0 or (idx.min() >= 0 and idx.max() < n_experts), f"expert ids must be in [0, {n_experts})")
    return np.bincount(idx.ravel().astype(int), minlength=n_experts)


def switch_aux_loss(router_probs, idx, n_experts: int) -> float:
    """N * sum_i f_i * P_i  (f_i: share of all T*k picks sent to expert i, P_i: its mean router prob).

    Equals 1.0 when perfectly balanced. Its maximum, when one expert is always chosen
    and gets all the probability, is N for top-1 but N/k for top-k: each token picks k
    DISTINCT experts, so one expert can receive at most 1/k of the picks. (f here sums
    to 1; HF Mixtral's load_balancing_loss_func lets f sum to k, so its value is k x this.)
    """
    idx = np.asarray(idx)
    require(idx.size > 0, "idx is empty: there are no routing decisions to balance")
    router_probs = as_array("router_probs", router_probs, 2)
    require(router_probs.shape[1] == n_experts, f"router_probs must have one column per expert ({n_experts})")
    f = expert_load(idx, n_experts) / idx.size
    p = router_probs.mean(axis=0)
    return float(n_experts * np.sum(f * p))


def update_balance_bias(bias, load, gamma: float = 0.01):
    """Aux-loss-free balancing step: overloaded experts down, idle experts up."""
    require(gamma > 0, f"gamma must be > 0 (a negative step would push the wrong way), got {gamma}")
    load = np.asarray(load, dtype=np.float64)
    return np.asarray(bias, dtype=np.float64) + gamma * np.sign(load.mean() - load)


def moe_param_counts(d_model: int, n_layers: int, expert_hidden: int, n_experts: int, top_k: int,
                     n_shared: int = 0, non_expert_params: int = 0) -> dict[str, int]:
    require(min(d_model, n_layers, expert_hidden, n_experts, top_k) > 0, "sizes, n_experts and top_k must be > 0")
    require(n_shared >= 0 and non_expert_params >= 0, "n_shared and non_expert_params must be >= 0")
    require(top_k <= n_experts, f"top_k ({top_k}) cannot exceed n_experts ({n_experts})")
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
