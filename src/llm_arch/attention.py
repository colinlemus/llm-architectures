"""Chapters 3-4: attention's costs, and the cheaper attention layouts.

Masks (who may read whom):
* causal          - read yourself and everything before you.
* sliding window  - read only the last `window` tokens (Mistral 7B, Gemma 3/4, GPT-OSS).
* chunked         - read back only to the start of your chunk (Llama 4).

Key/value sharing (how much each token stores in the KV cache):
* MHA - every query head has its own K/V head        (GPT-2, Llama 2 7B)
* GQA - groups of query heads share one K/V head     (Llama 2 70B, all of Llama 3)
* MQA - all query heads share a single K/V head
The per-head softmax/score math is unchanged; the cache (and the K/V projection
weights) shrink by n_heads / n_kv_heads. Heads in a group are forced to read the same
keys and values, which is a modelling change, not a free lunch.

FlashAttention: the SAME softmax attention, computed tile by tile with an online
softmax so the (T x T) score matrix never exists in memory at once.
"""
from __future__ import annotations

import numpy as np

from .common import as_array, causal_mask, require, require_int, scaled_dot_product_attention


# ---------------------------------------------------------------------------- masks
def sliding_window_mask(t: int, window: int) -> np.ndarray:
    window = require_int("window", window, 1)
    mask = causal_mask(t)
    i, j = np.indices((t, t))
    return mask & (i - j < window)


def chunked_mask(t: int, chunk: int) -> np.ndarray:
    chunk = require_int("chunk", chunk, 1)
    mask = causal_mask(t)
    i, j = np.indices((t, t))
    return mask & (i // chunk == j // chunk)


# ---------------------------------------------------------------- MHA / GQA / MQA
def split_heads(x, n_heads: int):
    x = as_array("x", x, 2)
    n_heads = require_int("n_heads", n_heads, 1)   # before the modulo: 0 would divide by zero
    t, width = x.shape
    require(width % n_heads == 0, f"width {width} not divisible by {n_heads} heads")
    return x.reshape(t, n_heads, width // n_heads).transpose(1, 0, 2)


def merge_heads(x):
    h, t, hd = x.shape
    return x.transpose(1, 0, 2).reshape(t, h * hd)


def grouped_query_attention(x, W_q, W_k, W_v, W_o, n_heads: int, n_kv_heads: int, mask=None):
    """General attention: n_kv_heads == n_heads is MHA, 1 is MQA, anything between is GQA.

    Returns (output (T, d), cache) where cache holds what must be stored per token.
    """
    x = as_array("x", x, 2)
    n_heads = require_int("n_heads", n_heads, 1)
    n_kv_heads = require_int("n_kv_heads", n_kv_heads, 1)
    require(n_heads % n_kv_heads == 0,
            f"n_heads ({n_heads}) must be a positive multiple of n_kv_heads ({n_kv_heads})")
    W_q, W_k, W_v, W_o = (as_array(n, W, 2) for n, W in (("W_q", W_q), ("W_k", W_k), ("W_v", W_v), ("W_o", W_o)))
    q = split_heads(x @ W_q, n_heads)
    k = split_heads(x @ W_k, n_kv_heads)
    v = split_heads(x @ W_v, n_kv_heads)
    require(q.shape[-1] == k.shape[-1], "query and key head dims differ")
    group = n_heads // n_kv_heads
    k_rep = np.repeat(k, group, axis=0)   # query head h reads kv head h // group
    v_rep = np.repeat(v, group, axis=0)
    if mask is None:
        mask = causal_mask(x.shape[0])
    out, _ = scaled_dot_product_attention(q, k_rep, v_rep, mask)
    return merge_heads(out) @ W_o, dict(k=k, v=v)


# ---------------------------------------------------------------- FlashAttention
def flash_attention(q, k, v, causal: bool = True, block_q: int = 16, block_k: int = 16):
    """Tiled attention with an online softmax. Mathematically identical to softmax attention.

    For each block of queries keep three running values per row:
      m   - the largest score seen so far
      l   - the sum of exp(score - m) so far
      acc - the sum of exp(score - m) * v so far
    When a new tile raises the max, old sums are rescaled by exp(m_old - m_new).
    Returns (output, stats) where stats reports the largest score tile ever held.
    """
    q, k, v = as_array("q", q, 2), as_array("k", k, 2), as_array("v", v, 2)
    block_q, block_k = require_int("block_q", block_q, 1), require_int("block_k", block_k, 1)
    require(q.shape[1] == k.shape[1] and k.shape[0] == v.shape[0], "shape mismatch")
    tq, tk = q.shape[0], k.shape[0]
    require(not causal or tq == tk, "causal flash attention expects self-attention (Tq == Tk)")
    require(q.shape[1] > 0, "head dim must be > 0 (scores are scaled by 1/sqrt(head dim))")
    require(tq == 0 or tk > 0, "need at least one key to attend to")
    scale = 1.0 / np.sqrt(q.shape[1])
    out = np.zeros((tq, v.shape[1]))
    max_tile, tiles_computed, tiles_skipped = 0, 0, 0
    for qs in range(0, tq, block_q):
        qe = min(qs + block_q, tq)
        m = np.full(qe - qs, -np.inf)
        l = np.zeros(qe - qs)
        acc = np.zeros((qe - qs, v.shape[1]))
        for ks in range(0, tk, block_k):
            ke = min(ks + block_k, tk)
            if causal and ks > qe - 1:      # tile entirely in the future: skip it
                tiles_skipped += 1
                continue
            s = (q[qs:qe] @ k[ks:ke].T) * scale
            if causal:
                rows = np.arange(qs, qe)[:, None]
                cols = np.arange(ks, ke)[None, :]
                s = np.where(cols <= rows, s, -np.inf)
            tiles_computed += 1
            max_tile = max(max_tile, s.size)
            m_new = np.maximum(m, s.max(axis=1))
            safe = np.where(np.isfinite(m_new), m_new, 0.0)
            p = np.exp(s - safe[:, None])
            corr = np.where(np.isfinite(m), np.exp(m - safe), 0.0)
            l = l * corr + p.sum(axis=1)
            acc = acc * corr[:, None] + p @ v[ks:ke]
            m = m_new
        out[qs:qe] = acc / l[:, None]
    return out, dict(max_tile_elements=max_tile, full_matrix_elements=tq * tk,
                     tiles_computed=tiles_computed, tiles_skipped=tiles_skipped)
