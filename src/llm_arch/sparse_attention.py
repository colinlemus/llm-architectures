"""Chapter 8: keep every token, but READ only the few that matter.

* DSA (DeepSeek Sparse Attention, V3.2): a tiny "lightning indexer" (few heads, cheap
  math) scores every past token; real attention then reads only the top-k (2048).
  Also in GLM 5, Kimi K3.1, Mistral Large 4, LongCat 2.5.
* Block sparse (MiniMax Sparse Attention, MiniMax M3): GPUs fetch contiguous memory
  fast, so pick whole blocks of 128 neighbouring tokens instead of scattered lines.
* Compressed sparse (DeepSeek V4): squeeze every `ratio` tokens into one learned
  summary entry, pick the best top-k summaries, and keep a sliding window of exact
  recent tokens beside them. This shrinks the cache AND the reading.
"""
from __future__ import annotations

import numpy as np

from .common import as_array, causal_mask, require, softmax


def lightning_indexer(q_idx, k_idx, head_weights):
    """I[t, s] = sum_h w[t, h] * ReLU(q_idx[t, h] . k_idx[s]); future positions are -inf.

    q_idx: (T, H_i, d_i)   k_idx: (T, d_i)   head_weights: (T, H_i)
    """
    q_idx, k_idx = as_array("q_idx", q_idx, 3), as_array("k_idx", k_idx, 2)
    head_weights = as_array("head_weights", head_weights, 2)
    require(q_idx.shape[2] == k_idx.shape[1], "indexer dims differ")
    dots = np.maximum(np.einsum("thd,sd->ths", q_idx, k_idx), 0.0)
    scores = np.einsum("th,ths->ts", head_weights, dots)
    return np.where(causal_mask(q_idx.shape[0]), scores, -np.inf)


def topk_select_mask(index_scores, top_k: int) -> np.ndarray:
    """For each query keep the top_k highest-scoring visible keys."""
    index_scores = as_array("index_scores", index_scores, 2)
    require(top_k >= 1, "top_k must be >= 1")
    t = index_scores.shape[0]
    mask = np.zeros((t, t), dtype=bool)
    for i in range(t):
        visible = np.where(np.isfinite(index_scores[i]))[0]
        keep = visible[np.argsort(-index_scores[i, visible], kind="stable")[:top_k]]
        mask[i, keep] = True
    return mask


def sparse_attention(q, k, v, select_mask):
    q, k, v = as_array("q", q, 2), as_array("k", k, 2), as_array("v", v, 2)
    scores = q @ k.T / np.sqrt(q.shape[1])
    w = softmax(np.where(select_mask & causal_mask(q.shape[0]), scores, -np.inf))
    return w @ v, w


def block_select_mask(q, k, block_size: int, top_blocks: int) -> np.ndarray:
    """Pick whole blocks: always the query's own block, plus the best-scoring earlier blocks
    (scored against each block's mean key)."""
    q, k = as_array("q", q, 2), as_array("k", k, 2)
    require(block_size >= 1 and top_blocks >= 1, "block_size and top_blocks must be >= 1")
    t = q.shape[0]
    n_blocks = -(-t // block_size)
    block_keys = np.stack([k[b * block_size:(b + 1) * block_size].mean(0) for b in range(n_blocks)])
    mask = np.zeros((t, t), dtype=bool)
    for i in range(t):
        own = i // block_size
        earlier = np.arange(own)
        chosen = [own]
        if earlier.size and top_blocks > 1:
            order = np.argsort(-(block_keys[earlier] @ q[i]), kind="stable")
            chosen += list(earlier[order[: top_blocks - 1]])
        for b in chosen:
            mask[i, b * block_size:(b + 1) * block_size] = True
    return mask & causal_mask(t)


def compress_kv(k, v, ratio: int, mix_logits=None):
    """Squeeze each complete group of `ratio` tokens into one entry (a learned weighted mix).

    Returns (compressed_k, compressed_v, end_position_of_each_group).
    """
    k, v = as_array("k", k, 2), as_array("v", v, 2)
    require(ratio >= 1, "ratio must be >= 1")
    n = k.shape[0] // ratio
    logits = np.zeros(k.shape[0]) if mix_logits is None else as_array("mix_logits", mix_logits, 1)
    ck, cv, ends = [], [], []
    for g in range(n):
        sl = slice(g * ratio, (g + 1) * ratio)
        w = softmax(logits[sl])
        ck.append(w @ k[sl])
        cv.append(w @ v[sl])
        ends.append((g + 1) * ratio - 1)
    d_k, d_v = k.shape[1], v.shape[1]
    return (np.array(ck).reshape(n, d_k), np.array(cv).reshape(n, d_v), np.array(ends, dtype=int))


def compressed_sparse_attention(q, k, v, ratio: int, top_k: int, window: int, mix_logits=None):
    """DeepSeek V4-style read: top-k compressed summaries + an exact sliding window, one softmax.

    A summary is usable only once all of its tokens are in the past (group end <= t).
    """
    q, k, v = as_array("q", q, 2), as_array("k", k, 2), as_array("v", v, 2)
    require(top_k >= 0 and window >= 0 and top_k + window > 0, "need something to read")
    ck, cv, ends = compress_kv(k, v, ratio, mix_logits)
    scale = 1.0 / np.sqrt(q.shape[1])
    out = np.zeros((q.shape[0], v.shape[1]))
    reads = np.zeros(q.shape[0], dtype=int)
    for t in range(q.shape[0]):
        usable = np.where(ends <= t)[0]
        comp_scores = ck[usable] @ q[t] * scale
        chosen = usable[np.argsort(-comp_scores, kind="stable")[:top_k]]
        win = np.arange(max(0, t - window + 1), t + 1) if window > 0 else np.array([], dtype=int)
        keys = np.concatenate([ck[chosen], k[win]])
        vals = np.concatenate([cv[chosen], v[win]])
        if keys.shape[0] == 0:
            continue
        w = softmax(keys @ q[t] * scale)
        out[t] = w @ vals
        reads[t] = keys.shape[0]
    return out, dict(cache_entries=ck.shape[0] + min(window, k.shape[0]), reads_per_query=reads)
