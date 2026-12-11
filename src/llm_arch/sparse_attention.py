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

from .common import as_array, causal_mask, require, require_int, softmax


def _self_attention_qkv(q, k, v):
    q, k, v = as_array("q", q, 2), as_array("k", k, 2), as_array("v", v, 2)
    require(q.shape == k.shape and k.shape[0] == v.shape[0],
            f"self-attention needs q and k of the same shape and one value per key, got {q.shape}, {k.shape}, {v.shape}")
    return q, k, v


def lightning_indexer(q_idx, k_idx, head_weights):
    """I[t, s] = sum_h w[t, h] * ReLU(q_idx[t, h] . k_idx[s]); future positions are -inf.

    q_idx: (T, H_i, d_i)   k_idx: (T, d_i)   head_weights: (T, H_i)
    """
    q_idx, k_idx = as_array("q_idx", q_idx, 3), as_array("k_idx", k_idx, 2)
    head_weights = as_array("head_weights", head_weights, 2)
    require(k_idx.shape[0] == q_idx.shape[0], f"k_idx must have one row per token ({q_idx.shape[0]}), got {k_idx.shape[0]}")
    require(q_idx.shape[2] == k_idx.shape[1], "indexer dims differ")
    require(head_weights.shape == q_idx.shape[:2], f"head_weights must be (T, H_i) = {q_idx.shape[:2]}, got {head_weights.shape}")
    dots = np.maximum(np.einsum("thd,sd->ths", q_idx, k_idx), 0.0)
    scores = np.einsum("th,ths->ts", head_weights, dots)
    return np.where(causal_mask(q_idx.shape[0]), scores, -np.inf)


def topk_select_mask(index_scores, top_k: int) -> np.ndarray:
    """For each query keep the top_k highest-scoring visible keys (-inf = not visible)."""
    index_scores = as_array("index_scores", index_scores, 2, allow_neg_inf=True)
    require(index_scores.shape[0] == index_scores.shape[1], f"index_scores must be square (T, T), got {index_scores.shape}")
    top_k = require_int("top_k", top_k, 1)
    t = index_scores.shape[0]
    mask = np.zeros((t, t), dtype=bool)
    for i in range(t):
        visible = np.where(np.isfinite(index_scores[i]))[0]
        keep = visible[np.argsort(-index_scores[i, visible], kind="stable")[:top_k]]
        mask[i, keep] = True
    return mask


def sparse_attention(q, k, v, select_mask):
    q, k, v = _self_attention_qkv(q, k, v)
    t = q.shape[0]
    require(select_mask is not None, "select_mask is required (e.g. from topk_select_mask)")
    select_mask = np.asarray(select_mask, dtype=bool)
    require(select_mask.shape == (t, t), f"select_mask must be ({t}, {t}), got {select_mask.shape}")
    scores = q @ k.T / np.sqrt(q.shape[1])
    w = softmax(np.where(select_mask & causal_mask(t), scores, -np.inf))
    return w @ v, w


def block_select_mask(q, k, block_size: int, top_blocks: int) -> np.ndarray:
    """Pick whole blocks: always the query's own block, plus the best-scoring earlier blocks
    (scored against each block's mean key)."""
    q, k = as_array("q", q, 2), as_array("k", k, 2)
    require(q.shape == k.shape, f"q and k must have the same shape, got {q.shape} and {k.shape}")
    block_size, top_blocks = require_int("block_size", block_size, 1), require_int("top_blocks", top_blocks, 1)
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

    mix_logits: (T,) one learned score per token (None = plain mean). The tokens after the
    last complete group are not compressed yet.
    Returns (compressed_k, compressed_v, end_position_of_each_group).
    """
    k, v = as_array("k", k, 2), as_array("v", v, 2)
    require(k.shape[0] == v.shape[0], f"k and v must have the same number of tokens, got {k.shape[0]} and {v.shape[0]}")
    ratio = require_int("ratio", ratio, 1)
    n = k.shape[0] // ratio
    logits = np.zeros(k.shape[0]) if mix_logits is None else as_array("mix_logits", mix_logits, 1)
    require(logits.shape == (k.shape[0],), f"mix_logits must have one logit per token ({k.shape[0]}), got {logits.shape}")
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

    * Summaries: a group is usable once all of its tokens are in the past (group end <= t),
      so a summary never peeks at the future; the top_k usable groups by score are read.
    * Exact tokens: the last `window` tokens, extended back if needed to cover the tokens
      after the last complete group. Those have no summary yet, so without this a window
      shorter than ratio - 1 would leave them unreadable.
    The two branches may overlap by design (as in DeepSeek's NSA): a chosen summary can
    cover tokens that are also in the window. The exact region holds at most
    max(window, ratio - 1) tokens.

    Returns (output, stats). stats: reads_per_query, and cache_entries = all complete
    summaries + the raw tokens still needed (the last `window`, or the not-yet-compressed
    tail if that is longer).
    """
    q, k, v = _self_attention_qkv(q, k, v)
    ratio = require_int("ratio", ratio, 1)
    top_k, window = require_int("top_k", top_k, 0), require_int("window", window, 0)
    require(top_k + window > 0, "need something to read")
    ck, cv, ends = compress_kv(k, v, ratio, mix_logits)
    t_len = q.shape[0]
    scale = 1.0 / np.sqrt(q.shape[1])
    out = np.zeros((t_len, v.shape[1]))
    reads = np.zeros(t_len, dtype=int)
    for t in range(t_len):
        tail_start = ((t + 1) // ratio) * ratio                # first token of the incomplete group
        exact_from = min(max(0, t - window + 1), tail_start)   # the window, or the raw tail if longer
        usable = np.where(ends <= t)[0]                         # complete groups only
        comp_scores = ck[usable] @ q[t] * scale
        chosen = usable[np.argsort(-comp_scores, kind="stable")[:top_k]]
        exact = np.arange(exact_from, t + 1)
        keys = np.concatenate([ck[chosen], k[exact]])
        vals = np.concatenate([cv[chosen], v[exact]])
        if keys.shape[0] == 0:
            continue
        w = softmax(keys @ q[t] * scale)
        out[t] = w @ vals
        reads[t] = keys.shape[0]
    n_groups = ck.shape[0]
    raw_kept = max(min(window, t_len), t_len - n_groups * ratio)
    return out, dict(cache_entries=n_groups + raw_kept, reads_per_query=reads)
