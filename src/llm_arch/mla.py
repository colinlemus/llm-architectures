"""Chapter 5: Multi-head Latent Attention (DeepSeek V2, 2024).

Instead of storing K and V for every head, store ONE small latent per token:
    c = x @ W_dkv                       (latent, e.g. 512 numbers)
    K_h = c @ W_uk[h],  V_h = c @ W_uv[h]   (rebuilt on demand, per head)

The absorption trick: q_h . K_h = q_h . (c W_uk[h]) = (q_h W_uk[h]^T) . c
so we can fold W_uk into the query and score directly against the latent, never
rebuilding keys. Likewise for values: mix the latents first and apply W_uv once,
(a @ c) @ W_uv[h] = a @ V_h. At inference W_uv[h] can go one step further and be folded
into the output projection, W_uv[h] @ W_o[rows of head h], so no per-head value is
ever expanded.

The wrinkle: RoPE rotates keys by a position-dependent matrix R_n, sitting between
q and W_uk, so W_uk can no longer be folded in once. Fix = decoupled RoPE: a small
extra key part k_rope (e.g. 64 numbers, shared by all heads) carries position, and
the latent carries content. Cache per token per layer = latent_dim + rope_dim.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .common import as_array, causal_mask, require, require_int, rng, softmax
from .positions import apply_rope


@dataclass
class MLAWeights:
    W_dkv: np.ndarray  # (d, c)          down-projection to the latent
    W_uk: np.ndarray   # (H, c, dh)      latent -> per-head content key
    W_uv: np.ndarray   # (H, c, dh)      latent -> per-head value
    W_q: np.ndarray    # (H, d, dh)      content query
    W_qr: np.ndarray   # (H, d, dr)      rope query
    W_kr: np.ndarray   # (d, dr)         shared rope key
    W_o: np.ndarray    # (H*dh, d)

    @property
    def n_heads(self):
        return self.W_uk.shape[0]


def init_mla(d_model=32, n_heads=4, head_dim=8, latent_dim=12, rope_dim=4, seed=0) -> MLAWeights:
    for name, size in (("d_model", d_model), ("n_heads", n_heads), ("head_dim", head_dim),
                       ("latent_dim", latent_dim), ("rope_dim", rope_dim)):
        require_int(name, size, 1)
    require(rope_dim % 2 == 0, "rope_dim must be even")
    g = rng(seed)
    s = 0.3
    return MLAWeights(
        W_dkv=g.normal(0, s, (d_model, latent_dim)),
        W_uk=g.normal(0, s, (n_heads, latent_dim, head_dim)),
        W_uv=g.normal(0, s, (n_heads, latent_dim, head_dim)),
        W_q=g.normal(0, s, (n_heads, d_model, head_dim)),
        W_qr=g.normal(0, s, (n_heads, d_model, rope_dim)),
        W_kr=g.normal(0, s, (d_model, rope_dim)),
        W_o=g.normal(0, s, (n_heads * head_dim, d_model)),
    )


def mla_cache(x, w: MLAWeights):
    """What MLA stores per token: the latent and the shared rope key."""
    x = as_array("x", x, 2)
    pos = np.arange(x.shape[0])
    return dict(c_kv=x @ w.W_dkv, k_rope=apply_rope(x @ w.W_kr, pos))


def _queries(x, w, h, pos):
    return x @ w.W_q[h], apply_rope(x @ w.W_qr[h], pos)


def mla_attention_naive(x, w: MLAWeights):
    """Rebuild full K and V per head from the latent, then ordinary attention."""
    x = as_array("x", x, 2)
    t, pos = x.shape[0], np.arange(x.shape[0])
    cache = mla_cache(x, w)
    dh, dr = w.W_uk.shape[2], w.W_kr.shape[1]
    mask = causal_mask(t)
    heads = []
    for h in range(w.n_heads):
        K = cache["c_kv"] @ w.W_uk[h]
        V = cache["c_kv"] @ w.W_uv[h]
        q_nope, q_rope = _queries(x, w, h, pos)
        scores = (q_nope @ K.T + q_rope @ cache["k_rope"].T) / np.sqrt(dh + dr)
        heads.append(softmax(np.where(mask, scores, -np.inf)) @ V)
    return np.concatenate(heads, axis=-1) @ w.W_o


def mla_attention_absorbed(x, w: MLAWeights):
    """Never rebuild K or V: fold W_uk into the query, and apply W_uv only after mixing
    the latents (it could be folded further into W_o, see the module docstring)."""
    x = as_array("x", x, 2)
    t, pos = x.shape[0], np.arange(x.shape[0])
    cache = mla_cache(x, w)
    dh, dr = w.W_uk.shape[2], w.W_kr.shape[1]
    mask = causal_mask(t)
    heads = []
    for h in range(w.n_heads):
        q_nope, q_rope = _queries(x, w, h, pos)
        q_latent = q_nope @ w.W_uk[h].T                     # (T, c): query moved into latent space
        scores = (q_latent @ cache["c_kv"].T + q_rope @ cache["k_rope"].T) / np.sqrt(dh + dr)
        a = softmax(np.where(mask, scores, -np.inf))
        heads.append((a @ cache["c_kv"]) @ w.W_uv[h])        # mix latents first, expand once
    return np.concatenate(heads, axis=-1) @ w.W_o


def mla_values_per_token_per_layer(latent_dim: int, rope_dim: int) -> int:
    return latent_dim + rope_dim


def gqa_values_per_token_per_layer(n_kv_heads: int, head_dim: int) -> int:
    return 2 * n_kv_heads * head_dim
