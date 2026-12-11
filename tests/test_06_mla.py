"""Chapter 5: Multi-head Latent Attention and decoupled RoPE."""
import numpy as np
import pytest

from llm_arch.budgets import BF16, H100_BYTES, LONG_CONTEXT, conversations_that_fit
from llm_arch.mla import (gqa_values_per_token_per_layer, init_mla, mla_attention_absorbed, mla_attention_naive,
                          mla_cache, mla_values_per_token_per_layer)
from llm_arch.positions import apply_rope


def test_absorbed_mla_equals_rebuilding_every_key_and_value(g):
    """Folding W_uk into the query and W_uv into the output is exact, not an approximation."""
    w = init_mla(seed=3)
    x = g.normal(size=(9, 32))
    np.testing.assert_allclose(mla_attention_absorbed(x, w), mla_attention_naive(x, w), atol=1e-10)


def test_cache_holds_only_the_latent_and_one_shared_rope_key(g):
    """Per token MLA caches a 12-number latent and one 4-number rope key shared by all heads: 16 values,
    against 64 for MHA storing K and V for 4 heads of 8."""
    w = init_mla(d_model=32, n_heads=4, head_dim=8, latent_dim=12, rope_dim=4)
    cache = mla_cache(g.normal(size=(6, 32)), w)
    assert cache["c_kv"].shape == (6, 12) and cache["k_rope"].shape == (6, 4)
    assert mla_values_per_token_per_layer(12, 4) == 16 < gqa_values_per_token_per_layer(4, 8) == 64


def _best_single_fold_residual(q, latent, true_scores):
    """Least squares: the best ONE matrix M (head_dim x latent_dim) with q_m M c_n^T ~ true[m, n] over every
    causal pair n <= m. Returns the relative residual ||fit - true|| / ||true|| (0 = reproduced exactly)."""
    m_idx, n_idx = np.tril_indices(q.shape[0])
    rows = np.einsum("pi,pj->pij", q[m_idx], latent[n_idx]).reshape(len(m_idx), -1)   # q_m M c_n^T is linear in M
    target = true_scores[m_idx, n_idx]
    M, *_ = np.linalg.lstsq(rows, target, rcond=None)
    return np.linalg.norm(rows @ M - target) / np.linalg.norm(target)


def test_rope_on_the_rebuilt_keys_breaks_absorption(g):
    """Why decoupled RoPE exists: if the rebuilt keys are rotated by position, no single folded query
    matrix can reproduce the scores against the cached latent.

    True score: RoPE(q_m) . RoPE(c_n W_uk) = q_m R_(n-m) W_uk^T c_n, which depends on the distance n - m.
    Absorption needs one fixed matrix M with score = q_m M c_n for EVERY pair. We let M be the best possible
    (least squares) and even give it the already-rotated query. Over 40 tokens (820 causal pairs, only
    8 x 12 = 96 numbers in M) the best fold still misses by more than 10%. Over 8 tokens there are only
    36 pairs, fewer than M's 96 unknowns, so a fold CAN fit them exactly: short tests would prove nothing."""
    w = init_mla(seed=1)

    def residual(t):
        x, pos = g.normal(size=(t, 32)), np.arange(t)
        c = mla_cache(x, w)["c_kv"]                                   # the latent MLA really caches
        q = apply_rope(x @ w.W_q[0], pos)
        true_scores = q @ apply_rope(c @ w.W_uk[0], pos).T            # RoPE applied to the rebuilt keys
        return _best_single_fold_residual(q, c, true_scores)

    assert residual(40) > 0.1
    assert residual(8) < 1e-9


def test_deepseek_v3_mla_stores_less_than_llama_gqa():
    """DeepSeek V3: latent 512 + rope 64 = 576 values/layer vs Llama 3.1 8B's 2x8x128 = 2048."""
    assert mla_values_per_token_per_layer(512, 64) == 576
    assert gqa_values_per_token_per_layer(8, 128) == 2048
    # 61 layers of MLA still store less per token than 32 layers of GQA
    assert 61 * mla_values_per_token_per_layer(512, 64) * BF16 < 32 * gqa_values_per_token_per_layer(8, 128) * BF16


def test_mla_on_sams_model_fits_13_conversations():
    """The video's fourth column: 32 layers x (512 + 64) x 2 bytes per token -> 13 chats."""
    per_token = 32 * mla_values_per_token_per_layer(512, 64) * BF16
    assert conversations_that_fit(8_030_261_248 * BF16, per_token, LONG_CONTEXT, H100_BYTES) == 13


def test_rope_dim_must_be_even():
    """The shared rope key is rotated in pairs, so an odd rope_dim (3) is refused."""
    with pytest.raises(ValueError):
        init_mla(rope_dim=3)
