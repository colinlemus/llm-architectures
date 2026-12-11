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
    w = init_mla(d_model=32, n_heads=4, head_dim=8, latent_dim=12, rope_dim=4)
    cache = mla_cache(g.normal(size=(6, 32)), w)
    assert cache["c_kv"].shape == (6, 12) and cache["k_rope"].shape == (6, 4)
    assert 12 + 4 < 2 * 4 * 8  # vs MHA storing K and V for 4 heads of 8


def test_rope_on_the_rebuilt_keys_breaks_absorption(g):
    """Why decoupled RoPE exists: if keys are rotated by position, a single folded
    query matrix can no longer reproduce the scores."""
    w = init_mla(seed=1)
    x = g.normal(size=(8, 32))
    pos = np.arange(8)
    c = x @ w.W_dkv
    q = apply_rope(x @ w.W_q[0], pos)
    true_scores = q @ apply_rope(c @ w.W_uk[0], pos).T          # RoPE applied to full keys
    absorbed_scores = (q @ w.W_uk[0].T) @ c.T                   # fold once, score against latent
    assert not np.allclose(true_scores, absorbed_scores)


def test_deepseek_v3_mla_stores_less_than_llama_gqa():
    """DeepSeek V3: latent 512 + rope 64 = 576 values/layer vs Llama 3.1 8B's 2x8x128 = 2048."""
    assert mla_values_per_token_per_layer(512, 64) == 576
    assert gqa_values_per_token_per_layer(8, 128) == 2048
    assert 61 * 576 * BF16 < 32 * 2048 * BF16  # 61 layers of MLA still store less than 32 of GQA


def test_mla_on_sams_model_fits_13_conversations():
    """The video's fourth column: 32 layers x (512 + 64) x 2 bytes per token -> 13 chats."""
    per_token = 32 * mla_values_per_token_per_layer(512, 64) * BF16
    assert conversations_that_fit(8_030_261_248 * BF16, per_token, LONG_CONTEXT, H100_BYTES) == 13


def test_rope_dim_must_be_even():
    with pytest.raises(ValueError):
        init_mla(rope_dim=3)
