"""Chapters 3-4: FlashAttention, masks, MHA / GQA / MQA."""
import numpy as np
import pytest

from llm_arch.attention import (chunked_mask, flash_attention, grouped_query_attention, sliding_window_mask)
from llm_arch.budgets import BF16, H100_BYTES, LONG_CONTEXT, conversations_that_fit, kv_cache_bytes_per_token
from llm_arch.common import causal_mask, scaled_dot_product_attention


# ------------------------------------------------------------------ FlashAttention
@pytest.mark.parametrize("t,bq,bk", [(37, 8, 8), (64, 16, 4), (5, 16, 16), (33, 1, 7)])
def test_flash_attention_equals_softmax_attention(g, t, bq, bk):
    """Same math, different order: tiled online softmax == naive attention."""
    q, k, v = g.normal(size=(t, 16)), g.normal(size=(t, 16)), g.normal(size=(t, 8))
    ref, _ = scaled_dot_product_attention(q, k, v, causal_mask(t))
    out, _ = flash_attention(q, k, v, causal=True, block_q=bq, block_k=bk)
    np.testing.assert_allclose(out, ref, atol=1e-12)


def test_flash_attention_never_holds_the_full_score_matrix(g):
    t = 256
    q, k, v = g.normal(size=(t, 8)), g.normal(size=(t, 8)), g.normal(size=(t, 8))
    _, stats = flash_attention(q, k, v, block_q=32, block_k=32)
    assert stats["max_tile_elements"] == 32 * 32 < stats["full_matrix_elements"]
    assert stats["tiles_skipped"] > 0  # future tiles are never computed


def test_flash_attention_is_stable_with_huge_scores(g):
    q = g.normal(size=(20, 4)) * 1e3
    out, _ = flash_attention(q, q, g.normal(size=(20, 4)), block_q=4, block_k=4)
    assert np.all(np.isfinite(out))


def test_non_causal_flash_attention(g):
    q, k, v = g.normal(size=(9, 4)), g.normal(size=(13, 4)), g.normal(size=(13, 3))
    ref, _ = scaled_dot_product_attention(q, k, v)
    out, _ = flash_attention(q, k, v, causal=False, block_q=4, block_k=5)
    np.testing.assert_allclose(out, ref, atol=1e-12)


# ------------------------------------------------------------------ masks
def test_sliding_window_reads_at_most_window_tokens():
    m = sliding_window_mask(20, 4)
    assert m.sum(1).max() == 4 and np.all(m <= causal_mask(20))


def test_window_longer_than_text_is_just_causal():
    np.testing.assert_array_equal(sliding_window_mask(10, 50), causal_mask(10))


def test_chunked_attention_reads_back_only_to_chunk_start():
    """Llama 4's staircase: token 9 in chunk [8..11] sees only 8 and 9."""
    m = chunked_mask(12, 4)
    assert list(np.where(m[9])[0]) == [8, 9]


# ------------------------------------------------------------------ MHA / GQA / MQA
def _weights(g, d, h, h_kv, hd):
    return (g.normal(size=(d, h * hd)), g.normal(size=(d, h_kv * hd)),
            g.normal(size=(d, h_kv * hd)), g.normal(size=(h * hd, d)))


def test_gqa_equals_mha_with_duplicated_kv_heads(g):
    """GQA is exactly MHA where groups of heads happen to have identical K/V weights."""
    d, h, h_kv, hd, t = 16, 8, 2, 4, 7
    Wq, Wk, Wv, Wo = _weights(g, d, h, h_kv, hd)
    x = g.normal(size=(t, d))
    out_gqa, cache = grouped_query_attention(x, Wq, Wk, Wv, Wo, h, h_kv)
    rep = lambda W: np.repeat(W.reshape(d, h_kv, hd), h // h_kv, axis=1).reshape(d, h * hd)
    out_mha, _ = grouped_query_attention(x, Wq, rep(Wk), rep(Wv), Wo, h, h)
    np.testing.assert_allclose(out_gqa, out_mha, atol=1e-10)
    assert cache["k"].shape == (h_kv, t, hd)


@pytest.mark.parametrize("h_kv", [8, 4, 2, 1])
def test_kv_cache_shrinks_by_heads_over_kv_heads(g, h_kv):
    d, h, hd, t = 16, 8, 4, 5
    Wq, Wk, Wv, Wo = _weights(g, d, h, h_kv, hd)
    _, cache = grouped_query_attention(g.normal(size=(t, d)), Wq, Wk, Wv, Wo, h, h_kv)
    assert cache["k"].size + cache["v"].size == 2 * t * h_kv * hd


def test_sams_gpu_fits_0_then_3_then_29_conversations():
    """The video's headline: 80 GB GPU, 16 GB of weights, 131k-token chats.
    MHA (32 kv heads) -> 0, GQA (8) -> 3, MQA (1) -> 29."""
    weights = 8_030_261_248 * BF16
    fits = [conversations_that_fit(weights, kv_cache_bytes_per_token(32, n, 128), LONG_CONTEXT, H100_BYTES)
            for n in (32, 8, 1)]
    assert fits == [0, 3, 29]


def test_heads_must_be_a_multiple_of_kv_heads(g):
    Wq, Wk, Wv, Wo = _weights(g, 16, 6, 4, 2)
    with pytest.raises(ValueError):
        grouped_query_attention(g.normal(size=(3, 16)), Wq, Wk, Wv, Wo, 6, 4)
