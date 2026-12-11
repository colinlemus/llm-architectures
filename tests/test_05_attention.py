"""Chapters 3-4: FlashAttention, masks, MHA / GQA / MQA."""
import numpy as np
import pytest

from llm_arch.attention import (chunked_mask, flash_attention, grouped_query_attention, sliding_window_mask)
from llm_arch.budgets import BF16, H100_BYTES, LONG_CONTEXT, conversations_that_fit, kv_cache_bytes_per_token
from llm_arch.common import apply_mask, as_array, causal_mask, scaled_dot_product_attention


# ------------------------------------------------------------------ FlashAttention
@pytest.mark.parametrize("t,bq,bk", [(37, 8, 8), (64, 16, 4), (5, 16, 16), (33, 1, 7)])
def test_flash_attention_equals_softmax_attention(g, t, bq, bk):
    """Same math, different order: tiled online softmax == naive attention."""
    q, k, v = g.normal(size=(t, 16)), g.normal(size=(t, 16)), g.normal(size=(t, 8))
    ref, _ = scaled_dot_product_attention(q, k, v, causal_mask(t))
    out, _ = flash_attention(q, k, v, causal=True, block_q=bq, block_k=bk)
    np.testing.assert_allclose(out, ref, atol=1e-12)


def _tiles_with_and_without_a_visible_pair(t, bq, bk):
    """Brute force: a (query block, key block) tile is needed iff some query i in it may read some key j <= i."""
    needed = skipped = 0
    for qs in range(0, t, bq):
        for ks in range(0, t, bk):
            if any(j <= i for i in range(qs, min(qs + bq, t)) for j in range(ks, min(ks + bk, t))):
                needed += 1
            else:
                skipped += 1
    return needed, skipped


@pytest.mark.parametrize("t,bq,bk", [(256, 32, 32), (64, 16, 16), (40, 5, 13), (40, 13, 5)])
def test_flash_attention_never_holds_the_full_score_matrix(g, t, bq, bk):
    """The largest thing ever held is one tile, and exactly the tiles lying wholly in the future are skipped
    (e.g. 256 tokens in 32x32 tiles: 36 computed, 28 skipped), counted against a brute-force check."""
    q, k, v = g.normal(size=(t, 8)), g.normal(size=(t, 8)), g.normal(size=(t, 8))
    _, stats = flash_attention(q, k, v, block_q=bq, block_k=bk)
    assert stats["max_tile_elements"] == bq * bk < stats["full_matrix_elements"]
    assert (stats["tiles_computed"], stats["tiles_skipped"]) == _tiles_with_and_without_a_visible_pair(t, bq, bk)
    assert stats["tiles_skipped"] > 0  # future tiles are never computed


def test_flash_attention_is_stable_with_huge_scores(g):
    """Scores around 1e6 would overflow exp() in a naive softmax; the running max keeps every output finite."""
    q = g.normal(size=(20, 4)) * 1e3
    out, _ = flash_attention(q, q, g.normal(size=(20, 4)), block_q=4, block_k=4)
    assert np.all(np.isfinite(out))


def test_non_causal_flash_attention(g):
    """Without the causal mask (and with Tq != Tk) the tiled computation still equals plain softmax attention."""
    q, k, v = g.normal(size=(9, 4)), g.normal(size=(13, 4)), g.normal(size=(13, 3))
    ref, _ = scaled_dot_product_attention(q, k, v)
    out, _ = flash_attention(q, k, v, causal=False, block_q=4, block_k=5)
    np.testing.assert_allclose(out, ref, atol=1e-12)


# ------------------------------------------------------------------ masks
def test_sliding_window_reads_at_most_window_tokens():
    """A 4-token window: never more than 4 keys, never the future, and they are the LAST 4 (token 9 reads 6-9)."""
    m = sliding_window_mask(20, 4)
    assert m.sum(1).max() == 4 and np.all(m <= causal_mask(20))
    assert list(np.where(m[9])[0]) == [6, 7, 8, 9]
    assert list(np.where(m[2])[0]) == [0, 1, 2]


def test_window_longer_than_text_is_just_causal():
    """A window longer than the text cuts nothing: the mask is the ordinary causal mask."""
    np.testing.assert_array_equal(sliding_window_mask(10, 50), causal_mask(10))


def test_chunked_attention_reads_back_only_to_chunk_start():
    """Llama 4's staircase: token 9 in chunk [8..11] sees only 8 and 9."""
    m = chunked_mask(12, 4)
    assert list(np.where(m[9])[0]) == [8, 9]


# ------------------------------------------------------------------ MHA / GQA / MQA
def _weights(g, d, h, h_kv, hd):
    """Random W_q (d, h*hd), W_k and W_v (d, h_kv*hd) and W_o (h*hd, d)."""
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
    """The cache holds K and V for h_kv heads only: 8 (MHA), 4 and 2 (GQA) or 1 (MQA), whatever n_heads is."""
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
    """6 query heads cannot be shared out evenly over 4 KV heads."""
    Wq, Wk, Wv, Wo = _weights(g, 16, 6, 4, 2)
    with pytest.raises(ValueError):
        grouped_query_attention(g.normal(size=(3, 16)), Wq, Wk, Wv, Wo, 6, 4)


def test_attention_inputs_are_validated_with_clear_messages(g):
    """Bad inputs fail with a message saying what is wrong, rather than a NumPy error or a silent broadcast:
    NaN, a wrong number of dimensions, a (1, 3) mask on (3, 3) scores (which NumPy would broadcast),
    q and k of different widths, and a projection width that does not split into whole heads."""
    with pytest.raises(ValueError, match="NaN"):
        as_array("x", [1.0, np.nan])
    with pytest.raises(ValueError, match="ndim"):
        as_array("x", np.ones(3), 2)
    with pytest.raises(ValueError, match="mask shape"):
        apply_mask(np.zeros((3, 3)), np.ones((1, 3), bool))
    with pytest.raises(ValueError, match="head dims"):
        scaled_dot_product_attention(np.ones((2, 4)), np.ones((2, 3)), np.ones((2, 3)))
    _, Wk, Wv, Wo = _weights(g, 16, 4, 2, 4)
    with pytest.raises(ValueError, match="not divisible"):   # a 10-wide W_q cannot make 4 heads
        grouped_query_attention(g.normal(size=(3, 16)), g.normal(size=(16, 10)), Wk, Wv, Wo, 4, 2)
