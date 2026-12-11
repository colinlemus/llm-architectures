"""Chapter 8: DSA top-k, block sparse attention, DeepSeek V4 compressed sparse attention."""
import numpy as np
import pytest

from llm_arch.common import causal_mask, scaled_dot_product_attention
from llm_arch.sparse_attention import (block_select_mask, compress_kv, compressed_sparse_attention,
                                       lightning_indexer, sparse_attention, topk_select_mask)


def full(q, k, v):
    return scaled_dot_product_attention(q, k, v, causal_mask(q.shape[0]))[0]


def test_indexer_scores_are_causal_and_use_relu(g):
    t = 6
    I = lightning_indexer(g.normal(size=(t, 2, 4)), g.normal(size=(t, 4)), np.abs(g.normal(size=(t, 2))))
    assert np.all(np.isneginf(I[np.triu_indices(t, 1)]))
    assert np.all(I[np.tril_indices(t)] >= 0)  # ReLU + positive weights


def test_topk_reads_at_most_k_keys_per_query(g):
    t, k = 40, 5
    mask = topk_select_mask(g.normal(size=(t, t)) + np.where(causal_mask(t), 0, -np.inf), k)
    assert mask.sum(1).max() == k
    assert np.all(mask <= causal_mask(t))


def test_topk_larger_than_text_is_full_attention(g):
    q, k, v = g.normal(size=(10, 4)), g.normal(size=(10, 4)), g.normal(size=(10, 3))
    scores = np.where(causal_mask(10), q @ k.T, -np.inf)
    out, _ = sparse_attention(q, k, v, topk_select_mask(scores, 100))
    np.testing.assert_allclose(out, full(q, k, v), atol=1e-12)


def test_a_good_indexer_makes_topk_nearly_exact(g):
    """When attention is peaked, reading only the best keys loses almost nothing,
    and far less than reading random keys."""
    t, d, k_top = 64, 16, 8
    q, k, v = g.normal(size=(t, d)) * 2, g.normal(size=(t, d)) * 2, g.normal(size=(t, 4))
    scores = np.where(causal_mask(t), q @ k.T, -np.inf)
    ref = full(q, k, v)
    err_top = np.abs(sparse_attention(q, k, v, topk_select_mask(scores, k_top))[0] - ref).mean()
    rand = np.where(causal_mask(t), g.normal(size=(t, t)), -np.inf)
    err_rand = np.abs(sparse_attention(q, k, v, topk_select_mask(rand, k_top))[0] - ref).mean()
    assert err_top < 0.05 and err_top < err_rand / 5


def test_block_sparse_selects_whole_contiguous_blocks(g):
    t, bs = 32, 4
    q, k = g.normal(size=(t, 8)), g.normal(size=(t, 8))
    mask = block_select_mask(q, k, bs, top_blocks=3)
    for i in range(t):
        assert mask[i, i]                                   # own block always included
        picked_blocks = {j // bs for j in np.where(mask[i])[0]}
        assert len(picked_blocks) <= 3
        for b in picked_blocks:
            if b < i // bs:
                assert mask[i, b * bs:(b + 1) * bs].all()   # earlier blocks read whole


def test_block_sparse_with_every_block_is_full_attention(g):
    q, k, v = g.normal(size=(16, 4)), g.normal(size=(16, 4)), g.normal(size=(16, 3))
    out, _ = sparse_attention(q, k, v, block_select_mask(q, k, 4, top_blocks=99))
    np.testing.assert_allclose(out, full(q, k, v), atol=1e-12)


def test_compression_turns_ratio_tokens_into_one_entry(g):
    k, v = g.normal(size=(512, 8)), g.normal(size=(512, 8))
    ck4, _, _ = compress_kv(k, v, 4)       # V4 compressed sparse attention
    ck128, _, ends = compress_kv(k, v, 128)  # V4 heavily compressed attention
    assert ck4.shape[0] == 128 and ck128.shape[0] == 4 and list(ends) == [127, 255, 383, 511]


def test_compressed_entry_with_uniform_mix_is_the_mean(g):
    k, v = g.normal(size=(8, 3)), g.normal(size=(8, 3))
    ck, cv, _ = compress_kv(k, v, 4)
    np.testing.assert_allclose(ck[1], k[4:8].mean(0))


def test_compressed_sparse_reduces_to_full_attention_at_ratio_one(g):
    q, k, v = g.normal(size=(12, 4)), g.normal(size=(12, 4)), g.normal(size=(12, 3))
    out, _ = compressed_sparse_attention(q, k, v, ratio=1, top_k=12, window=0)
    np.testing.assert_allclose(out, full(q, k, v), atol=1e-12)


def test_v4_style_read_is_bounded_by_topk_plus_window(g):
    q, k, v = g.normal(size=(256, 8)), g.normal(size=(256, 8)), g.normal(size=(256, 4))
    _, stats = compressed_sparse_attention(q, k, v, ratio=4, top_k=16, window=8)
    assert stats["reads_per_query"].max() <= 16 + 8
    assert stats["cache_entries"] == 256 // 4 + 8


def test_compressed_summaries_never_peek_at_the_future(g):
    """Changing the last token must not change any earlier output."""
    q, k, v = g.normal(size=(20, 4)), g.normal(size=(20, 4)), g.normal(size=(20, 3))
    a, _ = compressed_sparse_attention(q, k, v, ratio=4, top_k=3, window=2)
    k2, v2 = k.copy(), v.copy()
    k2[-1] += 10
    v2[-1] += 10
    b, _ = compressed_sparse_attention(q, k2, v2, ratio=4, top_k=3, window=2)
    np.testing.assert_allclose(a[:-1], b[:-1], atol=1e-12)


def test_needs_something_to_read(g):
    with pytest.raises(ValueError):
        compressed_sparse_attention(np.ones((4, 2)), np.ones((4, 2)), np.ones((4, 2)), 2, 0, 0)
