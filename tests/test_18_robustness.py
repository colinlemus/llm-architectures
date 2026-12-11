"""Robustness and edge cases: wrong inputs fail loudly with a readable ValueError,
extreme-but-valid inputs give finite, correct answers, and two design gaps in the
math (compressed sparse attention coverage, Sinkhorn convergence) stay fixed.

Each test names the audit finding it pins (math-NN, robustness-NN, tests-NN).
"""
# Many calls below pass wrong types ON PURPOSE (floats for sizes, strings for tokens, ...).
# pyright: reportArgumentType=false, reportIndexIssue=false, reportAttributeAccessIssue=false
import numpy as np
import pytest

from llm_arch import budgets, common, frontier
from llm_arch.attention import (chunked_mask, flash_attention, grouped_query_attention, sliding_window_mask,
                                split_heads)
from llm_arch.common import as_array, causal_mask, scaled_dot_product_attention, sigmoid, softmax
from llm_arch.diffusion import masked_diffusion_decode
from llm_arch.engram import EngramMemory, ngram_hash
from llm_arch.gpt2 import TinyGPT2
from llm_arch.linear_attention import (gated_deltanet_recurrent, gated_linear_attention_recurrent,
                                       kimi_delta_attention_recurrent, linear_attention_parallel,
                                       linear_attention_recurrent, mamba2_scan, state_bytes)
from llm_arch.mla import init_mla, mla_attention_naive, mla_cache
from llm_arch.mlp import gelu_mlp_params, swiglu_mlp
from llm_arch.moe import (expert_load, moe_layer, moe_param_counts, sigmoid_bias_router, softmax_topk_router,
                          switch_aux_loss, update_balance_bias)
from llm_arch.mtp import greedy_decode
from llm_arch.norms import layer_norm, rms_norm
from llm_arch.positions import apply_rope, llama3_scale_inv_freq, rope_inv_freq
from llm_arch.residuals import (attention_residual_input, block_attention_residual_input, is_doubly_stochastic,
                                sinkhorn_knopp)
from llm_arch.sinks import attention_with_learned_sink, gated_attention
from llm_arch.sparse_attention import (block_select_mask, compress_kv, compressed_sparse_attention,
                                       lightning_indexer, sparse_attention, topk_select_mask)


def full_attention(q, k, v):
    return scaled_dot_product_attention(q, k, v, causal_mask(q.shape[0]))[0]


# =========================================================== compressed sparse attention (math-01, math-02, math-17)
@pytest.mark.parametrize("window", [0, 1, 2, 3, 5, 8, 13])
def test_compressed_sparse_never_skips_a_past_token(g, window):
    """math-01. With every summary allowed (top_k = all), q = 0 (every read entry gets the same
    weight 1/n) and one-hot values, output[t, j] is how much token j was read. Every past token
    must be read (no blind spot), nothing in the future, and the exact reads must be one run
    ending at t that covers both the window and the not-yet-compressed tail (whose tokens have
    no summary yet)."""
    t_len, ratio = 30, 4
    q, k, v = np.zeros((t_len, 4)), g.normal(size=(t_len, 4)), np.eye(t_len)
    out, stats = compressed_sparse_attention(q, k, v, ratio=ratio, top_k=t_len, window=window)
    for t in range(t_len):
        n, read = stats["reads_per_query"][t], out[t]
        assert np.all(read[:t + 1] > 0), f"t={t}: tokens {np.where(read[:t + 1] == 0)[0]} are never read"
        assert np.all(read[t + 1:] == 0), "a query read the future"
        exact_from = min(max(0, t - window + 1), ((t + 1) // ratio) * ratio)
        assert np.all(read[exact_from:t + 1] >= 1 / n - 1e-12), f"t={t}: a recent token is not read exactly"


def test_compressed_sparse_summaries_may_overlap_the_window_by_design(g):
    """math-02 is NOT a bug: like DeepSeek's NSA, the summary branch and the sliding window
    overlap, so a recent token can count once inside a chosen summary and once exactly.
    ratio=1 makes it visible: each summary is one token, so the 3 newest tokens are read
    twice (weight 2/n) and older ones once (1/n)."""
    t_len = 12
    q, k, v = np.zeros((t_len, 4)), g.normal(size=(t_len, 4)), np.eye(t_len)
    out, stats = compressed_sparse_attention(q, k, v, ratio=1, top_k=t_len, window=3)
    t, n = t_len - 1, stats["reads_per_query"][t_len - 1]
    assert n == t_len + 3
    np.testing.assert_allclose(out[t, -3:], 2 / n, atol=1e-12)
    np.testing.assert_allclose(out[t, :-3], 1 / n, atol=1e-12)


def test_compressed_sparse_reads_the_best_scoring_summaries():
    """The top_k summaries read are the ones whose compressed key matches the query best.
    Group 2 (tokens 8-11) holds keys along the query, every other group points away; with
    top_k = 1 and a 2-token window, the last query must read tokens 8-11 and no other old group."""
    t_len, ratio, d = 24, 4, 4
    u = np.eye(d)[0]
    k = np.tile(-u, (t_len, 1))
    k[8:12] = u
    q, v = np.tile(u, (t_len, 1)), np.eye(t_len)
    out, _ = compressed_sparse_attention(q, k, v, ratio=ratio, top_k=1, window=2)
    read = out[-1]
    assert np.all(read[8:12] > 0)
    assert np.all(read[:8] == 0) and np.all(read[12:22] == 0)


def test_compressed_sparse_cache_never_counts_more_raw_tokens_than_exist(g):
    """A window longer than the sequence keeps every token raw, not `window` of them:
    T=6, ratio 4, window 8 -> 1 summary + 6 raw tokens."""
    _, stats = compressed_sparse_attention(*(g.normal(size=(6, 4)),) * 3, ratio=4, top_k=1, window=8)
    assert stats["cache_entries"] == 1 + 6


def test_compressed_sparse_changes_when_any_past_token_changes(g):
    """math-01 (the auditor's probe): ratio 4, window 2. Perturbing token 4 must change the
    output at t=6 (token 4 is past the last complete group and outside the window)."""
    q, k, v = g.normal(size=(8, 4)), g.normal(size=(8, 4)), g.normal(size=(8, 3))
    a, _ = compressed_sparse_attention(q, k, v, ratio=4, top_k=3, window=2)
    k2, v2 = k.copy(), v.copy()
    k2[4] += 50
    v2[4] += 50
    b, _ = compressed_sparse_attention(q, k2, v2, ratio=4, top_k=3, window=2)
    assert not np.allclose(a[6], b[6])
    np.testing.assert_allclose(a[:4], b[:4], atol=1e-12)     # causality still holds


def test_compressed_sparse_reads_are_bounded(g):
    """Reads per query <= top_k + max(window, ratio - 1): the exact region is the window
    (rounded to whole groups) or the raw, not-yet-compressed tail, whichever is longer."""
    q, k, v = g.normal(size=(64, 8)), g.normal(size=(64, 8)), g.normal(size=(64, 4))
    for ratio, top_k, window in [(4, 5, 8), (4, 5, 2), (8, 3, 0), (4, 2, 3)]:
        _, stats = compressed_sparse_attention(q, k, v, ratio, top_k, window)
        assert stats["reads_per_query"].max() <= top_k + max(window, ratio - 1)


def test_compressed_sparse_cache_counts_the_raw_tail(g):
    """math-17b: with window < ratio the tokens of the incomplete group must still be stored
    raw until their group completes. T=7, ratio=4, window=1: 1 summary + 3 raw tokens."""
    q, k, v = g.normal(size=(7, 4)), g.normal(size=(7, 4)), g.normal(size=(7, 3))
    _, stats = compressed_sparse_attention(q, k, v, ratio=4, top_k=2, window=1)
    assert stats["cache_entries"] == 1 + 3
    _, stats = compressed_sparse_attention(*(g.normal(size=(256, 8)),) * 3, ratio=4, top_k=16, window=8)
    assert stats["cache_entries"] == 256 // 4 + 8              # unchanged when window >= ratio - 1


def test_compress_kv_checks_mix_logits_and_lengths(g):
    """math-17a / robustness-14."""
    k, v = g.normal(size=(8, 3)), g.normal(size=(8, 3))
    with pytest.raises(ValueError, match="mix_logits"):
        compress_kv(k, v, 4, np.zeros(5))
    with pytest.raises(ValueError, match="mix_logits"):
        compress_kv(k, v, 4, np.zeros(9))
    with pytest.raises(ValueError, match="same number of tokens"):
        compress_kv(k, v[:7], 4)
    with pytest.raises(ValueError, match="ratio"):
        compress_kv(k, v, 2.0)


# =========================================================== Sinkhorn (math-03, math-05, math-06, robustness-02, tests-02)
@pytest.mark.parametrize("n", [4, 8])
def test_sinkhorn_converges_for_wide_range_logits(n):
    """math-03: for logits of scale 10, the result is doubly stochastic to 1e-8 and never
    amplifies (spectral norm <= 1)."""
    for seed in range(50):
        J = sinkhorn_knopp(np.random.default_rng(seed).normal(size=(n, n)) * 10)
        assert is_doubly_stochastic(J, tol=1e-8), seed
        assert np.linalg.norm(J, 2) <= 1 + 1e-9, seed


def test_sinkhorn_converges_on_the_seeds_that_used_to_flake():
    """tests-02: the chapter test's input (normal(4, 4) * 3) failed at these seeds with 500 rounds."""
    for seed in (374, 406, 506, 595):
        assert is_doubly_stochastic(sinkhorn_knopp(np.random.default_rng(seed).normal(size=(4, 4)) * 3), tol=1e-9)


@pytest.mark.parametrize("raw", [[[800.0, 0.0], [0.0, 0.0]],
                                 [[0.0, -1000.0], [-1000.0, -1000.0]],
                                 [[0.0, -800.0, 0.0], [-800.0, 0.0, 0.0], [0.0, 0.0, -800.0]],
                                 [[1e6, 0.0, 3.0], [0.0, 0.0, -1e6], [5.0, 1e5, 0.0]]])
def test_sinkhorn_never_returns_nan(raw):
    """math-06 / robustness-02: logit ranges past ~745 used to underflow a row to 0 and give NaN."""
    J = sinkhorn_knopp(raw)
    assert np.all(np.isfinite(J))
    assert is_doubly_stochastic(J, tol=1e-9)


def test_sinkhorn_fixed_rounds_are_the_textbook_steps(g):
    """The explicit n_iters path (used by the video to show each step) is exactly:
    exponentiate, then n rounds of 'divide rows by their sums, divide columns by their sums'."""
    raw = g.normal(size=(4, 4))
    m = np.exp(raw - raw.max())
    np.testing.assert_allclose(sinkhorn_knopp(raw, 0), m, rtol=1e-13)
    for rounds in range(1, 6):
        m = m / m.sum(1, keepdims=True)
        m = m / m.sum(0, keepdims=True)
        np.testing.assert_allclose(sinkhorn_knopp(raw, rounds), m, rtol=1e-12, atol=1e-15)


def test_sinkhorn_rejects_bad_input():
    """robustness-02: negative round counts, NaN and -inf logits are rejected."""
    with pytest.raises(ValueError, match="n_iters"):
        sinkhorn_knopp(np.zeros((2, 2)), -5)
    with pytest.raises(ValueError, match="n_iters"):
        sinkhorn_knopp(np.zeros((2, 2)), 2.5)
    with pytest.raises(ValueError):
        sinkhorn_knopp([[0.0, np.nan], [0.0, 0.0]])
    with pytest.raises(ValueError):
        sinkhorn_knopp([[0.0, -np.inf], [0.0, 0.0]])


def test_is_doubly_stochastic_respects_tol():
    """math-05: the check used numpy's default rtol=1e-5 on top of tol."""
    m = np.eye(3) * (1 + 9e-6)
    assert not is_doubly_stochastic(m, tol=1e-6)
    assert not is_doubly_stochastic(m, tol=1e-9)
    assert is_doubly_stochastic(m, tol=1e-5)


# =========================================================== common.py (robustness-03, -04, -13, -17, -21, tests-26)
def test_softmax_rows_that_are_entirely_neg_inf_become_zeros():
    """tests-26: the documented guarantee."""
    np.testing.assert_array_equal(softmax([[-np.inf, -np.inf], [0.0, -np.inf]]), [[0.0, 0.0], [1.0, 0.0]])


def test_softmax_rejects_nan_and_plus_inf():
    """robustness-04: NaN or +inf used to come out as NaN."""
    with pytest.raises(ValueError, match="softmax"):
        softmax([np.inf, 0.0])
    with pytest.raises(ValueError, match="softmax"):
        softmax([np.nan, 0.0])
    with pytest.raises(ValueError, match="empty"):
        softmax(np.zeros((3, 0)))


def test_sigmoid_matches_exact_value_far_in_the_tail():
    """robustness-03: 0.5 * (1 + tanh(x/2)) returned exactly 0 for x <= -38."""
    for x in (-20.0, -30.0, -38.0, -40.0, -700.0):
        assert sigmoid(x) == pytest.approx(np.exp(-np.logaddexp(0, -x)), rel=1e-12)
    assert sigmoid(-745.0) > 0
    assert sigmoid(1000.0) == 1.0 and sigmoid(-1000.0) == 0.0


def test_as_array_rejects_neg_inf_unless_allowed_and_explains_bad_types():
    """robustness-04: -inf used to pass in every data array; None and complex gave odd results."""
    with pytest.raises(ValueError, match="-inf"):
        as_array("x", [1.0, -np.inf])
    np.testing.assert_array_equal(as_array("scores", [1.0, -np.inf], allow_neg_inf=True), [1.0, -np.inf])
    with pytest.raises(ValueError, match="x must be"):
        as_array("x", None)
    with pytest.raises(ValueError, match="complex"):
        as_array("x", [1 + 2j, 3])


def test_attention_inputs_reject_non_finite_values():
    """robustness-04: NaN in q (SDPA), -inf in q (flash), -inf in a norm input."""
    x = np.ones((3, 4))
    bad = x.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="q"):
        scaled_dot_product_attention(bad, x, x)
    bad[0, 0] = -np.inf
    with pytest.raises(ValueError, match="q"):
        flash_attention(bad, x, x)
    with pytest.raises(ValueError):
        rms_norm([[1.0, -np.inf]])


def test_attention_rejects_empty_keys_and_zero_head_dim():
    """robustness-13: these gave NaN or an opaque NumPy reduction error."""
    with pytest.raises(ValueError, match="key"):
        scaled_dot_product_attention(np.ones((2, 3)), np.ones((0, 3)), np.ones((0, 3)))
    with pytest.raises(ValueError, match="head dim"):
        scaled_dot_product_attention(np.ones((2, 0)), np.ones((2, 0)), np.ones((2, 3)))
    with pytest.raises(ValueError, match="key"):
        flash_attention(np.ones((7, 3)), np.ones((0, 3)), np.ones((0, 3)), causal=False)
    with pytest.raises(ValueError, match="head dim"):
        flash_attention(np.ones((4, 0)), np.ones((4, 0)), np.ones((4, 3)))
    out, _ = flash_attention(np.ones((0, 3)), np.ones((0, 3)), np.ones((0, 2)))   # empty causal input is fine
    assert out.shape == (0, 2)


def test_require_int_rejects_floats_bools_and_strings():
    """robustness-17: one helper for every size, count and token argument."""
    assert common.require_int("n", 3) == 3 and common.require_int("n", np.int64(3)) == 3
    for bad in (3.0, 2.5, True, "3", None):
        with pytest.raises(ValueError, match="n must be an int"):
            common.require_int("n", bad)
    with pytest.raises(ValueError, match="n must be >= 1"):
        common.require_int("n", 0, 1)


def test_masks_and_weights_may_be_plain_lists():
    """robustness-21: lists gave AttributeError; causal_mask(True) gave a TypeError."""
    x = np.ones((3, 2))
    mask = causal_mask(3).tolist()
    np.testing.assert_allclose(scaled_dot_product_attention(x, x, x, mask)[0], x)
    W, W_down = np.ones((2, 3)), np.ones((3, 2))
    np.testing.assert_allclose(swiglu_mlp(x, W.tolist(), W.tolist(), W_down.tolist()), swiglu_mlp(x, W, W, W_down))
    gated, _ = gated_attention(np.ones((1, 3, 2)), x, np.zeros((2, 2)).tolist())
    np.testing.assert_allclose(gated, 0.5)
    with pytest.raises(ValueError):
        causal_mask(True)


def test_wrong_mask_shapes_are_rejected():
    """robustness-04/-06: masks of the wrong shape used to broadcast silently."""
    x = np.ones((4, 2))
    with pytest.raises(ValueError, match="mask"):
        scaled_dot_product_attention(x, x, x, np.ones(4, bool))


# =========================================================== gpt2.py (math-11, robustness-01, -11, -12, -17)
def test_kv_cache_must_match_the_model():
    """math-11 / robustness-01: zip() silently dropped layers of a short cache."""
    model = TinyGPT2(n_layers=2)
    with pytest.raises(ValueError, match="layers"):
        model.forward_step(5, model.new_cache()[:1])
    with pytest.raises(ValueError, match="layers"):
        model.forward_step(5, TinyGPT2(n_layers=3).new_cache())
    with pytest.raises(ValueError, match="layers"):
        model.forward_step(5, [])
    cache = model.new_cache()
    model.forward_step(5, cache)
    cache[1]["k"] = cache[1]["k"][:, :0]                    # layers disagree on how many tokens they hold
    with pytest.raises(ValueError, match="cache"):
        model.forward_step(6, cache)
    with pytest.raises(ValueError, match="cache"):
        model.forward_step(6, TinyGPT2(n_heads=2).new_cache())   # wrong head layout


def test_forward_step_rejects_non_integer_tokens():
    """robustness-17: 3.7 ran as token 3, '7' as 7, True as 1."""
    model = TinyGPT2()
    for bad in (3.7, "7", True):
        with pytest.raises(ValueError, match="token"):
            model.forward_step(bad, model.new_cache())
    logits, _ = model.forward_step(np.int64(3), model.new_cache())
    assert logits.shape == (model.vocab_size,)


def test_heads_must_be_a_positive_int():
    """robustness-11: n_heads=0 gave ZeroDivisionError; n_heads=-4 built a model with head_dim -8."""
    for bad in (0, -4, 2.0):
        with pytest.raises(ValueError, match="n_heads"):
            TinyGPT2(n_heads=bad)
    x = np.ones((3, 8))
    with pytest.raises(ValueError, match="n_heads"):
        split_heads(x, 0)
    with pytest.raises(ValueError, match="x"):
        split_heads(np.ones(8), 2)
    W = np.ones((8, 8))
    with pytest.raises(ValueError, match="n_heads"):
        grouped_query_attention(x, W, W, W, W, 0, 1)
    with pytest.raises(ValueError, match="n_kv_heads"):
        grouped_query_attention(x, W, W, W, W, 4, 2.0)


def test_generate_explains_what_is_wrong():
    """robustness-17: n_new=-1 said 'too many tokens requested'."""
    model = TinyGPT2(max_len=8)
    with pytest.raises(ValueError, match="n_new"):
        model.generate([1, 2], -1)
    with pytest.raises(ValueError, match="max_len"):
        model.generate([1, 2], 7)
    with pytest.raises(ValueError, match="n_new"):
        model.generate([1, 2], 2.0)


def test_gpt2_uses_the_validated_layer_norm():
    """robustness-12: gpt2 kept a second, unvalidated copy of layer_norm."""
    import llm_arch.gpt2 as gpt2
    import llm_arch.norms as norms
    assert gpt2.layer_norm is norms.layer_norm


def test_norms_reject_non_positive_eps():
    """robustness-12: eps <= 0 gave NaN on a constant row."""
    x = np.ones((2, 4))
    with pytest.raises(ValueError, match="eps"):
        layer_norm(x, eps=0)
    with pytest.raises(ValueError, match="eps"):
        rms_norm(x, eps=-1)


# =========================================================== masks, positions, MLA (robustness-11, -17, -18, math-12)
def test_mask_sizes_must_be_ints():
    """robustness-17."""
    with pytest.raises(ValueError, match="window"):
        sliding_window_mask(4, 2.5)
    with pytest.raises(ValueError, match="chunk"):
        chunked_mask(4, 1.5)
    with pytest.raises(ValueError, match="head_dim"):
        rope_inv_freq(8.0)
    with pytest.raises(ValueError, match="block"):
        flash_attention(np.ones((4, 2)), np.ones((4, 2)), np.ones((4, 2)), block_q=2.5)


def test_rope_rejects_bad_positions_and_shapes():
    """robustness-18."""
    x = np.ones((2, 4))
    with pytest.raises(ValueError, match="positions"):
        apply_rope(x, [0, np.nan])
    with pytest.raises(ValueError, match="x"):
        apply_rope(np.ones(4), [0])
    with pytest.raises(ValueError, match="even"):
        apply_rope(np.ones((2, 3)), [0, 1], inv_freq=[1.0])
    with pytest.raises(ValueError, match="original_max_len"):
        llama3_scale_inv_freq(rope_inv_freq(8), original_max_len=-8192)
    with pytest.raises(ValueError, match="inv_freq"):
        llama3_scale_inv_freq([1.0, 0.0])


def test_init_mla_validates_every_size():
    """robustness-11: n_heads=0 failed later inside np.concatenate."""
    with pytest.raises(ValueError, match="n_heads"):
        init_mla(n_heads=0)
    with pytest.raises(ValueError, match="rope_dim"):
        init_mla(rope_dim=0)
    with pytest.raises(ValueError, match="latent_dim"):
        init_mla(latent_dim=-1)


def test_w_uv_folds_into_w_o(g):
    """math-12: the docstring's claim that W_uv can be folded into the output projection."""
    w = init_mla()
    x = g.normal(size=(6, 32))
    t, pos = 6, np.arange(6)
    cache = mla_cache(x, w)
    dh, dr = w.W_uk.shape[2], w.W_kr.shape[1]
    out = np.zeros((t, 32))
    for h in range(w.n_heads):
        q_latent = (x @ w.W_q[h]) @ w.W_uk[h].T
        q_rope = apply_rope(x @ w.W_qr[h], pos)
        scores = (q_latent @ cache["c_kv"].T + q_rope @ cache["k_rope"].T) / np.sqrt(dh + dr)
        a = softmax(np.where(causal_mask(t), scores, -np.inf))
        W_uvo = w.W_uv[h] @ w.W_o[h * dh:(h + 1) * dh]       # (c, d): value expansion folded into W_o
        out += (a @ cache["c_kv"]) @ W_uvo
    np.testing.assert_allclose(out, mla_attention_naive(x, w), atol=1e-12)


# =========================================================== sinks (robustness-05)
def test_learned_sink_validates_mask_and_sink_logit(g):
    q, k, v = g.normal(size=(4, 3)), g.normal(size=(4, 3)), g.normal(size=(4, 2))
    with pytest.raises(ValueError, match="mask"):
        attention_with_learned_sink(q, k, v, None, 0.0)
    with pytest.raises(ValueError, match="mask"):
        attention_with_learned_sink(q, k, v, np.ones(4, bool), 0.0)
    for bad in (np.inf, np.nan):
        with pytest.raises(ValueError, match="sink_logit"):
            attention_with_learned_sink(q, k, v, causal_mask(4), bad)
    with pytest.raises(ValueError):
        attention_with_learned_sink(q, k, v[:3], causal_mask(4), 0.0)
    out, _, share = attention_with_learned_sink(q, k, v, causal_mask(4), -np.inf)   # no sink at all
    np.testing.assert_allclose(out, full_attention(q, k, v), atol=1e-12)
    np.testing.assert_array_equal(share, 0.0)


# =========================================================== linear attention (robustness-08, -14, -19, math-16)
def test_decays_and_write_strengths_must_be_in_range(g):
    """robustness-08: alpha > 1 or beta outside [0, 2] makes the fixed-size state grow without bound."""
    t = 5
    q = g.normal(size=(t, 4))
    k = q / np.linalg.norm(q, axis=1, keepdims=True)
    v = g.normal(size=(t, 3))
    with pytest.raises(ValueError, match="alpha"):
        gated_linear_attention_recurrent(q, k, v, np.full(t, 1.5))
    with pytest.raises(ValueError, match="alpha"):
        gated_deltanet_recurrent(q, k, v, np.full(t, -0.1), np.ones(t))
    with pytest.raises(ValueError, match="beta"):
        gated_deltanet_recurrent(q, k, v, np.ones(t), np.full(t, 3.0))
    with pytest.raises(ValueError, match="alpha"):
        kimi_delta_attention_recurrent(q, k, v, np.full((t, 4), 2.0), np.ones(t))
    with pytest.raises(ValueError, match="beta"):
        kimi_delta_attention_recurrent(q, k, v, np.ones((t, 4)), np.full(t, -1.0))


def test_linear_attention_forms_agree_on_empty_input():
    """robustness-19: the parallel form rejected T=0 while the recurrent form accepted it."""
    for fn in (linear_attention_parallel, linear_attention_recurrent):
        with pytest.raises(ValueError, match="token"):
            fn(np.ones((0, 2)), np.ones((0, 2)), np.ones((0, 2)))


def test_mamba_inputs_must_share_length_and_a_must_be_a_negative_number():
    """robustness-14 / -19."""
    x, B, C, dt = np.ones((3, 2)), np.ones((3, 4)), np.ones((3, 4)), np.ones(3)
    with pytest.raises(ValueError, match="B"):
        mamba2_scan(x, np.ones((4, 4)), C, dt, -1.0)
    with pytest.raises(ValueError, match="B"):
        mamba2_scan(x, np.ones((2, 4)), C, dt, -1.0)
    with pytest.raises(ValueError, match="C"):
        mamba2_scan(x, B, np.ones((3, 5)), dt, -1.0)
    with pytest.raises(ValueError, match="A"):
        mamba2_scan(x, B, C, dt, np.array([-1.0, -2.0]))
    with pytest.raises(ValueError, match="A"):
        mamba2_scan(x, B, C, np.zeros(3), -np.inf)
    y, _ = mamba2_scan(x, B, C, np.array([1.0, 0.0, 0.5]), -1.0)      # dt = 0 is allowed (ignore that input)
    assert np.all(np.isfinite(y))


def test_size_helpers_reject_negative_sizes():
    """robustness-19."""
    with pytest.raises(ValueError):
        state_bytes(-1, 4)
    with pytest.raises(ValueError):
        gelu_mlp_params(-2, 4)


# =========================================================== sparse attention (robustness-06, -14)
def test_selection_masks_and_indexer_inputs_must_have_the_right_shape(g):
    t = 5
    q, k, v = g.normal(size=(t, 4)), g.normal(size=(t, 4)), g.normal(size=(t, 3))
    with pytest.raises(ValueError, match="select_mask"):
        sparse_attention(q, k, v, np.ones(t, bool))
    with pytest.raises(ValueError, match="select_mask"):
        sparse_attention(q, k, v, None)
    with pytest.raises(ValueError):
        sparse_attention(q, k, v[:4], causal_mask(t))
    q_idx, k_idx, w = g.normal(size=(t, 2, 4)), g.normal(size=(t, 4)), g.normal(size=(t, 2))
    with pytest.raises(ValueError, match="k_idx"):
        lightning_indexer(q_idx, k_idx[:1], w)
    with pytest.raises(ValueError, match="head_weights"):
        lightning_indexer(q_idx, k_idx, w[:, :1])


def test_sparse_helpers_reject_mismatched_lengths(g):
    """robustness-14."""
    q, k, v = g.normal(size=(5, 4)), g.normal(size=(5, 4)), g.normal(size=(5, 3))
    with pytest.raises(ValueError):
        block_select_mask(q, k[:3], 2, 2)
    with pytest.raises(ValueError, match="square"):
        topk_select_mask(g.normal(size=(5, 7)), 2)
    with pytest.raises(ValueError):
        compressed_sparse_attention(g.normal(size=(6, 4)), k, v, 2, 1, 1)
    with pytest.raises(ValueError, match="top_k"):
        topk_select_mask(g.normal(size=(5, 5)), 1.5)


# =========================================================== MoE (robustness-03, -07, -14, -17, -19, math-07)
def test_sigmoid_router_weights_are_finite_for_very_negative_logits():
    """robustness-03: tiny affinities underflowed to 0 and the mixing weights became 0/0 = NaN."""
    for logit in (-40.0, -100.0, -800.0):
        _, w, _ = sigmoid_bias_router(np.ones((2, 4)), np.full((4, 6), logit / 4), 2)
        assert np.all(np.isfinite(w))
        np.testing.assert_allclose(w.sum(1), 1.0)


def test_moe_layer_rejects_mismatched_idx_and_weights(g):
    """robustness-07: a narrower weights array silently dropped experts."""
    x = g.normal(size=(3, 4))
    experts = [lambda z: z * 2, lambda z: z * 3]
    idx = np.array([[0, 1], [1, 0], [0, 1]])
    w = np.full((3, 2), 0.5)
    with pytest.raises(ValueError, match="weights"):
        moe_layer(x, experts, idx, w[:, :1])
    with pytest.raises(ValueError, match="integer"):
        moe_layer(x, experts, idx.astype(float), w)
    with pytest.raises(ValueError, match="row"):
        moe_layer(x, experts, idx[:2], w[:2])
    with pytest.raises(ValueError):
        moe_layer(x, experts, idx, np.where(w > 0, np.nan, w))
    with pytest.raises(ValueError, match="n_zero_experts"):
        moe_layer(x, experts, idx, w, n_zero_experts=-1)
    out, _ = moe_layer(x, experts, idx.tolist(), w)          # nested lists are fine
    np.testing.assert_allclose(out, x * 2.5)


def test_moe_helpers_validate_their_inputs():
    """robustness-14 / -17 / -19."""
    with pytest.raises(ValueError, match="expert"):
        expert_load([0, 5], 4)
    with pytest.raises(ValueError, match="empty"):
        switch_aux_loss(np.ones((0, 4)), np.zeros((0, 2), int), 4)
    with pytest.raises(ValueError, match="gamma"):
        update_balance_bias(np.zeros(3), [1, 2, 3], gamma=-0.1)
    with pytest.raises(ValueError, match="top_k"):
        moe_param_counts(8, 2, 16, 4, 5)
    with pytest.raises(ValueError, match="k"):
        softmax_topk_router(np.ones((2, 3)), np.ones((3, 4)), 2.0)
    with pytest.raises(ValueError, match="k"):
        sigmoid_bias_router(np.ones((2, 3)), np.ones((3, 4)), 2.0)


def test_switch_aux_loss_maximum_is_n_over_k():
    """math-07: with top-k each token picks k distinct experts, so the collapsed maximum is N/k."""
    n, t = 8, 10
    idx = np.stack([np.zeros(t, int), np.arange(t) % (n - 1) + 1], axis=1)   # expert 0 always chosen
    probs = np.zeros((t, n))
    probs[:, 0] = 1.0
    assert switch_aux_loss(probs, idx, n) == pytest.approx(n / 2)


# =========================================================== residuals, Engram, MTP, diffusion
def test_attention_residuals_need_at_least_one_earlier_output():
    """robustness-13."""
    with pytest.raises(ValueError, match="at least one"):
        attention_residual_input(np.ones((0, 4)), np.ones(4))
    with pytest.raises(ValueError, match="at least one"):
        block_attention_residual_input(np.ones((0, 4)), np.ones(4), 2)
    with pytest.raises(ValueError, match="block_size"):
        block_attention_residual_input(np.ones((3, 4)), np.ones(4), 1.5)


def test_engram_rejects_duplicate_orders_and_non_integer_tokens():
    """robustness-17 / -19."""
    with pytest.raises(ValueError, match="orders"):
        EngramMemory(orders=(2, 2))
    with pytest.raises(ValueError, match="token"):
        ngram_hash((1, 2.7), 64)


def test_greedy_decode_rejects_negative_lengths():
    """robustness-19: n_new=-3 returned passes=-3."""
    with pytest.raises(ValueError, match="n_new"):
        greedy_decode(lambda _ctx: 0, [1], -3)


def test_diffusion_never_writes_the_mask_token():
    """math-08 / robustness-09: a predictor whose favourite token is [MASK] used to leave masks
    in the 'finished' canvas and break the fill schedule."""
    length, steps, mask_id, vocab = 6, 3, 7, 10

    def predict(canvas):
        p = np.full((canvas.size, vocab), 0.01)
        p[:, mask_id] = 0.9                       # the mask token is the top pick everywhere
        p[:, 2] = 0.05
        return p

    canvas, history, _ = masked_diffusion_decode(predict, length, steps, mask_id)
    assert mask_id not in canvas
    filled = [int(np.sum(h != mask_id)) for h in history]
    assert filled == [int(np.ceil(length * s / steps)) for s in range(steps + 1)]


def test_diffusion_validates_the_predictor_output():
    """robustness-09: NaN rows decoded to token 0; 1-D output gave an AxisError."""
    with pytest.raises(ValueError, match="probs"):
        masked_diffusion_decode(lambda c: np.full((c.size, 4), np.nan), 4, 2, 3)
    with pytest.raises(ValueError, match="probs"):
        masked_diffusion_decode(lambda c: np.ones(c.size), 4, 2, 3)


# =========================================================== budgets and frontier (robustness-15, -16, math-09)
def test_budget_helpers_reject_zero_or_negative_bytes():
    with pytest.raises(ValueError):
        budgets.kv_cache_bytes_per_token(32, 8, 128, 0)
    with pytest.raises(ValueError):
        budgets.kv_cache_bytes_per_token(32, 8, 128, -2)
    with pytest.raises(ValueError):
        budgets.conversations_that_fit(16e9, 0.0)
    with pytest.raises(ValueError):
        budgets.conversations_that_fit(16e9, -100.0)
    with pytest.raises(ValueError):
        budgets.conversations_that_fit(16e9, 1000.0, seq_len=0)
    with pytest.raises(ValueError):
        budgets.attention_flops_per_token(-32, 32, 128, 1000)


def test_dense_config_needs_ints_and_counts_exactly_with_numpy_int32():
    """robustness-15: floats were accepted; np.int32 fields wrapped around silently."""
    with pytest.raises(ValueError, match="d_model"):
        budgets.DenseConfig(128_256, 4096.5, 32, 32, 8, 128, 14_336)
    cfg = budgets.DenseConfig(*map(np.int32, (128_256, 4096, 32, 32, 8, 128, 14_336)))
    assert budgets.dense_param_breakdown(cfg)["total"] == 8_030_261_248


def test_active_fraction_explains_missing_sizes():
    """math-09 / robustness-16: 9 of the 16 models raised a bare KeyError."""
    for name, info in frontier.MODELS.items():
        if "active_b" in info and "total_b" in info:
            assert 0 < frontier.active_fraction(name) <= 1
        else:
            with pytest.raises(ValueError, match=name.split(" ")[0]):
                frontier.active_fraction(name)
    with pytest.raises(ValueError, match="unknown model"):
        frontier.active_fraction("Nope")
