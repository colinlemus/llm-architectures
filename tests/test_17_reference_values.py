"""Reference values: every chapter's math checked against an independent re-implementation.

The chapter tests (test_01 ... test_13) mostly prove properties, often by comparing two of this
project's own functions with each other (forward vs KV cache, absorbed vs naive MLA, GQA vs GQA with
copied weights). A bug shared by both sides passes such a test. The tests in this file close that gap:
each one recomputes a result from the textbook formula, written out here with nothing but NumPy and
`math`, and demands the code agree. The helpers below deliberately do not import from `llm_arch`.

A mutation run (one deliberate bug at a time in src/llm_arch) showed which bugs the chapter tests
missed, e.g. a GPT-2 block with no residuals, RoPE with the wrong pairing, MLA with no causal mask,
or a router that picks the worst experts. Each test's docstring names the property it pins.
"""
import math

import numpy as np
import pytest

from llm_arch.attention import grouped_query_attention, sliding_window_mask
from llm_arch.budgets import DenseConfig, attention_flops_per_token, dense_param_breakdown
from llm_arch.common import gelu, sigmoid, silu
from llm_arch.engram import EngramMemory
from llm_arch.gpt2 import TinyGPT2
from llm_arch.hybrid import hybrid_memory_bytes
from llm_arch.linear_attention import state_bytes
from llm_arch.mla import init_mla, mla_attention_absorbed, mla_attention_naive, mla_cache
from llm_arch.mlp import swiglu_mlp
from llm_arch.moe import expert_load, moe_param_counts
from llm_arch.mtp import mtp_draft_logits
from llm_arch.norms import layer_norm, qk_norm, rms_norm
from llm_arch.positions import add_learned_positions, apply_nope, apply_rope, llama3_scale_inv_freq, rope_inv_freq
from llm_arch.residuals import (attention_residual_input, block_attention_residual_input, hyper_connection_layer,
                                is_doubly_stochastic)
from llm_arch.sinks import gated_attention
from llm_arch.sparse_attention import block_select_mask, compress_kv, lightning_indexer, sparse_attention


# ---------------------------------------------------------------- independent references
def ref_sigmoid(x):
    """The logistic function as written in every textbook."""
    return 1.0 / (1.0 + np.exp(-x))


def ref_softmax(s):
    """Softmax over the last axis (rows must have at least one finite entry)."""
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def ref_rms(x, eps=1e-6):
    """RMSNorm without a gain: x / sqrt(mean(x^2) + eps)."""
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps)


def ref_layer_norm(x, gamma, beta, eps=1e-5):
    """LayerNorm: centre, divide by the (biased) std, then scale and shift."""
    mu = x.mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(((x - mu) ** 2).mean(-1, keepdims=True) + eps) * gamma + beta


def ref_gelu_tanh(x):
    """GPT-2's GELU, from the paper: 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))."""
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


def ref_gelu_erf(x):
    """The exact GELU, x * Phi(x), which the tanh form approximates."""
    return np.array([0.5 * v * (1 + math.erf(v / math.sqrt(2))) for v in np.ravel(x)]).reshape(np.shape(x))


def ref_masked_attention(q, k, v, allowed):
    """One head of softmax attention, scale 1/sqrt(d), reading only where allowed[i, j] is True."""
    s = q @ k.T / math.sqrt(q.shape[1])
    s = np.where(allowed, s, -np.inf)
    return ref_softmax(s) @ v


def lower_triangle(t):
    """The causal rule spelled out: query i may read key j when j <= i."""
    return np.arange(t)[:, None] >= np.arange(t)[None, :]


# ---------------------------------------------------------------- common.py
def test_sigmoid_and_silu_match_their_closed_forms():
    """sigmoid(x) = 1 / (1 + e^-x) and SiLU(x) = x * sigmoid(x), across [-30, 30].

    The code computes sigmoid as 0.5 (1 + tanh(x/2)) for stability; this pins it to the textbook form,
    so a wrong argument (tanh(x)) or a SiLU that forgets its x would fail."""
    x = np.linspace(-30, 30, 601)
    np.testing.assert_allclose(sigmoid(x), ref_sigmoid(x), rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(silu(x), x * ref_sigmoid(x), rtol=1e-12, atol=1e-13)


def test_gelu_is_the_tanh_formula_and_close_to_the_exact_erf_gelu():
    """gelu() is GPT-2's tanh approximation exactly, and within 1e-3 of the exact x * Phi(x) on [-6, 6]."""
    x = np.linspace(-6, 6, 241)
    np.testing.assert_allclose(gelu(x), ref_gelu_tanh(x), rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(gelu(x), ref_gelu_erf(x), atol=1e-3)
    assert gelu(np.array([1.0]))[0] == pytest.approx(0.8411919906082768, abs=1e-12)  # published tanh-GELU(1)


# ---------------------------------------------------------------- budgets.py (chapter 1)
def test_tied_embeddings_and_an_ungated_mlp_are_counted_correctly():
    """Tying the output head to the embedding removes exactly V*d parameters; a 2-matrix (GELU) MLP
    has 2*d*ffn weights per layer instead of SwiGLU's 3."""
    def tiny(tied_embeddings=False, gated_mlp=True):
        return dense_param_breakdown(DenseConfig(vocab_size=10, d_model=4, n_layers=1, n_heads=2, n_kv_heads=1,
                                                 head_dim=2, ffn_hidden=6, tied_embeddings=tied_embeddings,
                                                 gated_mlp=gated_mlp))
    untied, tied = tiny(), tiny(tied_embeddings=True)
    assert tied["lm_head"] == 0 and untied["lm_head"] == 10 * 4
    assert untied["total"] - tied["total"] == 10 * 4
    assert untied["mlp"] == 3 * 4 * 6
    assert tiny(gated_mlp=False)["mlp"] == 2 * 4 * 6


def test_attention_flops_match_a_brute_force_count():
    """Per layer, per head, a new token does a q.k dot product with each of `ctx` keys and adds `ctx`
    weighted values: 2 * hd * ctx FLOPs for each (a multiply and an add per number). Counting that
    by hand for 2 layers, 3 heads, head_dim 5, 7 tokens of context gives 840."""
    n_layers, n_heads, head_dim, ctx = 2, 3, 5, 7
    flops = 0
    for _layer in range(n_layers):
        for _head in range(n_heads):
            flops += ctx * (2 * head_dim)   # scores: one q.k per key
            flops += ctx * (2 * head_dim)   # output: weight * value, summed over keys
    assert flops == 840
    assert attention_flops_per_token(n_layers, n_heads, head_dim, ctx) == flops


# ---------------------------------------------------------------- gpt2.py (chapter 1)
def _ref_gpt2_logits(m, tokens):
    """GPT-2 written out the slow way: pre-LN, per-head causal softmax, residuals, tanh-GELU MLP,
    final LN and the tied output head."""
    t, d, n_heads = len(tokens), m.d_model, m.n_heads
    hd = d // n_heads
    x = m.wte[tokens] + m.wpe[:t]
    for p in m.layers:
        h = ref_layer_norm(x, p["ln1_g"], p["ln1_b"])
        qkv = h @ p["W_qkv"] + p["b_qkv"]
        q, k, v = qkv[:, :d], qkv[:, d:2 * d], qkv[:, 2 * d:]
        heads = [ref_masked_attention(q[:, i * hd:(i + 1) * hd], k[:, i * hd:(i + 1) * hd], v[:, i * hd:(i + 1) * hd],
                                      lower_triangle(t)) for i in range(n_heads)]
        x = x + np.concatenate(heads, 1) @ p["W_o"] + p["b_o"]
        h2 = ref_layer_norm(x, p["ln2_g"], p["ln2_b"])
        x = x + ref_gelu_tanh(h2 @ p["W_fc"] + p["b_fc"]) @ p["W_proj"] + p["b_proj"]
    return ref_layer_norm(x, m.lnf_g, m.lnf_b) @ m.wte.T


def test_gpt2_forward_matches_an_independent_reference(g):
    """TinyGPT2.forward equals a from-scratch GPT-2 (above) to 1e-10. The norm gains and all biases are
    randomised first: freshly initialised they are 1 and 0, which would hide a norm or bias mistake."""
    m = TinyGPT2(vocab_size=40, d_model=32, n_heads=4, n_layers=2, max_len=32, seed=0)
    for p in m.layers:
        for name in p:
            if name.startswith("ln") or name.startswith("b_"):
                p[name] = p[name] + g.normal(0, 0.3, p[name].shape)
    m.lnf_g, m.lnf_b = 1 + g.normal(0, 0.3, 32), g.normal(0, 0.3, 32)
    tokens = np.array([7, 3, 9, 1, 0, 22, 5])
    np.testing.assert_allclose(m.forward(tokens), _ref_gpt2_logits(m, tokens), atol=1e-10)


# ---------------------------------------------------------------- positions.py (chapter 2)
def test_rope_inverse_frequencies_are_base_to_the_minus_2i_over_d():
    """rope_inv_freq(d) = base^(-2i/d): for d=4 that is [1, base^-1/2], i.e. [1, 0.01] at base 10,000
    and [1, 0.1] at base 100 (so the `base` argument is really used)."""
    np.testing.assert_allclose(rope_inv_freq(4), [1.0, 0.01], rtol=1e-15)
    np.testing.assert_allclose(rope_inv_freq(4, base=100.0), [1.0, 0.1], rtol=1e-15)
    np.testing.assert_allclose(rope_inv_freq(8), 10_000.0 ** (-np.array([0, 2, 4, 6]) / 8), rtol=1e-15)


def test_apply_rope_rotates_each_pair_i_and_i_plus_half_by_position_times_frequency(g):
    """RoPE ("rotate half" layout) turns the pair (x_i, x_{i+d/2}) by angle p * base^(-2i/d):
    the identity at position 0, and an explicit 2x2 rotation, written out pair by pair, elsewhere."""
    x = g.normal(size=(3, 8))
    np.testing.assert_allclose(apply_rope(x[:1], [0]), x[:1], atol=0)
    pos = np.array([0.0, 1.0, 5.0])
    ref = x.copy()
    for t in range(3):
        for i in range(4):
            angle = pos[t] * 10_000.0 ** (-2 * i / 8)
            u, w = x[t, i], x[t, i + 4]
            ref[t, i] = u * math.cos(angle) - w * math.sin(angle)
            ref[t, i + 4] = u * math.sin(angle) + w * math.cos(angle)
    np.testing.assert_allclose(apply_rope(x, pos), ref, atol=1e-12)


def test_llama31_scaling_matches_the_reference_algorithm_including_the_blend_band():
    """Every one of the 64 frequencies equals Llama 3.1's published if/elif rule (factor 8, low 1,
    high 4, original context 8192): short wavelengths kept, long ones divided by 8, and the band in
    between blended with s = (8192/wavelength - 1) / 3. The band is non-empty, so the blend is tested."""
    f = rope_inv_freq(128, base=500_000.0)
    ref, blended = [], 0
    for fi in f:
        wavelength = 2 * math.pi / fi
        if wavelength < 8192 / 4:
            ref.append(fi)
        elif wavelength > 8192 / 1:
            ref.append(fi / 8)
        else:
            blended += 1
            s = (8192 / wavelength - 1) / (4 - 1)
            ref.append((1 - s) * fi / 8 + s * fi)
    assert blended == 6
    np.testing.assert_allclose(llama3_scale_inv_freq(f, factor=8), ref, rtol=1e-12)


def test_learned_positions_add_rows_0_to_t_minus_1_and_nope_changes_nothing(g):
    """GPT-2's learned positions add table rows 0..T-1 to the T tokens; NoPE returns its input unchanged."""
    x, table = g.normal(size=(3, 4)), g.normal(size=(5, 4))
    np.testing.assert_allclose(add_learned_positions(x, table), x + table[:3], rtol=1e-15)
    np.testing.assert_array_equal(apply_nope(x), x)


# ---------------------------------------------------------------- norms.py / mlp.py (chapter 2)
def test_norms_apply_their_gains_and_biases(g):
    """With non-trivial gains and shifts: LayerNorm = (x - mean)/sqrt(var + 1e-5) * gamma + beta,
    RMSNorm = x/sqrt(mean(x^2) + 1e-6) * gamma, and QK-Norm gives q and k their OWN gains."""
    x, gamma, beta = g.normal(size=(3, 6)), g.normal(size=6), g.normal(size=6)
    # atol as well as rtol: an output that lands near 0 has no meaningful relative error
    np.testing.assert_allclose(layer_norm(x, gamma, beta), ref_layer_norm(x, gamma, beta), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(rms_norm(x, gamma), ref_rms(x) * gamma, rtol=1e-12, atol=1e-13)
    qn, kn = qk_norm(x, 2 * x, gamma, beta)
    np.testing.assert_allclose(qn, ref_rms(x) * gamma, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(kn, ref_rms(2 * x) * beta, rtol=1e-12, atol=1e-13)


def test_swiglu_is_silu_of_the_gate_times_up_then_down(g):
    """SwiGLU(x) = ((x W_gate) * sigmoid(x W_gate) * (x W_up)) W_down: a SiLU gate, not a bare sigmoid."""
    x = g.normal(size=(3, 4))
    W_gate, W_up, W_down = g.normal(size=(4, 8)), g.normal(size=(4, 8)), g.normal(size=(8, 4))
    a = x @ W_gate
    np.testing.assert_allclose(swiglu_mlp(x, W_gate, W_up, W_down), (a * ref_sigmoid(a) * (x @ W_up)) @ W_down,
                               rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------- attention.py (chapter 4)
def _ref_gqa(x, Wq, Wk, Wv, Wo, n_heads, n_kv_heads, hd, allowed):
    """GQA one head at a time, with no repeat/reshape tricks: slice out each head's q, k and v by hand."""
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    group = n_heads // n_kv_heads
    heads = []
    for h in range(n_heads):
        j = h // group                                   # query head h reads KV head h // group
        heads.append(ref_masked_attention(q[:, h * hd:(h + 1) * hd], k[:, j * hd:(j + 1) * hd],
                                          v[:, j * hd:(j + 1) * hd], allowed))
    return np.concatenate(heads, 1) @ Wo


def test_gqa_matches_a_per_head_reference_with_its_mask_and_output_projection(g):
    """GQA = per-head softmax attention where query head h reads KV head h // (n_heads/n_kv_heads),
    then the output projection. By default the mask is causal; an explicit mask (here a 3-token
    sliding window) replaces it."""
    d, h, h_kv, hd, t = 16, 8, 2, 4, 6
    Wq, Wk, Wv = g.normal(size=(d, h * hd)), g.normal(size=(d, h_kv * hd)), g.normal(size=(d, h_kv * hd))
    Wo = g.normal(size=(h * hd, d))
    x = g.normal(size=(t, d))
    out, _ = grouped_query_attention(x, Wq, Wk, Wv, Wo, h, h_kv)
    np.testing.assert_allclose(out, _ref_gqa(x, Wq, Wk, Wv, Wo, h, h_kv, hd, lower_triangle(t)), atol=1e-10)
    window = lower_triangle(t) & (np.arange(t)[:, None] - np.arange(t)[None, :] < 3)
    out_sw, _ = grouped_query_attention(x, Wq, Wk, Wv, Wo, h, h_kv, mask=sliding_window_mask(t, 3))
    np.testing.assert_allclose(out_sw, _ref_gqa(x, Wq, Wk, Wv, Wo, h, h_kv, hd, window), atol=1e-10)


# ---------------------------------------------------------------- mla.py (chapter 5)
def test_mla_matches_plain_attention_on_rebuilt_keys(g):
    """Both MLA paths equal ordinary causal attention on keys [c W_uk[h] ; RoPE(x W_kr)] and values
    c W_uv[h], with queries [x W_q[h] ; RoPE(x W_qr[h])], scale 1/sqrt(dh + dr), then W_o.
    The cached latent c = x W_dkv itself is never rotated."""
    w = init_mla(seed=3)
    t = 7
    x, pos = g.normal(size=(t, 32)), np.arange(t)
    c = x @ w.W_dkv
    k_rope = apply_rope(x @ w.W_kr, pos)
    heads = []
    for h in range(w.n_heads):
        Q = np.concatenate([x @ w.W_q[h], apply_rope(x @ w.W_qr[h], pos)], 1)
        K = np.concatenate([c @ w.W_uk[h], k_rope], 1)
        heads.append(ref_masked_attention(Q, K, c @ w.W_uv[h], lower_triangle(t)))
    ref = np.concatenate(heads, 1) @ w.W_o
    np.testing.assert_allclose(mla_attention_naive(x, w), ref, atol=1e-10)
    np.testing.assert_allclose(mla_attention_absorbed(x, w), ref, atol=1e-10)
    np.testing.assert_allclose(mla_cache(x, w)["c_kv"], c, rtol=1e-15)
    np.testing.assert_allclose(mla_cache(x, w)["k_rope"], k_rope, rtol=1e-15)


# ---------------------------------------------------------------- sinks.py (chapter 6)
def test_gated_attention_gate_is_computed_from_each_token(g):
    """Each head's output for token t is multiplied, element by element, by sigmoid(x_t W_gate[:, that
    head's slice]): a different gate for every token, computed from that token."""
    heads, x, W = g.normal(size=(2, 3, 4)), g.normal(size=(3, 5)), g.normal(size=(5, 8))
    out, _ = gated_attention(heads, x, W)
    for h in range(2):
        for t in range(3):
            # atol: a nearly closed gate (pre-activation around -15) is ~1e-7, and two correct sigmoid
            # formulas agree there to ~1e-16 absolutely but not to 1e-12 relatively.
            np.testing.assert_allclose(out[h, t], heads[h, t] * ref_sigmoid(x[t] @ W[:, h * 4:(h + 1) * 4]),
                                       rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------- linear_attention.py / hybrid.py (chapter 7)
def test_linear_state_bytes_and_hybrid_memory_exact_values():
    """A linear-attention state is d_k x d_v per head: 128 x 128 x 32 heads x 2 bytes = 1 MiB.
    A hybrid stores seq_len tokens of KV per full layer plus one fixed state per linear layer:
    1 full layer x 3 B x 10 tokens + 2 linear layers x 5 B = 40 B."""
    assert state_bytes(128, 128, n_heads=32, bytes_per_value=2) == 1_048_576
    assert hybrid_memory_bytes(["full", "linear", "linear"], 10, 3.0, 5.0) == 1 * 3.0 * 10 + 2 * 5.0


# ---------------------------------------------------------------- sparse_attention.py (chapter 8)
def test_lightning_indexer_matches_its_formula(g):
    """I[t, s] = sum over indexer heads h of w[t, h] * ReLU(q[t, h] . k[s]), for every s <= t:
    the ReLU is per head, before the weighted sum."""
    t = 5
    q_idx, k_idx, w = g.normal(size=(t, 3, 4)), g.normal(size=(t, 4)), np.abs(g.normal(size=(t, 3)))
    index = lightning_indexer(q_idx, k_idx, w)
    for a in range(t):
        for b in range(a + 1):
            assert index[a, b] == pytest.approx(sum(w[a, h] * max(q_idx[a, h] @ k_idx[b], 0.0) for h in range(3)))


def test_block_sparse_picks_the_best_scoring_earlier_block():
    """Block 0 holds keys along +e, block 1 along -e, block 2 is zeros. A query along +e (in block 2),
    allowed its own block plus one more, reads block 0 (score +1), not block 1 (score -1)."""
    e = np.array([1.0, 0.0])
    k = np.vstack([np.tile(e, (4, 1)), np.tile(-e, (4, 1)), np.zeros((4, 2))])
    q = np.tile(e, (12, 1))
    mask = block_select_mask(q, k, 4, top_blocks=2)
    assert mask[11, :4].all() and not mask[11, 4:8].any() and mask[11, 8:12].all()


def test_compress_kv_mixes_each_group_with_softmax_of_the_mix_logits(g):
    """A compressed entry is softmax(mix_logits over its group) @ the group's keys (and values),
    so the learned logits decide which tokens dominate the summary."""
    k, v, logits = g.normal(size=(8, 3)), g.normal(size=(8, 3)), g.normal(size=8)
    ck, cv, _ = compress_kv(k, v, 4, logits)
    for grp in range(2):
        sl = slice(4 * grp, 4 * grp + 4)
        np.testing.assert_allclose(ck[grp], ref_softmax(logits[sl]) @ k[sl], rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(cv[grp], ref_softmax(logits[sl]) @ v[sl], rtol=1e-12, atol=1e-13)


def test_sparse_attention_stays_causal_even_with_a_full_select_mask(g):
    """sparse_attention applies the causal mask itself: a select mask that allows every key still
    gives ordinary causal attention, never a peek at the future."""
    q, k, v = g.normal(size=(6, 4)), g.normal(size=(6, 4)), g.normal(size=(6, 3))
    out, _ = sparse_attention(q, k, v, np.ones((6, 6), bool))
    np.testing.assert_allclose(out, ref_masked_attention(q, k, v, lower_triangle(6)), atol=1e-12)


# ---------------------------------------------------------------- moe.py (chapters 9-10)
def test_moe_param_counts_include_shared_experts_and_the_router():
    """d=2, 1 layer, expert hidden 3: each SwiGLU expert has 3*2*3 = 18 weights and the router 2*4 = 8.
    With 4 routed + 1 shared expert, top-2: total = 18*5 + 8 = 98, active = 18*(2+1) + 8 = 62."""
    p = moe_param_counts(d_model=2, n_layers=1, expert_hidden=3, n_experts=4, top_k=2, n_shared=1)
    assert p == dict(total=98, active=62, per_expert=18)


def test_expert_load_has_one_count_per_expert_even_when_some_are_idle():
    """expert_load counts picks per expert and always returns n_experts entries (idle experts get 0)."""
    np.testing.assert_array_equal(expert_load([[0, 1]], 4), [1, 1, 0, 0])
    np.testing.assert_array_equal(expert_load([[2, 2], [0, 2]], 3), [1, 0, 3])


# ---------------------------------------------------------------- residuals.py (chapter 11)
def test_hyper_connection_matches_its_formula(g):
    """One hyper-connection layer on n lanes H: out = J H + outer(post, f(pre . H)), with a random
    junction J, read weights `pre` and write weights `post`."""
    n, d = 3, 4
    H, J = g.normal(size=(n, d)), g.normal(size=(n, n))
    pre, post = g.normal(size=n), g.normal(size=n)
    out = hyper_connection_layer(H, np.tanh, pre, post, J)
    np.testing.assert_allclose(out, J @ H + np.outer(post, np.tanh(pre @ H)), rtol=1e-12, atol=1e-12)


def test_attention_residual_matches_its_formula(g):
    """Kimi attention residuals: weights = softmax(RMSNorm(v_i) . query) over earlier outputs v_i, and the
    input is the weighted sum of the RAW outputs. The block version first SUMS the outputs in each block."""
    prev, q = g.normal(size=(5, 4)), g.normal(size=4)
    mixed, w = attention_residual_input(prev, q)
    w_ref = ref_softmax(ref_rms(prev) @ q)
    np.testing.assert_allclose(w, w_ref, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(mixed, w_ref @ prev, rtol=1e-12, atol=1e-12)
    blocks = np.stack([prev[:2].sum(0), prev[2:4].sum(0)])
    mixed_b, w_b, n_blocks = block_attention_residual_input(prev[:4], q, 2)
    wb_ref = ref_softmax(ref_rms(blocks) @ q)
    assert n_blocks == 2
    np.testing.assert_allclose(w_b, wb_ref, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(mixed_b, wb_ref @ blocks, rtol=1e-12, atol=1e-12)


def test_doubly_stochastic_check_needs_non_negative_entries_and_unit_rows_and_columns():
    """is_doubly_stochastic accepts an averaging matrix and a permutation, and rejects a matrix with
    negative entries (even though its sums are right) and one whose columns are right but rows are not."""
    assert is_doubly_stochastic([[0.5, 0.5], [0.5, 0.5]])
    assert is_doubly_stochastic([[0.0, 1.0], [1.0, 0.0]])
    assert not is_doubly_stochastic([[1.5, -0.5], [-0.5, 1.5]])   # rows and columns sum to 1, but negative
    assert not is_doubly_stochastic([[1.0, 1.0], [0.0, 0.0]])     # columns sum to 1, rows to 2 and 0


# ---------------------------------------------------------------- engram.py (chapter 11)
def test_engram_gate_and_output_match_the_formula(g):
    """For every token with an n-gram: gate = sigmoid(sum(RMSNorm(h) * RMSNorm(m)) / sqrt(d)) and
    output = h + gate * m, where m is the looked-up memory row."""
    mem = EngramMemory(table_size=512, d_model=8, orders=(2,))
    hidden, tokens = g.normal(size=(4, 8)), [4, 8, 15, 16]
    out, gate = mem.gated_add(hidden, tokens)
    m, _, _ = mem.lookup(tokens)
    gate_ref = ref_sigmoid((ref_rms(hidden[1:]) * ref_rms(m[1:])).sum(-1) / math.sqrt(8))
    np.testing.assert_allclose(gate[1:], gate_ref, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(out[1:], hidden[1:] + gate_ref[:, None] * m[1:], rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------- mtp.py (chapter 11)
def test_mtp_draft_is_the_concatenation_of_normalised_hidden_and_embedding_then_projected(g):
    """DeepSeek V3's MTP draft (one depth, simplified): logits = [RMSNorm(h) ; RMSNorm(e)] W_proj W_out,
    with the main model's hidden state h FIRST and the next token's embedding e second."""
    h, e, W_proj, W_out = g.normal(size=8), g.normal(size=8), g.normal(size=(16, 8)), g.normal(size=(8, 30))
    expected = np.concatenate([ref_rms(h), ref_rms(e)]) @ W_proj @ W_out
    np.testing.assert_allclose(mtp_draft_logits(h, e, W_proj, W_out), expected, rtol=1e-12, atol=1e-12)
