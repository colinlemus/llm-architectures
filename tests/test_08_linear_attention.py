"""Chapter 7: linear attention, Gated DeltaNet, Kimi Delta Attention, Mamba-2, hybrids."""
import numpy as np
import pytest

from llm_arch.hybrid import hybrid_layer_pattern, hybrid_memory_bytes
from llm_arch.linear_attention import (gated_deltanet_recurrent, gated_linear_attention_recurrent,
                                       kimi_delta_attention_recurrent, linear_attention_parallel,
                                       linear_attention_recurrent, mamba2_scan)


def unit(v):
    """v scaled to length 1 (the delta rule assumes L2-normalised keys)."""
    return v / np.linalg.norm(v)


def test_parallel_and_recurrent_linear_attention_are_identical(g):
    """Train with a (T x T) matrix, serve with a fixed-size state: same outputs."""
    q, k, v = g.normal(size=(12, 6)), g.normal(size=(12, 6)), g.normal(size=(12, 5))
    rec, _ = linear_attention_recurrent(q, k, v)
    np.testing.assert_allclose(linear_attention_parallel(q, k, v), rec, atol=1e-10)


def test_state_size_does_not_grow_with_text_length(g):
    """After 5, 50 or 500 tokens the memory is the same (d_k x d_v) matrix: no cache that grows with the text."""
    for t in (5, 50, 500):
        _, S = linear_attention_recurrent(g.normal(size=(t, 6)), g.normal(size=(t, 6)), g.normal(size=(t, 5)))
        assert S.shape == (6, 5)


def test_plain_linear_attention_cannot_overwrite_only_add(g):
    """Write v1 then v2 under the same key: plain linear attention returns the muddy sum."""
    k = unit(g.normal(size=4))
    v1, v2 = g.normal(size=3), g.normal(size=3)
    _, S = linear_attention_recurrent(np.zeros((2, 4)), np.stack([k, k]), np.stack([v1, v2]))
    np.testing.assert_allclose(k @ S, v1 + v2)


def test_delta_rule_overwrites_the_old_value(g):
    """Gated DeltaNet with beta=1: the second write REPLACES the first."""
    k = unit(g.normal(size=4))
    v1, v2 = g.normal(size=3), g.normal(size=3)
    _, S = gated_deltanet_recurrent(np.zeros((2, 4)), np.stack([k, k]), np.stack([v1, v2]),
                                    alpha=np.ones(2), beta=np.ones(2))
    np.testing.assert_allclose(k @ S, v2, atol=1e-12)


def test_delta_rule_keeps_other_orthogonal_memories(g):
    """Writing under key k2 does not disturb what is stored under an orthogonal key k1."""
    k1, k2 = np.eye(4)[0], np.eye(4)[1]
    v1, v2 = g.normal(size=3), g.normal(size=3)
    _, S = gated_deltanet_recurrent(np.zeros((2, 4)), np.stack([k1, k2]), np.stack([v1, v2]), np.ones(2), np.ones(2))
    np.testing.assert_allclose(k1 @ S, v1, atol=1e-12)
    np.testing.assert_allclose(k2 @ S, v2, atol=1e-12)


def test_gate_alpha_zero_forgets_everything_before(g):
    """A decay gate alpha=0 (with nothing new written) wipes the whole memory."""
    k = g.normal(size=(3, 4))
    v = g.normal(size=(3, 2))
    _, S = gated_deltanet_recurrent(np.zeros((3, 4)), k, v, alpha=np.array([1, 1, 0.0]), beta=np.array([1, 1, 0.0]))
    np.testing.assert_allclose(S, 0)


def test_kimi_delta_with_equal_channel_decay_is_gated_deltanet(g):
    """Kimi Delta Attention with the same decay on every channel is exactly Gated DeltaNet."""
    t, dk = 10, 6
    q, v = g.normal(size=(t, dk)), g.normal(size=(t, 4))
    k = np.stack([unit(r) for r in g.normal(size=(t, dk))])
    a, b = g.uniform(0.5, 1, t), g.uniform(0, 1, t)
    out_gdn, _ = gated_deltanet_recurrent(q, k, v, a, b)
    out_kda, _ = kimi_delta_attention_recurrent(q, k, v, np.repeat(a[:, None], dk, 1), b)
    np.testing.assert_allclose(out_kda, out_gdn, atol=1e-12)


def test_kimi_delta_fades_each_row_at_its_own_speed(g):
    """Channel decay [1, 0, ...]: the row for channel 0 survives, channel 1 is wiped."""
    dk = 4
    k = np.stack([np.eye(dk)[0], np.eye(dk)[1], np.zeros(dk)])
    v = g.normal(size=(3, 2))
    alpha = np.ones((3, dk))
    alpha[2] = [1, 0, 1, 1]
    _, S = kimi_delta_attention_recurrent(np.zeros((3, dk)), k, v, alpha, beta=np.array([1, 1, 0.0]))
    np.testing.assert_allclose(S[0], v[0], atol=1e-12)
    np.testing.assert_allclose(S[1], 0, atol=1e-12)


def test_kimi_delta_needs_one_decay_per_key_channel():
    """Kimi's decay is per channel, shape (T, d_k); a (T, d_k + 1) decay is refused with a clear message."""
    with pytest.raises(ValueError, match="alpha must be"):
        kimi_delta_attention_recurrent(np.ones((2, 3)), np.ones((2, 3)), np.ones((2, 2)), np.ones((2, 4)), np.ones(2))


def test_mamba2_is_gated_linear_attention(g):
    """Mamba-2's scan == gated linear attention with q=C, k=dt*B, v=x, decay=exp(dt*A)."""
    t, n, dv = 15, 4, 3
    x, B, C = g.normal(size=(t, dv)), g.normal(size=(t, n)), g.normal(size=(t, n))
    dt, A = g.uniform(0.01, 1.0, t), -1.5
    y, _ = mamba2_scan(x, B, C, dt, A)
    ref, _ = gated_linear_attention_recurrent(C, dt[:, None] * B, x, np.exp(dt * A))
    np.testing.assert_allclose(y, ref, atol=1e-12)


def test_mamba_selectivity_big_step_forgets_small_step_ignores(g):
    """Mamba's step size dt is chosen per token: dt ~ 0 ignores the token and keeps the state,
    a huge dt forgets the past and keeps only the new token."""
    x, B, C = g.normal(size=(2, 3)), np.ones((2, 2)), np.ones((2, 2))
    _, h_keep = mamba2_scan(x, B, C, dt=np.array([1.0, 1e-9]), A=-1.0)
    _, h_first = mamba2_scan(x[:1], B[:1], C[:1], dt=np.array([1.0]), A=-1.0)
    np.testing.assert_allclose(h_keep, h_first, atol=1e-8)       # tiny dt: input ignored, state kept
    _, h_reset = mamba2_scan(x, B, C, dt=np.array([1.0, 50.0]), A=-1.0)
    np.testing.assert_allclose(h_reset, np.outer(50.0 * B[1], x[1]), atol=1e-12)  # huge dt: past forgotten


@pytest.mark.parametrize("A", [0.5, 0.0])
def test_mamba_needs_a_decaying_state(A):
    """A must be strictly negative: A > 0 would make the state grow, A = 0 would never forget."""
    with pytest.raises(ValueError):
        mamba2_scan(np.ones((2, 2)), np.ones((2, 2)), np.ones((2, 2)), np.ones(2), A=A)


# ------------------------------------------------------------------ hybrids
def test_hybrid_patterns_from_the_video():
    """3:1 gives [lin, lin, lin, full] x 2; Nemotron's 60 layers at 4:1 give 48 Mamba + 12 attention;
    MiniMax M1's 7:1 over 64 layers gives 8 full layers."""
    assert hybrid_layer_pattern(8, 3) == ["linear"] * 3 + ["full"] + ["linear"] * 3 + ["full"]
    nemotron = hybrid_layer_pattern(60, 4)
    assert nemotron.count("linear") == 48 and nemotron.count("full") == 12
    assert hybrid_layer_pattern(64, 7).count("full") == 8   # MiniMax M1, 7:1


def test_three_to_one_hybrid_cuts_long_context_memory_by_about_75_percent():
    """Kimi Linear: 'up to 75% less KV cache'."""
    full = hybrid_memory_bytes(["full"] * 48, 1_000_000, 1000, 0)
    hyb = hybrid_memory_bytes(hybrid_layer_pattern(48, 3), 1_000_000, 1000, 2 * 128 * 128 * 32)
    assert 1 - hyb / full == pytest.approx(0.75, abs=0.01)


def test_linear_layers_cost_the_same_at_any_length():
    """Doubling the text adds KV cache only for the full layers; the linear layers' state stays fixed."""
    p =hybrid_layer_pattern(8, 3)
    a = hybrid_memory_bytes(p, 1000, 10, 77)
    b = hybrid_memory_bytes(p, 2000, 10, 77)
    assert b - a == p.count("full") * 10 * 1000
