"""Chapter 2: learned positions, RoPE, Llama 3.1 scaling, NoPE."""
import numpy as np
import pytest

from llm_arch.common import scaled_dot_product_attention
from llm_arch.positions import add_learned_positions, apply_rope, llama3_scale_inv_freq, rope_inv_freq


# A fixed shuffle that moves every token. A random permutation is occasionally the identity
# (1 seed in 720), which would make the order tests below prove nothing.
SHUFFLE = np.array([5, 4, 3, 2, 1, 0])


def test_attention_without_positions_is_order_blind(g):
    """Shuffle the tokens and the outputs are just shuffled the same way (no mask, no positions)."""
    x = g.normal(size=(6, 8))
    perm = SHUFFLE
    out, _ = scaled_dot_product_attention(x, x, x)
    out_p, _ = scaled_dot_product_attention(x[perm], x[perm], x[perm])
    np.testing.assert_allclose(out_p, out[perm], atol=1e-12)


def test_rope_breaks_order_blindness(g):
    """With RoPE applied by position, shuffling the tokens changes the outputs, not just their order:
    the model can now tell 'dog bites man' from 'man bites dog'."""
    x = g.normal(size=(6, 8))
    pos = np.arange(6)
    perm = SHUFFLE
    q = apply_rope(x, pos)
    out, _ = scaled_dot_product_attention(q, q, x)
    qp = apply_rope(x[perm], pos)
    out_p, _ = scaled_dot_product_attention(qp, qp, x[perm])
    assert not np.allclose(out_p, out[perm])


def test_rope_is_a_rotation_so_lengths_are_preserved(g):
    """RoPE only rotates: every vector keeps its length at every position."""
    x = g.normal(size=(10, 16))
    np.testing.assert_allclose(np.linalg.norm(apply_rope(x, np.arange(10)), axis=1), np.linalg.norm(x, axis=1))


def test_rope_scores_depend_only_on_relative_distance(g):
    """q at m, k at n scores the same as q at m+s, k at n+s: RoPE encodes RELATIVE position."""
    q, k = g.normal(size=(1, 16)), g.normal(size=(1, 16))
    def score(m, n):
        return float((apply_rope(q, [m]) @ apply_rope(k, [n]).T)[0, 0])
    assert score(5, 2) == pytest.approx(score(105, 102))
    assert score(5, 2) == pytest.approx(score(1003, 1000))
    assert score(5, 2) != pytest.approx(score(5, 3))


def test_rope_first_pair_spins_fastest():
    """Pair 0 turns 1 radian per position (the 'second hand'); every later pair turns more slowly."""
    f = rope_inv_freq(128)
    assert f[0] == 1.0 and np.all(np.diff(f) < 0)


def test_llama31_scaling_slows_only_the_slow_hands():
    """Fast (local) frequencies untouched, slowest divided by 8 so 131k tokens stay in range.

    With base 500,000 and 64 pairs: 29 fast pairs (wavelength < 2,048 tokens) are untouched, 29 slow
    pairs (wavelength > 8,192) are divided by exactly 8, and the 6 in between are blended, landing
    strictly between the two. (The exact blend is pinned in test_17_reference_values.py.)"""
    f = rope_inv_freq(128, base=500_000.0)
    s = llama3_scale_inv_freq(f, factor=8)
    wavelength = 2 * np.pi / f
    fast, slow = wavelength < 2048, wavelength > 8192
    mid = ~fast & ~slow
    assert (fast.sum(), mid.sum(), slow.sum()) == (29, 6, 29)
    np.testing.assert_array_equal(s[fast], f[fast])
    np.testing.assert_allclose(s[slow], f[slow] / 8, rtol=1e-15)
    assert np.all((s[mid] > f[mid] / 8) & (s[mid] < f[mid]))
    assert s[0] == f[0]
    assert s[-1] == pytest.approx(f[-1] / 8)


def test_learned_table_cannot_go_past_its_last_row():
    """GPT-2 has 1024 rows: position 1025 simply does not exist."""
    with pytest.raises(ValueError):
        add_learned_positions(np.zeros((5, 4)), np.zeros((4, 4)))


def test_rope_requires_even_head_dim():
    """RoPE rotates dimensions in pairs, so an odd head dimension (7) is refused."""
    with pytest.raises(ValueError):
        rope_inv_freq(7)
