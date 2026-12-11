"""Chapter 2: learned positions, RoPE, Llama 3.1 scaling, NoPE."""
import numpy as np
import pytest

from llm_arch.common import scaled_dot_product_attention
from llm_arch.positions import add_learned_positions, apply_rope, llama3_scale_inv_freq, rope_inv_freq


def test_attention_without_positions_is_order_blind(g):
    """Shuffle the tokens and the outputs are just shuffled the same way (no mask, no positions)."""
    x = g.normal(size=(6, 8))
    perm = g.permutation(6)
    out, _ = scaled_dot_product_attention(x, x, x)
    out_p, _ = scaled_dot_product_attention(x[perm], x[perm], x[perm])
    np.testing.assert_allclose(out_p, out[perm], atol=1e-12)


def test_rope_breaks_order_blindness(g):
    x = g.normal(size=(6, 8))
    pos = np.arange(6)
    perm = g.permutation(6)
    q = apply_rope(x, pos)
    out, _ = scaled_dot_product_attention(q, q, x)
    qp = apply_rope(x[perm], pos)
    out_p, _ = scaled_dot_product_attention(qp, qp, x[perm])
    assert not np.allclose(out_p, out[perm])


def test_rope_is_a_rotation_so_lengths_are_preserved(g):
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
    f = rope_inv_freq(128)
    assert f[0] == 1.0 and np.all(np.diff(f) < 0)


def test_llama31_scaling_slows_only_the_slow_hands():
    """Fast (local) frequencies untouched, slowest divided by 8 so 131k tokens stay in range."""
    f = rope_inv_freq(128, base=500_000.0)
    s = llama3_scale_inv_freq(f, factor=8)
    assert s[0] == f[0]
    assert s[-1] == pytest.approx(f[-1] / 8)
    assert np.all(s <= f + 1e-18)


def test_learned_table_cannot_go_past_its_last_row():
    """GPT-2 has 1024 rows: position 1025 simply does not exist."""
    with pytest.raises(ValueError):
        add_learned_positions(np.zeros((5, 4)), np.zeros((4, 4)))


def test_rope_requires_even_head_dim():
    with pytest.raises(ValueError):
        rope_inv_freq(7)
