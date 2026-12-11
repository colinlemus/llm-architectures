"""Chapter 2: RMSNorm, QK-Norm, SwiGLU and dropping biases."""
import numpy as np
import pytest

from llm_arch.common import scaled_dot_product_attention
from llm_arch.mlp import gelu_mlp, gelu_mlp_params, swiglu_mlp, swiglu_mlp_params
from llm_arch.norms import layer_norm, qk_norm, rms_norm


def test_layernorm_centres_and_scales(g):
    """LayerNorm output has mean 0 and std 1 per row (std only to 1e-4, because eps=1e-5 sits under the sqrt)."""
    y = layer_norm(g.normal(3, 5, size=(4, 64)))
    np.testing.assert_allclose(y.mean(-1), 0, atol=1e-12)
    np.testing.assert_allclose(y.std(-1), 1, atol=1e-4)


def test_rmsnorm_only_rescales(g):
    """RMSNorm makes the root-mean-square 1 but does NOT remove the mean."""
    x = g.normal(3, 1, size=(4, 64))
    y = rms_norm(x)
    np.testing.assert_allclose(np.sqrt((y ** 2).mean(-1)), 1, atol=1e-6)
    assert np.all(y.mean(-1) > 0.5)


def test_rmsnorm_ignores_overall_volume(g):
    """Scaling a vector 1000x does not change its RMSNorm (up to the tiny eps)."""
    x = g.normal(size=(3, 16))
    np.testing.assert_allclose(rms_norm(1000 * x), rms_norm(x), rtol=1e-5)  # only eps differs


def test_qk_norm_stops_a_loud_key_from_winning_every_match(g):
    """Without QK-norm, one key scaled 1000x grabs ~all attention. With it, matches depend on direction."""
    q = g.normal(size=(8, 16))
    k = g.normal(size=(8, 16))
    # Every query agrees with key 3 by at least a small margin. With the sign flip alone, a query that is
    # almost orthogonal to key 3 lets the other keys compete even against the loud one (5 seeds in 1000).
    q = q * np.sign(q @ k[3])[:, None] + 0.1 * k[3] / np.linalg.norm(k[3])
    k_loud = k.copy()
    k_loud[3] *= 1000
    _, w_plain = scaled_dot_product_attention(q, k_loud, k_loud)
    qn, kn = qk_norm(q, k_loud)
    _, w_norm = scaled_dot_product_attention(qn, kn, kn)
    qn0, kn0 = qk_norm(q, k)
    _, w_ref = scaled_dot_product_attention(qn0, kn0, kn0)
    assert w_plain[:, 3].min() > 0.99          # the loud key wins every match
    assert w_norm[:, 3].mean() < 0.5
    # Loudness no longer matters. Only eps=1e-6 under the square root tells the two key-3 versions apart,
    # which moves the weights by ~1e-6, hence atol 1e-5.
    np.testing.assert_allclose(w_norm, w_ref, atol=1e-5)


def test_qk_norm_bounds_every_logit(g):
    """After QK-norm |q.k|/sqrt(d) <= sqrt(d): no score can explode."""
    d = 16
    qn, kn = qk_norm(g.normal(size=(5, d)) * 1e3, g.normal(size=(5, d)) * 1e3)
    assert np.all(np.abs(qn @ kn.T / np.sqrt(d)) <= np.sqrt(d) + 1e-9)


def test_swiglu_with_8d_over_3_hidden_has_the_same_params_as_gelu_with_4d():
    """3 matrices of width 8d/3 hold as many weights as 2 matrices of width 4d (biases dropped)."""
    d = 3072
    assert swiglu_mlp_params(d, 8 * d // 3) == gelu_mlp_params(d, 4 * d, bias=False)


def test_swiglu_gate_can_switch_a_feature_off(g):
    """A strongly negative gate pre-activation multiplies that feature by ~0."""
    d, h = 4, 6
    x = np.ones((1, d))
    W_up = np.ones((d, h))
    W_gate = np.full((d, h), 5.0)
    W_gate[:, 0] = -50.0                   # this token switches hidden feature 0 off
    W_down = np.zeros((h, d))
    W_down[0, 0] = 1.0                     # output 0 reads only hidden feature 0
    W_down[1, 1] = 1.0                     # output 1 reads only hidden feature 1
    out = swiglu_mlp(x, W_gate, W_up, W_down)
    assert abs(out[0, 0]) < 1e-30
    assert out[0, 1] > 1.0


def test_dropping_biases_saves_parameters():
    """GPT-2 small's MLP has one bias per hidden unit and per output: 3072 + 768 numbers that modern models drop."""
    assert gelu_mlp_params(768, 3072, bias=True) - gelu_mlp_params(768, 3072, bias=False) == 3072 + 768


def test_gelu_mlp_is_up_then_gelu_then_down_with_both_biases(g):
    """GPT-2's MLP: GELU(x W_up + b_up) W_down + b_down, with GPT-2's tanh GELU written out here."""
    x = g.normal(size=(2, 4))
    W_up, W_down, b_up, b_down = g.normal(size=(4, 16)), g.normal(size=(16, 4)), g.normal(size=16), g.normal(size=4)
    h = x @ W_up + b_up
    gelu_h = 0.5 * h * (1 + np.tanh(np.sqrt(2 / np.pi) * (h + 0.044715 * h ** 3)))
    out = gelu_mlp(x, W_up, W_down, b_up, b_down)
    assert out.shape == (2, 4)
    np.testing.assert_allclose(out, gelu_h @ W_down + b_down, rtol=1e-12, atol=1e-12)


def test_swiglu_rejects_mismatched_shapes(g):
    """Gate and up projections of different widths (6 vs 5) cannot be multiplied element-wise: refused."""
    with pytest.raises(ValueError):
        swiglu_mlp(np.ones((1, 4)), np.ones((4, 6)), np.ones((4, 5)), np.ones((5, 4)))
