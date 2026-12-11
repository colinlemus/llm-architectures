"""Chapter 2: RMSNorm, QK-Norm, SwiGLU and dropping biases."""
import numpy as np
import pytest

from llm_arch.common import scaled_dot_product_attention
from llm_arch.mlp import gelu_mlp, gelu_mlp_params, swiglu_mlp, swiglu_mlp_params
from llm_arch.norms import layer_norm, qk_norm, rms_norm


def test_layernorm_centres_and_scales(g):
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
    x = g.normal(size=(3, 16))
    np.testing.assert_allclose(rms_norm(1000 * x), rms_norm(x), rtol=1e-5)  # only eps differs


def test_qk_norm_stops_a_loud_key_from_winning_every_match(g):
    """Without QK-norm, one key scaled 100x grabs ~all attention. With it, matches depend on direction."""
    q = g.normal(size=(8, 16))
    k = g.normal(size=(8, 16))
    q = q * np.sign(q @ k[3])[:, None]   # every query agrees (a little) with key 3
    k_loud = k.copy()
    k_loud[3] *= 1000
    _, w_plain = scaled_dot_product_attention(q, k_loud, k_loud)
    qn, kn = qk_norm(q, k_loud)
    _, w_norm = scaled_dot_product_attention(qn, kn, kn)
    qn0, kn0 = qk_norm(q, k)
    _, w_ref = scaled_dot_product_attention(qn0, kn0, kn0)
    assert w_plain[:, 3].mean() > 0.9          # the loud key wins almost every match
    assert w_norm[:, 3].mean() < 0.5
    np.testing.assert_allclose(w_norm, w_ref, atol=1e-6)   # loudness no longer matters


def test_qk_norm_bounds_every_logit(g):
    """After QK-norm |q.k|/sqrt(d) <= sqrt(d): no score can explode."""
    d = 16
    qn, kn = qk_norm(g.normal(size=(5, d)) * 1e3, g.normal(size=(5, d)) * 1e3)
    assert np.all(np.abs(qn @ kn.T / np.sqrt(d)) <= np.sqrt(d) + 1e-9)


def test_swiglu_with_8d_over_3_hidden_has_the_same_params_as_gelu_with_4d():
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
    assert gelu_mlp_params(768, 3072, bias=True) - gelu_mlp_params(768, 3072, bias=False) == 3072 + 768


def test_gelu_mlp_shapes(g):
    x = g.normal(size=(2, 4))
    assert gelu_mlp(x, g.normal(size=(4, 16)), g.normal(size=(16, 4))).shape == (2, 4)


def test_swiglu_rejects_mismatched_shapes(g):
    with pytest.raises(ValueError):
        swiglu_mlp(np.ones((1, 4)), np.ones((4, 6)), np.ones((4, 5)), np.ones((5, 4)))
