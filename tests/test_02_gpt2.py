"""Chapter 1: GPT-2's block, causal masking and the KV cache."""
import numpy as np
import pytest

from llm_arch.gpt2 import TinyGPT2


@pytest.fixture
def model():
    return TinyGPT2(vocab_size=40, d_model=32, n_heads=4, n_layers=2, max_len=32, seed=0)


def test_real_gpt2_small_parameter_count():
    """The closed-form count reproduces GPT-2 small's famous 124,439,808 parameters."""
    assert TinyGPT2.expected_num_params(50_257, 768, 12, 1024) == 124_439_808


def test_parameter_formula_matches_the_actual_arrays(model):
    assert model.num_params() == TinyGPT2.expected_num_params(40, 32, 2, 32)


def test_forward_returns_one_distribution_per_token(model):
    logits = model.forward(np.array([1, 2, 3, 4, 5]))
    assert logits.shape == (5, 40)


def test_causal_mask_future_tokens_cannot_change_the_past(model):
    """Changing token 4 must not change the logits at positions 0-3."""
    a = model.forward(np.array([1, 2, 3, 4, 5]))
    b = model.forward(np.array([1, 2, 3, 4, 39]))
    np.testing.assert_allclose(a[:4], b[:4], atol=1e-12)
    assert not np.allclose(a[4], b[4])


def test_attention_rows_sum_to_one_and_ignore_the_future(model):
    _, maps = model.forward(np.array([3, 1, 4, 1, 5, 9]), return_attention=True)
    w = maps[0]  # (heads, T, T)
    np.testing.assert_allclose(w.sum(-1), 1.0)
    assert np.all(np.triu(w[0], k=1) == 0)


def test_kv_cache_decoding_gives_identical_logits(model):
    """Feeding tokens one at a time through the cache == one full forward pass."""
    tokens = np.array([7, 3, 9, 1, 0, 22, 5])
    full = model.forward(tokens)
    cache = model.new_cache()
    for i, tok in enumerate(tokens):
        step, cache = model.forward_step(int(tok), cache)
        np.testing.assert_allclose(step, full[i], atol=1e-10)


def test_kv_cache_grows_linearly_one_token_at_a_time(model):
    """Each token adds 2 (K,V) x layers x d_model numbers. This is the cost the video measures."""
    _, cache = model.generate([1, 2, 3], n_new=5)
    assert model.cache_values(cache) == 8 * 2 * model.n_layers * model.d_model


def test_generation_is_greedy_and_deterministic(model):
    a, _ = model.generate([1, 2, 3], 4)
    b, _ = model.generate([1, 2, 3], 4)
    assert a == b and len(a) == 7


@pytest.mark.parametrize("tokens", [[], [40], [-1], list(range(33))])
def test_invalid_token_sequences_are_rejected(model, tokens):
    with pytest.raises(ValueError):
        model.forward(np.array(tokens, dtype=int))


def test_heads_must_divide_width():
    with pytest.raises(ValueError):
        TinyGPT2(d_model=30, n_heads=4)
