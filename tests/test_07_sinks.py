"""Chapter 6: sliding windows, attention sinks and their three fixes."""
import numpy as np
import pytest

from llm_arch.attention import sliding_window_mask
from llm_arch.common import causal_mask, scaled_dot_product_attention
from llm_arch.sinks import attention_with_learned_sink, gated_attention, streaming_llm_mask


def test_softmax_must_spend_all_of_its_attention(g):
    """The root of the sink problem: weights add up to 1 even when nothing is relevant."""
    q, k = g.normal(size=(6, 4)) * 1e-6, g.normal(size=(6, 4))
    _, w = scaled_dot_product_attention(q, k, k, causal_mask(6))
    np.testing.assert_allclose(w.sum(1), 1.0)


def test_streaming_llm_keeps_the_first_tokens_forever():
    """Late tokens read the sink tokens plus the recent window (at most n_sink + window keys), but the sinks
    are still causal: early tokens never read sink tokens that come after them."""
    m = streaming_llm_mask(20, window=4, n_sink=2)
    assert m[19, 0] and m[19, 1] and not m[19, 2] and m[19, 16]
    assert m.sum(1).max() == 6
    m4 = streaming_llm_mask(20, window=4, n_sink=4)
    assert np.all(m4 <= causal_mask(20))
    assert list(np.where(m4[1])[0]) == [0, 1]


def test_streaming_llm_without_sinks_is_a_sliding_window():
    """With n_sink=0 nothing is kept from the start: the mask is exactly the sliding window."""
    np.testing.assert_array_equal(streaming_llm_mask(12, 3, n_sink=0), sliding_window_mask(12, 3))


def test_learned_sink_soaks_up_leftover_attention(g):
    """With the 'empty chair' the real weights can add to less than 1."""
    q, k, v = g.normal(size=(5, 4)), g.normal(size=(5, 4)), g.normal(size=(5, 3))
    _, w, sink = attention_with_learned_sink(q, k, v, causal_mask(5), sink_logit=2.0)
    np.testing.assert_allclose(w.sum(1) + sink, 1.0)
    assert np.all(sink > 0)


def test_a_very_low_sink_is_ordinary_attention(g):
    """A sink logit of -1e9 gets no weight, so attention with a learned sink falls back to plain attention."""
    q, k, v = g.normal(size=(5, 4)), g.normal(size=(5, 4)), g.normal(size=(5, 3))
    out, _, _ = attention_with_learned_sink(q, k, v, causal_mask(5), sink_logit=-1e9)
    ref, _ = scaled_dot_product_attention(q, k, v, causal_mask(5))
    np.testing.assert_allclose(out, ref, atol=1e-12)


def test_a_head_can_say_nothing_with_a_high_sink(g):
    """A sink logit of 50 takes essentially all the weight, so the head's output is ~0: it can stay silent."""
    q, k, v = g.normal(size=(5, 4)), g.normal(size=(5, 4)), g.normal(size=(5, 3))
    out, _, _ = attention_with_learned_sink(q, k, v, causal_mask(5), sink_logit=50.0)
    assert np.abs(out).max() < 1e-15


def test_gated_attention_can_silence_or_pass_a_head(g):
    """A gate pre-activation of -20 per input closes a head (output ~0); +20 opens it (output unchanged)."""
    heads = g.normal(size=(2, 3, 4))
    x = np.ones((3, 5))
    W = np.zeros((5, 8))
    W[:, :4] = -20.0   # head 0 gate closed
    W[:, 4:] = 20.0    # head 1 gate open
    out, gate = gated_attention(heads, x, W)
    assert np.abs(out[0]).max() < 1e-30
    np.testing.assert_allclose(out[1], heads[1], rtol=1e-12)


def test_gated_attention_validates_gate_shape(g):
    """2 heads of width 4 need an 8-wide gate projection; a 7-wide one is refused."""
    with pytest.raises(ValueError):
        gated_attention(g.normal(size=(2, 3, 4)), np.ones((3, 5)), np.zeros((5, 7)))
