"""Chapter 11: plain residual stream, hyper-connections, mHC, attention residuals."""
import numpy as np
import pytest

from llm_arch.residuals import (attention_residual_input, block_attention_residual_input, hyper_connection_layer,
                                is_doubly_stochastic, plain_residual_stream, propagate_through_junctions,
                                sinkhorn_knopp)


def test_plain_stream_keeps_growing_so_each_edit_becomes_a_sliver(g):
    """64 unit-size edits: the stream ends up ~8x (sqrt 64) bigger than any single edit."""
    edits = [g.normal(size=32) for _ in range(64)]
    edits = [e / np.linalg.norm(e) for e in edits]
    states = plain_residual_stream(np.zeros(32), [lambda x, e=e: e for e in edits])
    assert np.linalg.norm(states[-1]) > 5 * np.linalg.norm(edits[0])


def test_sinkhorn_makes_a_doubly_stochastic_junction(g):
    """Sinkhorn-Knopp turns any square matrix of logits into one with non-negative entries whose rows and
    columns each sum to 1."""
    J = sinkhorn_knopp(g.normal(size=(4, 4)) * 3)
    assert is_doubly_stochastic(J)


def test_doubly_stochastic_junctions_never_amplify(g):
    """A doubly stochastic junction has spectral norm 1: it can shuffle and average lanes, never enlarge them."""
    J = sinkhorn_knopp(g.normal(size=(4, 4)))
    assert np.linalg.norm(J, 2) <= 1 + 1e-9


def test_unconstrained_junctions_explode_but_mhc_stays_stable(g):
    """The video: plain hyper-connections grew the signal ~3000x in DeepSeek's 27B test.
    mHC's rule (rows and columns sum to 1, nothing negative) keeps it at its size."""
    n, depth = 4, 64
    raws = [np.log(np.eye(n) + np.abs(g.normal(0, 0.05, (n, n)))) for _ in range(depth)]
    H0 = g.normal(size=(n, 16))
    free = propagate_through_junctions(H0, [np.exp(r) for r in raws])
    mhc = propagate_through_junctions(H0, [sinkhorn_knopp(r) for r in raws])
    assert free[-1] / free[0] > 1000
    assert max(mhc) <= mhc[0] + 1e-9


def test_hyper_connection_layer_reads_mixes_and_writes(g):
    """Read the lanes with `pre` (here their mean), run the layer, write its edit into each lane scaled by
    `post`: lane 0 (post 1) gets the whole edit, lane 1 (post 0) none of it. The general formula, with a
    random junction, is pinned in test_17_reference_values.py."""
    n, d = 4, 6
    H = g.normal(size=(n, d))
    pre, post = np.full(n, 1 / n), np.array([1.0, 0.0, 0.5, 0.0])
    out = hyper_connection_layer(H, lambda v: 2 * v, pre, post, np.eye(n))
    edit = 2 * H.mean(0)
    np.testing.assert_allclose(out[0], H[0] + edit)
    np.testing.assert_allclose(out[1], H[1])          # lane 1 receives none of this edit


def test_attention_residual_weights_are_shares_that_sum_to_one(g):
    """The weights over earlier layers' outputs are a softmax: all positive, summing to 1."""
    prev = g.normal(size=(6, 8))
    _, w = attention_residual_input(prev, g.normal(size=8))
    assert w.sum() == pytest.approx(1.0) and np.all(w > 0)


def test_a_layer_can_reach_back_and_pick_an_early_layer(g):
    """Query aligned with layer 1's output -> layer 1 dominates the input, however deep we are."""
    prev = g.normal(size=(20, 16))
    from llm_arch.norms import rms_norm
    query = 5 * rms_norm(prev[1])
    mixed, w = attention_residual_input(prev, query)
    assert np.argmax(w) == 1 and w[1] > 0.9


def test_attention_residual_input_stays_bounded_unlike_the_plain_sum(g):
    """A weighted average of 64 outputs is never longer than the longest one, while their plain sum is."""
    prev = g.normal(size=(64, 16))
    mixed, _ = attention_residual_input(prev, g.normal(size=16))
    assert np.linalg.norm(mixed) <= np.linalg.norm(prev, axis=1).max() + 1e-9
    assert np.linalg.norm(prev.sum(0)) > np.linalg.norm(mixed)


def test_block_attention_residuals_attend_over_fewer_items(g):
    """32 earlier layers in blocks of 8: the layer attends over just 4 block summaries."""
    prev = g.normal(size=(32, 8))
    _, w, n_blocks = block_attention_residual_input(prev, g.normal(size=8), block_size=8)
    assert n_blocks == 4 and w.shape == (4,)


def test_junction_must_be_square():
    """A junction maps n lanes to n lanes, so a 3 x 4 matrix is refused."""
    with pytest.raises(ValueError):
        sinkhorn_knopp(np.ones((3, 4)))
