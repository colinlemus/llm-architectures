"""Chapters 9-10: Mixture of Experts, fine-grained + shared experts, balancing, zero experts."""
import numpy as np
import pytest

from llm_arch.moe import (expert_combinations, expert_load, make_swiglu_expert, mixtral_8x7b_param_counts,
                          moe_layer, sigmoid_bias_router, softmax_topk_router, switch_aux_loss,
                          update_balance_bias)


@pytest.fixture
def experts():
    """8 small SwiGLU experts (d_model 8, hidden 16), each with its own weights."""
    return [make_swiglu_expert(8, 16, seed=i) for i in range(8)]


def test_mixtral_router_picks_two_of_eight_and_weights_sum_to_one(g):
    """Mixtral's router picks the 2 experts with the LARGEST logits for each token (two different ones),
    and their mixing weights sum to 1. Its full router probabilities form one distribution per token."""
    x, W = g.normal(size=(10, 8)), g.normal(size=(8, 8))
    idx, w, probs = softmax_topk_router(x, W, k=2)
    assert idx.shape == (10, 2) and np.all(idx[:, 0] != idx[:, 1])
    np.testing.assert_allclose(w.sum(1), 1)
    logits = x @ W
    for t in range(10):
        assert logits[t, idx[t]].min() >= np.delete(logits[t], idx[t]).max()
    np.testing.assert_allclose(probs.sum(1), 1)


def test_moe_output_is_the_weighted_sum_of_chosen_experts(g, experts):
    """A token's output is w1 * expert_a(x) + w2 * expert_b(x), and only those 2 of the 8 experts run."""
    x = g.normal(size=(4, 8))
    idx, w, _ = softmax_topk_router(x, g.normal(size=(8, 8)), k=2)
    out, stats = moe_layer(x, experts, idx, w)
    t = 2
    manual = w[t, 0] * experts[idx[t, 0]](x[t:t + 1])[0] + w[t, 1] * experts[idx[t, 1]](x[t:t + 1])[0]
    np.testing.assert_allclose(out[t], manual)
    assert np.all(stats["real_expert_calls"] == 2)  # the other six never see the token


def test_one_expert_with_k1_is_just_a_dense_mlp(g):
    """MoE with a single expert, always chosen with weight 1, is the ordinary dense MLP."""
    e =make_swiglu_expert(8, 16, seed=0)
    x = g.normal(size=(3, 8))
    out, _ = moe_layer(x, [e], np.zeros((3, 1), int), np.ones((3, 1)))
    np.testing.assert_allclose(out, e(x))


def test_mixtral_total_vs_active_parameters():
    """Memory pays for 46.7B, each token computes with only 12.9B."""
    p = mixtral_8x7b_param_counts()
    assert p["total"] / 1e9 == pytest.approx(46.7, abs=0.1)
    assert p["active"] / 1e9 == pytest.approx(12.9, abs=0.1)


def test_fine_grained_experts_give_vastly_more_combinations():
    """Same compute: 2 of 8 big experts (28 combos) vs 16 of 64 eighth-size ones (16 x E/8 = 2 x E),
    about 4.9 x 10^14 combinations."""
    assert expert_combinations(8, 2) == 28
    assert expert_combinations(64, 16) > 4e14


def test_shared_expert_sees_every_token(g, experts):
    """A shared expert adds shared(x) to every token's output on top of the routed experts: 3 expert calls each."""
    shared =make_swiglu_expert(8, 16, seed=99)
    x = g.normal(size=(5, 8))
    idx, w, _ = softmax_topk_router(x, g.normal(size=(8, 8)), k=2)
    with_shared, stats = moe_layer(x, experts, idx, w, shared_experts=[shared])
    without, _ = moe_layer(x, experts, idx, w)
    np.testing.assert_allclose(with_shared - without, shared(x))
    assert np.all(stats["real_expert_calls"] == 3)


def test_aux_loss_is_one_when_balanced_and_large_when_collapsed():
    """Switch's balance loss N * sum(f_i P_i) is 1.0 for an even spread and N (=4) when one expert takes
    every token (top-1) with all the router probability."""
    n = 4
    probs = np.full((8, n), 1 / n)
    balanced = np.arange(8).reshape(8, 1) % n
    collapsed = np.zeros((8, 1), int)
    assert switch_aux_loss(probs, balanced, n) == pytest.approx(1.0)
    collapsed_probs = np.tile([1.0, 0, 0, 0], (8, 1))
    assert switch_aux_loss(collapsed_probs, collapsed, n) == pytest.approx(n)


def test_bias_changes_who_is_picked_but_never_how_much_they_count(g):
    """DeepSeek V3's balance bias decides WHO is picked: -10 pushes the favourite out, +10 pulls an outsider
    in. The mixing weights still come from the affinities alone: even the expert that only got in thanks
    to its +10 bias counts with its own score, not its score + 10."""
    x, W = g.normal(size=(6, 8)), g.normal(size=(8, 8))
    idx0, _, s = sigmoid_bias_router(x, W, k=2)
    favourite = idx0[0, 0]
    outsider = [e for e in range(8) if e not in idx0[0]][0]
    for expert, nudge in ((favourite, -10.0), (outsider, +10.0)):
        bias = np.zeros(8)
        bias[expert] = nudge
        idx1, w1, _ = sigmoid_bias_router(x, W, k=2, bias=bias)
        assert (expert in idx1[0]) == (nudge > 0)
        chosen = np.take_along_axis(s, idx1, 1)
        np.testing.assert_allclose(w1, chosen / chosen.sum(1, keepdims=True))  # weights from scores only


def test_aux_loss_free_balancing_evens_out_a_lopsided_router(g):
    """DeepSeek V3's nudge: overloaded experts' bias goes down, idle ones' goes up,
    until the router's built-in favouritism is cancelled out."""
    n, k, d = 8, 2, 8
    W = np.vstack([0.5 * g.normal(size=(d, n)), np.zeros((1, n))])
    W[-1, :2] = 2.0                               # a constant feature makes experts 0 and 1 favourites

    def load_with(bias, n_tokens=256):
        x = np.hstack([g.normal(size=(n_tokens, d)), np.ones((n_tokens, 1))])
        idx, _, _ = sigmoid_bias_router(x, W, k, bias=bias)
        return expert_load(idx, n)

    def imbalance(load):
        return load.max() / load.mean()

    bias = np.zeros(n)
    before = imbalance(load_with(bias, 4096))
    for step in range(400):
        gamma = 0.01 if step < 300 else 0.002     # big nudges first, then fine ones
        bias = update_balance_bias(bias, load_with(bias), gamma=gamma)
    after = imbalance(load_with(bias, 4096))      # big sample so noise does not hide the result
    assert before > 2.0 and after < 1.3
    assert bias[:2].mean() < bias[2:].mean()      # the favourites were nudged down


def test_zero_experts_return_the_token_and_cost_no_math(g, experts):
    """LongCat: ids >= n_real are zero experts. An easy token sent there uses less compute."""
    x = g.normal(size=(2, 8))
    idx = np.array([[0, 8], [8, 9]])               # token 1 picked two zero experts
    w = np.array([[0.5, 0.5], [0.7, 0.3]])
    out, stats = moe_layer(x, experts, idx, w, n_zero_experts=2)
    np.testing.assert_allclose(out[1], x[1])       # handed back unchanged (0.7 + 0.3 = 1)
    assert list(stats["real_expert_calls"]) == [1, 0]


@pytest.mark.parametrize("bad_id", [8, -1])
def test_expert_index_out_of_range_is_rejected(g, experts, bad_id):
    """Only ids 0..7 name an expert here: 8 does not exist, and -1 would silently run the last expert."""
    with pytest.raises(ValueError):
        moe_layer(g.normal(size=(1, 8)), experts, np.array([[bad_id]]), np.array([[1.0]]))
