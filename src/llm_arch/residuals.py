"""Chapter 11a: rewiring the residual stream.

Plain stream (GPT-2 to today): x_{l+1} = x_l + f_l(x_l). Every edit is added with
weight exactly 1, so the stream keeps growing and any one layer's edit becomes a thin
sliver that later layers cannot turn back up.

* Hyper-connections: keep n lanes (copies) of the stream. Before a layer, a learned mix
  reads the lanes into one input; after it, the edit is written back into each lane by
  a different amount; between layers an (n x n) "junction" lets lanes trade content.
  Unconstrained junctions can amplify, and over dozens of layers the signal explodes.
* mHC (manifold-constrained HC, DeepSeek V4): force each junction to be doubly
  stochastic (non-negative, every row and column sums to 1) via Sinkhorn-Knopp.
  Such a matrix can only shuffle and average lanes, never amplify (spectral norm 1).
  Sinkhorn is iterative, so in practice "doubly stochastic" means "to within a
  tolerance" (1e-12 here); real models run a fixed ~20 rounds and accept the rest.
* Attention residuals (Kimi K3): each layer has a learned query and attends over all
  earlier layers' outputs, taking a softmax-weighted mix as its input. Weights sum to
  1, so an early edit can come back strong high in the stack. Block version: sum
  layers within blocks first and attend over the blocks.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .common import as_array, require, require_int, softmax
from .norms import rms_norm


def plain_residual_stream(x0, layer_fns: Sequence[Callable]):
    x = as_array("x0", x0, 1)
    states = [x]
    for f in layer_fns:
        x = x + f(x)
        states.append(x)
    return states


def _logsumexp(a, axis):
    m = a.max(axis=axis, keepdims=True)
    return m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))


def sinkhorn_knopp(raw, n_iters: int | None = None, tol: float = 1e-12, max_rounds: int = 500,
                   max_newton_steps: int = 100) -> np.ndarray:
    """Turn a real (n x n) matrix of logits into a doubly stochastic one: exp(), then
    alternately divide every row and every column by its sum.

    Everything runs on log m (dividing by a sum = subtracting its logsumexp), so logits
    that differ by thousands cannot underflow a row to 0 and turn the result into NaN.

    n_iters given: run exactly that many rounds (0 = just exponentiate). This is the
      textbook procedure, step by step; it may stop short of doubly stochastic.
    n_iters None (default): iterate until every row and column sums to 1 within `tol`.
      Alternating rounds crawl when the answer has near-zero entries (widely spread
      logits), so after `max_rounds` the same equations are finished with Newton's
      method; a ValueError is raised if even that does not reach `tol`.
    """
    raw = as_array("raw", raw, 2)
    require(raw.shape[0] == raw.shape[1], "junction must be square")
    log_m = raw - raw.max()                                 # log of the exp() step, largest entry 1
    require(np.all(np.isfinite(log_m)), "logits are too spread out to exponentiate in float64")
    if n_iters is not None:
        for _ in range(require_int("n_iters", n_iters, 0)):
            log_m = log_m - _logsumexp(log_m, axis=1)       # rows sum to 1
            log_m = log_m - _logsumexp(log_m, axis=0)       # columns sum to 1
        return np.exp(log_m)

    def worst_row_error(lm):                                # columns are exact after each round
        return float(np.abs(np.expm1(_logsumexp(lm, axis=1))).max())

    for _ in range(max_rounds):
        log_m = log_m - _logsumexp(log_m, axis=1)
        log_m = log_m - _logsumexp(log_m, axis=0)
        if worst_row_error(log_m) <= tol:
            return np.exp(log_m)
    return np.exp(_sinkhorn_newton(raw - raw.max(), log_m, tol, max_newton_steps))


def _sinkhorn_newton(log_start, log_m, tol, max_steps):
    """Finish Sinkhorn with Newton's method. The answer is exp(log_start + a_i + b_j) for
    row scales a and column scales b. For given a, the column scales that make every
    column sum to 1 are known exactly, so only a is unknown, and the equations are
    g_i(a) = log(row sum i) = 0. Their Jacobian is a graph Laplacian
    (J = D - W, W_ik = sum_j P_ij M_kj, P = M with rows normalised), built from W so no
    precision is lost to cancellation when M is nearly a permutation."""
    a = (log_m - log_start)[:, 0]                           # current row scales (up to a constant)

    def balanced(a):
        lm = log_start + a[:, None]
        lm = lm - _logsumexp(lm, axis=0)                    # columns exactly 1
        return lm, _logsumexp(lm, axis=1)[:, 0]             # and the log row sums

    lm, g = balanced(a)
    for _ in range(max_steps):
        if np.abs(np.expm1(g)).max() <= tol:
            return lm
        log_p = lm - g[:, None]
        W = np.exp(_logsumexp(log_p[:, None, :] + lm[None, :, :], axis=2)[:, :, 0])
        np.fill_diagonal(W, 0.0)
        J = np.diag(W.sum(axis=1)) - W
        step = np.linalg.lstsq(J, -g, rcond=None)[0]
        t = 1.0                                             # halve the step until it helps
        while True:
            lm_new, g_new = balanced(a + t * step)
            if np.abs(g_new).max() < np.abs(g).max() or t < 1e-8:
                break
            t /= 2
        a, lm, g = a + t * step, lm_new, g_new
    require(np.abs(np.expm1(g)).max() <= tol,
            f"Sinkhorn-Knopp did not reach tol={tol}: the logits are too spread out (range {np.ptp(log_start):.3g})")
    return lm


def is_doubly_stochastic(m, tol: float = 1e-6) -> bool:
    """Non-negative, and every row and column sums to 1 within tol (absolute)."""
    m = np.asarray(m)
    return bool(np.all(m >= -tol) and np.all(np.abs(m.sum(0) - 1) <= tol) and np.all(np.abs(m.sum(1) - 1) <= tol))


def hyper_connection_layer(H, layer_fn: Callable, pre, post, junction):
    """One layer on an n-lane stream H (n, d): read -> layer -> write back + mix lanes."""
    H = as_array("H", H, 2)
    n = H.shape[0]
    pre, post, junction = np.asarray(pre), np.asarray(post), np.asarray(junction)
    require(pre.shape == (n,) and post.shape == (n,) and junction.shape == (n, n), "lane shapes mismatch")
    edit = layer_fn(pre @ H)
    return junction @ H + np.outer(post, edit)


def propagate_through_junctions(H0, junctions: Sequence[np.ndarray]) -> list[float]:
    """Signal size (Frobenius norm) as the lanes pass through a stack of junctions."""
    H = as_array("H0", H0, 2)
    norms = [float(np.linalg.norm(H))]
    for J in junctions:
        H = J @ H
        norms.append(float(np.linalg.norm(H)))
    return norms


def attention_residual_input(prev_outputs, query):
    """Kimi attention residuals: softmax(query . RMSNorm(v_i)) over earlier outputs v_i.

    prev_outputs: (L, d) (embedding first, then each earlier layer's output)
    Returns (mixed input (d,), weights (L,)).
    """
    prev = as_array("prev_outputs", prev_outputs, 2)
    query = as_array("query", query, 1)
    require(prev.shape[0] >= 1, "need at least one earlier output (the embedding comes first)")
    require(prev.shape[1] == query.shape[0], "query width must match outputs")
    w = softmax(rms_norm(prev) @ query)
    return w @ prev, w


def block_attention_residual_input(prev_outputs, query, block_size: int):
    """Cheaper variant: sum outputs inside each block of layers, attend over blocks."""
    prev = as_array("prev_outputs", prev_outputs, 2)
    block_size = require_int("block_size", block_size, 1)
    require(prev.shape[0] >= 1, "need at least one earlier output (the embedding comes first)")
    blocks = np.stack([prev[i:i + block_size].sum(0) for i in range(0, prev.shape[0], block_size)])
    mixed, w = attention_residual_input(blocks, query)
    return mixed, w, blocks.shape[0]
