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
* Attention residuals (Kimi K3): each layer has a learned query and attends over all
  earlier layers' outputs, taking a softmax-weighted mix as its input. Weights sum to
  1, so an early edit can come back strong high in the stack. Block version: sum
  layers within blocks first and attend over the blocks.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .common import as_array, require, softmax
from .norms import rms_norm


def plain_residual_stream(x0, layer_fns: Sequence[Callable]):
    x = as_array("x0", x0, 1)
    states = [x]
    for f in layer_fns:
        x = x + f(x)
        states.append(x)
    return states


def sinkhorn_knopp(raw, n_iters: int = 500) -> np.ndarray:
    """Turn any real matrix into a doubly stochastic one: exp(), then alternately
    normalise rows and columns."""
    raw = as_array("raw", raw, 2)
    require(raw.shape[0] == raw.shape[1], "junction must be square")
    m = np.exp(raw - raw.max())
    for _ in range(n_iters):
        m = m / m.sum(axis=1, keepdims=True)
        m = m / m.sum(axis=0, keepdims=True)
    return m


def is_doubly_stochastic(m, tol: float = 1e-6) -> bool:
    m = np.asarray(m)
    return bool(np.all(m >= -tol) and np.allclose(m.sum(0), 1, atol=tol) and np.allclose(m.sum(1), 1, atol=tol))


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
    require(prev.shape[1] == query.shape[0], "query width must match outputs")
    w = softmax(rms_norm(prev) @ query)
    return w @ prev, w


def block_attention_residual_input(prev_outputs, query, block_size: int):
    """Cheaper variant: sum outputs inside each block of layers, attend over blocks."""
    prev = as_array("prev_outputs", prev_outputs, 2)
    require(block_size >= 1, "block_size must be >= 1")
    blocks = np.stack([prev[i:i + block_size].sum(0) for i in range(0, prev.shape[0], block_size)])
    mixed, w = attention_residual_input(blocks, query)
    return mixed, w, blocks.shape[0]
