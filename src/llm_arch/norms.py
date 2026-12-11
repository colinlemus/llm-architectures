"""Chapter 2b: norms keep every half-block reading numbers in a steady range.

* LayerNorm (GPT-2): subtract the mean, divide by the std, then scale + shift.
* RMSNorm (Llama onward): skip the centering, only rescale by the root-mean-square.
  Cheaper, and works just as well.
* QK-Norm: RMSNorm applied to each query and key head before scoring, so one "loud"
  key cannot win every match and blow up the softmax during training.
Both sit in front of attention and in front of the MLP ("pre-norm").

eps keeps a constant (or all-zero) row from dividing by zero, so it must be > 0.
These are the plain textbook formulas: entries beyond ~1e154 overflow when squared,
far outside anything a real hidden state holds.
"""
from __future__ import annotations

import numpy as np

from .common import as_array, require


def layer_norm(x, gamma=None, beta=None, eps: float = 1e-5):
    x = as_array("x", x)
    require(eps > 0, f"eps must be > 0 (it guards the division for constant rows), got {eps}")
    y = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + eps)
    if gamma is not None:
        y = y * gamma
    if beta is not None:
        y = y + beta
    return y


def rms_norm(x, gamma=None, eps: float = 1e-6):
    x = as_array("x", x)
    require(eps > 0, f"eps must be > 0 (it guards the division for all-zero rows), got {eps}")
    y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return y * gamma if gamma is not None else y


def qk_norm(q, k, q_gamma=None, k_gamma=None, eps: float = 1e-6):
    """RMS-normalise every query and key vector over its head dimension."""
    q, k = as_array("q", q), as_array("k", k)
    require(q.shape[-1] == k.shape[-1], "q and k must share the head dim")
    return rms_norm(q, q_gamma, eps), rms_norm(k, k_gamma, eps)
