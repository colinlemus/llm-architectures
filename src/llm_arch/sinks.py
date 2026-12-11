"""Chapter 6: sliding windows and attention sinks.

Softmax weights always add up to 1, so a head with nothing useful to read must still
put its attention SOMEWHERE. Trained models dump it on the first token: an
"attention sink". Slide a window past that first token and the dump site vanishes,
outputs go haywire. Three fixes:

1. StreamingLLM (2023): never evict the first few tokens; keep them beside the window.
2. Learned sink (GPT-OSS, Xiaomi MiMo): an extra softmax slot that belongs to no token
   (an "empty chair"). Leftover attention flows there and contributes nothing.
3. Gated attention (Qwen; NeurIPS 2025 best paper; Qwen 3.5, Kimi K3): a sigmoid gate
   per head output, computed from the token, can turn a head down to silence, so the
   head never needs a sink.
"""
from __future__ import annotations

import numpy as np

from .common import as_array, causal_mask, require, sigmoid, softmax


def streaming_llm_mask(t: int, window: int, n_sink: int = 4) -> np.ndarray:
    require(window >= 1 and n_sink >= 0, "window must be >= 1 and n_sink >= 0")
    i, j = np.indices((t, t))
    return causal_mask(t) & ((i - j < window) | (j < n_sink))


def attention_with_learned_sink(q, k, v, mask, sink_logit: float):
    """Softmax over [real scores..., sink_logit]; the sink column is then dropped.

    Returns (output, weights over real tokens, share that went to the sink per query).
    """
    q, k, v = as_array("q", q, 2), as_array("k", k, 2), as_array("v", v, 2)
    scores = q @ k.T / np.sqrt(q.shape[1])
    scores = np.where(mask, scores, -np.inf)
    sink = np.full((scores.shape[0], 1), float(sink_logit))
    w = softmax(np.concatenate([scores, sink], axis=1))
    real, sink_share = w[:, :-1], w[:, -1]
    return real @ v, real, sink_share


def gated_attention(head_outputs, x, W_gate):
    """Elementwise sigmoid gate on each head's output, computed from the token itself.

    head_outputs: (H, T, hd)   x: (T, d)   W_gate: (d, H*hd)
    """
    head_outputs, x = as_array("head_outputs", head_outputs, 3), as_array("x", x, 2)
    h, t, hd = head_outputs.shape
    require(W_gate.shape == (x.shape[1], h * hd), f"W_gate must be ({x.shape[1]}, {h * hd})")
    gate = sigmoid(x @ W_gate).reshape(t, h, hd).transpose(1, 0, 2)
    return head_outputs * gate, gate
