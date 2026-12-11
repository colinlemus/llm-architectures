"""Chapter 11d: diffusion text generation (Google's Gemini Diffusion / "Diffusion Gemma").

Instead of left-to-right, start from a canvas of [MASK] placeholders. Each step the
model predicts every masked position at once; the sampler keeps the predictions it is
most confident about and leaves the rest masked for the next step. After `steps`
passes the whole canvas is filled, giving length/steps tokens per forward pass.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .common import require


def masked_diffusion_decode(predict: Callable[[np.ndarray], np.ndarray], length: int, steps: int, mask_id: int):
    """predict(canvas) -> probabilities (length, vocab). Returns (canvas, history, passes)."""
    require(length >= 1 and 1 <= steps <= length, "need 1 <= steps <= length")
    canvas = np.full(length, mask_id, dtype=int)
    history = [canvas.copy()]
    for step in range(steps):
        probs = np.asarray(predict(canvas.copy()), dtype=np.float64)
        require(probs.shape[0] == length, "predict must return one distribution per position")
        masked = np.where(canvas == mask_id)[0]
        target_filled = math.ceil(length * (step + 1) / steps)
        n_new = target_filled - (length - masked.size)
        conf = probs[masked].max(axis=1)
        pick = masked[np.argsort(-conf, kind="stable")[:n_new]]
        canvas[pick] = probs[pick].argmax(axis=1)
        history.append(canvas.copy())
    return canvas, history, steps
