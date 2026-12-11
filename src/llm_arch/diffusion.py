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

from .common import as_array, require, require_int


def masked_diffusion_decode(predict: Callable[[np.ndarray], np.ndarray], length: int, steps: int, mask_id: int):
    """predict(canvas) -> probabilities (length, vocab). Returns (canvas, history, passes).

    The sampler never writes mask_id itself: a slot "filled" with [MASK] would look
    unfilled, break the schedule, and leave masks in the finished text.
    """
    length, steps, mask_id = require_int("length", length, 1), require_int("steps", steps, 1), require_int("mask_id", mask_id)
    require(steps <= length, "need 1 <= steps <= length")
    canvas = np.full(length, mask_id, dtype=int)
    history = [canvas.copy()]
    for step in range(steps):
        probs = as_array("probs", predict(canvas.copy()), 2)
        require(probs.shape[0] == length, "predict must return one distribution per position")
        if 0 <= mask_id < probs.shape[1]:
            require(probs.shape[1] > 1, "the vocabulary needs at least one token besides mask_id")
            probs = probs.copy()
            probs[:, mask_id] = -np.inf                      # never pick the mask token
        masked = np.where(canvas == mask_id)[0]
        target_filled = math.ceil(length * (step + 1) / steps)
        n_new = target_filled - (length - masked.size)
        conf = probs[masked].max(axis=1)
        pick = masked[np.argsort(-conf, kind="stable")[:n_new]]
        canvas[pick] = probs[pick].argmax(axis=1)
        history.append(canvas.copy())
    return canvas, history, steps
