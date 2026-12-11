"""Chapter 11c: multi-token prediction (DeepSeek V3: 1 extra layer, StepFun Step 5: 3).

Decoding is memory-bound: each pass mostly waits on reading weights, so checking a few
extra tokens in the same pass is nearly free. Small extra layers DRAFT the next few
tokens; the main model VERIFIES them all in one pass, keeps the longest correct prefix,
and adds its own token at the first mismatch (or a bonus token if all were right).
Output is identical to normal greedy decoding, just in fewer passes.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .common import as_array, require
from .norms import rms_norm


def mtp_draft_logits(h_last, next_token_embedding, W_proj, W_out):
    """DeepSeek V3 MTP module (one depth): combine the main model's final hidden state
    with the embedding of the token it just wrote, project, and predict one more token."""
    h = np.concatenate([rms_norm(as_array("h_last", h_last, 1)),
                        rms_norm(as_array("next_token_embedding", next_token_embedding, 1))])
    require(W_proj.shape[0] == h.shape[0], "W_proj must take [h ; emb]")
    return (h @ W_proj) @ W_out


def verify_drafts(drafts: Sequence[int], target_predictions: Sequence[int]) -> list[int]:
    """target_predictions[i] = what the main model writes after context + drafts[:i].
    It has len(drafts) + 1 entries (all computed in ONE parallel pass)."""
    require(len(target_predictions) == len(drafts) + 1, "need one more target prediction than drafts")
    accepted = []
    for d, t in zip(drafts, target_predictions):
        if d != t:
            accepted.append(t)   # the main model's correction
            return accepted
        accepted.append(d)
    accepted.append(target_predictions[-1])  # bonus token: all drafts were right
    return accepted


def expected_tokens_per_pass(acceptance: float, n_drafts: int) -> float:
    """1 + p + p^2 + ... + p^n (each draft must be right for the next to count)."""
    require(0 <= acceptance <= 1 and n_drafts >= 0, "invalid acceptance or draft count")
    return float(sum(acceptance ** i for i in range(n_drafts + 1)))


def greedy_decode(target_next: Callable[[list[int]], int], prompt: Sequence[int], n_new: int):
    out = list(prompt)
    for _ in range(n_new):
        out.append(target_next(out))
    return out, n_new


def speculative_decode(target_next: Callable[[list[int]], int], draft_next: Callable[[list[int]], int],
                       prompt: Sequence[int], n_new: int, n_drafts: int):
    """Returns (tokens, number of main-model passes)."""
    require(n_drafts >= 0 and n_new >= 0, "invalid sizes")
    out, passes = list(prompt), 0
    while len(out) - len(prompt) < n_new:
        drafts, ctx = [], list(out)
        for _ in range(n_drafts):
            d = draft_next(ctx)
            drafts.append(d)
            ctx.append(d)
        targets = [target_next(out + drafts[:i]) for i in range(n_drafts + 1)]  # one parallel pass
        passes += 1
        out.extend(verify_drafts(drafts, targets))
    return out[: len(prompt) + n_new], passes
