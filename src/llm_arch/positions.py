"""Chapter 2a: how a model knows word order.

Attention by itself is order-blind: shuffle the tokens and (without a mask) every
output is simply shuffled the same way. Three answers:

* Learned positions (GPT-2): add a trained vector per position once, at the entrance.
  Hard limit: there is no row for position 1025 in a 1024-row table.
* RoPE (Llama, DeepSeek, Qwen, Kimi, Gemma, GLM, GPT-OSS): inside EVERY layer, rotate
  each (x_i, x_{i+d/2}) pair of the query and key by angle position x frequency.
  Rotations preserve length, and q_m . k_n only depends on (m - n): relative position.
  Fast-turning pairs (the "second hand") tell near tokens apart; slow pairs (the
  "hour hand") tell far tokens apart.
* NoPE: a layer simply skips RoPE and reads by content only; the causal mask still
  leaks order. Llama 4, Mistral Large 4 and Kimi K3 do this every 4th layer.
"""
from __future__ import annotations

import numpy as np

from .common import as_array, require, require_int


def add_learned_positions(x, table):
    """GPT-2 style: x (T, d) + table[:T]."""
    x, table = as_array("x", x, 2), as_array("table", table, 2)
    require(x.shape[0] <= table.shape[0], f"sequence of {x.shape[0]} exceeds the {table.shape[0]}-row position table")
    require(x.shape[1] == table.shape[1], "width mismatch between x and position table")
    return x + table[: x.shape[0]]


def rope_inv_freq(head_dim: int, base: float = 10_000.0) -> np.ndarray:
    """One angular speed per pair of dimensions: base^(-2i/d). Pair 0 is the fastest."""
    head_dim = require_int("head_dim", head_dim)
    require(head_dim > 0 and head_dim % 2 == 0, f"RoPE needs an even head_dim, got {head_dim}")
    require(base > 1, "base must be > 1")
    return base ** (-np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)


def llama3_scale_inv_freq(inv_freq, factor: float = 8.0, low_freq_factor: float = 1.0,
                          high_freq_factor: float = 4.0, original_max_len: int = 8192) -> np.ndarray:
    """Llama 3.1's long-context trick: slow the slow hands down `factor` times.

    * wavelength shorter than original_max/high_freq_factor  -> untouched (local detail)
    * wavelength longer than original_max/low_freq_factor    -> divided by `factor`
    * in between                                             -> smooth blend
    """
    inv_freq = as_array("inv_freq", inv_freq, 1)
    require(np.all(inv_freq > 0), "inv_freq must be positive (each pair turns at some speed)")
    require(original_max_len > 0, f"original_max_len must be > 0, got {original_max_len}")
    require(factor >= 1 and high_freq_factor > low_freq_factor > 0, "invalid scaling factors")
    low_wavelen = original_max_len / low_freq_factor
    high_wavelen = original_max_len / high_freq_factor
    wavelen = 2 * np.pi / inv_freq
    smooth = (original_max_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
    blended = (1 - smooth) * inv_freq / factor + smooth * inv_freq
    return np.where(wavelen < high_wavelen, inv_freq, np.where(wavelen > low_wavelen, inv_freq / factor, blended))


def apply_rope(x, positions, inv_freq=None, base: float = 10_000.0):
    """Rotate pairs (x[i], x[i + d/2]) by angle positions * inv_freq[i] ("rotate half" layout).

    x: (..., T, d)  positions: (T,)
    """
    x = as_array("x", x)
    require(x.ndim >= 2, f"x must be (..., T, d), got shape {x.shape}")
    d = x.shape[-1]
    require(d > 0 and d % 2 == 0, f"RoPE rotates pairs, so the head dim must be even, got {d}")
    inv_freq = rope_inv_freq(d, base) if inv_freq is None else as_array("inv_freq", inv_freq, 1)
    require(inv_freq.size == d // 2, "inv_freq must have head_dim/2 entries")
    positions = as_array("positions", positions, 1)
    require(positions.shape == (x.shape[-2],), f"positions must have shape ({x.shape[-2]},)")
    angles = positions[:, None] * inv_freq[None, :]
    cos, sin = np.cos(angles), np.sin(angles)
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


def apply_nope(x, positions=None):
    """NoPE: no positional signal at all. Included so layer recipes can name it."""
    return as_array("x", x)
