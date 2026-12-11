"""Layer recipes shared by the PDF guide and scripts/make_diagrams.py, so both draw the same curves.

A "5 windowed : 1 global" recipe (Gemma style) over 32 layers cannot split evenly (32 / 6 is not whole).
Both pictures use the interleaving a real model would: every 6th layer is global, so layers 6, 12, 18,
24 and 30 are global and the other 27 are windowed. hybrid_layer_pattern (tested in test_08) builds it.
"""
from __future__ import annotations

import numpy as np

from llm_arch.hybrid import hybrid_layer_pattern


def windowed_and_global_layers(n_layers: int, windowed_per_global: int) -> tuple[int, int]:
    """(windowed, global) layer counts when every (windowed_per_global + 1)-th layer is global."""
    pattern = hybrid_layer_pattern(n_layers, windowed_per_global)
    return pattern.count("linear"), pattern.count("full")


def gemma_style_kv_bytes(ctx, per_layer_bytes_per_token: float, n_layers: int = 32, window: int = 1024):
    """KV cache of one conversation: windowed layers keep at most `window` tokens, global layers keep all."""
    n_win, n_glob = windowed_and_global_layers(n_layers, 5)
    ctx = np.asarray(ctx, dtype=np.float64)
    return per_layer_bytes_per_token * (n_win * np.minimum(ctx, window) + n_glob * ctx)
