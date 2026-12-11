"""Chapter 7b: hybrids mix a few full-attention layers into many linear ones.

Pure linear attention blurs old details; pure full attention pays an ever-growing
cache. Labs interleave them:
* Kimi Linear / Kimi K3   - 3 Kimi Delta Attention layers per full (MLA) layer
* Qwen3-Next / Qwen 3.5   - 3 Gated DeltaNet layers per full layer
* Nemotron 3 Ultra        - 48 Mamba-2 layers + 12 attention layers (4:1)
* MiniMax M1              - 7 linear layers per full layer (then M2 went back to all-full)
"""
from __future__ import annotations

from .common import require, require_int


def hybrid_layer_pattern(n_layers: int, linear_per_full: int) -> list[str]:
    """E.g. (8, 3) -> [lin, lin, lin, full, lin, lin, lin, full].

    Every (linear_per_full + 1)-th layer is full. If linear_per_full >= n_layers the
    stack never reaches a full layer and is purely linear; 0 gives all full layers.
    """
    n_layers = require_int("n_layers", n_layers, 1)
    linear_per_full = require_int("linear_per_full", linear_per_full, 0)
    period = linear_per_full + 1
    return ["full" if (i + 1) % period == 0 else "linear" for i in range(n_layers)]


def hybrid_memory_bytes(pattern: list[str], seq_len: int, kv_bytes_per_token_per_full_layer: float,
                        state_bytes_per_linear_layer: float) -> float:
    require(all(p in ("full", "linear") for p in pattern), "pattern entries must be 'full' or 'linear'")
    require(seq_len >= 0, "seq_len must be non-negative")
    n_full = pattern.count("full")
    n_linear = pattern.count("linear")
    return n_full * kv_bytes_per_token_per_full_layer * seq_len + n_linear * state_bytes_per_linear_layer
