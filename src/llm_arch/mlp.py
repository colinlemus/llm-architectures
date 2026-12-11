"""Chapter 2c: the MLP, where each token "thinks alone" (~70% of a dense model's weights).

* GPT-2:  down( GELU( up(x) ) )            2 matrices, one fixed curve for every token.
* SwiGLU: down( SiLU(gate(x)) * up(x) )    3 matrices. The gate is computed FROM the token,
  so each token sets its own "dimmer" per feature. To keep the parameter count equal,
  the hidden width shrinks from 4d to (2/3)*4d = 8d/3.
* Modern models also drop biases (fewer numbers, no quality loss).
"""
from __future__ import annotations

from .common import as_array, gelu, require, silu


def gelu_mlp(x, W_up, W_down, b_up=None, b_down=None):
    x = as_array("x", x)
    h = x @ W_up + (0 if b_up is None else b_up)
    return gelu(h) @ W_down + (0 if b_down is None else b_down)


def swiglu_mlp(x, W_gate, W_up, W_down):
    x = as_array("x", x)
    require(W_gate.shape == W_up.shape, "gate and up projections must have the same shape")
    require(W_down.shape == (W_up.shape[1], W_up.shape[0]), "down projection must map hidden -> d_model")
    return (silu(x @ W_gate) * (x @ W_up)) @ W_down


def gelu_mlp_params(d_model: int, hidden: int, bias: bool = True) -> int:
    return 2 * d_model * hidden + ((hidden + d_model) if bias else 0)


def swiglu_mlp_params(d_model: int, hidden: int) -> int:
    return 3 * d_model * hidden
