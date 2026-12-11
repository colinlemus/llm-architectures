"""Chapter 1: the three budgets every architecture swap is trying to cut.

1. Weight memory   - bytes to hold the parameters (params x bytes per param).
2. Compute / token - about 2 FLOPs per active parameter (one multiply + one add),
                     plus attention, which grows with the context length.
3. KV cache        - bytes stored per token so later tokens can attend to it:
                     2 (K and V) x layers x kv_heads x head_dim x bytes.

The constants below are Llama 3.1 8B, the video's running example ("Sam's model").
"""
from __future__ import annotations

from dataclasses import dataclass

from .common import require, require_int


@dataclass(frozen=True)
class DenseConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    ffn_hidden: int
    tied_embeddings: bool = False
    gated_mlp: bool = True  # SwiGLU uses 3 matrices, GELU MLP uses 2

    def __post_init__(self):
        # Store every size as a Python int: Python ints never overflow, whereas NumPy
        # int32 fields would silently wrap around in the parameter counts below.
        for name in ("vocab_size", "d_model", "n_layers", "n_heads", "n_kv_heads", "head_dim", "ffn_hidden"):
            object.__setattr__(self, name, require_int(name, getattr(self, name), 1))
        require(self.n_heads % self.n_kv_heads == 0, "n_heads must be a multiple of n_kv_heads")


LLAMA_3_1_8B = DenseConfig(vocab_size=128_256, d_model=4096, n_layers=32, n_heads=32,
                           n_kv_heads=8, head_dim=128, ffn_hidden=14_336)

H100_BYTES = 80e9          # one 80 GB GPU, decimal gigabytes
LONG_CONTEXT = 131_072     # Llama 3.1's maximum context
BF16 = 2                   # bytes per value


def dense_param_breakdown(cfg: DenseConfig) -> dict[str, int]:
    """Count the parameters of a Llama-style dense model, part by part."""
    d, L = cfg.d_model, cfg.n_layers
    q_dim, kv_dim = cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim
    attention = L * (d * q_dim + 2 * d * kv_dim + q_dim * d)
    mlp = L * (3 if cfg.gated_mlp else 2) * d * cfg.ffn_hidden
    norms = L * 2 * d + d
    embedding = cfg.vocab_size * d
    lm_head = 0 if cfg.tied_embeddings else cfg.vocab_size * d
    total = attention + mlp + norms + embedding + lm_head
    return dict(embedding=embedding, attention=attention, mlp=mlp, norms=norms, lm_head=lm_head, total=total)


def weight_memory_bytes(n_params: int, bytes_per_param: float = BF16) -> float:
    require(n_params >= 0 and bytes_per_param > 0, "invalid parameter count or byte width")
    return n_params * bytes_per_param


def kv_cache_bytes_per_token(n_layers: int, n_kv_heads: int, head_dim: int, bytes_per_value: float = BF16) -> float:
    """2 (keys and values) x layers x kv heads x head dim x bytes."""
    require(min(n_layers, n_kv_heads, head_dim) > 0, "layers, kv heads and head dim must be positive")
    require(bytes_per_value > 0, f"bytes_per_value must be > 0, got {bytes_per_value}")
    return 2 * n_layers * n_kv_heads * head_dim * bytes_per_value


def kv_cache_bytes(bytes_per_token: float, seq_len: int) -> float:
    require(seq_len >= 0, "seq_len must be non-negative")
    return bytes_per_token * seq_len


def conversations_that_fit(weight_bytes: float, kv_bytes_per_token: float,
                           seq_len: int = LONG_CONTEXT, gpu_bytes: float = H100_BYTES) -> int:
    """How many full-length conversations fit in GPU memory beside the weights."""
    require(kv_bytes_per_token > 0, f"kv_bytes_per_token must be > 0, got {kv_bytes_per_token}")
    require(seq_len > 0, f"seq_len must be > 0, got {seq_len}")
    free = gpu_bytes - weight_bytes
    require(free > 0, "the weights alone do not fit on this GPU")
    return int(free // kv_cache_bytes(kv_bytes_per_token, seq_len))


def matmul_flops_per_token(active_params: int) -> float:
    """~2 FLOPs (multiply + add) per active weight per token."""
    require(active_params >= 0, "active_params must be non-negative")
    return 2.0 * active_params


def attention_flops_per_token(n_layers: int, n_heads: int, head_dim: int, context_len: int) -> float:
    """Scores (q.k) + weighted sum (a.v): 2 matmuls x 2 FLOPs x context x head dim, per head per layer.

    This is the part that grows with context: a token at position 100k does 100k times
    more attention math than a token at position 1.
    """
    require(min(n_layers, n_heads, head_dim) > 0, "layers, heads and head dim must be positive")
    require(context_len >= 0, "context_len must be non-negative")
    return 4.0 * n_layers * n_heads * head_dim * context_len
