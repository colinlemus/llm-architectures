"""Chapter 12: the frontier, swap by swap.

The facts below are exactly what the video states (recorded Dec 2026). Treat them as
the video's claims; confirm against each model card before relying on them.
"rope", "rmsnorm" and "swiglu" are listed as the near-universal post-GPT-2 basics;
"moe" is listed for every non-dense model because the video says all but Gemma 4 use experts.
"""
from __future__ import annotations

from .common import require

SWAPS = [
    "rope", "nope_layers", "rmsnorm", "swiglu", "gqa", "mqa_shared_kv", "mla", "sliding_window",
    "learned_sink", "gated_attention", "linear_hybrid", "dsa", "block_sparse", "compressed_sparse",
    "moe", "shared_expert", "aux_free_bias", "zero_experts", "mhc", "attention_residuals",
    "engram", "mtp", "diffusion",
]

MODELS = {
    "GPT-2 (2019)": dict(total_b=0.124, active_b=0.124, swaps=[]),
    "Llama 3.1 8B": dict(total_b=8.03, active_b=8.03, swaps=["rope", "rmsnorm", "swiglu", "gqa"]),
    "Mixtral 8x7B": dict(total_b=46.7, active_b=12.9, swaps=["rope", "rmsnorm", "swiglu", "gqa", "moe"]),
    "DeepSeek V3": dict(total_b=671, active_b=37, experts=256, top_k=8,
                        swaps=["rope", "rmsnorm", "swiglu", "mla", "moe", "shared_expert", "aux_free_bias", "mtp"]),
    "DeepSeek V4 Pro": dict(total_b=1600, active_b=49, experts=384, top_k=6,
                            swaps=["rope", "rmsnorm", "swiglu", "mqa_shared_kv", "sliding_window", "compressed_sparse",
                                   "moe", "aux_free_bias", "mhc"]),
    "DeepSeek V4 Flash": dict(total_b=284, kv_bytes_per_token=3500,
                              swaps=["rope", "rmsnorm", "swiglu", "mqa_shared_kv", "sliding_window", "compressed_sparse",
                                     "moe", "aux_free_bias", "mhc"]),
    "DeepSeek V4.1 Flash": dict(engram_b=196, swaps=["engram"], note="only the Engram fact is stated in the video"),
    "Kimi K3": dict(total_b=2800, active_b=104, experts=896, top_k=16,
                    swaps=["rope", "nope_layers", "rmsnorm", "swiglu", "mla", "gated_attention", "linear_hybrid",
                           "moe", "aux_free_bias", "attention_residuals"]),
    "MiniMax M3": dict(swaps=["rope", "rmsnorm", "swiglu", "block_sparse", "moe", "aux_free_bias"]),
    "Qwen 3.5": dict(experts=512, swaps=["rope", "rmsnorm", "swiglu", "gated_attention", "linear_hybrid", "moe"]),
    "GLM 5": dict(swaps=["rope", "rmsnorm", "swiglu", "mla", "dsa", "moe", "aux_free_bias"]),
    "Mistral Large 4": dict(swaps=["rope", "nope_layers", "rmsnorm", "swiglu", "mla", "dsa", "moe"]),
    "Gemma 4": dict(total_b=31, active_b=31, swaps=["rope", "rmsnorm", "swiglu", "sliding_window"]),
    "GPT-OSS": dict(swaps=["rope", "rmsnorm", "swiglu", "sliding_window", "learned_sink", "moe"]),
    "LongCat 2.5": dict(experts=768, zero_experts=128, swaps=["rope", "rmsnorm", "swiglu", "dsa", "moe", "zero_experts"]),
    "StepFun Step 5": dict(swaps=["rope", "rmsnorm", "swiglu", "moe", "aux_free_bias", "mtp"]),
}


def swap_matrix_markdown() -> str:
    """A markdown table: rows = models, columns = swaps, 'x' where the model uses it."""
    cols = SWAPS
    lines = ["| model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for name, info in MODELS.items():
        lines.append(f"| {name} | " + " | ".join("x" if c in info["swaps"] else "" for c in cols) + " |")
    return "\n".join(lines)


def active_fraction(name: str) -> float:
    """Active / total parameters, for the models where the video gives both."""
    require(name in MODELS, f"unknown model {name!r}; choose one of: {', '.join(MODELS)}")
    info = MODELS[name]
    require("active_b" in info and "total_b" in info, f"the video gives no active/total parameter split for {name}")
    return info["active_b"] / info["total_b"]
