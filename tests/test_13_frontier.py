"""Chapter 12: the frontier, using the numbers the video states."""
import pytest

from llm_arch.budgets import BF16, LONG_CONTEXT, kv_cache_bytes_per_token
from llm_arch.frontier import MODELS, SWAPS, active_fraction, swap_matrix_markdown


def test_every_swap_name_is_known():
    for name, info in MODELS.items():
        assert set(info["swaps"]) <= set(SWAPS), name


def test_active_parameters_never_exceed_total():
    for info in MODELS.values():
        if "active_b" in info:
            assert info["active_b"] <= info["total_b"]


def test_kimi_k3_uses_about_one_weight_in_27_per_token():
    """'Many of today's models use about one weight in 20 to one in 30 for each token.'"""
    assert 1 / 30 <= active_fraction("Kimi K3") <= 1 / 20


def test_gemma_4_is_the_dense_one():
    dense = [n for n, i in MODELS.items() if "moe" not in i["swaps"] and n not in ("GPT-2 (2019)", "Llama 3.1 8B")
             and i["swaps"] != ["engram"]]
    assert dense == ["Gemma 4"]


def test_deepseek_v4_flash_kv_cache_is_under_half_a_gigabyte_vs_17_for_llama():
    """~3,500 bytes/token x 131,072 tokens < 0.5 GB, against ~17 GB for Llama 3.1 8B."""
    v4 = MODELS["DeepSeek V4 Flash"]["kv_bytes_per_token"] * LONG_CONTEXT / 1e9
    llama = kv_cache_bytes_per_token(32, 8, 128, BF16) * LONG_CONTEXT / 1e9
    assert v4 < 0.5 and llama == pytest.approx(17.18, abs=0.01)


def test_swap_matrix_has_a_row_per_model():
    assert swap_matrix_markdown().count("\n") == len(MODELS) + 1
