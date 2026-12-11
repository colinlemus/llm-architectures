"""Chapter 12: the frontier, using the numbers the video states."""
import pytest

from llm_arch.budgets import BF16, LONG_CONTEXT, kv_cache_bytes_per_token
from llm_arch.frontier import MODELS, SWAPS, active_fraction, swap_matrix_markdown


def test_every_swap_name_is_known():
    """Every swap listed for a model is one of the named SWAPS columns, so no typo can hide a swap."""
    for name, info in MODELS.items():
        assert set(info["swaps"]) <= set(SWAPS), name


def test_active_parameters_never_exceed_total():
    """Wherever the video gives both numbers, the parameters used per token are at most the total."""
    for info in MODELS.values():
        if "active_b" in info:
            assert info["active_b"] <= info["total_b"]


def test_kimi_k3_uses_about_one_weight_in_27_per_token():
    """'Many of today's models use about one weight in 20 to one in 30 for each token.'"""
    assert 1 / 30 <= active_fraction("Kimi K3") <= 1 / 20


def test_gemma_4_is_the_dense_one():
    """Apart from the two baselines (and the Engram-only entry), Gemma 4 is the only frontier model without experts."""
    dense = [n for n, i in MODELS.items() if "moe" not in i["swaps"] and n not in ("GPT-2 (2019)", "Llama 3.1 8B")
             and i["swaps"] != ["engram"]]
    assert dense == ["Gemma 4"]


def test_deepseek_v4_flash_kv_cache_is_under_half_a_gigabyte_vs_17_for_llama():
    """~3,500 bytes/token x 131,072 tokens < 0.5 GB, against ~17 GB for Llama 3.1 8B."""
    v4 = MODELS["DeepSeek V4 Flash"]["kv_bytes_per_token"] * LONG_CONTEXT / 1e9
    llama = kv_cache_bytes_per_token(32, 8, 128, BF16) * LONG_CONTEXT / 1e9
    assert v4 < 0.5 and llama == pytest.approx(17.18, abs=0.01)


def test_swap_matrix_has_a_row_per_model():
    """The markdown table has a header, a separator and one row per model."""
    assert swap_matrix_markdown().count("\n") == len(MODELS) + 1


def test_swap_matrix_marks_exactly_each_models_swaps():
    """The header names every swap in order; each row has an 'x' in exactly that model's swap columns
    (GPT-2's row is empty, Llama 3.1 8B's has rope, rmsnorm, swiglu and gqa)."""
    lines = swap_matrix_markdown().splitlines()
    assert [c.strip() for c in lines[0].split("|")[2:-1]] == SWAPS
    rows = {ln.split("|")[1].strip(): [c.strip() for c in ln.split("|")[2:-1]] for ln in lines[2:]}
    assert list(rows) == list(MODELS)
    assert rows["GPT-2 (2019)"] == [""] * len(SWAPS)
    assert [s for s, c in zip(SWAPS, rows["Llama 3.1 8B"]) if c == "x"] == ["rope", "rmsnorm", "swiglu", "gqa"]
    for name, cells in rows.items():
        assert {s for s, c in zip(SWAPS, cells) if c == "x"} == set(MODELS[name]["swaps"]), name
        assert set(cells) <= {"x", ""}, name
