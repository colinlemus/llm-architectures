"""Chapter 1: the three budgets, checked against the video's numbers for Llama 3.1 8B."""
import pytest

from llm_arch.budgets import (BF16, LLAMA_3_1_8B, LONG_CONTEXT, DenseConfig, attention_flops_per_token,
                              conversations_that_fit, dense_param_breakdown, kv_cache_bytes,
                              kv_cache_bytes_per_token, matmul_flops_per_token, weight_memory_bytes)


def test_llama_3_1_8b_has_about_8_billion_parameters():
    """Counting every matrix of the config gives 8.03B, the number on the model card."""
    assert dense_param_breakdown(LLAMA_3_1_8B)["total"] == 8_030_261_248


def test_mlp_holds_about_70_percent_of_the_weights():
    """The video: the two MLP matrices hold ~70% of Sam's model."""
    p = dense_param_breakdown(LLAMA_3_1_8B)
    assert p["mlp"] / p["total"] == pytest.approx(0.70, abs=0.01)


def test_weight_memory_is_16_gb_in_bf16():
    """Budget 1: 8.03B params x 2 bytes = ~16 GB just to hold the model."""
    assert weight_memory_bytes(dense_param_breakdown(LLAMA_3_1_8B)["total"]) / 1e9 == pytest.approx(16.06, abs=0.01)


def test_kv_cache_is_128_kib_per_token_and_17_gb_per_long_conversation():
    """Budget 3: 2 x 32 layers x 8 kv heads x 128 dims x 2 bytes = 131,072 bytes per token,
    so one 131,072-token conversation needs ~17 GB (the video's '17 for Sam's model')."""
    per_tok = kv_cache_bytes_per_token(32, 8, 128, BF16)
    assert per_tok == 131_072
    assert kv_cache_bytes(per_tok, LONG_CONTEXT) / 1e9 == pytest.approx(17.18, abs=0.01)


def test_compute_per_token_is_two_flops_per_weight():
    """Budget 2: one multiply + one add per weight per token."""
    assert matmul_flops_per_token(8_000_000_000) == 16e9


def test_attention_flops_grow_linearly_with_context():
    """Attention's second cost: a token at position 2n does twice the attention math of one at n."""
    a = attention_flops_per_token(32, 32, 128, 1000)
    b = attention_flops_per_token(32, 32, 128, 2000)
    assert b == pytest.approx(2 * a)


@pytest.mark.parametrize("weight_bytes", [100e9, 80e9])
def test_conversations_that_fit_requires_weights_to_fit(weight_bytes):
    """Weights larger than the 80 GB GPU, or exactly filling it, leave no room for any KV cache: an error,
    not a silent answer of 0 conversations."""
    with pytest.raises(ValueError):
        conversations_that_fit(weight_bytes=weight_bytes, kv_bytes_per_token=1)


def test_a_negative_sequence_length_is_rejected():
    """A KV cache for -1 tokens is meaningless, so kv_cache_bytes refuses it instead of returning a negative size."""
    with pytest.raises(ValueError):
        kv_cache_bytes(1.0, -1)


@pytest.mark.parametrize("bad", [dict(n_heads=30, n_kv_heads=8), dict(d_model=0)])
def test_invalid_configs_are_rejected(bad):
    """Query heads must be a multiple of KV heads (30 is not a multiple of 8), and every size must be positive."""
    base = dict(vocab_size=10, d_model=8, n_layers=1, n_heads=4, n_kv_heads=2, head_dim=2, ffn_hidden=8)
    base.update(bad)
    with pytest.raises(ValueError):
        DenseConfig(**base)
