"""Chapter 11: Engram, multi-token prediction and diffusion decoding."""
import numpy as np
import pytest

from llm_arch.diffusion import masked_diffusion_decode
from llm_arch.engram import EngramMemory, ngram_hash
from llm_arch.mtp import (expected_tokens_per_pass, greedy_decode, mtp_draft_logits, speculative_decode,
                          verify_drafts)


# ------------------------------------------------------------------ Engram
def test_hash_is_deterministic_and_in_range():
    assert ngram_hash((5, 9), 1000) == ngram_hash((5, 9), 1000)
    assert 0 <= ngram_hash((5, 9, 2), 97) < 97


def test_same_phrase_reads_the_same_row_anywhere_in_the_text():
    """'of Wales' at position 3 and position 10 look up the identical stored vector."""
    mem = EngramMemory(table_size=4096, d_model=8, orders=(2,))
    of, wales = 11, 22
    tokens = [1, 2, of, wales, 3, 4, 5, 6, 7, of, wales]
    vecs, _, _ = mem.lookup(tokens)
    np.testing.assert_allclose(vecs[3], vecs[10])


def test_reads_are_sparse_one_row_per_order_per_token():
    mem = EngramMemory(table_size=100_000, d_model=8, orders=(2, 3))
    _, reads, touched = mem.lookup(list(range(50)))
    assert reads[0] == 0 and reads[1] == 1 and np.all(reads[2:] == 2)
    assert len(touched) <= 2 * 50 < 100_000  # a tiny fraction of the table is ever read


def test_engram_adds_to_the_stream_and_never_replaces_it(g):
    mem = EngramMemory(table_size=512, d_model=8, orders=(2, 3))
    hidden = g.normal(size=(6, 8))
    out, gate = mem.gated_add(hidden, [4, 8, 15, 16, 23, 42])
    assert gate[0] == 0                    # first token: no n-gram yet, nothing added
    np.testing.assert_allclose(out[0], hidden[0])
    assert np.all((gate[1:] > 0) & (gate[1:] < 1))


# ------------------------------------------------------------------ MTP
def test_verify_accepts_correct_prefix_then_corrects():
    assert verify_drafts([5, 6, 7], [5, 6, 9, 1]) == [5, 6, 9]
    assert verify_drafts([5, 6, 7], [5, 6, 7, 8]) == [5, 6, 7, 8]   # all right: bonus token
    assert verify_drafts([5, 6, 7], [4, 6, 7, 8]) == [4]            # first wrong: still progress


def test_deepseek_v3_acceptance_gives_about_1_8x_tokens_per_pass():
    """85-90% acceptance of one draft -> 1.85-1.9 tokens per pass (~1.8x throughput)."""
    assert 1.84 < expected_tokens_per_pass(0.85, 1) < expected_tokens_per_pass(0.90, 1) < 1.91


def _target(ctx):
    return (ctx[-1] * 7 + 3) % 50


def test_speculative_decoding_output_is_identical_to_greedy():
    """Drafts change how many passes it takes, never what gets written."""
    def noisy_draft(ctx):
        return _target(ctx) if len(ctx) % 4 else 0   # wrong every 4th position
    ref, ref_passes = greedy_decode(_target, [1], 40)
    out, passes = speculative_decode(_target, noisy_draft, [1], 40, n_drafts=3)
    assert out == ref and passes < ref_passes


def test_perfect_three_drafts_write_four_tokens_per_pass():
    out, passes = speculative_decode(_target, _target, [1], 40, n_drafts=3)
    assert passes == 10


def test_useless_drafts_cost_no_extra_passes():
    out, passes = speculative_decode(_target, lambda ctx: -1, [1], 20, n_drafts=2)
    assert out == greedy_decode(_target, [1], 20)[0] and passes == 20


def test_mtp_module_shapes(g):
    logits = mtp_draft_logits(g.normal(size=8), g.normal(size=8), g.normal(size=(16, 8)), g.normal(size=(8, 30)))
    assert logits.shape == (30,)


# ------------------------------------------------------------------ diffusion
MASK = 99


def oracle(target):
    """A toy denoiser: always right, more confident next to already-filled neighbours."""
    def predict(canvas):
        L, V = len(target), 100
        probs = np.full((L, V), 1e-3)
        for i in range(L):
            filled = sum(1 for j in (i - 1, i + 1) if 0 <= j < L and canvas[j] != MASK)
            probs[i, target[i]] = 0.3 + 0.3 * filled - 0.001 * i
        return probs
    return predict


def test_diffusion_fills_the_whole_canvas_in_few_passes():
    """Gemini/Diffusion-Gemma style: 256 tokens in 16 passes = 16 tokens per pass."""
    target = np.arange(256) % 90
    canvas, history, passes = masked_diffusion_decode(oracle(target), 256, 16, MASK)
    np.testing.assert_array_equal(canvas, target)
    assert passes == 16 and 256 / passes == 16


def test_each_step_keeps_the_surest_tokens_and_never_unfills():
    target = np.arange(32) % 90
    _, history, _ = masked_diffusion_decode(oracle(target), 32, 8, MASK)
    filled = [int((h != MASK).sum()) for h in history]
    assert filled == [0, 4, 8, 12, 16, 20, 24, 28, 32]
    for a, b in zip(history, history[1:]):
        assert np.all(b[a != MASK] == a[a != MASK])


def test_diffusion_validates_steps():
    with pytest.raises(ValueError):
        masked_diffusion_decode(oracle(np.zeros(4, int)), 4, 5, MASK)
