"""Chapter 11: Engram, multi-token prediction and diffusion decoding."""
import numpy as np
import pytest

from llm_arch.diffusion import masked_diffusion_decode
from llm_arch.engram import EngramMemory, ngram_hash
from llm_arch.mtp import (expected_tokens_per_pass, greedy_decode, mtp_draft_logits, speculative_decode,
                          verify_drafts)


# ------------------------------------------------------------------ Engram
def test_hash_is_deterministic_and_in_range():
    """The n-gram hash is a fixed polynomial, not Python's per-process salted hash(): the same phrase lands
    on the same row in every run and on every machine (pinned values), always inside the table."""
    assert ngram_hash((5, 9), 1000) == 444
    assert ngram_hash((5, 9, 2), 97) == 61
    assert all(0 <= ngram_hash((a, b), 97) < 97 for a in range(20) for b in range(20))


def test_hash_tells_word_order_apart():
    """'of Wales' and 'Wales of' are different phrases, so they must hash to different rows."""
    of, wales = 11, 22
    assert ngram_hash((of, wales), 1 << 20) != ngram_hash((wales, of), 1 << 20)
    assert ngram_hash((5, 9), 1000) != ngram_hash((9, 5), 1000)


def test_same_phrase_reads_the_same_row_anywhere_in_the_text():
    """'of Wales' at position 3 and position 10 look up the identical stored vector."""
    mem = EngramMemory(table_size=4096, d_model=8, orders=(2,))
    of, wales = 11, 22
    tokens = [1, 2, of, wales, 3, 4, 5, 6, 7, of, wales]
    vecs, _, _ = mem.lookup(tokens)
    np.testing.assert_allclose(vecs[3], vecs[10])


def test_reads_are_sparse_one_row_per_order_per_token():
    """Each token reads one row per n-gram order it has (token 0: none, token 1: a 2-gram, then a 2-gram
    and a 3-gram): 49 + 48 = 97 reads for 50 tokens, under 0.1% of a 100,000-row table."""
    mem = EngramMemory(table_size=100_000, d_model=8, orders=(2, 3))
    _, reads, touched = mem.lookup(list(range(50)))
    assert reads[0] == 0 and reads[1] == 1 and np.all(reads[2:] == 2)
    assert len(touched) <= reads.sum() == 49 + 48
    assert len(touched) < mem.table_size / 1000  # a tiny fraction of the table is ever read


def test_engram_adds_to_the_stream_and_never_replaces_it(g):
    """Engram adds gate * memory to the hidden state: the first token (no n-gram yet) is left unchanged,
    and every other gate lies strictly between 0 and 1. The exact gate formula is pinned in test_17."""
    mem =EngramMemory(table_size=512, d_model=8, orders=(2, 3))
    hidden = g.normal(size=(6, 8))
    out, gate = mem.gated_add(hidden, [4, 8, 15, 16, 23, 42])
    assert gate[0] == 0                    # first token: no n-gram yet, nothing added
    np.testing.assert_allclose(out[0], hidden[0])
    assert np.all((gate[1:] > 0) & (gate[1:] < 1))


# ------------------------------------------------------------------ MTP
def test_verify_accepts_correct_prefix_then_corrects():
    """The main model keeps drafts up to the first mistake, then writes its own token there; if every draft
    was right it adds one bonus token. Either way each pass makes progress."""
    assert verify_drafts([5, 6, 7], [5, 6, 9, 1]) == [5, 6, 9]
    assert verify_drafts([5, 6, 7], [5, 6, 7, 8]) == [5, 6, 7, 8]   # all right: bonus token
    assert verify_drafts([5, 6, 7], [4, 6, 7, 8]) == [4]            # first wrong: still progress


def test_deepseek_v3_acceptance_gives_about_1_8x_tokens_per_pass():
    """85-90% acceptance of one draft -> 1.85-1.9 tokens per pass (~1.8x throughput)."""
    assert 1.84 < expected_tokens_per_pass(0.85, 1) < expected_tokens_per_pass(0.90, 1) < 1.91


def _target(ctx):
    """A toy 'main model': the next token is a fixed function of the last one."""
    return (ctx[-1] * 7 + 3) % 50


def test_speculative_decoding_output_is_identical_to_greedy():
    """Drafts change how many passes it takes, never what gets written."""
    def noisy_draft(ctx):
        return _target(ctx) if len(ctx) % 4 else 0   # wrong every 4th position
    ref, ref_passes = greedy_decode(_target, [1], 40)
    out, passes = speculative_decode(_target, noisy_draft, [1], 40, n_drafts=3)
    assert out == ref and passes < ref_passes


def test_perfect_three_drafts_write_four_tokens_per_pass():
    """With drafts that are always right, each pass keeps 3 drafts + 1 bonus token: 40 tokens in 10 passes,
    and they are exactly the greedy tokens."""
    out, passes = speculative_decode(_target, _target, [1], 40, n_drafts=3)
    assert passes == 10
    assert out == greedy_decode(_target, [1], 40)[0]


def test_speculative_decoding_stops_at_exactly_n_new_tokens():
    """When the last pass overshoots (5 tokens wanted, 4 per pass), the extra accepted tokens are dropped:
    exactly 5 new tokens, equal to greedy, in 2 passes."""
    out, passes = speculative_decode(_target, _target, [1], 5, n_drafts=3)
    assert out == greedy_decode(_target, [1], 5)[0] and len(out) == 1 + 5
    assert passes == 2


def test_useless_drafts_cost_no_extra_passes():
    """Drafts that are always wrong still leave one correct token per pass: plain greedy speed, same output."""
    out, passes = speculative_decode(_target, lambda ctx: -1, [1], 20, n_drafts=2)
    assert out == greedy_decode(_target, [1], 20)[0] and passes == 20


def test_mtp_module_shapes(g):
    """DeepSeek V3's MTP module maps a hidden state and the next token's embedding (8 each) to one row
    of vocabulary logits (30). Its exact formula is pinned in test_17_reference_values.py."""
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
    """Each step fills the masked positions the model is MOST confident about (here confidences .1, .9, .5, .8:
    step 1 of 2 fills positions 1 and 3), the count filled follows ceil(length * step / steps) even when
    steps do not divide the length (10 tokens in 3 steps: 4, 7, 10), and a filled token is never undone."""
    target = np.arange(32) % 90
    _, history, _ = masked_diffusion_decode(oracle(target), 32, 8, MASK)
    filled = [int((h != MASK).sum()) for h in history]
    assert filled == [0, 4, 8, 12, 16, 20, 24, 28, 32]
    for a, b in zip(history, history[1:]):
        assert np.all(b[a != MASK] == a[a != MASK])

    confidence = np.array([0.1, 0.9, 0.5, 0.8])

    def fixed_confidence(canvas):
        probs = np.zeros((4, 100))
        probs[:, 3] = confidence        # every position predicts token 3, with its own confidence
        return probs

    _, history, _ = masked_diffusion_decode(fixed_confidence, 4, 2, MASK)
    assert list(np.where(history[1] != MASK)[0]) == [1, 3]

    _, history, _ = masked_diffusion_decode(oracle(np.arange(10)), 10, 3, MASK)
    assert [int((h != MASK).sum()) for h in history] == [0, 4, 7, 10]


def test_diffusion_validates_steps():
    """5 steps cannot fill a 4-token canvas (at least one token per step), so it is refused."""
    with pytest.raises(ValueError):
        masked_diffusion_decode(oracle(np.zeros(4, int)), 4, 5, MASK)
