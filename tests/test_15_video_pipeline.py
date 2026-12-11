"""The tutorial-video pipeline's pure helpers: timing, captions, chapters, camera, recording."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "video"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from tutor import core  # noqa: E402
from tutor.recorder import RecordingDoc, record  # noqa: E402


def test_ease_runs_from_zero_to_one_monotonically():
    vals = [core.ease(i / 20) for i in range(21)]
    assert vals[0] == 0 and vals[-1] == 1
    assert all(a <= b for a, b in zip(vals, vals[1:]))
    assert core.ease(-3) == 0 and core.ease(7) == 1


def test_beats_play_back_to_back_with_lead_and_tail():
    beats = core.layout_beats([2.0, 0.5, 3.0], lead=0.25, tail=0.5, min_dur=1.5)
    assert [b.start for b in beats] == [0.0, 2.75, 4.25]
    assert [b.duration for b in beats] == [2.75, 1.5, 3.75]
    assert [b.audio_start for b in beats] == [0.25, 3.0, 4.5]
    assert core.total_duration(beats) == pytest.approx(8.0)


def test_beat_layout_rejects_negative_audio():
    with pytest.raises(ValueError):
        core.layout_beats([1.0, -0.1])


def test_srt_timestamps_and_blocks():
    assert core.srt_time(3723.0456) == "01:02:03,046"
    srt = core.build_srt([(0.0, 1.5, "Hello there."), (1.5, 3.0, "Second line.")])
    assert srt.startswith("1\n00:00:00,000 --> 00:00:01,500\nHello there.\n\n2\n")


def test_captions_split_long_sentences_without_losing_words():
    text = "Every layer in a transformer is mostly this operation, which is why the weights are the model itself."
    chunks = core.split_caption(text, max_chars=42)
    assert all(len(line) <= 42 for c in chunks for line in c.split("\n"))
    assert " ".join(c.replace("\n", " ") for c in chunks).split() == text.split()


def test_sentences_split_on_full_stops_but_not_decimals():
    s = core.split_sentences("Llama 3.1 is dense. It has 8.03 billion weights! Why? Because.")
    assert s == ["Llama 3.1 is dense.", "It has 8.03 billion weights!", "Why?", "Because."]


def test_chapters_metadata_lists_every_section_in_milliseconds():
    meta = core.chapters_ffmetadata("Episode 0", [(0.0, "Intro"), (12.5, "Tokens")], total=30.0)
    assert meta.startswith(";FFMETADATA1\ntitle=Episode 0\n")
    assert "START=12500\nEND=30000\ntitle=Tokens" in meta
    with pytest.raises(ValueError):
        core.chapters_ffmetadata("x", [(5.0, "b"), (1.0, "a")], total=10.0)


def test_narration_must_be_plain_speech():
    core.check_speakable("Softmax turns scores into shares.")
    for bad in ["", "   ", "uses **bold**", "inline $x$ math", "a `code` span", "back\\slash"]:
        with pytest.raises(ValueError):
            core.check_speakable(bad)


def test_speech_substitutions_only_change_the_spoken_text():
    assert core.to_speech("128 KiB per token, an id, 16 GFLOPs") == "128 kibibytes per token, an I D, 16 giga-flops"
    assert core.to_speech("idea") == "idea"


def test_camera_rect_interpolates_and_validates():
    assert core.interp_rect((0, 0, 1, 1), (0.5, 0.5, 1, 1), 0.5) == (0.25, 0.25, 1, 1)
    for bad in [(0.5, 0, 0.4, 1), (-0.1, 0, 1, 1), (0, 0, 1, 1.2)]:
        with pytest.raises(ValueError):
            core.check_rect(bad)


def test_fit_keeps_aspect_and_centres():
    x, y, w, h = core.fit_rect(200, 100, (0, 0, 1000, 1000))
    assert (w, h) == (1000, 500) and (x, y) == (0, 250)


def test_recording_doc_captures_blocks_and_figures():
    doc = RecordingDoc()
    doc.chapter("0", "Foundations", "sub")
    doc.section("0.1  Tokens")
    doc.para("Hello **there**.")
    doc.figure(lambda fig, rect: None, 2.0, "A caption.")
    doc.figure(lambda fig, rect: None, 1.0, "Another.")
    kinds = [b["kind"] for b in doc.blocks]
    assert kinds == ["chapter", "section", "para", "figure", "figure"]
    assert [f["tag"] for f in doc.figures()] == ["0.1", "0.2"]
    with pytest.raises(ValueError):
        doc.figure(lambda fig, rect: None, 50, "too tall")


def test_recording_the_real_foundations_chapter_matches_the_pdf():
    from guide import ch_basics
    doc = record(ch_basics.foundations)
    assert [f["tag"] for f in doc.figures()] == ["0.1", "0.2", "0.3", "0.4", "0.5"]
    assert doc.figure_by_tag("0.4")["caption"].startswith("Softmax step by step")
    with pytest.raises(KeyError):
        doc.figure_by_tag("9.9")


def test_episode0_builds_with_correct_numbers():
    """The pilot script builds, every beat is speakable, and the 8B numbers are not double counted."""
    import matplotlib
    matplotlib.use("Agg")
    from episodes import ep00_foundations as ep0
    assert 8.0e9 < ep0.N_PARAMS < 8.1e9
    assert 16.0 < ep0.WEIGHT_GB < 16.2
    ep = ep0.build()
    assert len(ep.beats) >= 30
    assert sum(b.section is not None for b in ep.beats) >= 6
    words = sum(len(b.say.split()) for b in ep.beats)
    assert 1300 < words < 2200, words


def test_caption_runs_split_holds_at_cue_edges():
    """A held frame is cut wherever a caption starts or ends, so burned-in captions change on time."""
    cues = [(1.0, 2.0, "one"), (2.0, 3.5, "two")]          # seconds; 30 fps
    runs = core.caption_runs(0, 150, cues, fps=30)       # frames 0..149 = 0 s .. 5 s
    assert runs == [(30, None), (30, "one"), (45, "two"), (45, None)]
    assert sum(n for n, _ in runs) == 150
    assert core.caption_runs(40, 5, cues, fps=30) == [(5, "one")]
    assert core.caption_runs(0, 0, cues, fps=30) == []


def test_caption_overlay_draws_only_near_bottom():
    """Captions are drawn in a box at the bottom; the top of the frame is untouched."""
    from PIL import Image, ImageChops
    from tutor import visuals as V
    base = Image.new("RGB", (1920, 1080), "white")
    out = V.burn_caption(base, "Every model in this series\nis built from a few ideas.")
    assert out.size == base.size and out is not base
    diff = ImageChops.difference(base, out).getbbox()
    assert diff is not None and diff[1] > 1080 * 0.7
    assert V.burn_caption(base, None) is base


def test_split_caption_has_no_orphan_cards():
    """A sentence slightly over one card is split into balanced cards, never a lone trailing word."""
    text = "Notice that the and The are different tokens here, because capital letters count."
    chunks = core.split_caption(text, max_chars=42)
    assert len(chunks) == 2
    sizes = [len(c) for c in chunks]
    assert min(sizes) > 0.6 * max(sizes)
    assert all(len(line) <= 42 for c in chunks for line in c.split("\n"))
    assert " ".join(c.replace("\n", " ") for c in chunks).split() == text.split()
    assert core.split_caption("Six words, six tokens.") == ["Six words, six tokens."]


def test_close_caption_gaps_bridges_short_pauses_only():
    cues = [(0.0, 1.0, "a"), (1.2, 2.0, "b"), (3.5, 4.0, "c")]
    assert core.close_caption_gaps(cues, max_gap=0.6) == [(0.0, 1.2, "a"), (1.2, 2.0, "b"), (3.5, 4.0, "c")]
    assert core.close_caption_gaps([]) == []


# ------------------------------------------------------------------ parallel-build + series support
def test_to_speech_accepts_per_episode_extras():
    """Episodes add their own pronunciations without editing the shared table; extras run first."""
    assert core.to_speech("DeltaNet and RoPE", extra=[(r"\bDeltaNet\b", "delta net")]) == "delta net and rope"
    assert core.to_speech("RoPE") == "rope"


def test_parse_and_merge_srt_with_offsets():
    a = core.build_srt([(0.0, 1.0, "first"), (1.5, 2.5, "two\nlines")])
    b = core.build_srt([(0.25, 1.0, "third")])
    assert core.parse_srt(a) == [(0.0, 1.0, "first"), (1.5, 2.5, "two\nlines")]
    merged = core.parse_srt(core.merge_srts([(a, 0.0), (b, 10.0)]))
    assert merged[-1] == (10.25, 11.0, "third")
    assert [c[2] for c in merged] == ["first", "two\nlines", "third"]


def test_series_chapters_prefix_and_offset():
    eps = [("Ep 0 · Foundations", 0.0, [(0.0, "Introduction"), (61.0, "0.1  Tokens")]),
           ("Ep 1 · GPT-2", 600.0, [(0.0, "Introduction"), (30.0, "1.1  Step 1")])]
    ch = core.series_chapters(eps)
    assert ch == [(0.0, "Ep 0 · Foundations"), (61.0, "Ep 0 · 0.1  Tokens"),
                  (600.0, "Ep 1 · GPT-2"), (630.0, "Ep 1 · 1.1  Step 1")]


def test_episode_registry_discovers_modules_in_order():
    """Episodes are found by file name (no shared registry to edit) and sorted by ORDER."""
    from tutor import registry
    eps = registry.discover()
    keys = [e.key for e in eps]
    assert "00" in keys
    assert [e.order for e in eps] == sorted(e.order for e in eps)
    ep0 = registry.get("00")
    assert ep0.module.CHAPTER.__name__ == "foundations"
    import pytest
    with pytest.raises(KeyError):
        registry.get("99")


def test_registry_can_load_one_episode_without_importing_others():
    """Parallel builders: loading episode X must not import (possibly half-written) episode Y."""
    import sys as _sys
    from tutor import registry
    assert registry.file_key("ep01_gpt2_block") == "01" and registry.file_key("epintro_start_here") == "intro"
    only = registry.discover(["00"])
    assert [e.key for e in only] == ["00"]
    assert registry.discover(["nope"]) == []


def test_render_slot_lock_is_exclusive(tmp_path):
    from tutor.slots import render_slot
    with render_slot(str(tmp_path), n=1, wait=0) as a:
        assert a == 0
        import pytest
        with pytest.raises(TimeoutError):
            with render_slot(str(tmp_path), n=1, wait=0):
                pass
    with render_slot(str(tmp_path), n=1, wait=0) as b:      # released again
        assert b == 0


def test_episode_without_number_is_labelled_by_title():
    """Start Here has no episode number: its label (file title, full-course chapters) is just the title."""
    from tutor.episode import Episode
    assert Episode("", "Start Here").label == "Start Here"
    assert Episode("3", "Better parts").label == "Episode 3 · Better parts"


def test_episode_card_without_number_renders():
    from tutor import visuals as V
    img = V.card_episode("", "Start Here", "How this course works", ["One", "Two"])
    assert img.size == (1920, 1080)
