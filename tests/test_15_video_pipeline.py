"""The tutorial-video pipeline: pure helpers (timing, captions, chapters, camera, recording), a tiny real
render with a fake narrator, and the command-line tools. Render tests skip without ffmpeg/ffprobe/soundfile."""
import contextlib
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys

import numpy as np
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


# ------------------------------------------------------------------ SRT parsing is strict, never lossy
def test_srt_parse_keeps_cues_with_trailing_space_or_dot_milliseconds():
    """Hand-edited SRTs often have a trailing space after the timing line or '.' before the milliseconds."""
    assert core.parse_srt("1\n00:00:01,000 --> 00:00:02,000 \nhello\n") == [(1.0, 2.0, "hello")]
    assert core.parse_srt("1\n00:00:01.000 --> 00:00:02.500\nhello\n") == [(1.0, 2.5, "hello")]
    assert core.parse_srt("1\n00:00:01,000 --> 00:00:02,000\nhi\n \n2\n00:00:03,000 --> 00:00:04,000\nyo\n") == \
        [(1.0, 2.0, "hi"), (3.0, 4.0, "yo")]


def test_srt_parse_refuses_to_drop_cues_silently():
    """A timing line that cannot be read is an error, not a missing caption in the full-course merge."""
    bad = "1\n00:00:01,000 --> 00:00:02,000\nok\n\n2\n00:00:03,000 -> 00:00:04,000\nbroken arrow\n\n" \
          "3\n0:0:5,000 --> 00:00:06,000\nbad time\n"
    with pytest.raises(ValueError, match="timing"):
        core.parse_srt(bad)


def test_build_srt_rejects_text_that_would_split_a_cue():
    """A blank line ends a cue in SRT, so caption text containing one would be cut on reading."""
    with pytest.raises(ValueError):
        core.build_srt([(0.0, 1.0, "line one\n\nline three")])
    cues = [(0.0, 1.0, "first"), (1.5, 2.5, "two\nlines")]
    assert core.parse_srt(core.build_srt(cues)) == cues


def test_concat_entry_escapes_quotes_for_ffmpeg(tmp_path):
    """A checkout under /home/o'brien/ must not break the concat lists handed to ffmpeg."""
    assert core.concat_entry("/a/o'b/x.png") == "file '/a/o'\\''b/x.png'"
    if not shutil.which("ffprobe"):
        pytest.skip("ffprobe not installed")
    from PIL import Image
    d = tmp_path / "o'brien dir"
    d.mkdir()
    Image.new("RGB", (16, 16), "red").save(d / "x.png")
    lst = d / "list.txt"
    lst.write_text(core.concat_entry(str(d / "x.png")) + "\n", encoding="utf-8")
    r = subprocess.run(["ffprobe", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ------------------------------------------------------------------ frame template, camera links
def test_template_and_compose_frame_size_and_progress_bar():
    """Every frame is the template (header + progress bar) with the content pasted at PLACE."""
    from PIL import Image
    from tutor import visuals as V
    base = V.template("Episode 0 · X", "Sec", 0.5)
    assert base.size == (1920, 1080)
    bottom = base.convert("RGB")
    gold, grey = bottom.getpixel((int(0.25 * 1920), 1079)), bottom.getpixel((int(0.75 * 1920), 1079))
    assert max(abs(a - b) for a, b in zip(gold, (0xe0, 0xa4, 0x3a))) <= 3, gold
    assert max(abs(a - b) for a, b in zip(grey, (0xec, 0xee, 0xf2))) <= 3, grey
    x, y, w, h = V.PLACE
    out = V.compose(base, Image.new("RGB", (w, h), (255, 0, 0)))
    assert out.size == base.size and out is not base
    assert out.convert("RGB").getpixel((x + 5, y + 5)) == (255, 0, 0)
    assert out.convert("RGB").getpixel((x - 5, y + 5)) != (255, 0, 0)


def test_figure_views_link_into_camera_moves_or_crossfades():
    """Same figure, new camera: a 0.9 s camera move with no cross-fade. A different figure: a cross-fade."""
    from tutor.episode import FigureView
    a = FigureView({"tag": "1.1"}, cam=(0, 0, 1, 1))
    moved = FigureView({"tag": "1.1"}, cam=(0.2, 0.2, 0.8, 0.8))
    moved.link(a)
    assert moved.continues and moved.anim == 0.9 and moved.from_cam == a.cam
    same = FigureView({"tag": "1.1"}, cam=(0, 0, 1, 1))
    same.link(a)
    assert same.continues and same.anim == 0.0
    other = FigureView({"tag": "2.1"})
    other.link(a)
    assert not other.continues and other.anim == 0.0


# ------------------------------------------------------------------ narrator (Kokoro is faked)
def test_narrator_caches_and_validates(tmp_path):
    from tutor.tts import Narrator
    with pytest.raises(ValueError):
        Narrator(str(tmp_path), speed=3)
    calls = []

    def pipe(text, voice, speed):
        calls.append((text, voice, speed))
        yield None, None, np.ones(10)

    n = Narrator(str(tmp_path / "c"))
    n._pipe = pipe
    first = n.sentence("Hi.")
    assert len(calls) == 1 and len(os.listdir(tmp_path / "c")) == 1
    assert np.array_equal(n.sentence("Hi."), first) and len(calls) == 1        # cached: no second call
    other = Narrator(str(tmp_path / "c"), voice="am_michael")
    other._pipe = pipe
    other.sentence("Hi.")
    assert len(calls) == 2 and len(os.listdir(tmp_path / "c")) == 2            # voice is part of the key
    empty = Narrator(str(tmp_path / "e"))
    empty._pipe = lambda text, voice, speed: iter(())
    with pytest.raises(RuntimeError):
        empty.sentence("Nothing comes back.")


def test_loading_kokoro_does_not_silence_warnings_for_the_whole_process(tmp_path, monkeypatch):
    """Kokoro's import noise is hidden, but matplotlib/numpy warnings later in the render still show."""
    import types
    import warnings
    from tutor.tts import Narrator
    fake = types.ModuleType("kokoro")

    class KPipeline:
        def __init__(self, **kw):
            warnings.warn("noisy model warning")

    fake.KPipeline = KPipeline
    monkeypatch.setitem(sys.modules, "kokoro", fake)
    before = list(warnings.filters)
    Narrator(str(tmp_path))._pipeline()
    assert warnings.filters == before


# ------------------------------------------------------------------ a tiny real render (fake narrator)
HAVE_RENDER_TOOLS = (shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
                     and importlib.util.find_spec("soundfile") is not None)
needs_render_tools = pytest.mark.skipif(not HAVE_RENDER_TOOLS, reason="needs ffmpeg, ffprobe and soundfile")


class FakeNarrator:
    """Stands in for Kokoro: 0.3 s of a quiet tone per word, so timing is predictable and no model loads."""

    def __init__(self):
        self.calls = 0

    def sentence(self, text, extra=()):
        from tutor.tts import SR
        self.calls += 1
        n = int(0.3 * len(text.split()) * SR)
        return (0.1 * np.sin(np.arange(n) * 2 * np.pi * 220 / SR)).astype(np.float32)


def tiny_episode(section1="Part one", say1="Then a small animation runs."):
    """Three beats: a full-frame card, an animation (new section), a still (new section)."""
    from tutor import visuals as V
    from tutor.episode import Anim, Episode, Still
    ep = Episode("9", "Tiny")
    ep.add("A short opening line.", Still(lambda: V.card_episode("9", "Tiny", "A test", ["One"]), full=True))
    ep.add(say1, Anim(lambda s, p: s.text(1, 1, f"{p:.2f}", size=40), dur=1.0), section=section1)
    ep.add("And a still to finish.", Still(lambda: V.Slide().image()), section="Part two")
    return ep


def expected_total(ep):
    from tutor.episode import narrate
    from tutor.tts import SR
    audios, _ = narrate(ep, FakeNarrator())
    return core.total_duration(core.layout_beats([len(a) / SR for a in audios]))


def ffprobe_json(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-show_chapters", "-of", "json",
                        str(path)], check=True, capture_output=True, text=True, encoding="utf-8")
    return json.loads(r.stdout)


@pytest.fixture(scope="module")
def tiny_render(tmp_path_factory):
    import matplotlib
    matplotlib.use("Agg")
    from tutor.episode import render
    d = tmp_path_factory.mktemp("tiny")
    ep = tiny_episode()
    out = d / "out" / "episode_tiny.mp4"
    render(ep, str(out), FakeNarrator(), str(d / "work"))
    return ep, out, expected_total(tiny_episode())


@needs_render_tools
def test_render_tiny_episode_end_to_end(tiny_render):
    """The mp4 holds every frame of the timeline: the subtitle track must not cut the picture short."""
    _, out, total = tiny_render
    info = ffprobe_json(out)
    kinds = sorted(s["codec_type"] for s in info["streams"] if s["codec_type"] != "data")   # data = chapter track
    assert kinds == ["audio", "subtitle", "video"]
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next(s for s in info["streams"] if s["codec_type"] == "audio")
    assert int(v["nb_frames"]) == round(total * core.FPS), (v["nb_frames"], total)
    assert abs(float(a["duration"]) - total) < 0.05
    assert abs(float(info["format"]["duration"]) - total) < 0.05
    chapters = info["chapters"]
    assert [c["tags"]["title"] for c in chapters] == ["Introduction", "Part one", "Part two"]
    assert abs(float(chapters[-1]["end_time"]) - total) < 0.01
    assert info["format"]["tags"]["title"] == "Episode 9 · Tiny"
    assert out.with_suffix(".srt").exists()


@needs_render_tools
def test_render_writes_text_files_as_utf8_whatever_the_locale(tmp_path):
    """Captions and chapter titles are UTF-8 even where the default encoding is not (Windows cp1252, LC_ALL=C)."""
    script = tmp_path / "go.py"
    script.write_text(
        "import sys\n"
        f"sys.path[:0] = {[os.path.join(ROOT, 'video'), os.path.join(ROOT, 'scripts'), os.path.dirname(__file__)]!r}\n"
        "import matplotlib\nmatplotlib.use('Agg')\n"
        "from test_15_video_pipeline import FakeNarrator, tiny_episode\n"
        "from tutor.episode import render\n"
        "ep = tiny_episode(section1='LayerNorm → RMSNorm', say1='The loss ℓ goes down.')\n"
        "render(ep, sys.argv[1], FakeNarrator(), sys.argv[2])\n", encoding="utf-8")
    env = dict(os.environ, LC_ALL="C", LANG="C", PYTHONUTF8="0", PYTHONCOERCECLOCALE="0", PYTHONIOENCODING="utf-8")
    out, work = tmp_path / "ep.mp4", tmp_path / "work"
    r = subprocess.run([sys.executable, str(script), str(out), str(work)], env=env, capture_output=True, text=True,
                       encoding="utf-8")
    assert r.returncode == 0, r.stderr[-2000:]
    assert "ℓ" in (work / "captions.srt").read_text(encoding="utf-8")
    meta = (work / "chapters.txt").read_text(encoding="utf-8")
    assert "LayerNorm → RMSNorm" in meta and "Episode 9 · Tiny" in meta
    info = ffprobe_json(out)
    assert info["format"]["tags"]["title"] == "Episode 9 · Tiny"
    assert [c["tags"]["title"] for c in info["chapters"]][1] == "LayerNorm → RMSNorm"


def test_stills_mode_needs_no_ffmpeg_or_kokoro(tmp_path, monkeypatch):
    """--stills is the dependency-free layout check: one 1920x1080 PNG per beat, no narration, no mp4."""
    import matplotlib
    matplotlib.use("Agg")
    from PIL import Image
    from tutor.episode import render
    monkeypatch.setenv("PATH", "")
    ep = tiny_episode()
    sdir = render(ep, str(tmp_path / "ep.mp4"), None, str(tmp_path / "work"), stills_only=True)
    pngs = sorted(os.listdir(sdir))
    assert len(pngs) == len(ep.beats)
    assert {Image.open(os.path.join(sdir, p)).size for p in pngs} == {(1920, 1080)}
    assert not (tmp_path / "ep.mp4").exists()


def test_render_checks_soundfile_before_narrating(tmp_path, monkeypatch):
    """A missing soundfile is reported before minutes of narration, not after."""
    from tutor.episode import render
    monkeypatch.setitem(sys.modules, "soundfile", None)
    narrator = FakeNarrator()
    with pytest.raises(ImportError):
        render(tiny_episode(), str(tmp_path / "ep.mp4"), narrator, str(tmp_path / "work"))
    assert narrator.calls == 0


# ------------------------------------------------------------------ the command-line tools
def _import_fresh(name):
    sys.modules.pop(name, None)
    return importlib.import_module(name)


@pytest.fixture
def cli(monkeypatch):
    """make_episode with render, render slots and Kokoro stubbed out; records what would have run."""
    import make_episode as me
    calls = {"render": [], "slots": [], "narrator": []}

    def render(ep, out, narrator, work, stills_only=False, captions=True):
        calls["render"].append({"out": os.path.basename(out), "stills_only": stills_only, "captions": captions})

    @contextlib.contextmanager
    def render_slot(lock_dir, n=4):
        calls["slots"].append(n)
        yield 0

    class Narr:
        def __init__(self, cache_dir, voice="af_heart", speed=1.0):
            calls["narrator"].append((voice, speed))

    monkeypatch.setattr(me, "render", render)
    monkeypatch.setattr(me, "render_slot", render_slot)
    monkeypatch.setattr(me, "Narrator", Narr)
    return me, calls


@pytest.mark.parametrize("argv", [["00", "--still"], ["00", "--Stills"], ["00", "--stills=false"],
                                  ["00", "--no-captions=0"], ["00", "--speed=fast"], ["00", "--speed=3"],
                                  ["00", "--slots=0"], ["00", "--slots=x"], ["00", "01"]])
def test_make_episode_rejects_unknown_and_bad_options(cli, argv, capsys):
    """A typo must never start a full render (minutes of Kokoro + ffmpeg) or end in a traceback."""
    me, calls = cli
    assert me.main(argv) == 2
    assert calls["render"] == []
    assert "usage" in capsys.readouterr().err.lower()


def test_make_episode_valid_options_reach_render(cli, monkeypatch, capsys):
    me, calls = cli
    monkeypatch.setattr(me.deps, "render_requirements", lambda: [])
    assert me.main(["0", "--stills"]) == 0
    assert me.main(["intro", "--stills"]) == 0
    assert [c["out"] for c in calls["render"]] == ["episode_00.mp4", "episode_intro.mp4"]
    assert all(c["stills_only"] for c in calls["render"])
    assert me.main(["00", "--no-captions", "--voice=am_michael", "--speed=1.05", "--slots=2"]) == 0
    assert calls["render"][-1] == {"out": "episode_00.mp4", "stills_only": False, "captions": False}
    assert calls["narrator"][-1] == ("am_michael", 1.05) and calls["slots"] == [2]
    capsys.readouterr()
    assert me.main(["99"]) == 2
    assert "ERROR: no episode with KEY '99'. Available:" in capsys.readouterr().out
    assert me.main(["--list"]) == 0
    assert "ep00_foundations" in capsys.readouterr().out


def test_make_episode_checks_dependencies_before_any_work(cli, monkeypatch, capsys):
    """No ffmpeg / kokoro: one clear line each and exit 1, before narration starts; --stills still works."""
    me, calls = cli
    real_find_spec = importlib.util.find_spec
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "kokoro" else
                        real_find_spec(name, *a))
    assert me.main(["00"]) == 1
    out = capsys.readouterr().out
    assert calls["render"] == [] and calls["slots"] == []
    assert "ERROR: ffmpeg not found" in out and "pip install kokoro" in out
    assert me.main(["00", "--stills"]) == 0 and calls["render"][-1]["stills_only"]


def test_slots_module_imports_without_fcntl(tmp_path, monkeypatch):
    """Windows has no fcntl: the CLIs must still import, and the render slots lock with msvcrt instead."""
    import types
    monkeypatch.setitem(sys.modules, "fcntl", None)
    held = set()
    fake = types.ModuleType("msvcrt")
    fake.LK_NBLCK, fake.LK_UNLCK = 2, 0

    def locking(fd, mode, nbytes):
        key = os.fstat(fd).st_ino
        if mode == fake.LK_NBLCK:
            if key in held:
                raise PermissionError(13, "Permission denied")
            held.add(key)
        else:
            held.discard(key)

    fake.locking = locking
    monkeypatch.setitem(sys.modules, "msvcrt", fake)
    for name in ("tutor.slots", "make_episode", "make_series"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    me = importlib.import_module("make_episode")
    importlib.import_module("make_series")
    assert me.main(["--list"]) == 0
    from tutor.slots import render_slot
    with render_slot(str(tmp_path), n=1, wait=0) as a:
        assert a == 0
        with pytest.raises(TimeoutError):
            with render_slot(str(tmp_path), n=1, wait=0):
                pass
    with render_slot(str(tmp_path), n=1, wait=0) as b:
        assert b == 0
    assert not held


def test_contact_sheet_normalises_key_and_validates_per(tmp_path, monkeypatch, capsys):
    from PIL import Image
    cs = _import_fresh("contact_sheet")
    monkeypatch.setattr(cs, "HERE", str(tmp_path))
    stills = tmp_path / "build" / "ep00" / "stills"
    stills.mkdir(parents=True)
    for i in range(3):
        Image.new("RGB", (192, 108), "white").save(stills / f"beat_{i + 1:03d}.png")
    assert cs.main(["0"]) == 0
    sheet = tmp_path / "build" / "ep00" / "sheets" / "sheet_01.png"
    assert sheet.exists()
    before = sheet.read_bytes()
    for bad in (["00", "--per=0"], ["00", "--per=-2"], ["00", "--per=x"], ["00", "--bogus"]):
        assert cs.main(bad) == 2, bad
    assert sheet.read_bytes() == before                      # nothing deleted by a bad option
    capsys.readouterr()
    assert cs.main(["1"]) == 1
    assert "python video/make_episode.py 01 --stills" in capsys.readouterr().out


def _series(monkeypatch, tmp_path, parts):
    """Point make_series at `parts` ({key: mp4 path}) and a scratch output."""
    from types import SimpleNamespace
    ms = _import_fresh("make_series")
    monkeypatch.setattr(ms.registry, "discover", lambda keys=None: [SimpleNamespace(key=k) for k in parts])
    monkeypatch.setattr(ms, "out_path", lambda key: str(parts[key]))
    monkeypatch.setattr(ms, "HERE", str(tmp_path / "video"))
    monkeypatch.setattr(ms, "FINAL", str(tmp_path / "course.mp4"))
    return ms


@needs_render_tools
def test_make_series_joins_two_tiny_episodes(tiny_render, tmp_path, monkeypatch):
    """Chapters and captions of part 2 are offset by part 1's length; paths with quotes work."""
    _, out, total = tiny_render
    d = tmp_path / "o'brien dir"
    d.mkdir()
    parts = {}
    for k in ("a", "b"):
        shutil.copy(out, d / f"episode_{k}.mp4")
        shutil.copy(out.with_suffix(".srt"), d / f"episode_{k}.srt")
        parts[k] = d / f"episode_{k}.mp4"
    ms = _series(monkeypatch, tmp_path, parts)
    assert ms.main([]) == 0
    info = ffprobe_json(tmp_path / "course.mp4")
    part = float(ffprobe_json(out)["format"]["duration"])
    assert abs(float(info["format"]["duration"]) - 2 * part) < 0.1
    titles = [c["tags"]["title"] for c in info["chapters"]]
    assert titles == ["Episode 9 · Tiny", "Episode 9 · Part one", "Episode 9 · Part two"] * 2
    one = core.parse_srt(out.with_suffix(".srt").read_text(encoding="utf-8"))
    both = core.parse_srt((tmp_path / "course.srt").read_text(encoding="utf-8"))
    assert len(both) == 2 * len(one)
    assert both[len(one)][0] == pytest.approx(one[0][0] + part, abs=0.002)


@needs_render_tools
def test_make_series_without_any_srt(tiny_render, tmp_path, monkeypatch):
    """No captions anywhere: the course is joined without a subtitle track instead of failing in ffmpeg."""
    _, out, _ = tiny_render
    parts = {}
    for k in ("a", "b"):
        shutil.copy(out, tmp_path / f"episode_{k}.mp4")
        parts[k] = tmp_path / f"episode_{k}.mp4"
    ms = _series(monkeypatch, tmp_path, parts)
    assert ms.main([]) == 0
    streams = ffprobe_json(tmp_path / "course.mp4")["streams"]
    assert sorted(s["codec_type"] for s in streams if s["codec_type"] != "data") == ["audio", "video"]


def test_make_series_reports_bad_inputs_clearly(tmp_path, monkeypatch, capsys):
    (tmp_path / "episode_a.mp4").write_bytes(b"")
    ms = _series(monkeypatch, tmp_path, {"a": tmp_path / "episode_a.mp4"})
    monkeypatch.setattr(ms.deps, "series_requirements", lambda: [])
    monkeypatch.setattr(ms, "probe", lambda path: {"format": {"duration": "1.0"}, "streams": [
        {"codec_type": "video", "codec_name": "h264", "width": 8, "height": 8, "pix_fmt": "yuv420p",
         "r_frame_rate": "30/1"}]})
    assert ms.main([]) == 1
    assert "no audio stream" in capsys.readouterr().out
    assert ms.main(["--partail"]) == 2


def test_make_series_checks_ffmpeg_and_ffprobe_first(tmp_path, monkeypatch, capsys):
    (tmp_path / "episode_a.mp4").write_bytes(b"")
    ms = _series(monkeypatch, tmp_path, {"a": tmp_path / "episode_a.mp4"})
    monkeypatch.setenv("PATH", "")
    assert ms.main([]) == 1
    out = capsys.readouterr().out
    assert "ERROR: ffprobe not found" in out and "ERROR: ffmpeg not found" in out


def test_thumbnails_fall_back_to_a_bundled_font(tmp_path, monkeypatch, capsys):
    """Off macOS, Impact and Avenir are missing: the script says so and uses matplotlib's DejaVu Sans."""
    import matplotlib
    matplotlib.use("Agg")
    from PIL import Image
    monkeypatch.chdir(tmp_path)                 # paths must come from __file__, not the working directory
    monkeypatch.syspath_prepend(os.path.join(ROOT, "src"))
    mt = _import_fresh("make_thumbnail")
    monkeypatch.setattr(mt, "IMPACT", [str(tmp_path / "nope.ttf")])
    monkeypatch.setattr(mt, "AVENIR", [str(tmp_path / "nope.ttc")])
    assert mt.main([f"--out={tmp_path / 'yt'}", f"--review={tmp_path / 'review.png'}"]) == 0
    for name in ("thumbnail_A.png", "thumbnail_B.png"):
        assert Image.open(tmp_path / "yt" / name).size == (1280, 720)
    assert (tmp_path / "review.png").exists()
    assert "DejaVu" in capsys.readouterr().out


@pytest.mark.skipif(not os.path.exists("/System/Library/Fonts/Supplemental/Impact.ttf"), reason="macOS fonts only")
def test_thumbnails_reproduce_the_committed_ones(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    from PIL import Image, ImageChops
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(os.path.join(ROOT, "src"))
    mt = _import_fresh("make_thumbnail")
    assert mt.main([f"--out={tmp_path}", f"--review={tmp_path / 'review.png'}"]) == 0
    for name in ("thumbnail_A.png", "thumbnail_B.png"):
        committed = Image.open(os.path.join(ROOT, "video", "out", "youtube", name)).convert("RGB")
        assert ImageChops.difference(committed, Image.open(tmp_path / name).convert("RGB")).getbbox() is None


# ------------------------------------------------------------------ portability guards (static)
def _owned_python_files():
    for d, _, files in os.walk(os.path.join(ROOT, "video")):
        if "build" in d.split(os.sep) or "out" in d.split(os.sep):
            continue
        yield from (os.path.join(d, f) for f in files if f.endswith(".py"))
    yield os.path.join(ROOT, "scripts", "make_video_specs.py")


def test_every_text_file_is_opened_as_utf8():
    """open() without encoding= uses the locale's encoding (cp1252 on Windows), which cannot write → or ℓ."""
    import ast
    bad = []
    for path in _owned_python_files():
        with open(path, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "open":
                mode = node.args[1].value if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) else \
                    next((k.value.value for k in node.keywords if k.arg == "mode"), "r")
                if "b" not in mode and not any(k.arg == "encoding" for k in node.keywords):
                    bad.append(f"{os.path.relpath(path, ROOT)}:{node.lineno}")
    with open(os.path.join(ROOT, "video", "run_agents.sh"), encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            if "open(" in line and "encoding=" not in line:
                bad.append(f"video/run_agents.sh:{i}")
    assert bad == []


# ------------------------------------------------------------------ run_agents.sh
def _agents_sandbox(tmp_path, with_claude=False):
    """A copy of run_agents.sh in a scratch repo with one Draft spec, and a PATH without (or with) claude."""
    os.makedirs(tmp_path / "video")
    shutil.copy(os.path.join(ROOT, "video", "run_agents.sh"), tmp_path / "video" / "run_agents.sh")
    spec = tmp_path / "specs" / "004-ep01-gpt2-block"
    spec.mkdir(parents=True)
    (spec / "spec.md").write_text("# Ep 1\n\n**Status**: Draft\n", encoding="utf-8")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for tool in ("bash", "xargs", "tee", "grep", "sed", "date", "mkdir", "basename", "dirname", "cat", "rmdir",
                 "python3", "python", "env", "sleep"):
        found = shutil.which(tool)
        if found:
            os.symlink(found, bindir / tool)
    if with_claude:
        fake = bindir / "claude"
        fake.write_text("#!/bin/sh\nexit 3\n", encoding="utf-8")
        fake.chmod(0o755)
    return spec / "spec.md", str(bindir)


@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32", reason="needs bash")
def test_run_agents_fails_fast_without_the_claude_cli(tmp_path):
    """No claude CLI: exit 1 with a clear message and leave every spec untouched (never mark it Blocked)."""
    spec, path = _agents_sandbox(tmp_path)
    before = spec.read_text(encoding="utf-8")
    r = subprocess.run(["bash", str(tmp_path / "video" / "run_agents.sh")], env=dict(os.environ, PATH=path),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "claude" in (r.stdout + r.stderr) and "not found" in (r.stdout + r.stderr)
    assert spec.read_text(encoding="utf-8") == before
    assert not (spec.parent / "report.md").exists()


@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32", reason="needs bash")
def test_run_agents_dry_run_needs_no_claude(tmp_path):
    spec, path = _agents_sandbox(tmp_path)
    r = subprocess.run(["bash", str(tmp_path / "video" / "run_agents.sh"), "--dry-run"],
                       env=dict(os.environ, PATH=path), capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "would run: specs/004-ep01-gpt2-block" in r.stdout


@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32", reason="needs bash")
def test_run_agents_rejects_unknown_flags(tmp_path):
    """A mistyped flag must not be taken as a feature folder."""
    spec, path = _agents_sandbox(tmp_path)
    r = subprocess.run(["bash", str(tmp_path / "video" / "run_agents.sh"), "--dryrun"],
                       env=dict(os.environ, PATH=path), capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "unknown option" in (r.stdout + r.stderr)


@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32", reason="needs bash")
def test_run_agents_marks_blocked_after_two_real_agent_failures(tmp_path):
    """An agent that runs and fails twice is Blocked (spec FR-013), using python3 if python is absent."""
    spec, path = _agents_sandbox(tmp_path, with_claude=True)
    os.remove(os.path.join(path, "python")) if os.path.lexists(os.path.join(path, "python")) else None
    r = subprocess.run(["bash", str(tmp_path / "video" / "run_agents.sh")], env=dict(os.environ, PATH=path),
                       capture_output=True, text=True, timeout=120)
    assert "BLOCKED specs/004-ep01-gpt2-block" in r.stdout, r.stdout + r.stderr
    assert "**Status**: Blocked" in spec.read_text(encoding="utf-8")
