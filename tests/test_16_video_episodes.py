"""Checks every tutorial episode found in video/episodes/ (one parametrized case per episode).

Agents building episodes in parallel never edit this file: a new episode module is picked up automatically.
"""
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "video"), os.path.join(ROOT, "scripts"), os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from tutor import registry  # noqa: E402
from tutor.episode import FigureView  # noqa: E402
from tutor.recorder import record  # noqa: E402

# VIDEO_EPISODES=01,02 limits the run (and the imports) to those episodes, for parallel builders.
_ONLY = [k for k in os.environ.get("VIDEO_EPISODES", "").split(",") if k] or None
EPISODES = registry.discover(_ONLY)
WORDS = (1100, 2600)          # about 8 to 16 minutes of narration; a module may set WORDS = (lo, hi)


@pytest.fixture(scope="module", params=[e.key for e in EPISODES], ids=[f"ep{e.key}" for e in EPISODES])
def built(request):
    info = registry.get(request.param)
    return info, info.module.build()


def test_episode_metadata(built):
    """Numbered episodes are labelled "Episode N · Title"; Start Here has no number ("") and is just its title."""
    info, ep = built
    assert ep.title and ep.number == ep.number.strip()
    assert ep.label == (f"Episode {ep.number} · {ep.title}" if ep.number else ep.title)
    assert callable(info.module.CHAPTER)


def test_episode_length_and_structure(built):
    info, ep = built
    words = sum(len(b.say.split()) for b in ep.beats)
    lo, hi = getattr(info.module, "WORDS", WORDS)
    assert lo <= words <= hi, f"episode {info.key}: {words} narration words, expected {lo}-{hi}"
    assert sum(b.section is not None for b in ep.beats) >= 3
    assert [b.section for b in ep.beats if b.section][-1] == "Recap", f"episode {info.key} must end with a Recap"


def test_speech_has_no_unhandled_symbols(built):
    """Kokoro reads unknown symbols literally (or not at all): every non-ASCII character needs a spoken form."""
    from tutor.core import split_sentences, to_speech
    info, ep = built
    left = {ch for b in ep.beats for s in split_sentences(b.say) for ch in to_speech(s, ep.speech) if ord(ch) > 127}
    assert not left, f"episode {info.key}: add a pronunciation for {sorted(left)}"


def test_committed_srt_matches_narration(built):
    """video/out/episode_<KEY>.srt is committed: it must still be the captions the current narration produces."""
    from tutor.core import parse_srt, split_caption, split_sentences
    info, ep = built
    path = os.path.join(ROOT, "video", "out", f"episode_{info.key}.srt")
    if not os.path.exists(path):
        pytest.skip(f"no committed captions for episode {info.key}")
    with open(path, encoding="utf-8") as fh:
        committed = [text for _, _, text in parse_srt(fh.read())]
    expected = [c for b in ep.beats for s in split_sentences(b.say) for c in split_caption(s)]
    if committed != expected:   # a measured rounding error may be spoken with other digits on another machine
        assert _without_measured_noise(committed) == _without_measured_noise(expected), \
            f"episode {info.key}: narration changed since its captions were rendered"


_NUMBER_WORD = r"(?:\d+(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine)(?: point(?: (?:zero|one|two|three|four|five|six|seven|eight|nine))+)?"
_MEASURED_NOISE = re.compile(rf"\b{_NUMBER_WORD} times ten to the minus (?:\d+|[a-z]+)\b")


def _without_measured_noise(captions):
    """Captions joined into one text, with every measured float error ("4.4 times ten to the minus
    16") replaced by a placeholder. Its digits depend on the machine's BLAS and NumPy build, so a
    clone on Linux speaks different digits than the Mac that rendered the committed captions."""
    return _MEASURED_NOISE.sub("<measured error>", " ".join(" ".join(captions).split()))


def test_only_measured_float_errors_are_allowed_to_differ():
    """The tolerance in test_committed_srt_matches_narration covers rounding-noise digits and nothing else."""
    a = ["The error is 4.4 times ten to the minus 16.", "Then nine times ten to the", "minus sixteen here."]
    assert _without_measured_noise(a) == _without_measured_noise(
        ["The error is 6.7 times ten to the minus 15.", "Then three times ten to the minus", "fifteen here."])
    assert _without_measured_noise(a) != _without_measured_noise(
        ["The error is 4.4 times ten to the minus 16.", "Then nine times ten to the", "minus sixteen there."])
    assert _without_measured_noise(["within ten to the minus ten."]) == "within ten to the minus ten."


def test_every_chapter_figure_is_shown(built):
    info, ep = built
    wanted = {f["tag"] for f in record(info.module.CHAPTER).figures()}
    shown = {b.visual.block["tag"] for b in ep.beats if isinstance(b.visual, FigureView)}
    assert wanted <= shown, f"episode {info.key} never shows figures {sorted(wanted - shown)}"


def test_every_beat_renders(built):
    """Every visual draws at the start and end of its beat without errors and at the right size."""
    from tutor import visuals as V
    _, ep = built
    prev = None
    for b in ep.beats:
        b.visual.link(prev)
        prev = b.visual
        for p in ((0.0, 1.0) if b.visual.anim else (1.0,)):
            img = b.visual.frame(p)
            assert img.size == ((1920, 1080) if b.visual.full else (V.CONTENT[2], V.CONTENT[3]))
