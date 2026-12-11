"""Checks every tutorial episode found in video/episodes/ (one parametrized case per episode).

Agents building episodes in parallel never edit this file: a new episode module is picked up automatically.
"""
import os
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
    info, ep = built
    assert ep.number and ep.title
    assert callable(info.module.CHAPTER)


def test_episode_length_and_structure(built):
    info, ep = built
    words = sum(len(b.say.split()) for b in ep.beats)
    lo, hi = getattr(info.module, "WORDS", WORDS)
    assert lo <= words <= hi, f"episode {info.key}: {words} narration words, expected {lo}-{hi}"
    assert sum(b.section is not None for b in ep.beats) >= 3
    assert ep.beats[-1].section is None or ep.beats[-1].section == "Recap" or len(ep.beats) > 1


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
