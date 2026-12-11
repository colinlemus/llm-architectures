"""Check the tools a command needs before it starts, so a missing ffmpeg is reported in the first second
instead of after minutes of narration and frame rendering. Each problem is one actionable line."""
from __future__ import annotations

import importlib.util
import shutil
import sys

_INSTALL_FFMPEG = "install it (macOS: brew install ffmpeg; Ubuntu/Debian: sudo apt install ffmpeg; " \
                  "Windows: winget install ffmpeg)"
TOOLS = {
    "ffmpeg": f"ffmpeg not found on PATH; {_INSTALL_FFMPEG}",
    "ffprobe": f"ffprobe not found on PATH (it ships with ffmpeg); {_INSTALL_FFMPEG}",
}
MODULES = {
    "kokoro": "the kokoro narration model is not installed; run: pip install kokoro soundfile "
              "(kokoro needs Python 3.10 to 3.12; its first run downloads the voice model)",
    "soundfile": "soundfile is not installed (writes the narration track); run: pip install soundfile",
}


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):       # e.g. a broken install, or sys.modules[name] set to None
        return False


def problems(tools=(), modules=()) -> list[str]:
    """One message per missing tool (looked up on PATH) or Python module (looked up without importing it)."""
    out = [TOOLS[t] for t in tools if shutil.which(t) is None]
    out += [MODULES[m] for m in modules if not _has_module(m)]
    if "kokoro" in modules and not _has_module("kokoro") and sys.version_info >= (3, 13):
        out.append(f"this is Python {sys.version_info[0]}.{sys.version_info[1]}; kokoro has no release for it yet, "
                   "so narrate with a Python 3.10 to 3.12 environment")
    return out


def render_requirements() -> list[str]:
    """A full episode render: Kokoro narration, soundfile for the audio track, ffmpeg to encode."""
    return problems(tools=("ffmpeg",), modules=("kokoro", "soundfile"))


def series_requirements() -> list[str]:
    """Joining episodes: ffprobe reads each episode, ffmpeg joins them."""
    return problems(tools=("ffprobe", "ffmpeg"))


def report(found: list[str]) -> int:
    """Print each problem as an ERROR line; 1 if there were any (the command's exit code), else 0."""
    for p in found:
        print(f"ERROR: {p}")
    return 1 if found else 0
