"""Find episode modules by file name, so parallel builders never edit a shared list.

An episode module is video/episodes/ep<KEY>_<slug>.py and defines:
    KEY = "01"          # used on the command line and in output names (episode_01.mp4)
    ORDER = 1           # position in the full course (Start Here is -1)
    CHAPTER = ch_basics.gpt_block   # the guide chapter it teaches
    def build() -> tutor.episode.Episode
"""
from __future__ import annotations

import glob
import importlib
import os
from dataclasses import dataclass
from types import ModuleType

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REQUIRED = ("KEY", "ORDER", "CHAPTER", "build")


@dataclass(frozen=True)
class EpisodeInfo:
    key: str
    order: int
    name: str
    module: ModuleType


def file_key(name: str) -> str:
    """ep01_gpt2_block -> "01"; the key is the part of the file name between "ep" and the first "_"."""
    return name[2:].split("_", 1)[0]


def available_keys() -> list[str]:
    """Every episode KEY, read from the file names only (no episode module is imported)."""
    return [file_key(os.path.splitext(os.path.basename(p))[0])
            for p in sorted(glob.glob(os.path.join(HERE, "episodes", "ep*.py")))]


def resolve_key(arg: str) -> str:
    """A KEY as typed on the command line -> the KEY in the file name: "intro" and "00" stay, "0" -> "00"."""
    return arg if arg in available_keys() else arg.zfill(2)


def discover(keys=None) -> list[EpisodeInfo]:
    """All episodes (or only `keys`), sorted by ORDER. Only the selected files are imported."""
    found = []
    for path in sorted(glob.glob(os.path.join(HERE, "episodes", "ep*.py"))):
        name = os.path.splitext(os.path.basename(path))[0]
        if keys is not None and file_key(name) not in keys:
            continue
        mod = importlib.import_module(f"episodes.{name}")
        missing = [a for a in REQUIRED if not hasattr(mod, a)]
        if missing:
            raise ValueError(f"episodes/{name}.py is missing {', '.join(missing)}")
        if str(mod.KEY) != file_key(name):
            raise ValueError(f"episodes/{name}.py: KEY {mod.KEY!r} must match its file name ({file_key(name)!r})")
        found.append(EpisodeInfo(str(mod.KEY), int(mod.ORDER), name, mod))
    keys_found = [e.key for e in found]
    dupes = {k for k in keys_found if keys_found.count(k) > 1}
    if dupes:
        raise ValueError(f"duplicate episode KEY: {sorted(dupes)}")
    return sorted(found, key=lambda e: e.order)


def get(key: str) -> EpisodeInfo:
    found = discover([key])
    if not found:
        raise KeyError(f"no episode with KEY {key!r}")
    return found[0]
