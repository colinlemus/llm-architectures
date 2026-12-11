"""Build tutorial episodes from the guide.

    python video/make_episode.py --list             # episodes found in video/episodes/
    python video/make_episode.py 00                 # render video/out/episode_00.mp4 (+ .srt)
    python video/make_episode.py 00 --stills        # one PNG per beat, no audio (fast layout check)
    python video/make_episode.py 00 --voice=am_michael --speed=1.05
    python video/make_episode.py 00 --no-captions   # no burned-in captions (soft track + .srt still made)
    python video/make_episode.py 00 --slots=4       # max full renders at once across processes (default 4)

Narration uses Kokoro on this machine (pip install kokoro soundfile); video uses ffmpeg.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from tutor import registry  # noqa: E402
from tutor.episode import render  # noqa: E402
from tutor.slots import render_slot  # noqa: E402
from tutor.tts import Narrator  # noqa: E402


def out_path(key: str) -> str:
    return os.path.join(HERE, "out", f"episode_{key}.mp4")


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], True) for a in argv if a.startswith("--"))
    if opts.get("list"):
        eps = registry.discover()
        for e in eps:
            done = "rendered" if os.path.exists(out_path(e.key)) else "-"
            print(f"{e.key:>6}  order {e.order:>3}  {e.name:<34} {done}")
        return 0
    keys = [registry.file_key(os.path.splitext(f)[0]) for f in sorted(os.listdir(os.path.join(HERE, "episodes")))
            if f.startswith("ep") and f.endswith(".py")]
    if len(args) != 1:
        print("usage: python video/make_episode.py <KEY> [--stills] [--no-captions] [--voice=NAME] [--speed=X]\n"
              f"episodes available: {', '.join(keys)}")
        return 2
    key = args[0] if args[0] in keys else args[0].zfill(2)
    try:
        info = registry.get(key)
    except KeyError as e:
        print(f"ERROR: {e}. Available: {', '.join(keys)}")
        return 2
    ep = info.module.build()
    narrator = Narrator(os.path.join(HERE, "build", "tts_cache"), voice=opts.get("voice", "af_heart"),
                        speed=float(opts.get("speed", 1.0)))
    work = os.path.join(HERE, "build", f"ep{info.key}")
    if opts.get("stills"):
        render(ep, out_path(info.key), narrator, work, stills_only=True)
        return 0
    with render_slot(os.path.join(HERE, "build", "locks"), n=int(opts.get("slots", 4))) as slot:
        print(f"render slot {slot} acquired")
        render(ep, out_path(info.key), narrator, work, captions=not opts.get("no-captions"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
