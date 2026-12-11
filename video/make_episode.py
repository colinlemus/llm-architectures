"""Build tutorial episodes from the guide.

    python video/make_episode.py --list             # episodes found in video/episodes/
    python video/make_episode.py 00                 # render video/out/episode_00.mp4 (+ .srt)
    python video/make_episode.py 00 --stills        # one PNG per beat, no audio (fast layout check)
    python video/make_episode.py 00 --voice=am_michael --speed=1.05
    python video/make_episode.py 00 --no-captions   # no burned-in captions (soft track + .srt still made)
    python video/make_episode.py 00 --slots=4       # max full renders at once across processes (default 4)

Narration uses Kokoro, which runs locally with no account (pip install kokoro soundfile); video uses ffmpeg.
--stills needs neither. A full render checks for both before it starts.
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from tutor import deps, registry  # noqa: E402
from tutor.episode import render  # noqa: E402
from tutor.slots import render_slot  # noqa: E402
from tutor.tts import Narrator  # noqa: E402


def out_path(key: str) -> str:
    return os.path.join(HERE, "out", f"episode_{key}.mp4")


def _speed(text: str) -> float:
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not 0.5 <= v <= 2.0:
        raise argparse.ArgumentTypeError("must be between 0.5 and 2.0")
    return v


def _positive_int(text: str) -> int:
    try:
        v = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {text!r}") from None
    if v < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return v


def parser() -> argparse.ArgumentParser:
    # allow_abbrev=False: otherwise argparse would read the typo --still as --stills, and an unknown
    # option must never fall through to a full render (minutes of narration and encoding).
    p = argparse.ArgumentParser(prog="python video/make_episode.py", allow_abbrev=False,
                                description="Render one tutorial episode (see video/README.md).")
    p.add_argument("key", nargs="?", help="episode KEY: 00 (or 0), 01, ..., intro")
    p.add_argument("--list", action="store_true", help="list the episodes and whether they are rendered")
    p.add_argument("--stills", action="store_true", help="one PNG per beat, no audio (needs no Kokoro or ffmpeg)")
    p.add_argument("--no-captions", action="store_true", help="no burned-in captions (soft track + .srt still made)")
    p.add_argument("--voice", default="af_heart", help="Kokoro voice (default af_heart)")
    p.add_argument("--speed", type=_speed, default=1.0, help="speaking speed, 0.5 to 2.0 (default 1.0)")
    p.add_argument("--slots", type=_positive_int, default=4,
                   help="max full renders at once across processes (default 4)")
    return p


def main(argv):
    try:
        args = parser().parse_args(argv)
    except SystemExit as e:                  # argparse already printed usage and the problem
        return e.code if isinstance(e.code, int) else 2
    if args.list:
        for e in registry.discover():
            done = "rendered" if os.path.exists(out_path(e.key)) else "-"
            print(f"{e.key:>6}  order {e.order:>3}  {e.name:<34} {done}")
        return 0
    keys = registry.available_keys()
    if args.key is None:
        parser().print_usage()
        print(f"episodes available: {', '.join(keys)}")
        return 2
    try:
        info = registry.get(registry.resolve_key(args.key))
    except KeyError as e:
        print(f"ERROR: {e.args[0]}. Available: {', '.join(keys)}")
        return 2
    if not args.stills and deps.report(deps.render_requirements()):
        return 1
    ep = info.module.build()
    narrator = Narrator(os.path.join(HERE, "build", "tts_cache"), voice=args.voice, speed=args.speed)
    work = os.path.join(HERE, "build", f"ep{info.key}")
    if args.stills:
        render(ep, out_path(info.key), narrator, work, stills_only=True)
        return 0
    with render_slot(os.path.join(HERE, "build", "locks"), n=args.slots) as slot:
        print(f"render slot {slot} acquired")
        render(ep, out_path(info.key), narrator, work, captions=not args.no_captions)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
