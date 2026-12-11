"""Tile episode stills into contact sheets for visual review.

    python video/contact_sheet.py 01            # video/build/ep01/sheets/sheet_01.png, sheet_02.png ...
    python video/contact_sheet.py 01 --per=6    # beats per sheet (default 6, 2 columns)
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from tutor.registry import resolve_key  # noqa: E402


def _positive_int(text: str) -> int:
    try:
        v = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {text!r}") from None
    if v < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return v


def main(argv):
    p = argparse.ArgumentParser(prog="python video/contact_sheet.py", allow_abbrev=False,
                                description="Tile an episode's stills (from make_episode.py KEY --stills).")
    p.add_argument("key", help="episode KEY: 00 (or 0), 01, ..., intro")
    p.add_argument("--per", type=_positive_int, default=6, help="beats per sheet (default 6, 2 columns)")
    try:
        args = p.parse_args(argv)            # every option is checked before any old sheet is deleted
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2
    key, per = resolve_key(args.key), args.per   # "0" -> "00", the same folder make_episode.py writes
    stills = sorted(glob.glob(os.path.join(HERE, "build", f"ep{key}", "stills", "beat_*.png")))
    if not stills:
        print(f"ERROR: no stills for episode {key}; run: python video/make_episode.py {key} --stills")
        return 1
    out_dir = os.path.join(HERE, "build", f"ep{key}", "sheets")
    os.makedirs(out_dir, exist_ok=True)
    for old in glob.glob(os.path.join(out_dir, "sheet_*.png")):
        os.remove(old)
    w, h, cols = 960, 540, 2
    for s, start in enumerate(range(0, len(stills), per)):
        batch = stills[start:start + per]
        rows = (len(batch) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * w, rows * (h + 24)), "black")
        for i, f in enumerate(batch):
            x, y = (i % cols) * w, (i // cols) * (h + 24)
            sheet.paste(Image.open(f).resize((w, h)), (x, y + 24))
            ImageDraw.Draw(sheet).text((x + 6, y + 4), os.path.basename(f), fill="white")
        path = os.path.join(out_dir, f"sheet_{s + 1:02d}.png")
        sheet.save(path)
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
