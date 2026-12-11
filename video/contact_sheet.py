"""Tile episode stills into contact sheets for visual review.

    python video/contact_sheet.py 01            # video/build/ep01/sheets/sheet_01.png, sheet_02.png ...
    python video/contact_sheet.py 01 --per=6    # beats per sheet (default 6, 2 columns)
"""
from __future__ import annotations

import glob
import os
import sys

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    per = int(next((a.split("=")[1] for a in argv if a.startswith("--per=")), 6))
    if len(args) != 1:
        print(__doc__)
        return 2
    key = args[0]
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
