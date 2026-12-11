"""YouTube thumbnails (1280x720) for the full course. Attention pattern = real TinyGPT2 output from src/llm_arch.

    python video/make_thumbnail.py                    # video/out/youtube/thumbnail_A.png, thumbnail_B.png
    python video/make_thumbnail.py --out=DIR          # somewhere else
    python video/make_thumbnail.py --review=PATH      # review sheet (default video/build/thumbnail_review.png)

The committed thumbnails use the macOS fonts Impact and Avenir Next Heavy. Where those are missing (Linux,
most Windows installs) the script says so and falls back to DejaVu Sans Bold, which ships with matplotlib:
the layout is the same, the lettering is not.
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))

from llm_arch.gpt2 import TinyGPT2  # noqa: E402

W, H = 1280, 720
OUT = os.path.join(HERE, "out", "youtube")
REVIEW = os.path.join(HERE, "build", "thumbnail_review.png")      # video/build/ is git-ignored
# The first path that exists wins (macOS, Windows, Linux with the MS core fonts); else the DejaVu fallback.
IMPACT = ["/System/Library/Fonts/Supplemental/Impact.ttf", "C:/Windows/Fonts/impact.ttf",
          "/usr/share/fonts/truetype/msttcorefonts/Impact.ttf"]
AVENIR = ["/System/Library/Fonts/Avenir Next.ttc"]
NAVY1, NAVY2 = (11, 22, 42), (27, 52, 92)
GOLD, WHITE = (255, 196, 46), (255, 255, 255)
_FOUND: dict = {}


def find_font(candidates, what):
    """The first candidate that exists, else matplotlib's bundled DejaVu Sans Bold (with a note saying so)."""
    key = (tuple(candidates), what)
    if key not in _FOUND:
        path = next((c for c in candidates if os.path.exists(c)), None)
        if path is None:
            from matplotlib import font_manager
            path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"),
                                         fallback_to_default=False)
            print(f"NOTE: {what} not found (looked in {', '.join(candidates)}); using {os.path.basename(path)} "
                  "(DejaVu Sans Bold), so the thumbnails will not match the committed ones")
        _FOUND[key] = path
    return _FOUND[key]


def _truetype(path, size, index=0):
    try:
        return ImageFont.truetype(path, size, index=index)
    except OSError as e:
        raise RuntimeError(f"cannot open font {path} (face {index}): {e}") from None


def font(size):
    """The headline font (Impact)."""
    return _truetype(find_font(IMPACT, "Impact"), size)


def avenir_heavy(size):
    path = find_font(AVENIR, "Avenir Next")
    if not path.lower().endswith(".ttc"):     # the fallback is a single-face file
        return _truetype(path, size)
    for i in range(12):           # pick the Heavy face from the collection
        f = _truetype(path, size, index=i)
        if "Heavy" in " ".join(f.getname()):
            return f
    return _truetype(path, size)


def background():
    y = np.linspace(0, 1, H)[:, None, None]
    x = np.linspace(0, 1, W)[None, :, None]
    t = np.clip(0.55 * y + 0.45 * x, 0, 1)
    arr = (np.array(NAVY1) * (1 - t) + np.array(NAVY2) * t).astype(np.uint8)
    return Image.fromarray(np.broadcast_to(arr, (H, W, 3)).copy())


def attention(n=12):
    """The most peaked real head over a few seeds/prompts, row-normalised and sharpened for contrast."""
    best, best_score = None, -1
    for seed in range(8):
        np.random.seed(seed)
        m = TinyGPT2()
        _, att = m.forward([int(t) for t in np.random.default_rng(seed).integers(1, 50, n)], return_attention=True)
        for layer in att:
            for a in np.asarray(layer):
                r = a / a.max(axis=1, keepdims=True)
                score = np.tril(r, -1)[np.tril_indices(n, -1)].std()
                if score > best_score:
                    best, best_score = r, score
    return best ** 1.6


def heatmap(size, n=12):
    a = attention(n)
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cell, gap = size / n, max(3, size // 120)
    for i in range(n):
        for j in range(n):
            x0, y0 = j * cell + gap / 2, i * cell + gap / 2
            box = [x0, y0, x0 + cell - gap, y0 + cell - gap]
            if j > i:                                     # the future: masked
                d.rounded_rectangle(box, radius=cell * 0.18, fill=(255, 255, 255, 18))
                continue
            v = float(a[i, j])
            col = tuple(int(c0 + (c1 - c0) * v) for c0, c1 in zip((40, 70, 120), GOLD)) + (255,)
            d.rounded_rectangle(box, radius=cell * 0.18, fill=col)
    return img


def glow(img, radius=22, strength=0.9):
    g = img.filter(ImageFilter.GaussianBlur(radius))
    alpha = g.split()[-1].point(lambda p: int(p * strength))
    g.putalpha(alpha)
    return g


def text_shadow(base, xy, txt, f, fill, shadow=(0, 0, 0), off=5, blur=6):
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).text((xy[0] + off, xy[1] + off), txt, font=f, fill=shadow + (200,))
    base.alpha_composite(layer.filter(ImageFilter.GaussianBlur(blur)))
    ImageDraw.Draw(base).text(xy, txt, font=f, fill=fill)


def pill(base, xy, txt, f, bg=GOLD, fg=NAVY1, pad=(22, 10)):
    d = ImageDraw.Draw(base)
    l, t, r, b = d.textbbox((0, 0), txt, font=f)
    w, h = r - l + 2 * pad[0], b - t + 2 * pad[1]
    d.rounded_rectangle([xy[0], xy[1], xy[0] + w, xy[1] + h], radius=h // 2, fill=bg)
    d.text((xy[0] + pad[0] - l, xy[1] + pad[1] - t), txt, font=f, fill=fg)
    return w, h


def variant_a():
    """Text left, glowing causal attention matrix right."""
    base = background().convert("RGBA")
    hm = heatmap(540)
    base.alpha_composite(glow(hm), (705, 105))
    base.alpha_composite(hm, (705, 90))
    pill(base, (60, 58), "FULL COURSE  ·  3.5 HOURS", avenir_heavy(34))
    big = font(150)
    text_shadow(base, (52, 130), "LLM", big, WHITE)
    text_shadow(base, (52, 285), "ARCHITECTURES", font(92), WHITE)
    text_shadow(base, (58, 420), "GPT-2  →  DEEPSEEK V4", font(62), GOLD)
    text_shadow(base, (58, 520), "STEP BY STEP", font(62), (200, 214, 235))
    return base.convert("RGB")


def variant_b():
    """Big question hook over a faded matrix."""
    base = background().convert("RGBA")
    hm = heatmap(700)
    hm.putalpha(hm.split()[-1].point(lambda p: int(p * 0.55)))
    base.alpha_composite(glow(hm, 30, 0.6), (600, 20))
    base.alpha_composite(hm, (600, 10))
    shade = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(shade).rectangle([0, 0, 760, H], fill=NAVY1 + (150,))
    base.alpha_composite(shade.filter(ImageFilter.GaussianBlur(60)))
    text_shadow(base, (55, 60), "HOW EVERY", font(118), WHITE)
    text_shadow(base, (55, 190), "MODERN LLM", font(118), GOLD)
    text_shadow(base, (55, 320), "IS BUILT", font(118), WHITE)
    pill(base, (60, 490), "3.5-HOUR FULL COURSE", avenir_heavy(40))
    ImageDraw.Draw(base).text((62, 580), "GPT-2 · Llama · DeepSeek · Kimi · Qwen", font=avenir_heavy(36),
                              fill=(200, 214, 235))
    return base.convert("RGB")


def review_sheet(a, b):
    """Both thumbnails at half size, and at the size of a phone search result (246x138)."""
    sheet = Image.new("RGB", (W, 2 * H + 170), (240, 240, 240))
    sheet.paste(a.resize((W // 2, H // 2)), (0, 0))
    sheet.paste(b.resize((W // 2, H // 2)), (W // 2, 0))
    sa, sb = a.resize((246, 138), Image.LANCZOS), b.resize((246, 138), Image.LANCZOS)
    sheet.paste(sa, (40, H // 2 + 20))
    sheet.paste(sb, (W // 2 + 40, H // 2 + 20))
    return sheet.crop((0, 0, W, H // 2 + 180))


def main(argv):
    p = argparse.ArgumentParser(prog="python video/make_thumbnail.py", allow_abbrev=False,
                                description="Draw the two YouTube thumbnails for the full course.")
    p.add_argument("--out", default=OUT, help="output folder (default video/out/youtube)")
    p.add_argument("--review", default=REVIEW, help="review sheet path (default video/build/thumbnail_review.png)")
    try:
        args = p.parse_args(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2
    try:
        a, b = variant_a(), variant_b()
    except RuntimeError as e:
        print(f"ERROR: {e}")
        return 1
    os.makedirs(args.out, exist_ok=True)
    written = []
    for name, img in (("thumbnail_A.png", a), ("thumbnail_B.png", b)):
        written.append(os.path.join(args.out, name))
        img.save(written[-1], optimize=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.review)), exist_ok=True)
    review_sheet(a, b).save(args.review)
    written.append(args.review)
    print({os.path.basename(f): os.path.getsize(f) // 1024 for f in written}, "KB")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
