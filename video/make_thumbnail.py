"""YouTube thumbnails (1280x720) for the full course. Attention pattern = real TinyGPT2 output from src/llm_arch."""
import sys
sys.path[:0] = ["src"]
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from llm_arch.gpt2 import TinyGPT2

W, H = 1280, 720
OUT = "video/out/youtube"
IMPACT = "/System/Library/Fonts/Supplemental/Impact.ttf"
AVENIR = "/System/Library/Fonts/Avenir Next.ttc"
NAVY1, NAVY2 = (11, 22, 42), (27, 52, 92)
GOLD, WHITE = (255, 196, 46), (255, 255, 255)


def font(path, size, index=0):
    return ImageFont.truetype(path, size, index=index)


def avenir_heavy(size):
    for i in range(12):           # pick the Heavy face from the collection
        f = ImageFont.truetype(AVENIR, size, index=i)
        if "Heavy" in " ".join(f.getname()):
            return f
    return ImageFont.truetype(AVENIR, size)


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
    big = font(IMPACT, 150)
    text_shadow(base, (52, 130), "LLM", big, WHITE)
    text_shadow(base, (52, 285), "ARCHITECTURES", font(IMPACT, 92), WHITE)
    text_shadow(base, (58, 420), "GPT-2  →  DEEPSEEK V4", font(IMPACT, 62), GOLD)
    text_shadow(base, (58, 520), "STEP BY STEP", font(IMPACT, 62), (200, 214, 235))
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
    text_shadow(base, (55, 60), "HOW EVERY", font(IMPACT, 118), WHITE)
    text_shadow(base, (55, 190), "MODERN LLM", font(IMPACT, 118), GOLD)
    text_shadow(base, (55, 320), "IS BUILT", font(IMPACT, 118), WHITE)
    pill(base, (60, 490), "3.5-HOUR FULL COURSE", avenir_heavy(40))
    ImageDraw.Draw(base).text((62, 580), "GPT-2 · Llama · DeepSeek · Kimi · Qwen", font=avenir_heavy(36),
                              fill=(200, 214, 235))
    return base.convert("RGB")


a, b = variant_a(), variant_b()
a.save(f"{OUT}/thumbnail_A.png", optimize=True)
b.save(f"{OUT}/thumbnail_B.png", optimize=True)
# review sheet: both at full size, and at the size of a phone search result (246x138)
sheet = Image.new("RGB", (W, 2 * H + 170), (240, 240, 240))
sheet.paste(a.resize((W // 2, H // 2)), (0, 0)); sheet.paste(b.resize((W // 2, H // 2)), (W // 2, 0))
sa, sb = a.resize((246, 138), Image.LANCZOS), b.resize((246, 138), Image.LANCZOS)
sheet.paste(sa, (40, H // 2 + 20)); sheet.paste(sb, (W // 2 + 40, H // 2 + 20))
sheet = sheet.crop((0, 0, W, H // 2 + 180))
sheet.save(f"{OUT}/thumbnail_review.png")
import os
print({f: os.path.getsize(f"{OUT}/{f}") // 1024 for f in os.listdir(OUT)}, "KB")
