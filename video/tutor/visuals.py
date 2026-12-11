"""Everything that draws pixels: the frame template, title cards, slides, the figure camera.

Coordinates for slides are inches from the TOP-LEFT of the slide (100 px per inch), so a
1780 x 890 px content slide is 17.8 x 8.9 in. Figures from the guide are rendered by their
own draw functions on a letter page at high dpi, then trimmed and moved through by a camera.
"""
from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle
from PIL import Image, ImageChops, ImageDraw

from guide.layout import C, CALLOUTS, ML, PAGE_H, PAGE_W, TEXT_W, merge_line, parse_markup, props, text_width, wrap_runs

from .core import H, W, check_rect, fit_rect

DPI = 100
CONTENT = (70, 118, 1780, 892)          # x, y, w, h in px, top-left origin: the size slides are drawn at
PLACE = (130, 116, 1660, 832)           # where content is pasted: scaled a little to leave a caption strip
GOLD = "#e0a43a"
NAVY = C["band"]
INK = C["ink"]
MUTED = C["muted"]
ACCENT = C["accent"]


def to_image(fig: Figure) -> Image.Image:
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba())[..., :3].copy())


# ------------------------------------------------------------------ slide canvas
class Slide:
    """A matplotlib figure addressed in inches from the top-left corner."""

    def __init__(self, w_px: int = CONTENT[2], h_px: int = CONTENT[3], bg: str = "white"):
        self.fig = Figure(figsize=(w_px / DPI, h_px / DPI), dpi=DPI)
        self.fig.patch.set_facecolor(bg)
        self.w, self.h = w_px / DPI, h_px / DPI

    def _xy(self, x, y):
        return x / self.w, 1 - y / self.h

    def text(self, x, y, s, size=24, style="normal", color=INK, **kw):
        fx, fy = self._xy(x, y)
        return self.fig.text(fx, fy, s, **props(style, size, color), **kw)

    def rich(self, x, y, text, size=24, width=None, color=INK, lead=1.42, align="left") -> float:
        """Draw wrapped **bold** *italic* `code` $math$ text whose first line's top is at y. Returns y below."""
        width = width if width is not None else self.w - x - 0.4
        for line in wrap_runs(parse_markup(text), width * 72, size):
            base = y + size / 72
            xx = x if align == "left" else x + (width - sum(p[2] for p in line) / 72) / (2 if align == "center" else 1)
            for t, st in merge_line(line):
                self.text(xx, base, t, size=size, style=st, color=color, va="baseline", ha="left")
                xx += text_width(t, st, size) / 72
            y += size * lead / 72
        return y

    def lines_needed(self, text, size, width) -> int:
        return len(wrap_runs(parse_markup(text), width * 72, size))

    def box(self, x, y, w, h, fc="#ffffff", ec="none", lw=1.5, r=0.12, alpha=1.0, z=0):
        fx, fy = self._xy(x, y + h)
        self.fig.patches.append(FancyBboxPatch((fx, fy), w / self.w, h / self.h, transform=self.fig.transFigure,
                                               boxstyle=f"round,pad=0,rounding_size={r / self.h}", fc=fc, ec=ec,
                                               lw=lw, alpha=alpha, zorder=z))

    def rect(self, x, y, w, h, color, alpha=1.0, z=0):
        fx, fy = self._xy(x, y + h)
        self.fig.patches.append(Rectangle((fx, fy), w / self.w, h / self.h, transform=self.fig.transFigure,
                                          color=color, alpha=alpha, lw=0, zorder=z))

    def badge(self, x, y, n, color=ACCENT, size=18):
        fx, fy = self._xy(x, y)
        r = size / 72 * 0.85
        self.fig.patches.append(Ellipse((fx, fy), 2 * r / self.w, 2 * r / self.h, transform=self.fig.transFigure,
                                        fc=color, ec="none"))
        self.text(x, y, str(n), size=size, style="bold", color="white", ha="center", va="center")

    def axes(self, x, y, w, h):
        fx, fy = self._xy(x, y + h)
        return self.fig.add_axes([fx, fy, w / self.w, h / self.h])

    def canvas(self, x, y, w, h, xlim, ylim):
        ax = self.axes(x, y, w, h)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.axis("off")
        return ax

    def image(self) -> Image.Image:
        return to_image(self.fig)


def style_axes(ax, fs=15):
    ax.tick_params(labelsize=fs, colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b6bdc9")
    ax.grid(True, color="#eceef2", lw=0.8)
    ax.set_axisbelow(True)
    return ax


# ------------------------------------------------------------------ frame template
_TEMPLATES: dict = {}


def template(ep_label: str, section: str, progress: float) -> Image.Image:
    key = (ep_label, section, round(progress, 3))
    if key in _TEMPLATES:
        return _TEMPLATES[key]
    s = Slide(W, H, bg="#ffffff")
    s.rect(0, 0, W / DPI, 0.92, NAVY)
    s.rect(0, 0.92, W / DPI, 0.05, GOLD)
    s.text(0.7, 0.36, ep_label.upper(), size=13, style="bold", color="#9fb6d8", va="center")
    s.text(0.7, 0.66, section, size=21, style="bold", color="white", va="center")
    s.text(W / DPI - 0.7, 0.5, "LLM Architectures, Step by Step", size=13, color="#d6e0ef", va="center", ha="right")
    s.rect(0, H / DPI - 0.07, W / DPI, 0.07, "#eceef2")
    s.rect(0, H / DPI - 0.07, W / DPI * min(max(progress, 0), 1), 0.07, GOLD)
    img = s.image()
    if len(_TEMPLATES) > 400:
        _TEMPLATES.clear()
    _TEMPLATES[key] = img
    return img


def compose(base: Image.Image, content: Image.Image) -> Image.Image:
    out = base.copy()
    x, y, w, h = PLACE
    if content.size != (w, h):
        content = content.resize((w, h), Image.LANCZOS)
    out.paste(content, (x, y))
    return out


# ------------------------------------------------------------------ full-frame cards
def card_episode(number: str, title: str, subtitle: str, agenda: list[str], active: int | None = None) -> Image.Image:
    s = Slide(W, H, bg=NAVY)
    s.rect(0, 3.9, W / DPI, 0.07, GOLD)
    if str(number).strip():
        s.text(1.2, 1.3, f"EPISODE {number}", size=22, style="bold", color="#9fb6d8")
    s.rich(1.2, 1.75, f"**{title}**", size=48, color="white", width=16)
    s.text(1.2, 3.45, subtitle, size=22, style="italic", color="#d6e0ef")
    y = 4.5
    for i, item in enumerate(agenda):
        on = active is None or i == active
        s.badge(1.45, y + 0.22, i + 1, color=GOLD if on else "#4a6487", size=16)
        s.rich(1.9, y, item, size=22, color="white" if on else "#8fa6c6", width=15)
        y += 0.62
    s.text(W / DPI - 1.2, H / DPI - 0.6, "LLM Architectures, Step by Step", size=15, color="#9fb6d8", ha="right")
    return s.image()


def card_section(kicker: str, title: str, line: str = "") -> Image.Image:
    s = Slide(W, H, bg="#ffffff")
    s.rect(0, 0, W / DPI, H / DPI, "#f4f6fa")
    s.rect(1.2, 3.3, 0.12, 3.2, GOLD)
    s.text(1.65, 3.75, kicker.upper(), size=22, style="bold", color=ACCENT)
    y = s.rich(1.65, 4.15, f"**{title}**", size=44, color=NAVY, width=15.5)
    if line:
        s.rich(1.65, y + 0.25, line, size=24, color=MUTED, width=15.5)
    return s.image()


# ------------------------------------------------------------------ content slides
def slide_equation(tex: str, caption: str = "", size: float = 40) -> Image.Image:
    s = Slide()
    tex = tex.replace(r"\frac", r"\dfrac").replace(r"\ddfrac", r"\dfrac")
    tex = tex if tex.startswith("$") else f"${tex}$"
    s.text(s.w / 2, s.h * (0.42 if caption else 0.5), tex, size=size, ha="center", va="center")
    if caption:
        s.rich(1.5, s.h * 0.66, caption, size=24, color=MUTED, width=s.w - 3, align="center")
    return s.image()


def slide_list(title: str, items, kind: str = "steps", active: int | None = None, size: float = 25,
               upto: int | None = None) -> Image.Image:
    """Numbered steps or bullets. `active` is highlighted; items after `upto` are hidden."""
    s = Slide()
    y = 0.35
    if title:
        y = s.rich(0.6, y, f"**{title}**", size=30, color=NAVY) + 0.25
    shown = items if upto is None else items[:upto + 1]
    width = s.w - 2.2
    total = sum(s.lines_needed(t, size, width) for t in items) * size * 1.42 / 72 + 0.38 * len(items)
    if total > s.h - y - 0.2:
        size = size * (s.h - y - 0.2) / total
    for i, item in enumerate(shown):
        n = s.lines_needed(item, size, width)
        h = n * size * 1.42 / 72 + 0.22
        on = active is None or i == active
        if active is not None and i == active:
            s.box(0.45, y - 0.1, s.w - 0.9, h, fc="#eef3fb", ec=ACCENT, lw=1.5)
        if kind == "steps":
            s.badge(0.95, y + size / 72 * 0.62, i + 1, color=ACCENT if on else "#a9b6cb", size=size * 0.7)
        else:
            s.text(0.85, y + size / 72, "•", size=size, style="bold", color=ACCENT if on else "#a9b6cb",
                   va="baseline")
        s.rich(1.45, y, item, size=size, width=width, color=INK if on else "#8a909c")
        y += h + 0.16
    return s.image()


def slide_callout(kind: str, title: str, items, size: float = 27) -> Image.Image:
    s = Slide()
    _, edge, fill = CALLOUTS[kind]
    width = s.w - 3.0
    n = sum(s.lines_needed(t, size, width) for t in items)
    hh = 1.1 + n * size * 1.42 / 72 + 0.25 * len(items)
    y0 = max((s.h - hh) / 2, 0.2)
    s.box(0.6, y0, s.w - 1.2, hh, fc=fill, ec=edge, lw=2)
    s.rect(0.6, y0, 0.14, hh, edge)
    s.text(1.1, y0 + 0.6, title.upper(), size=20, style="bold", color=edge, va="baseline")
    y = y0 + 0.95
    for t in items:
        if len(items) > 1:
            s.text(1.15, y + size / 72, "•", size=size, style="bold", color=edge, va="baseline")
        y = s.rich(1.55 if len(items) > 1 else 1.1, y, t, size=size, width=width) + 0.25
    return s.image()


def slide_table(header, rows, widths=None, highlight: int | None = None, size: float = 21) -> Image.Image:
    s = Slide()
    n = len(header)
    tw = s.w - 1.2
    widths = widths or [1] * n
    widths = [w / sum(widths) * tw for w in widths]
    pad = 0.14
    lh = size * 1.35 / 72

    def cells_lines(cells):
        return [wrap_runs(parse_markup(str(c)), (w - 2 * pad) * 72, size) or [[]] for c, w in zip(cells, widths)]

    all_rows = [header] + [list(r) for r in rows]
    heights = [max(len(cl) for cl in cells_lines(r)) * lh + 2 * pad for r in all_rows]
    y = max((s.h - sum(heights)) / 2, 0.2)
    for i, (r, h) in enumerate(zip(all_rows, heights)):
        fill = "#e4e9f2" if i == 0 else ("#fff4dc" if highlight is not None and i - 1 == highlight else
                                         ("#f7f8fb" if i % 2 == 0 else None))
        if fill:
            s.rect(0.6, y, tw, h, fill)
        x = 0.6
        for cl, w in zip(cells_lines(r), widths):
            yy = y + pad
            for line in cl:
                xx = x + pad
                for t, st in merge_line(line):
                    st2 = "bold" if i == 0 and st == "normal" else st
                    s.text(xx, yy + size / 72, t, size=size, style=st2, color=INK, va="baseline")
                    xx += text_width(t, st2, size) / 72
                yy += lh
            x += w
        y += h
        s.rect(0.6, y - 0.015, tw, 0.015, "#c9ced8")
    return s.image()


def slide_code(text: str, title: str = "", size: float = 19) -> Image.Image:
    s = Slide()
    lines = text.strip("\n").split("\n")
    lh = size * 1.45 / 72
    hh = len(lines) * lh + 0.5
    y0 = max((s.h - hh) / 2, 0.2)
    s.box(0.6, y0, s.w - 1.2, hh, fc="#f3f4f7", ec="#c9ced8", lw=1.2)
    for i, ln in enumerate(lines):
        s.text(0.95, y0 + 0.25 + i * lh + size / 72, ln, size=size, style="code", color="#2b2f38", va="baseline")
    if title:
        s.text(s.w - 0.8, y0 - 0.12, title, size=15, style="italic", color=MUTED, ha="right")
    return s.image()


def slide_statement(text: str, sub: str = "", size: float = 40) -> Image.Image:
    s = Slide()
    width = s.w - 3
    n = s.lines_needed(text, size, width)
    y = (s.h - n * size * 1.35 / 72) / 2 - (0.4 if sub else 0)
    y = s.rich(1.5, y, text, size=size, width=width, align="center", lead=1.35, color=NAVY)
    if sub:
        s.rich(1.5, y + 0.3, sub, size=24, width=width, align="center", color=MUTED)
    return s.image()


# ------------------------------------------------------------------ guide figures + camera
_FIGS: dict = {}


def figure_image(block: dict, dpi: int = 400) -> Image.Image:
    """Render a recorded guide figure with its own draw function, trimmed to its ink."""
    key = (block["tag"], dpi)
    if key in _FIGS:
        return _FIGS[key]
    width = block["width"] or TEXT_W
    h = block["height"]
    fig = Figure(figsize=(PAGE_W, PAGE_H), dpi=dpi)
    fig.patch.set_facecolor("white")
    x0, y0 = ML + (TEXT_W - width) / 2, (PAGE_H - h) / 2
    block["draw"](fig, [x0 / PAGE_W, y0 / PAGE_H, width / PAGE_W, h / PAGE_H])
    img = to_image(fig)
    m = 0.9
    box = (int((x0 - m) * dpi), int((PAGE_H - y0 - h - m) * dpi), int((x0 + width + m) * dpi),
           int((PAGE_H - y0 + m) * dpi))
    box = (max(box[0], 0), max(box[1], 0), min(box[2], img.width), min(box[3], img.height))
    img = img.crop(box)
    ink = ImageChops.difference(img, Image.new("RGB", img.size, "white")).convert("L").point(lambda v: 255 if v > 8 else 0)
    bb = ink.getbbox()
    if bb:
        pad = int(0.06 * dpi)
        img = img.crop((max(bb[0] - pad, 0), max(bb[1] - pad, 0), min(bb[2] + pad, img.width),
                        min(bb[3] + pad, img.height)))
    _FIGS[key] = img
    return img


def view_figure(img: Image.Image, cam=(0, 0, 1, 1), spot=None, spot_amount: float = 1.0,
                tag: str = "") -> Image.Image:
    """Crop the figure to the camera rect, fit it in the content box, optionally spotlight a region."""
    cam = check_rect(cam)
    cw, ch = CONTENT[2], CONTENT[3]
    iw, ih = img.size
    crop = (cam[0] * iw, cam[1] * ih, cam[2] * iw, cam[3] * ih)
    region = img.crop(tuple(int(round(v)) for v in crop))
    margin = 30
    x, y, w, h = fit_rect(region.width, region.height, (margin, margin, cw - 2 * margin, ch - 2 * margin - 20))
    out = Image.new("RGB", (cw, ch), "white")
    out.paste(region.resize((max(int(w), 1), max(int(h), 1)), Image.LANCZOS), (int(x), int(y)))
    if spot is not None and spot_amount > 0:
        spot = check_rect(spot)
        sx = lambda fx: x + (fx * iw - crop[0]) / (crop[2] - crop[0]) * w  # noqa: E731
        sy = lambda fy: y + (fy * ih - crop[1]) / (crop[3] - crop[1]) * h  # noqa: E731
        box = (sx(spot[0]) - 8, sy(spot[1]) - 8, sx(spot[2]) + 8, sy(spot[3]) + 8)
        veil = Image.new("L", out.size, int(150 * spot_amount))
        ImageDraw.Draw(veil).rounded_rectangle(box, radius=14, fill=0)
        out = Image.composite(Image.new("RGB", out.size, "white"), out, veil)
        d = ImageDraw.Draw(out)
        d.rounded_rectangle(box, radius=14, outline=_rgb(GOLD, spot_amount), width=5)
    if tag:
        s = ImageDraw.Draw(out)
        s.text((cw - 16, ch - 12), f"Figure {tag}", fill=(120, 126, 138), anchor="rs", font=_pil_font(20))
    return out


def _rgb(hex_color, amount=1.0):
    h = hex_color.lstrip("#")
    c = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    return tuple(int(255 + (v - 255) * amount) for v in c)


_FONTS: dict = {}


def _pil_font(size, bold=False):
    from matplotlib import font_manager
    from PIL import ImageFont
    if (size, bold) not in _FONTS:
        path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans",
                                                                 weight="bold" if bold else "normal"))
        _FONTS[(size, bold)] = ImageFont.truetype(path, size)
    return _FONTS[(size, bold)]


# ------------------------------------------------------------------ burned-in captions
CAPTION_SIZE = 36
CAPTION_BOTTOM = H - 22          # just above the progress bar


def burn_caption(img: Image.Image, text: str | None) -> Image.Image:
    """Draw one caption card (1 to 2 lines) centred at the bottom of a full frame."""
    if not text:
        return img
    font = _pil_font(CAPTION_SIZE, bold=True)
    lines = text.split("\n")
    draw = ImageDraw.Draw(img)
    widths = [draw.textlength(ln, font=font) for ln in lines]
    lh, pad_x, pad_y = int(CAPTION_SIZE * 1.3), 26, 12
    bw, bh = int(max(widths)) + 2 * pad_x, lh * len(lines) + 2 * pad_y
    x0, y0 = (img.width - bw) // 2, CAPTION_BOTTOM - bh
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle((x0, y0, x0 + bw, y0 + bh), radius=12, fill=(14, 24, 44, 215))
    for i, ln in enumerate(lines):
        d.text((img.width / 2, y0 + pad_y + i * lh + lh / 2), ln, font=font, fill=(255, 255, 255, 255), anchor="mm")
    return Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
