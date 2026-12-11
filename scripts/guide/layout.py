"""A small flowing-page layout engine on top of matplotlib (no extra dependencies).

Every page is a matplotlib Figure (US Letter). Content is appended top to bottom and
flows onto a new page when the current one is full:

    doc = Doc(title="...")
    doc.chapter("1", "Title", "subtitle")
    doc.para("Text with **bold**, *italic*, `code` and inline math $\\sqrt{d}$.")
    doc.figure(draw_fn, height=3.0, caption="...")   # draw_fn(fig, rect) draws inside rect
    doc.save("guide.pdf")

Inline markup: **bold**, *italic*, `code`, $mathtext$; \\$, \\* and \\` print a literal $, * or `.
Use escape_markup(text) to print text verbatim (for example a test docstring that contains dt*B).

A dagger (†) marks a reported claim about a specific real model. Any page that shows one gets a
footnote (DAGGER_NOTE) saying what it means, the way a printed book explains its symbols.
"""
from __future__ import annotations

import re
from functools import lru_cache

import matplotlib
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.textpath import TextToPath

matplotlib.rcParams.update({
    "pdf.fonttype": 42,              # embed real TrueType text (selectable, searchable)
    "mathtext.fontset": "dejavusans",
    "font.family": "DejaVu Sans",
})

PAGE_W, PAGE_H = 8.5, 11.0
ML, MR, MT, MB = 0.85, 0.85, 0.95, 0.85
TEXT_W = PAGE_W - ML - MR
BODY = 10.0
LEADING = 1.45

C = dict(
    ink="#1f2430", muted="#5b6270", accent="#2f5d9e", rule="#c9ced8", code_bg="#f3f4f7",
    band="#1f3b63", band2="#2f5d9e",
)
CALLOUTS = {
    "idea": ("Key idea", "#2f5d9e", "#eef3fb"),
    "why": ("Why it matters", "#7a4fa3", "#f4eefa"),
    "warn": ("Watch out", "#c0661c", "#fdf2e7"),
    "test": ("Proved by the tests", "#2e7d4f", "#ecf6ef"),
    "numbers": ("Worked numbers", "#167d86", "#e9f6f7"),
    "analogy": ("Picture it", "#6b6f78", "#f2f3f5"),
    "recap": ("Recap", "#1f3b63", "#eef1f6"),
}

_STYLE_PROPS = {
    "normal": dict(family="DejaVu Sans"),
    "bold": dict(family="DejaVu Sans", weight="bold"),
    "italic": dict(family="DejaVu Sans", style="oblique"),
    "code": dict(family="DejaVu Sans Mono"),
    "math": dict(family="DejaVu Sans"),
}
_TOKEN = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\$[^$]+\$|\*(?=\S)[^*]+?(?<=\S)\*)")
# Escaped characters are swapped for private placeholders before tokenising, so the tokeniser never sees them.
_ESCAPES = {"\\$": "\u0000", "\\*": "\u0001", "\\`": "\u0002"}
DAGGER = "†"
DAGGER_NOTE = ("† Reported claim about a specific model, as stated in the source video or by its developers; "
               "not verified by this project's tests.")


# ------------------------------------------------------------------ text measurement
def props(style: str, size: float, color: str | None = None) -> dict:
    if style not in _STYLE_PROPS:
        raise ValueError(f"unknown text style {style!r}")
    p = dict(_STYLE_PROPS[style])
    return dict(fontproperties=FontProperties(size=size, **p), **({"color": color} if color else {}))


@lru_cache(maxsize=200_000)
def text_width(text: str, style: str = "normal", size: float = BODY) -> float:
    """Width in points. Spaces are measured as the advance they add between letters."""
    if not text:
        return 0.0
    fp = FontProperties(size=size, **_STYLE_PROPS[style])
    ttp = _ttp()
    if text.isspace():
        a = ttp.get_text_width_height_descent("a" + text + "a", fp, ismath=False)[0]
        b = ttp.get_text_width_height_descent("aa", fp, ismath=False)[0]
        return max(a - b, 0.0)
    w = ttp.get_text_width_height_descent(text, fp, ismath=(style == "math"))[0]
    return w * 1.01  # a hair of slack so measured runs never collide


@lru_cache(maxsize=1)
def _ttp() -> TextToPath:
    return TextToPath()


def math_height(tex: str, size: float) -> float:
    """Height + depth of a mathtext expression, in points."""
    _, h, d = _ttp().get_text_width_height_descent(tex, FontProperties(size=size), ismath=True)
    return h + d


# ------------------------------------------------------------------ markup + wrapping
def escape_markup(text: str) -> str:
    """Escape every markup character so parse_markup() returns `text` unchanged, in the normal style."""
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    return text.replace("$", "\\$").replace("*", "\\*").replace("`", "\\`")


def parse_markup(text: str) -> list[tuple[str, str]]:
    """Split inline markup into (text, style) segments. Raises on unclosed ** ` or $."""
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    for esc, placeholder in _ESCAPES.items():
        text = text.replace(esc, placeholder)
    out: list[tuple[str, str]] = []
    pos = 0
    for m in _TOKEN.finditer(text):
        if m.start() > pos:
            out.append((text[pos:m.start()], "normal"))
        tok = m.group(0)
        if tok.startswith("**"):
            out.append((tok[2:-2], "bold"))
        elif tok.startswith("`"):
            out.append((tok[1:-1], "code"))
        elif tok.startswith("$"):
            out.append((tok, "math"))
        else:
            out.append((tok[1:-1], "italic"))
        pos = m.end()
    if pos < len(text):
        out.append((text[pos:], "normal"))
    for seg, style in out:
        if style == "normal" and ("**" in seg or "`" in seg or "$" in seg):
            raise ValueError(f"unclosed markup near: {seg.strip()[:40]!r}")
    restored = []
    for t, s in out:
        for esc, placeholder in _ESCAPES.items():
            t = t.replace(placeholder, esc[1])
        restored.append((t, s))
    return restored


def wrap_runs(runs: list[tuple[str, str]], width_pt: float, size: float = BODY):
    """Greedy line breaking at spaces only. Returns lines of (text, style, width_pt) pieces."""
    if width_pt <= 0:
        raise ValueError("width must be positive")
    words: list[list[tuple[str, str]]] = []
    cur: list[tuple[str, str]] = []
    for text, style in runs:
        if style == "math":
            cur.append((text, style))
            continue
        for tok in re.findall(r"\s+|\S+", text):
            if tok.isspace():
                if cur:
                    words.append(cur)
                    cur = []
            else:
                cur.append((tok, style))
    if cur:
        words.append(cur)
    space = text_width(" ", "normal", size)
    lines, line, line_w = [], [], 0.0
    for word in words:
        pieces = [(t, s, text_width(t, s, size)) for t, s in word]
        w = sum(p[2] for p in pieces)
        if line and line_w + space + w > width_pt:
            lines.append(line)
            line, line_w = [], 0.0
        if line:
            sp_style = word[0][1] if line[-1][1] == word[0][1] and word[0][1] in ("bold", "italic", "code") else "normal"
            sp = space if sp_style == "normal" else text_width(" ", sp_style, size)
            line.append((" ", sp_style, sp))
            line_w += sp
        line.extend(pieces)
        line_w += w
    if line:
        lines.append(line)
    return lines


def merge_line(line):
    """Join neighbouring pieces of the same style so each run is drawn as one string."""
    merged: list[list] = []
    for text, style, _ in line:
        if merged and merged[-1][1] == style and style != "math":
            merged[-1][0] += text
        else:
            merged.append([text, style])
    return [(t, s) for t, s in merged]


# ------------------------------------------------------------------ the document
class Doc:
    def __init__(self, title: str = "", subtitle: str = "", header: str = ""):
        self.title, self.subtitle = title, subtitle
        self.header = header or title
        self.pages: list[Figure] = []
        self.page_running: list[str] = []
        self.page_is_opener: list[bool] = []
        self.toc: list[tuple[int, str, str, int]] = []   # (level, number, title, content page index)
        self.fig: Figure | None = None
        self.y = 0.0
        self.running = ""
        self.chapter_no = "0"
        self.fig_no = 0
        self.cover_art = None
        self.cover_lines: list[str] = []
        self.toc_links: list[tuple[int, tuple[float, float, float, float], int]] = []
        self.dagger_pages: set[int] = set()   # content pages that show a † and so need DAGGER_NOTE

    # ---------------------------------------------------------------- page mechanics
    @property
    def n_content_pages(self) -> int:
        return len(self.pages)

    def _new_page(self, opener: bool = False):
        self.fig = Figure(figsize=(PAGE_W, PAGE_H))
        self.pages.append(self.fig)
        self.page_running.append(self.running)
        self.page_is_opener.append(opener)
        self.y = PAGE_H - MT

    def _ensure(self, h: float):
        if self.fig is None or self.y - h < MB:
            self._new_page()

    def room(self) -> float:
        return 0.0 if self.fig is None else self.y - MB

    def _t(self, x: float, y: float, s: str, **kw):
        if DAGGER in s:   # every piece of page text goes through here, so no † can slip past the footnote
            self.dagger_pages.add(len(self.pages) - 1)
        return self.fig.text(x / PAGE_W, y / PAGE_H, s, **kw)

    def _rect(self, x, y, w, h, **kw):
        r = Rectangle((x / PAGE_W, y / PAGE_H), w / PAGE_W, h / PAGE_H, transform=self.fig.transFigure, **kw)
        self.fig.patches.append(r)
        return r

    def pagebreak(self):
        self._new_page()

    def spacer(self, h: float = 0.12):
        if self.fig is not None:
            self.y -= h

    def keep(self, h: float):
        """Start a new page unless at least h inches remain."""
        self._ensure(h)

    # ---------------------------------------------------------------- rich lines
    def _draw_lines(self, lines, x0: float, size: float, color: str = C["ink"], lead: float = LEADING,
                    align: str = "left", width: float | None = None):
        lh = size * lead / 72
        for line in lines:
            self._ensure(lh)
            base = self.y - size / 72 * 1.0
            x = x0
            if align == "center" and width is not None:
                x = x0 + (width - sum(p[2] for p in line) / 72) / 2
            for text, style in merge_line(line):
                self._t(x, base, text, va="baseline", ha="left", **props(style, size, color))
                x += text_width(text, style, size) / 72
            self.y -= lh

    def _lines(self, text: str, width_in: float, size: float):
        return wrap_runs(parse_markup(text), width_in * 72, size)

    # ---------------------------------------------------------------- headings
    def chapter(self, number: str, title: str, subtitle: str = "", tags: tuple[str, ...] = ()):
        self.running = f"{number} · {title}" if number else title
        self.chapter_no, self.fig_no = number, 0
        self._new_page(opener=True)
        band_h = 2.15
        self._rect(0, PAGE_H - band_h, PAGE_W, band_h, color=C["band"], lw=0)
        self._rect(0, PAGE_H - band_h - 0.07, PAGE_W, 0.07, color="#e0a43a", lw=0)
        label = (f"CHAPTER {number}" if number[0].isdigit() else f"APPENDIX {number}") if number else ""
        if label:
            self._t(ML, PAGE_H - 0.62, label, **props("bold", 11, "#9fb6d8"))
        title_lines = self._lines(title, TEXT_W, 25)
        yy = PAGE_H - 1.12
        for line in title_lines[:2]:
            self._t(ML, yy, "".join(t for t, _, _ in line), **props("bold", 25, "white"))
            yy -= 0.42
        if subtitle:
            self._t(ML, PAGE_H - band_h + 0.28, subtitle, **props("italic", 11, "#d6e0ef"))
        x = ML
        for tag in tags:
            w = text_width(tag, "bold", 8) / 72 + 0.18
            self.fig.patches.append(FancyBboxPatch(((x) / PAGE_W, (PAGE_H - band_h - 0.42) / PAGE_H),
                                                   w / PAGE_W, 0.22 / PAGE_H, boxstyle="round,pad=0.002",
                                                   transform=self.fig.transFigure, fc="#fbefd5", ec="#e0a43a", lw=0.8))
            self._t(x + 0.09, PAGE_H - band_h - 0.355, tag, **props("bold", 8, "#7a5209"))
            x += w + 0.1
        self.y = PAGE_H - band_h - (0.65 if tags else 0.4)
        self.toc.append((1, number, title, len(self.pages) - 1))

    def section(self, title: str, toc: bool = True):
        lines = self._lines(f"**{title}**", TEXT_W, 14)
        self._ensure(1.4 + 0.25 * (len(lines) - 1))
        if self.y < PAGE_H - MT - 0.01:
            self.y -= 0.16
        for line in lines:
            self._t(ML, self.y - 0.2, "".join(t for t, _, _ in line), **props("bold", 14, C["accent"]))
            self.y -= 0.26
        self.y -= 0.04
        self._rect(ML, self.y, TEXT_W, 0.012, color=C["rule"], lw=0)
        self.y -= 0.12
        if toc:
            self.toc.append((2, "", title, len(self.pages) - 1))

    def subsection(self, title: str):
        self._ensure(1.0)
        self.y -= 0.06
        self._t(ML, self.y - 0.17, title, **props("bold", 11.5, C["ink"]))
        self.y -= 0.3

    # ---------------------------------------------------------------- body text
    def para(self, text: str, size: float = BODY, color: str = C["ink"], indent: float = 0.0, after: float = 0.09,
             align: str = "left"):
        width = TEXT_W - indent
        self._draw_lines(self._lines(text, width, size), ML + indent, size, color, align=align, width=width)
        self.y -= after

    def note(self, text: str):
        self.para(text, size=8.6, color=C["muted"])

    def bullets(self, items, size: float = BODY, indent: float = 0.0, symbol: str = "•"):
        for item in items:
            lines = self._lines(item, TEXT_W - indent - 0.24, size)
            self._ensure(size * LEADING / 72)
            self._t(ML + indent + 0.06, self.y - size / 72, symbol, **props("bold", size, C["accent"]))
            self._draw_lines(lines, ML + indent + 0.24, size)
            self.y -= 0.04
        self.y -= 0.06

    def steps(self, items, size: float = BODY, start: int = 1):
        """Numbered steps with round badges."""
        for i, item in enumerate(items, start):
            lines = self._lines(item, TEXT_W - 0.42, size)
            self._ensure(min(len(lines), 3) * size * LEADING / 72 + 0.05)
            cy = self.y - size / 72 * 0.62
            self._t(ML + 0.13, cy, str(i), ha="center", va="center", **props("bold", 8.5, "white"),
                    bbox=dict(boxstyle="circle,pad=0.28", fc=C["accent"], ec="none"))
            self._draw_lines(lines, ML + 0.38, size)
            self.y -= 0.07
        self.y -= 0.05

    def equation(self, tex: str, size: float = 13.0, label: str = ""):
        tex = tex.replace(r"\frac", r"\dfrac").replace(r"\ddfrac", r"\dfrac")
        if not tex.startswith("$"):
            tex = f"${tex}$"
        h = math_height(tex, size) / 72 + 0.2
        self._ensure(h)
        self._t(ML + TEXT_W / 2, self.y - h / 2, tex, ha="center", va="center", **props("normal", size, C["ink"]))
        if label:
            self._t(ML + TEXT_W, self.y - h / 2, label, ha="right", va="center", **props("italic", 8.5, C["muted"]))
        self.y -= h

    def code(self, text: str, size: float = 8.6, title: str = ""):
        lines = text.strip("\n").split("\n")
        lh = size * 1.38 / 72
        i = 0
        while i < len(lines):
            self._ensure(lh * min(3, len(lines) - i) + 0.2)
            fit = max(1, int((self.y - MB - 0.16) / lh))
            chunk = lines[i:i + fit]
            h = len(chunk) * lh + 0.16
            self.fig.patches.append(FancyBboxPatch((ML / PAGE_W, (self.y - h) / PAGE_H), TEXT_W / PAGE_W, h / PAGE_H,
                                                   boxstyle="round,pad=0.0,rounding_size=0.006",
                                                   transform=self.fig.transFigure, fc=C["code_bg"], ec=C["rule"], lw=0.6))
            yy = self.y - 0.08
            for ln in chunk:
                self._t(ML + 0.14, yy - size / 72, ln, va="baseline", **props("code", size, "#2b2f38"))
                yy -= lh
            if title and i == 0:
                self._t(ML + TEXT_W - 0.1, self.y - 0.06, title, ha="right", va="top", **props("italic", 7.5, C["muted"]))
            self.y -= h + 0.1
            i += len(chunk)

    def callout(self, kind: str, title: str | None, body, size: float = 9.4):
        if kind not in CALLOUTS:
            raise ValueError(f"unknown callout kind {kind!r}; choose from {sorted(CALLOUTS)}")
        default_title, edge, fill = CALLOUTS[kind]
        title = title or default_title
        items = body if isinstance(body, (list, tuple)) else [body]
        inner = TEXT_W - 0.42
        blocks = []
        for item in items:
            bullet = isinstance(body, (list, tuple))
            blocks.append((bullet, self._lines(item, inner - (0.2 if bullet else 0), size)))
        lh = size * LEADING / 72
        h = 0.36 + sum(len(b[1]) for b in blocks) * lh + 0.05 * len(blocks) + 0.08
        if h > PAGE_H - MT - MB:
            raise ValueError("callout is taller than a page; split it")
        self._ensure(h + 0.05)
        top = self.y
        self.fig.patches.append(FancyBboxPatch((ML / PAGE_W, (top - h) / PAGE_H), TEXT_W / PAGE_W, h / PAGE_H,
                                               boxstyle="round,pad=0.0,rounding_size=0.008",
                                               transform=self.fig.transFigure, fc=fill, ec=edge, lw=0.9))
        self._rect(ML, top - h, 0.07, h, color=edge, lw=0)
        self._t(ML + 0.22, top - 0.24, title.upper(), **props("bold", 8.5, edge))
        self.y = top - 0.33
        for bullet, lines in blocks:
            x = ML + 0.22
            if bullet:
                self._t(x, self.y - size / 72, "•", **props("bold", size, edge))
                x += 0.2
            self._draw_lines(lines, x, size)
            self.y -= 0.05
        self.y = top - h - 0.14

    def figure(self, draw, height: float, caption: str = "", width: float | None = None):
        """Reserve `height` inches and call draw(fig, rect) with rect = [x, y, w, h] in figure fractions."""
        if not (0.3 <= height <= PAGE_H - MT - MB - 0.5):
            raise ValueError(f"figure height {height} in does not fit on a page")
        width = TEXT_W if width is None else width
        tag = f"{self.chapter_no}.{self.fig_no + 1}" if self.chapter_no else f"{self.fig_no + 1}"
        cap_lines = self._lines(f"**Figure {tag}**  {caption}", TEXT_W - 0.4, 8.6) \
            if caption else []
        need = height + len(cap_lines) * 8.6 * 1.4 / 72 + 0.2
        self._ensure(need)
        self.fig_no += 1
        x0 = ML + (TEXT_W - width) / 2
        rect = [x0 / PAGE_W, (self.y - height) / PAGE_H, width / PAGE_W, height / PAGE_H]
        draw(self.fig, rect)
        self.y -= height + 0.06
        if cap_lines:
            self._draw_lines(cap_lines, ML + 0.2, 8.6, C["muted"], lead=1.4, align="center", width=TEXT_W - 0.4)
        self.y -= 0.14

    def table(self, header, rows, widths=None, size: float = 8.8, align=None, bold_first: bool = False):
        n = len(header)
        if n == 0:
            raise ValueError("table needs at least one column")
        for r in rows:
            if len(r) != n:
                raise ValueError(f"every row needs {n} cells, got {len(r)}: {r}")
        if widths is None:
            lens = [max([len(str(header[i]))] + [len(str(r[i])) for r in rows]) + 4 for i in range(n)]
            widths = [l / sum(lens) * TEXT_W for l in lens]
        else:
            if len(widths) != n:
                raise ValueError("widths must have one entry per column")
            widths = [w / sum(widths) * TEXT_W for w in widths]
        align = align or ["left"] * n
        lh = size * 1.32 / 72
        pad = 0.06

        def layout(cells, style):
            ls = [wrap_runs(parse_markup(str(c)), (w - 2 * pad) * 72, size) or [[]] for c, w in zip(cells, widths)]
            if style == "bold":
                ls = [[[(t, "bold" if s == "normal" else s, wd) for t, s, wd in line] for line in cl] for cl in ls]
            return ls, max(len(cl) for cl in ls) * lh + 2 * pad

        def draw_row(cells_lines, h, fill):
            if fill:
                self._rect(ML, self.y - h, TEXT_W, h, color=fill, lw=0)
            x = ML
            for cl, w, al in zip(cells_lines, widths, align):
                yy = self.y - pad
                for line in cl:
                    lw = sum(p[2] for p in line) / 72
                    xx = x + pad if al == "left" else (x + w - pad - lw if al == "right" else x + (w - lw) / 2)
                    for text, style in merge_line(line):
                        self._t(xx, yy - size / 72, text, va="baseline", **props(style, size, C["ink"]))
                        xx += text_width(text, style, size) / 72
                    yy -= lh
                x += w
            self.y -= h
            self._rect(ML, self.y, TEXT_W, 0.008, color=C["rule"], lw=0)

        head_lines, head_h = layout(header, "bold")
        self._ensure(head_h + 2 * lh + 0.1)
        draw_row(head_lines, head_h, "#e4e9f2")
        for i, r in enumerate(rows):
            cells = list(r)
            if bold_first:
                cells[0] = f"**{cells[0]}**" if "**" not in str(cells[0]) else cells[0]
            cl, h = layout(cells, "normal")
            if self.y - h < MB:
                self._new_page()
                draw_row(head_lines, head_h, "#e4e9f2")
            draw_row(cl, h, "#f7f8fb" if i % 2 else None)
        self.y -= 0.16

    # ---------------------------------------------------------------- front matter + output
    def _toc_pages(self, page_offset: int) -> list[Figure]:
        pages, links = [], []
        fig, y = None, 0.0
        for level, number, title, idx in self.toc:
            h = 0.36 if level == 1 else 0.22
            if fig is None or y - h < MB:
                fig = Figure(figsize=(PAGE_W, PAGE_H))
                pages.append(fig)
                y = PAGE_H - MT
                if len(pages) == 1:
                    fig.text(ML / PAGE_W, (y - 0.35) / PAGE_H, "Contents", **props("bold", 22, C["band"]))
                    y -= 0.75
            page_no = idx + page_offset + 1
            size, style, x = (11, "bold", ML) if level == 1 else (9.2, "normal", ML + 0.45)
            if level == 1:
                y -= 0.1
            label = f"{number}   {title}" if number else title
            if DAGGER in label:   # a section title with a reported claim: this contents page needs the footnote too
                fig.dagger = True
            fig.text(x / PAGE_W, (y - 0.16) / PAGE_H, label, va="baseline", **props(style, size, C["ink"]))
            fig.text((PAGE_W - MR) / PAGE_W, (y - 0.16) / PAGE_H, str(page_no), ha="right", va="baseline",
                     **props(style, size, C["ink"]))
            lw = text_width(label, style, size) / 72
            dots_x0, dots_x1 = x + lw + 0.1, PAGE_W - MR - 0.35
            if dots_x1 > dots_x0:
                n = int((dots_x1 - dots_x0) / (text_width(". ", "normal", 8) / 72))
                fig.text(dots_x0 / PAGE_W, (y - 0.16) / PAGE_H, ". " * n, va="baseline", **props("normal", 8, "#a8afbd"))
            links.append((len(pages) - 1, (x, y - 0.22, PAGE_W - MR, y - 0.02), page_no - 1))
            y -= h
        self.toc_links = links
        return pages

    def _cover(self) -> Figure:
        fig = Figure(figsize=(PAGE_W, PAGE_H))
        fig.patches.append(Rectangle((0, 0.62), 1, 0.38, transform=fig.transFigure, color=C["band"], lw=0))
        fig.patches.append(Rectangle((0, 0.612), 1, 0.008, transform=fig.transFigure, color="#e0a43a", lw=0))
        fig.text(ML / PAGE_W, 0.88, self.title, **props("bold", 30, "white"))
        y = 0.835
        for line in wrap_runs(parse_markup(self.subtitle), TEXT_W * 72, 13):
            fig.text(ML / PAGE_W, y, "".join(t for t, _, _ in line), **props("italic", 13, "#d6e0ef"))
            y -= 0.028
        y -= 0.02
        for line in self.cover_lines:
            fig.text(ML / PAGE_W, y, line, **props("normal", 10.5, "#e8eef7"))
            y -= 0.024
        if self.cover_art is not None:
            self.cover_art(fig, [ML / PAGE_W, 0.08, TEXT_W / PAGE_W, 0.5])
        return fig

    def _decorate(self, fig: Figure, page_no: int, running: str, opener: bool, dagger: bool = False):
        if not opener:
            fig.text(ML / PAGE_W, (PAGE_H - 0.55) / PAGE_H, self.header, **props("normal", 7.8, C["muted"]))
            fig.text((PAGE_W - MR) / PAGE_W, (PAGE_H - 0.55) / PAGE_H, running, ha="right", **props("bold", 7.8, C["muted"]))
            fig.patches.append(Rectangle((ML / PAGE_W, (PAGE_H - 0.62) / PAGE_H), TEXT_W / PAGE_W, 0.01 / PAGE_H,
                                         transform=fig.transFigure, color=C["rule"], lw=0))
        if dagger:   # sits in the bottom margin, below the last line of content and above the page number
            fig.text(ML / PAGE_W, 0.66 / PAGE_H, DAGGER_NOTE, **props("italic", 6.8, C["muted"]))
        fig.text(0.5, 0.45 / PAGE_H, str(page_no), ha="center", **props("normal", 8.5, C["muted"]))

    def save(self, path: str, metadata: dict | None = None, png_dir: str | None = None, png_dpi: int = 70) -> int:
        if not self.pages:
            raise ValueError("nothing to save: the document has no content pages")
        n_toc = len(self._toc_pages(0))
        front = [self._cover()] + self._toc_pages(1 + n_toc)
        for i, fig in enumerate(front[1:], start=2):
            self._decorate(fig, i, "Contents", opener=False, dagger=getattr(fig, "dagger", False))
        self.front_figures = front
        for i, fig in enumerate(self.pages):
            self._decorate(fig, len(front) + i + 1, self.page_running[i], self.page_is_opener[i],
                           dagger=i in self.dagger_pages)
        meta = {"Title": self.title, "Subject": self.subtitle, "Creator": "scripts/make_guide_pdf.py",
                "CreationDate": None}
        meta.update(metadata or {})
        with PdfPages(path, metadata=meta) as pdf:
            for fig in front + self.pages:
                pdf.savefig(fig)
        self.front_pages = len(front)
        if png_dir:
            import os
            os.makedirs(png_dir, exist_ok=True)
            for i, fig in enumerate(front + self.pages, start=1):
                fig.savefig(os.path.join(png_dir, f"page_{i:03d}.png"), dpi=png_dpi, facecolor="white")
        return len(front) + len(self.pages)


def add_navigation(path: str, doc: Doc) -> bool:
    """Add PDF bookmarks and clickable contents lines if pypdf is installed. Returns True if added."""
    try:
        from pypdf import PdfReader, PdfWriter
        from pypdf.annotations import Link
        from pypdf.generic import Fit
    except ImportError:
        print("NOTE: pypdf not installed; skipping bookmarks and clickable contents")
        return False
    reader = PdfReader(path)
    writer = PdfWriter()
    writer.append(reader)
    front = doc.front_pages
    parent = None
    for level, number, title, idx in doc.toc:
        label = f"{number}  {title}" if number else title
        if level == 1:
            parent = writer.add_outline_item(label, front + idx)
        else:
            writer.add_outline_item(label, front + idx, parent=parent)
    for toc_page, (x0, y0, x1, y1), target in doc.toc_links:
        rect = (x0 * 72, y0 * 72, x1 * 72, y1 * 72)
        writer.add_annotation(page_number=1 + toc_page,
                              annotation=Link(rect=rect, target_page_index=target, fit=Fit.fit()))
    writer.page_mode = "/UseOutlines"
    if reader.metadata:   # writer.append() does not carry the document info over
        writer.add_metadata({k: v for k, v in reader.metadata.items() if isinstance(k, str) and k.startswith("/")})
    with open(path, "wb") as fh:
        writer.write(fh)
    return True
