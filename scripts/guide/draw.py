"""Drawing toolkit for the guide's schematic diagrams.

Schematics are drawn in a plain data-coordinate canvas (axis hidden) so boxes, arrows
and small matrices can be placed exactly. Numeric matrices are drawn cell by cell so a
real array from the project's code can sit inside a step-by-step pipeline.
"""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

INK = "#1f2430"
MUTED = "#5b6270"
GRID = "#d9dde5"
# component colours (used consistently through the whole guide)
COL = dict(
    embed="#5aa9c9", attn="#8172b3", mlp="#c8534f", norm="#9a8a6a", resid="#3d7bd9", out="#3a9a6a",
    cache="#55a868", weights="#4c72b0", compute="#dd8452", kv="#55a868", warn="#c0661c",
    light="#f4f6fa", grey="#9aa1ad", gold="#e0a43a",
)
BUDGET = {"weights": COL["weights"], "compute": COL["compute"], "kv": COL["kv"]}


def tint(hex_color: str, amount: float = 0.82) -> str:
    """Mix a colour with white (amount=1 -> white)."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    mix = lambda c: int(round(c + (255 - c) * amount))  # noqa: E731
    return f"#{mix(r):02x}{mix(g):02x}{mix(b):02x}"


# ------------------------------------------------------------------ canvases
def split(rect, n: int, gap: float = 0.04, weights=None, vertical: bool = False):
    """Split [x, y, w, h] into n sub-rects side by side (or stacked top-to-bottom)."""
    x, y, w, h = rect
    weights = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    total = (h if vertical else w) - gap * (n - 1)
    sizes = weights / weights.sum() * total
    out, pos = [], (y + h if vertical else x)
    for s in sizes:
        if vertical:
            out.append([x, pos - s, w, s])
            pos -= s + gap
        else:
            out.append([pos, y, s, h])
            pos += s + gap
    return out


def inset(rect, left=0.0, bottom=0.0, right=0.0, top=0.0):
    x, y, w, h = rect
    return [x + left * w, y + bottom * h, w * (1 - left - right), h * (1 - bottom - top)]


def canvas(fig, rect, xlim=(0, 10), ylim=(0, 4), equal: bool = True):
    ax = fig.add_axes(rect)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    if equal:
        ax.set_aspect("equal", adjustable="box", anchor="C")
    ax.axis("off")
    return ax


def ican(fig, rect, width_units: float = 10.0):
    """Canvas whose units are the same size in x and y: full text width = width_units.
    Returns (ax, height_units)."""
    from .layout import PAGE_H, PAGE_W
    w_in, h_in = rect[2] * PAGE_W, rect[3] * PAGE_H
    u = width_units / w_in
    return canvas(fig, rect, (0, width_units), (0, h_in * u)), h_in * u


def padded(rect, left=0.45, bottom=0.35, right=0.08, top=0.25):
    """Shrink a figure-fraction rect by margins given in inches (room for ticks, labels, titles)."""
    from .layout import PAGE_H, PAGE_W
    x, y, w, h = rect
    return [x + left / PAGE_W, y + bottom / PAGE_H, w - (left + right) / PAGE_W, h - (bottom + top) / PAGE_H]


def heat_axes(fig, rect, left=0.42, bottom=0.42, right=0.05, top=0.25):
    return fig.add_axes(padded(rect, left, bottom, right, top))


def plot_axes(fig, rect, title: str = "", xlabel: str = "", ylabel: str = "", fs: float = 8, pad: bool = True,
              left: float | None = None):
    if pad:
        rect = padded(rect, left=left if left is not None else (0.55 if ylabel else 0.42),
                      bottom=0.42 if xlabel else 0.3,
                      top=0.27 if title else 0.08)
    ax = fig.add_axes(rect)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=fs - 1, length=2.5)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#8b93a1")
    if title:
        ax.set_title(title, fontsize=fs + 0.6, fontweight="bold", color=INK, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=fs, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=fs, color=MUTED)
    ax.grid(alpha=0.25, lw=0.5)
    return ax


# ------------------------------------------------------------------ primitives
def box(ax, cx, cy, w, h, text="", fc="#ffffff", ec=None, fs=8.0, color=INK, bold=False, lw=1.0,
        rounding=0.08, ls="-", alpha=1.0, italic=False, z=2):
    ec = ec or fc
    p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}",
                       fc=fc, ec=ec, lw=lw, ls=ls, alpha=alpha, zorder=z)
    ax.add_patch(p)
    if text:
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=color, zorder=z + 1,
                fontweight="bold" if bold else "normal", style="italic" if italic else "normal",
                linespacing=1.25)
    return p


def cbox(ax, cx, cy, w, h, text, key, fs=8.0, bold=True, strong=False):
    """A box in one of the component colours (light fill, coloured border)."""
    c = COL[key]
    return box(ax, cx, cy, w, h, text, fc=c if strong else tint(c, 0.8), ec=c, fs=fs, bold=bold,
               color="white" if strong else INK, lw=1.2)


def arrow(ax, p, q, color="#59606d", lw=1.2, text=None, fs=7.0, rad=0.0, style="-|>", ls="-",
          toff=(0.0, 0.14), shrink=2.0, tcolor=None, z=1, ha="center", head=8):
    a = FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=head, color=color, lw=lw, ls=ls,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=shrink, shrinkB=shrink, zorder=z)
    ax.add_patch(a)
    if text:
        mx, my = (p[0] + q[0]) / 2 + toff[0], (p[1] + q[1]) / 2 + toff[1]
        ax.text(mx, my, text, ha=ha, va="center", fontsize=fs, color=tcolor or color, zorder=z + 2,
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))
    return a


def plus(ax, cx, cy, r=0.16, color=COL["resid"], sym="+"):
    ax.add_patch(Circle((cx, cy), r, fc="white", ec=color, lw=1.3, zorder=3))
    ax.text(cx, cy - 0.01, sym, ha="center", va="center", fontsize=9, fontweight="bold", color=color, zorder=4)


def label(ax, x, y, text, fs=7.5, color=MUTED, ha="center", va="center", bold=False, italic=False, **kw):
    return ax.text(x, y, text, fontsize=fs, color=color, ha=ha, va=va,
                   fontweight="bold" if bold else "normal", style="italic" if italic else "normal", **kw)


def bracket(ax, x0, x1, y, text="", color=MUTED, fs=7, down=True):
    d = -0.08 if down else 0.08
    ax.plot([x0, x0, x1, x1], [y - d, y, y, y - d], color=color, lw=0.9)
    if text:
        ax.text((x0 + x1) / 2, y + (0.14 if not down else 0.14), text, ha="center", va="bottom", fontsize=fs, color=color)


def grid(ax, M, x0, y0, cell=0.25, cmap="RdBu_r", vmin=None, vmax=None, fmt=None, fs=5.5, title=None,
         tfs=7.0, edge="white", mask=None, mask_color="#eceef2", rows=None, cols=None, lfs=6, outline=None):
    """Draw matrix M with its TOP-LEFT corner at (x0, y0). Returns (x0, y0, width, height).

    mask: boolean array, False cells are drawn greyed out (e.g. the future in causal attention).
    """
    import matplotlib.colors as mcolors

    M = np.atleast_2d(np.asarray(M, dtype=float))
    r, c = M.shape
    finite = M[np.isfinite(M)]
    if vmax is None:
        vmax = float(np.max(np.abs(finite))) if finite.size else 1.0
        vmax = vmax or 1.0
    if vmin is None:
        vmin = -vmax if cmap in ("RdBu_r", "PuOr_r", "coolwarm", "bwr") else 0.0
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cmap_obj = matplotlib_cmap(cmap)
    for i in range(r):
        for j in range(c):
            x, y = x0 + j * cell, y0 - (i + 1) * cell
            masked = (mask is not None and not mask[i, j]) or not np.isfinite(M[i, j])
            fc = mask_color if masked else cmap_obj(norm(M[i, j]))
            ax.add_patch(Rectangle((x, y), cell, cell, fc=fc, ec=edge, lw=0.5, zorder=2))
            if fmt and not masked:
                val = M[i, j]
                lum = np.dot(mcolors.to_rgb(fc), [0.299, 0.587, 0.114])
                ax.text(x + cell / 2, y + cell / 2, format(val, fmt), ha="center", va="center", fontsize=fs,
                        color="white" if lum < 0.5 else INK, zorder=3)
    w, h = c * cell, r * cell
    ax.add_patch(Rectangle((x0, y0 - h), w, h, fc="none", ec=outline or "#8b93a1", lw=0.8, zorder=4))
    if title:
        ax.text(x0 + w / 2, y0 + 0.12, title, ha="center", va="bottom", fontsize=tfs, color=INK, fontweight="bold")
    if rows is not None:
        for i, t in enumerate(rows):
            ax.text(x0 - 0.06, y0 - (i + 0.5) * cell, str(t), ha="right", va="center", fontsize=lfs, color=MUTED)
    if cols is not None:
        for j, t in enumerate(cols):
            ax.text(x0 + (j + 0.5) * cell, y0 - h - 0.06, str(t), ha="center", va="top", fontsize=lfs, color=MUTED)
    return x0, y0, w, h


def matplotlib_cmap(name):
    import matplotlib
    return matplotlib.colormaps[name]


def strip(ax, values, x0, y0, cell=0.25, colors=None, texts=None, fs=6.5, ec="white", vertical=False):
    """A row (or column) of coloured cells with optional labels inside."""
    n = len(values)
    for i in range(n):
        x = x0 + (0 if vertical else i * cell)
        y = y0 - (i * cell if vertical else 0)
        fc = colors[i] if colors is not None else values[i]
        ax.add_patch(Rectangle((x, y - cell), cell, cell, fc=fc, ec=ec, lw=0.8, zorder=2))
        if texts is not None:
            ax.text(x + cell / 2, y - cell / 2, str(texts[i]), ha="center", va="center", fontsize=fs, zorder=3,
                    color=INK)
    return n * cell


def heat(ax, M, title="", cmap="Blues", vmin=None, vmax=None, fmt=None, fs=6, xlabel="", ylabel="",
         mask=None, ticks=True, tfs=8):
    """An ordinary imshow heatmap on a regular axes."""
    M = np.asarray(M, dtype=float)
    shown = np.where(mask, M, np.nan) if mask is not None else M
    import matplotlib
    cm = matplotlib.colormaps[cmap].copy()
    cm.set_bad("#eceef2")
    im = ax.imshow(shown, cmap=cm, vmin=vmin, vmax=vmax, aspect="equal")
    if fmt:
        lo = np.nanmin(shown) if vmin is None else vmin
        hi = np.nanmax(shown) if vmax is None else vmax
        for (i, j), v in np.ndenumerate(M):
            if mask is not None and not mask[i, j]:
                continue
            frac = (v - lo) / (hi - lo + 1e-12)
            ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=fs,
                    color="white" if frac > 0.6 else INK)
    if title:
        ax.set_title(title, fontsize=tfs, fontweight="bold", color=INK)
    ax.set_xlabel(xlabel, fontsize=7, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=7, color=MUTED)
    if not ticks:
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        ax.tick_params(labelsize=6, length=2)
    for s in ax.spines.values():
        s.set_color("#8b93a1")
        s.set_visible(True)
    return im
