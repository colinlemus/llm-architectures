"""Episode 1 · The GPT-2 block, step by step (guide Chapter 1).

Every number on screen or in the narration comes from `llm_arch` (TinyGPT2, layer_norm, budgets) or from the
chapter's own figure data, read from the recorded figure closures so the video shows exactly what the guide draws.
"""
from __future__ import annotations

import numpy as np
from matplotlib import colormaps
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

from guide import ch_basics
from guide.draw import COL, tint
from llm_arch import budgets
from llm_arch.common import causal_mask, gelu, scaled_dot_product_attention
from llm_arch.gpt2 import TinyGPT2, layer_norm
from tutor import visuals as V
from tutor.episode import Anim, Episode, FigureView, Still
from tutor.recorder import record

KEY, ORDER, CHAPTER = "01", 1, ch_basics.gpt_block
WORDS = (1800, 2300)

INK, MUTED, NAVY, GOLD, ACCENT = V.INK, V.MUTED, V.NAVY, V.GOLD, V.ACCENT
TITLE = "The GPT-2 block, step by step"
SUBTITLE = "One sentence through a real tiny model, every number on screen"


# ------------------------------------------------------------------ numbers from the chapter and the code
def _free(fn, name):
    """A value a guide figure's draw function closes over (the exact data the figure draws)."""
    names = fn.__code__.co_freevars
    if name not in names:
        raise KeyError(f"{fn.__name__} has no free variable {name!r}; has {names}")
    return fn.__closure__[names.index(name)].cell_contents


DOC = record(CHAPTER)
FIG = {f["tag"]: f for f in DOC.figures()}
SECTIONS = [b["title"] for b in DOC.of_kind("section")]

# TinyGPT2 and the sentence (Figure 1.2)
M = _free(FIG["1.2"]["draw"], "m")
TOKS = _free(FIG["1.2"]["draw"], "toks")
T = len(TOKS)
D, N_LAYERS, N_HEADS, VOCAB = M.d_model, M.n_layers, M.n_heads, M.vocab_size
TINY_PARAMS = M.num_params()

# the 5-token attention example (Figures 1.3 and 1.4). Figure 1.3's own "V" is rebound later in the chapter
# (to the vocabulary size), so the value matrix is recomputed here from the same X and W_v.
_qkv, _att = FIG["1.3"]["draw"], FIG["1.4"]["draw"]
AX, AQ, AK = _free(_qkv, "X"), _free(_qkv, "Q"), _free(_qkv, "K")
AV = AX @ _free(_qkv, "Wv")
AS, AA, AO, AMASK = _free(_att, "S"), _free(_att, "A"), _free(_att, "O"), _free(_att, "mask")
HD = AQ.shape[1]
assert np.allclose(AA @ AV, AO), "attention example: A·V must reproduce the figure's output"

# two heads (Figure 1.5)
HEAD_MAPS = _free(FIG["1.5"]["draw"], "maps")

# output head (Figure 1.8)
P_NEXT, TOP = _free(FIG["1.8"]["draw"], "p"), _free(FIG["1.8"]["draw"], "order")

# one token's trip down the residual stream (last token, through both layers)
def _stream_trip():
    x = M.wte[TOKS] + M.wpe[:T]
    mask = causal_mask(T)
    states, edits, ln_in = [x[-1].copy()], [], x[-1].copy()
    for layer in M.layers:
        h = layer_norm(x, layer["ln1_g"], layer["ln1_b"])
        q, k, v = np.split(h @ layer["W_qkv"] + layer["b_qkv"], 3, axis=-1)
        out, _ = scaled_dot_product_attention(M._split(q), M._split(k), M._split(v), mask)
        e = M._merge(out) @ layer["W_o"] + layer["b_o"]
        x = x + e
        edits.append(e[-1].copy())
        states.append(x[-1].copy())
        e = M._mlp(layer, x)
        x = x + e
        edits.append(e[-1].copy())
        states.append(x[-1].copy())
    assert np.allclose(layer_norm(x, M.lnf_g, M.lnf_b) @ M.wte.T, M.forward(TOKS)), "trip must match forward()"
    return np.array(states), np.array(edits), ln_in


STATES, EDITS, LN_RAW = _stream_trip()
LN_OUT = layer_norm(LN_RAW, 1.0, 0.0)
EDIT_SIZES = np.linalg.norm(EDITS, axis=1)
STREAM_SIZE = np.linalg.norm(STATES[0])

# generation with a KV cache
N_NEW = 4
GEN, CACHE = M.generate(TOKS, N_NEW)
CACHE_ROWS = CACHE[0]["k"].shape[1]
CACHE_NUMBERS = TinyGPT2.cache_values(CACHE)
assert CACHE_NUMBERS == CACHE_ROWS * 2 * N_LAYERS * D
RECOMPUTE_ROWS = sum(T + j + 1 for j in range(N_NEW))     # rows of K and V rebuilt without a cache

# GPT-2 small, counted part by part (the chapter's own table)
_tbl = DOC.of_kind("table")[0]
PARAM_HEADER, PARAM_ROWS = _tbl["header"], _tbl["rows"]
_d, _V, _L, _ctx = 768, 50257, 12, 1024                       # the sizes the chapter states
EMB, POS = _V * _d, _ctx * _d
QKV, WO, UP, DOWN, LNS = 3 * _d * _d + 3 * _d, _d * _d + _d, 4 * _d * _d + 4 * _d, 4 * _d * _d + _d, 4 * _d
LAYER = 12 * _d * _d + 13 * _d
FINAL_LN = 2 * _d
GPT2_TOTAL = TinyGPT2.expected_num_params(_V, _d, _L, _ctx)
assert QKV + WO + UP + DOWN + LNS == LAYER and EMB + POS + _L * LAYER + FINAL_LN == GPT2_TOTAL
assert PARAM_ROWS[-1][2] == f"**{GPT2_TOTAL:,}**", "the chapter table total must match the closed form"

LLAMA = budgets.LLAMA_3_1_8B
_llama = budgets.dense_param_breakdown(LLAMA)
LLAMA_MLP_SHARE = _llama["mlp"] / _llama["total"]


def f2(x: float) -> str:
    return f"minus {abs(x):.2f}" if x < 0 else f"{x:.2f}"


# ------------------------------------------------------------------ spoken numbers
_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _under_1000(n: int) -> str:
    h, r = divmod(n, 100)
    parts = [f"{_ONES[h]} hundred"] if h else []
    if r:
        parts.append(_ONES[r] if r < 20 else _TENS[r // 10] + ("" if r % 10 == 0 else f" {_ONES[r % 10]}"))
    return " and ".join(parts)


def spell(n: int) -> str:
    """124439808 -> 'one hundred and twenty four million, four hundred and thirty nine thousand, eight hundred and eight'."""
    if n < 0:
        raise ValueError("spell() takes non-negative integers")
    if n == 0:
        return "zero"
    groups = []
    for value, name in ((10 ** 9, " billion"), (10 ** 6, " million"), (10 ** 3, " thousand"), (1, "")):
        q, n = divmod(n, value)
        if q:
            groups.append((_under_1000(q) + name, q, value))
    words = [g[0] for g in groups]
    if len(groups) > 1 and groups[-1][2] == 1 and groups[-1][1] < 100:
        return ", ".join(words[:-1]) + " and " + words[-1]
    return ", ".join(words)


def _say_decimal(m) -> str:
    return f"{spell(int(m.group(1)))} point {' '.join(_ONES[int(c)] for c in m.group(2))}"


SPEECH = [
    (r"\bTinyGPT2\b", "tiny G P T two"),
    (r"\bGPT-2\b", "G P T two"),
    (r"\bLlama 3\.1 8B\b", "llama three point one, eight B"),
    (r"\bKV\b", "K V"),
    (r"\bMLPs\b", "M L Ps"),
    (r"\bMLP\b", "M L P"),
    (r"\bLayerNorms\b", "layer norms"),
    (r"\bReLU\b", "ray-loo"),
    (r"\bNumPy\b", "num pie"),
    (r"\bt([1-9])\b", r"T \1"),
    (r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?!\d)(?!,\d)", lambda m: spell(int(m.group().replace(",", "")))),
    (r"(?<![\d.])(\d+)\.(\d+)(?!\d)", _say_decimal),
]


# ------------------------------------------------------------------ drawing helpers
def _top(s: V.Slide):
    """A full-slide matplotlib canvas in inches with a TOP-LEFT origin (y grows downward)."""
    return s.canvas(0, 0, s.w, s.h, (0, s.w), (s.h, 0))


def _sq(ax, x, y, w, h, fc, text=None, fs=20, color=INK, ec="white", lw=1.5, bold=False):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw))
    if text is not None:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
                fontweight="bold" if bold else "normal")


def _pill(ax, x, y, w, h, fc, ec, text, fs=20, color=INK, lw=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, fontweight="bold")


def _shade(v, vmax, cmap="RdBu_r", lo=None):
    if lo is None:
        t = 0.5 + 0.5 * float(np.clip(v / vmax, -1, 1))
    else:
        t = float(np.clip((v - lo) / (vmax - lo), 0, 1))
    rgba = colormaps[cmap](0.08 + 0.84 * t if cmap != "RdBu_r" else t)
    dark = (0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]) < 0.5
    return rgba, ("white" if dark else INK)


def _num(x, nd=2):
    x = float(x)
    if abs(x) < 0.5 * 10 ** -nd:        # no "−0.00"
        x = 0.0
    return f"{x:.{nd}f}".replace("-", "−")


# ------------------------------------------------------------------ animation 1: attention, step by step
GRID_X, GRID_Y, CELL = 1.15, 1.35, 0.86
FUTURE = [(i, j) for i in range(5) for j in range(5) if j > i]


def _attn_grid(ax, stage, p):
    smax = np.abs(AS).max()
    for i in range(5):
        ax.text(GRID_X - 0.15, GRID_Y + i * CELL + CELL / 2, f"t{i + 1}", ha="right", va="center", fontsize=20,
                color=MUTED)
        ax.text(GRID_X + i * CELL + CELL / 2, GRID_Y + 5 * CELL + 0.3, f"t{i + 1}", ha="center", va="center",
                fontsize=20, color=MUTED)
    n_fill = int(min(p / 0.8, 1.0) * 25 + 1e-9) if stage == 0 else 25
    n_mask = (int(min(p / 0.75, 1.0) * len(FUTURE) + 1e-9) if stage == 1 else (0 if stage == 0 else len(FUTURE)))
    rows_done = (int(min(p / 0.85, 1.0) * 5 + 1e-9) if stage == 2 else (5 if stage == 3 else 0))
    masked = set(FUTURE[:n_mask])
    for i in range(5):
        for j in range(5):
            x, y = GRID_X + j * CELL, GRID_Y + i * CELL
            k = i * 5 + j
            if stage == 0 and k >= n_fill:
                _sq(ax, x, y, CELL, CELL, "#ffffff", ec="#d5d9e0")
            elif (i, j) in masked:
                # after softmax (row i done) a masked score has become a weight of exactly 0
                _sq(ax, x, y, CELL, CELL, "#e4e7ee", "0" if i < rows_done else "−∞", fs=18, color="#8a909c")
            elif i < rows_done:
                fc, tc = _shade(AA[i, j], 1.0, "Purples", lo=0.0)
                _sq(ax, x, y, CELL, CELL, fc, _num(AA[i, j]), fs=19, color=tc)
            else:
                fc, tc = _shade(AS[i, j], smax)
                _sq(ax, x, y, CELL, CELL, fc, _num(AS[i, j], 1), fs=20, color=tc)
    # highlight
    if stage == 0:
        i, j = (4, 0) if p > 0.86 else divmod(max(n_fill - 1, 0), 5)
        ax.add_patch(Rectangle((GRID_X + j * CELL, GRID_Y + i * CELL), CELL, CELL, fc="none", ec=GOLD, lw=5))
        return int(i), int(j)
    if stage in (2, 3):
        i = min(rows_done, 4) if stage == 2 else min(int(min(p / 0.8, 1.0) * 5 + 1e-9), 4)
        ax.add_patch(Rectangle((GRID_X, GRID_Y + i * CELL), 5 * CELL, CELL, fc="none", ec=GOLD, lw=5))
        return int(i), 0
    return 0, 0


def _anim_attention(stage):
    titles = ["① score every pair:  S = Q·Kᵀ / √3", "② hide the future (causal mask)", "③ softmax each row → A",
              "④ mix the values:  output = A · V"]

    def fn(s: V.Slide, p: float):
        ax = _top(s)
        ax.text(0.5, 0.6, titles[stage], fontsize=28, fontweight="bold", color=NAVY, va="center")
        i, j = _attn_grid(ax, stage, p)
        rx = 6.4
        if stage == 0:
            ax.text(rx, 1.9, f"query of t{i + 1}:   q = [{', '.join(_num(v) for v in AQ[i])}]", fontsize=24,
                    color=COL["attn"], va="center")
            ax.text(rx, 2.8, f"key of t{j + 1}:      k = [{', '.join(_num(v) for v in AK[j])}]", fontsize=24,
                    color=COL["compute"], va="center")
            ax.text(rx, 3.9, f"q · k = {_num(AQ[i] @ AK[j])}", fontsize=34, color=INK, va="center")
            ax.text(rx, 5.0, f"÷ √{HD}  →  S[t{i + 1}, t{j + 1}] = {_num(AS[i, j])}", fontsize=34, color=INK,
                    fontweight="bold", va="center")
            ax.text(rx, 6.6, "dividing by √(head width) keeps scores in a sensible range", fontsize=22,
                    color=MUTED, style="italic", va="center")
        elif stage == 1:
            n_mask = int(min(p / 0.75, 1.0) * len(FUTURE) + 1e-9)
            ax.text(rx, 2.0, "token i may only read tokens 1 … i", fontsize=28, color=INK, va="center")
            ax.text(rx, 3.0, "future entries are set to −∞ (grey)", fontsize=28, color=INK, va="center")
            ax.text(rx, 4.5, f"{n_mask} of {len(FUTURE)} future entries hidden", fontsize=34, color=COL["warn"],
                    fontweight="bold", va="center")
            ax.text(rx, 6.2, "no peeking: that is what lets the model be", fontsize=22, color=MUTED, style="italic",
                    va="center")
            ax.text(rx, 6.75, "trained to predict the next token", fontsize=22, color=MUTED, style="italic",
                    va="center")
        elif stage == 2:
            bx = V.style_axes(s.axes(rx + 0.6, 1.5, 9.4, 4.6), 18)
            row = AA[i]
            bx.bar([f"t{j + 1}" for j in range(5)], row, color=[COL["attn"] if j <= i else "#d5d9e0" for j in range(5)],
                   width=0.6)
            bx.set_ylim(0, 1.15)
            for j, v in enumerate(row):
                bx.text(j, v + 0.03, _num(v), ha="center", fontsize=20, color=INK)
            ax.text(rx, 1.15, f"row t{i + 1} after softmax: shares add up to {row.sum():.2f}", fontsize=24,
                    color=INK, fontweight="bold", va="center")
            ax.text(rx, 7.1, "masked entries (−∞) get a share of exactly 0", fontsize=22, color=MUTED,
                    style="italic", va="center")
        else:
            vx, ox, c = rx + 1.9, rx + 6.8, 0.86
            ax.text(rx + 0.55, 1.05, f"A[t{i + 1}, j]", ha="center", fontsize=20, color=GOLD, fontweight="bold",
                    va="center")
            ax.text(vx + 1.5 * c, 1.05, "values V", ha="center", fontsize=20, color=COL["out"], fontweight="bold",
                    va="center")
            ax.text(ox + 1.5 * c, 1.05, "outputs", ha="center", fontsize=20, color=COL["out"], fontweight="bold",
                    va="center")
            vmax = np.abs(AV).max()
            for j in range(5):
                y = GRID_Y + j * CELL
                w = AA[i, j]
                ax.add_patch(Rectangle((rx, y + 0.14), 1.1 * w, CELL - 0.28, fc=tint(GOLD, 0.35), ec="none"))
                ax.text(rx + 1.2, y + CELL / 2, _num(w), fontsize=19, va="center", color=INK if w > 0 else MUTED)
                for col in range(3):
                    fc, tc = _shade(AV[j, col], vmax)
                    _sq(ax, vx + col * c, y, c, CELL, fc if w > 0 else "#f0f1f4", _num(AV[j, col]), fs=18,
                        color=tc if w > 0 else "#b0b5bf")
            ax.text(vx + 3 * c + 0.55, GRID_Y + 2.5 * CELL, "→", fontsize=40, color=INK, ha="center", va="center")
            within = min(p / 0.8, 1.0) * 5 - i
            for r in range(5):
                show = r < i or (r == i and (within > 0.55 or p > 0.8))
                for col in range(3):
                    if show:
                        fc, tc = _shade(AO[r, col], vmax)
                        _sq(ax, ox + col * c, GRID_Y + r * CELL, c, CELL, fc, _num(AO[r, col]), fs=18, color=tc)
                    else:
                        _sq(ax, ox + col * c, GRID_Y + r * CELL, c, CELL, "#ffffff", ec="#d5d9e0")
            ax.add_patch(Rectangle((ox, GRID_Y + i * CELL), 3 * c, CELL, fc="none", ec=GOLD, lw=5))
            terms = " + ".join(f"{_num(AA[i, j])}·v{j + 1}" for j in range(i + 1))
            ax.text(0.5, 7.15, f"output t{i + 1} = {terms}", fontsize=23, color=INK, va="center")
            if within > 0.55 or p > 0.8:
                ax.text(0.5, 7.9, f"= [{', '.join(_num(v) for v in AO[i])}]   a blend of everything t{i + 1} "
                                  "may read", fontsize=23, color=COL["out"], fontweight="bold", va="center")
    return fn


# ------------------------------------------------------------------ animation 2: the residual highway
STATIONS = ["embed", "Attn 1", "MLP 1", "Attn 2", "MLP 2"]


def anim_residual(s: V.Slide, p: float):
    n_edit = len(EDITS)
    t = (p - 0.08) / 0.84 * n_edit
    e = int(np.clip(np.floor(t), 0, n_edit - 1))
    within = float(np.clip(t - e, 0, 1)) if p >= 0.08 else -1.0
    if within < 0:
        vec, edit, k_done = STATES[0], None, 0
    elif p >= 0.92:
        vec, edit, k_done = STATES[-1], None, n_edit
    else:
        q = float(np.clip((within - 0.45) / 0.45, 0, 1))
        vec = STATES[e] + EDITS[e] * q
        edit, k_done = EDITS[e], e + (1 if q >= 1 else 0)
    s.text(0.6, 0.7, f"the last token's {D} numbers, travelling down the residual stream", size=26, style="bold",
           color=NAVY)
    bx = V.style_axes(s.axes(1.1, 1.3, 10.2, 4.3), 17)
    xs = np.arange(D)
    bx.bar(xs - 0.17, vec, width=0.34, color=COL["resid"], label="stream")
    if edit is not None:
        bx.bar(xs + 0.17, edit, width=0.34, color=GOLD, label="this half-block's edit")
    bx.axhline(0, color="#888", lw=1)
    lo = min(STATES.min(), EDITS.min()) * 1.25
    hi = max(STATES.max(), EDITS.max()) * 1.35
    bx.set_ylim(lo, hi)
    bx.set_xticks(xs, [str(i + 1) for i in xs])
    bx.legend(fontsize=17, frameon=False, loc="upper left")
    where = STATIONS[e + 1] if edit is not None else ("head" if k_done == n_edit else "embed")
    s.text(12.2, 2.0, f"now at: {where}", size=28, style="bold", color=INK)
    s.text(12.2, 3.0, f"stream length  {np.linalg.norm(vec):.2f}", size=24, color=COL["resid"])
    if edit is not None:
        s.text(12.2, 3.8, f"edit length  {EDIT_SIZES[e]:.2f}", size=24, color=GOLD)
    s.text(12.2, 4.9, "edits are added,", size=22, style="italic", color=MUTED)
    s.text(12.2, 5.4, "never a replacement", size=22, style="italic", color=MUTED)
    # the highway
    ax = _top(s)
    y = 7.55
    ax.plot([0.7, 17.1], [y, y], color=COL["resid"], lw=10, alpha=0.75, solid_capstyle="round", zorder=1)
    xs_st = [1.3 + i * 3.05 for i in range(6)]
    _pill(ax, xs_st[0] - 0.65, y - 0.35, 1.3, 0.7, tint(COL["embed"], 0.6), COL["embed"], "embed", fs=19)
    for i, nm in enumerate(STATIONS[1:]):
        x = xs_st[i + 1]
        kind = "attn" if nm.startswith("Attn") else "mlp"
        on = edit is not None and i == e
        _pill(ax, x - 0.75, 6.0, 1.5, 0.62, tint(COL[kind], 0.2 if on else 0.75), GOLD if on else COL[kind], nm,
              fs=19, lw=4 if on else 2)
        ax.annotate("", (x, y - 0.3), (x, 6.62), arrowprops=dict(arrowstyle="-|>", color=GOLD if on else "#888",
                                                                 lw=2.5 if on else 1.4, mutation_scale=18))
        ax.add_patch(Circle((x, y), 0.3, fc="white", ec=COL["resid"], lw=3, zorder=3))
        ax.text(x, y, "+", ha="center", va="center", fontsize=26, color=COL["resid"], fontweight="bold", zorder=4)
    _pill(ax, xs_st[-1] - 0.6, y - 0.35, 1.2, 0.7, tint(COL["out"], 0.6), COL["out"], "head", fs=19)
    pos = xs_st[0] if within < 0 else (xs_st[-1] - 0.95 if p >= 0.92 else
                                       xs_st[e] + (xs_st[e + 1] - xs_st[e]) * min(within / 0.45, 1.0))
    ax.add_patch(Circle((pos, y), 0.17, fc=GOLD, ec=NAVY, lw=2, zorder=5))


# ------------------------------------------------------------------ animation 3: LayerNorm rescales one row
def anim_layernorm(s: V.Slide, p: float):
    mu, sd = LN_RAW.mean(), LN_RAW.std()
    if p < 0.15:
        vals, title = LN_RAW, "1. the token's raw numbers"
    elif p < 0.5:
        q = (p - 0.15) / 0.35
        vals, title = LN_RAW - mu * q, "2. subtract the mean"
    else:
        q = min((p - 0.5) / 0.35, 1.0)
        vals, title = (LN_RAW - mu) * (1 + (1 / sd - 1) * q), "3. divide by the standard deviation"
    s.text(0.6, 0.7, title, size=30, style="bold", color=NAVY)
    bx = V.style_axes(s.axes(1.1, 1.4, 10.2, 6.6), 18)
    bx.bar(np.arange(D), vals, color=COL["norm"], width=0.6)
    bx.axhline(0, color="#888", lw=1)
    lo, hi = LN_OUT.min() * 1.2, LN_OUT.max() * 1.25
    bx.set_ylim(lo, hi)
    bx.set_xticks(np.arange(D), [str(i + 1) for i in range(D)])
    for i, v in enumerate(vals):
        bx.text(i, v + (0.03 if v >= 0 else -0.03) * (hi - lo), _num(v), ha="center", va="bottom" if v >= 0 else "top",
                fontsize=18, color=INK)
    s.text(12.3, 2.4, f"mean  {_num(vals.mean())}", size=32, style="bold", color=INK)
    s.text(12.3, 3.5, f"std     {_num(vals.std())}", size=32, style="bold", color=INK)
    s.rich(12.3, 4.6, "every layer reads its input in the same steady range", size=22, color=MUTED, width=5.1)


# ------------------------------------------------------------------ animation 4: generation with a KV cache
def anim_kv(s: V.Slide, p: float):
    step = min(int(p / 0.92 * N_NEW), N_NEW - 1)
    within = min(p / 0.92 * N_NEW - step, 1.0) if p < 0.92 else 1.0
    n = T + step + 1
    s.text(0.6, 0.65, f"writing new token {step + 1} of {N_NEW}  (the prompt had {T} tokens)", size=26,
           style="bold", color=NAVY)
    ax = _top(s)
    rh, cw = 0.46, 0.34
    top = 2.25
    cum_left = sum(T + j + 1 for j in range(step + 1))
    for panel, x0 in enumerate((0.5, 9.3)):
        cached = panel == 1
        ax.text(x0, 1.2, "With a KV cache" if cached else "Without a cache", fontsize=26, fontweight="bold",
                color=COL["kv"] if cached else COL["warn"], va="center")
        ax.text(x0, 1.65, "compute one new row, reuse the rest" if cached else "rebuild every K and V row, every step",
                fontsize=20, color=MUTED, style="italic", va="center")
        kx, vx = x0 + 0.9, x0 + 0.9 + 4 * cw + 0.35
        ax.text(kx + 2 * cw, top - 0.05, "K", fontsize=20, color=COL["cache"], fontweight="bold", ha="center",
                va="bottom")
        ax.text(vx + 2 * cw, top - 0.05, "V", fontsize=20, color=COL["compute"], fontweight="bold", ha="center",
                va="bottom")
        for r in range(T + N_NEW):
            y = top + r * rh
            if r >= n:
                continue
            new = r == n - 1
            ax.text(x0 + 0.75, y + rh / 2, f"t{r + 1}", fontsize=18, color=INK if new else MUTED, ha="right",
                    va="center")
            if cached:
                kc = tint(COL["cache"], 0.05 if new else 0.62)
                vc = tint(COL["compute"], 0.05 if new else 0.62)
                if new and within < 0.35:
                    kc = vc = "#ffffff"
            else:
                flash = 0.05 if within > 0.35 else 0.55
                kc, vc = tint(COL["warn"], flash), tint(COL["warn"], flash)
            for j in range(4):
                _sq(ax, kx + j * cw, y, cw, rh, kc, ec="white", lw=1)
                _sq(ax, vx + j * cw, y, cw, rh, vc, ec="white", lw=1)
        qy = top + (n - 1) * rh
        _pill(ax, vx + 4 * cw + 0.55, qy - 0.04, 1.4, rh + 0.08, tint(COL["attn"], 0.55), COL["attn"], "new q", fs=18)
        ax.annotate("", (vx + 4 * cw + 0.05, qy + rh / 2), (vx + 4 * cw + 0.55, qy + rh / 2),
                    arrowprops=dict(arrowstyle="-|>", color=COL["attn"], lw=2, mutation_scale=16))
        if cached:
            ax.text(x0 + 4.9, top + 1.2, f"{n - 1} rows reused", fontsize=22, color=COL["kv"], va="center")
            ax.text(x0 + 4.9, top + 1.75, "1 row computed", fontsize=22, color=COL["kv"], fontweight="bold",
                    va="center")
        else:
            ax.text(x0 + 4.9, top + 1.2, f"{n} rows computed", fontsize=22, color=COL["warn"], fontweight="bold",
                    va="center")
            ax.text(x0 + 4.9, top + 1.75, "this step", fontsize=22, color=COL["warn"], va="center")
        total = step + 1 if cached else cum_left
        ax.text(x0, 7.4, f"K and V rows computed so far: {total}", fontsize=22, fontweight="bold",
                color=COL["kv"] if cached else COL["warn"], va="center")
    ax.plot([8.9, 8.9], [1.0, 7.5], color="#d5d9e0", lw=2)
    ax.text(0.5, 8.3, f"cache now: {n} rows × (K and V) × {N_LAYERS} layers × {D} numbers = {n * 2 * N_LAYERS * D}",
            fontsize=21, color=INK, va="center")


# ------------------------------------------------------------------ animation 5: the parameter counter
SEGMENTS = ([("token embedding", EMB, COL["embed"]), ("position embedding", POS, tint(COL["embed"], 0.45))] +
            [(f"layer {i + 1}", LAYER, COL["attn"] if i % 2 == 0 else tint(COL["attn"], 0.4)) for i in range(_L)] +
            [("final LayerNorm", FINAL_LN, COL["norm"])])


def anim_params(s: V.Slide, p: float):
    n = len(SEGMENTS)
    t = min(p / 0.86, 1.0) * n
    k = min(int(t), n - 1)
    frac = 1.0 if p >= 0.86 else t - k
    shown = [seg[1] for seg in SEGMENTS[:k]] + [SEGMENTS[k][1] * frac]
    value = int(round(sum(shown))) if p < 0.86 else GPT2_TOTAL
    s.text(0.6, 0.7, "GPT-2 small, counted part by part", size=28, style="bold", color=NAVY)
    s.text(0.6, 2.35, f"{value:,}", size=80, style="bold", color=COL["out"] if p >= 0.86 else INK)
    s.text(0.65, 3.1, "parameters", size=26, color=MUTED)
    layers_done = sum(1 for seg in SEGMENTS[:k] if seg[0].startswith("layer")) + \
        (1 if SEGMENTS[k][0].startswith("layer") and frac >= 1 else 0)
    legend = [("token embedding (V × d)", EMB, 0), ("position embedding (1024 × d)", POS, 1),
              (f"layers: {layers_done} of {_L} × {LAYER:,}", layers_done * LAYER, 2),
              ("final LayerNorm (2d)", FINAL_LN, n - 1)]
    y = 1.35
    for name, val, idx in legend:
        reached = k > idx or (k == idx and frac > 0) or (idx == 2 and k >= 2)
        s.text(9.4, y, name, size=22, color=INK if reached else "#a9b0bc",
               style="bold" if (k == idx or (idx == 2 and 2 <= k < n - 1)) and p < 0.86 else "normal")
        s.text(17.2, y, f"{val:,}" if reached else "", size=22, color=INK, ha="right")
        y += 0.62
    # the bar
    x0, w, by, bh = 0.6, 16.6, 4.55, 1.0
    s.box(x0, by, w, bh, fc="#eceef2", r=0.05)
    x = x0
    for seg, amount in zip(SEGMENTS, shown):
        ww = w * amount / GPT2_TOTAL
        s.rect(x, by, ww, bh, seg[2])
        x += ww
    if k > 0:
        s.text(x0 + w * EMB / GPT2_TOTAL / 2, by + bh + 0.5, f"token embedding  {EMB / GPT2_TOTAL:.0%}", size=20,
               color=INK, ha="center")
    if layers_done == _L:
        mid = (EMB + POS + _L * LAYER / 2) / GPT2_TOTAL
        s.text(x0 + w * mid, by + bh + 0.5, f"{_L} layers  {_L * LAYER / GPT2_TOTAL:.0%}", size=20, color=INK,
               ha="center")
    if p >= 0.86:
        s.text(0.6, 7.35, f"= GPT-2 small's published {GPT2_TOTAL:,}", size=28, style="bold", color=COL["out"])
        s.text(0.6, 8.15, "V·d + 1024·d + L·(12d² + 13d) + 2d", size=24, color=MUTED)


# ------------------------------------------------------------------ the episode
def build() -> Episode:
    f = FIG
    agenda = ["The whole model at a glance", "Step 1: tokens plus positions", "Step 2: attention, where tokens talk",
              "Step 3: many heads", "Step 4: the MLP", "Step 5: the residual stream and LayerNorm",
              "Steps 6 and 7: the next token and the KV cache", f"Counting {GPT2_TOTAL:,} parameters"]
    ep = Episode("1", TITLE, speech=SPEECH)
    card = lambda active=None: Still(lambda: V.card_episode("1", TITLE, SUBTITLE, agenda, active), full=True)  # noqa: E731
    sec = lambda k, t, line: Still(lambda: V.card_section(k, t, line), full=True)  # noqa: E731
    s11, s12, s13, s14, s15, s16, s17, s18 = SECTIONS
    code = DOC.of_kind("code")[0]
    qkv_bullets = DOC.of_kind("bullets")[0]["items"]
    attn_steps = DOC.of_kind("steps")[0]["items"]
    eq_attn, eq_mlp = (b["tex"] for b in DOC.of_kind("equation"))
    callouts = DOC.of_kind("callout")
    t_attn, t_cache, w_price, t_params = callouts
    resid_bullets = DOC.of_kind("bullets")[1]["items"]
    top_id, top_p = int(TOP[0]), float(P_NEXT[TOP[0]])
    h1, h2 = HEAD_MAPS
    gelu1, gelu_m1 = float(gelu(1.0)), float(gelu(-1.0))

    # ---- opening
    ep.add("Welcome back to LLM Architectures, Step by Step. This is episode one: the GPT-2 block, the skeleton of "
           "every model in this series. Today we walk one sentence through it.", card())
    ep.add("Here is the plan. First, the whole model at a glance. Then seven steps, one piece at a time, from "
           "the first lookup to writing text. Finally, we count every parameter of GPT-2 small by hand.", card(0))
    ep.add(f"Our test subject is TinyGPT2, from this project's code. It has a "
           f"vocabulary of {VOCAB} tokens, a width of {D}, {N_HEADS} heads and {N_LAYERS} layers: just "
           f"{TINY_PARAMS:,} parameters, yet it runs exactly the same steps as the real thing.", card(0))
    ep.add("Last time, in episode zero, we built three tools. Tokens become vectors by looking up "
           "rows in an embedding table. The dot product scores how well two vectors match, and a matrix multiply "
           "is many dot products. And softmax turns any list of scores into shares that add up to one. Today all "
           "three snap together into one machine.",
           Still(lambda: V.slide_callout("recap", "Last time · Episode 0", [
               "Tokens become vectors: look up one row per token in the **embedding table**.",
               "The **dot product** scores how well two vectors match; a matrix multiply is many of them.",
               "**Softmax** turns scores into shares that add up to 1."])))
    ep.add("Here is the whole model in six lines. Look up the tokens and add positions. Then repeat one block N "
           "times: attention on a normalised copy, added back, then an MLP on a normalised copy, added back. "
           "Finally, compare the result with the embedding table to score every possible next token.",
           Still(lambda: V.slide_code(code["text"], code["title"], size=21)))
    ep.add("And here is the same model as a picture. Tokens are embedded on the left, flow through the block in "
           "the middle, and the head on the right predicts the next token.",
           FigureView(f["1.1"]))
    ep.add("The dashed box is one block, and it repeats. GPT-2 small stacks 12 of them, Llama 3.1 8B stacks 32. "
           "Every block has the same two halves: attention, then an MLP, each starting with a LayerNorm.",
           FigureView(f["1.1"], spot=(0.255, 0.02, 0.735, 0.98)))
    ep.add("The blue arrows matter most. They carry a copy of the input around each half-block, and the plus "
           "signs add the half-block's output back on. So a half-block never replaces the vector. It adds an "
           "edit. This highway is called the residual stream.",
           FigureView(f["1.1"], spot=(0.13, 0.1, 0.815, 0.8)))

    # ---- 1.1
    ep.add("Step one. Look up the tokens, and add positions.",
           sec("Step 1", "Look up tokens, add positions", "Two tables, one sum per token"), section=s11)
    ep.add("Our sentence is: The cat sat on the mat. Six tokens. As in episode zero, each token id picks one row "
           f"of the token embedding table. These are TinyGPT2's real rows, {D} numbers each. Red is positive, "
           "blue is negative.", FigureView(f["1.2"], spot=(0.0, 0.0, 0.295, 1.0)))
    ep.add("GPT-2 owns a second table, with one learned row per position: position zero, one, two, and so on, up "
           "to 1,023. The row for each position is simply added to the token's row.",
           FigureView(f["1.2"], spot=(0.32, 0.0, 0.61, 1.0)))
    ep.add("Why bother? Attention on its own does not see word order. Without positions, the model could not tell "
           "dog bites man from man bites dog. Episode three replaces this table with RoPE.",
           FigureView(f["1.2"], spot=(0.68, 0.0, 1.0, 1.0)))
    ep.add("Follow the first word across the three panels: its token row, plus the row for position zero, gives "
           "its row of x.", FigureView(f["1.2"], spot=(0.01, 0.185, 0.99, 0.28)))
    ep.add("Now the fifth word. Each place gets its own position row, so even a repeated word gets a different "
           "sum. The result, x, is the residual stream: one row per token, d numbers per row.",
           FigureView(f["1.2"], spot=(0.01, 0.708, 0.99, 0.802)))

    # ---- 1.2
    ep.add("Step two. Attention, the part where tokens talk.",
           sec("Step 2", "Attention, the part where tokens talk", "Queries, keys, values, and a causal mask"),
           section=s12)
    ep.add("Attention lets each token pull in information from earlier tokens. Every token makes three vectors "
           "from its own row, using three learned weight matrices. A query: what am I looking for? A key: what do "
           "I contain? And a value: what do I hand over if someone picks me?",
           Still(lambda: V.slide_list("Three vectors per token", qkv_bullets, "bullets", size=36)))
    ep.add("Picture a library. Your query is the question you walk in with. Each book's key is the label on its "
           "spine, and its value is what is written inside. You read mostly from the books whose labels match.",
           Still(lambda: V.slide_callout("analogy", "Picture it", [
               "**Query**: the question you walk in with.", "**Key**: the label on each book's spine.",
               "**Value**: what is written inside. Read most from the books whose labels match best."])))
    ep.add(f"Here it is with real numbers: {AX.shape[0]} tokens, a model width of {AX.shape[1]}, and one head of "
           f"width {HD}. Each row of x belongs to one token.",
           FigureView(f["1.3"], cam=(0.0, 0.0, 0.775, 0.88), spot=(0.0, 0.0, 0.215, 0.84)))
    ep.add("Multiply x by the query matrix and we get Q, one query per token. Multiply the same x by the key "
           "matrix and we get K, one key per token. A third matrix gives the values.", FigureView(f["1.3"], cam=(0.0, 0.0, 0.775, 0.88), spot=(0.315, 0.0, 0.765, 0.84)))
    ep.add("Then come four steps. Score every pair. Hide the future. Softmax each row. Mix the values. Let us "
           "watch each one happen on these exact numbers.",
           Still(lambda: V.slide_list("Four steps", attn_steps, "steps", size=24)))
    i5 = AX.shape[0] - 1
    ep.add(f"Step one: score every pair. Entry i, j is token i's query dotted with token j's key, divided by the "
           f"square root of the head width. For the last token's query against the first token's key, the dot "
           f"product is {f2(AQ[i5] @ AK[0])}, and dividing by the square root of {HD} gives {f2(AS[i5, 0])}. "
           "Dividing keeps the scores in a sensible range.", Anim(_anim_attention(0), fps=15))
    ep.add("Step two: hide the future. Token i may only read tokens one to i, so every entry above the diagonal "
           "is set to minus infinity, shown in grey. So during training, it cannot peek at the answer.", Anim(_anim_attention(1), fps=15))
    ep.add("Step three: softmax each row. Each row of scores becomes shares that add up to one, and minus "
           "infinity becomes a share of exactly zero. These shares are the attention weights, A. The first token "
           "can only read itself.", Anim(_anim_attention(2), fps=15))
    ep.add(f"Step four: mix the values. Output row i is a blend of the value rows, weighted by row i of A. For the "
           f"last token, that is {f2(AA[i5, 0])} of the first value row, plus {f2(AA[i5, 1])} of the second, and "
           "so on. The result carries information from the whole sentence so far.",
           Anim(_anim_attention(3), fps=15))
    ep.add("Here are all four steps side by side: the scores, the masked scores, the attention weights, and the "
           "output.", FigureView(f["1.4"]))
    ep.add(f"Row t5 of A shows how the last token splits its attention over all five tokens: {f2(AA[i5, 0])} on "
           f"the first, and between {f2(AA[i5, 1:].min())} and {f2(AA[i5, 1:].max())} on each of the others.",
           FigureView(f["1.4"], spot=(0.572, 0.635, 0.792, 0.79)))
    ep.add("All four steps fit in one line. Softmax of Q times K transposed, divided by the square root of the "
           "head size, plus the mask, times V. This one line is the heart of the block.",
           Still(lambda: V.slide_equation(eq_attn, "Score, mask, softmax, mix.")))
    ep.add("And the project's tests prove the two promises. Change token five, and the outputs for tokens one to "
           "four do not move at all. And every row of A adds up to exactly one, with zero weight on later tokens.",
           Still(lambda: V.slide_callout("test", t_attn["title"], t_attn["items"], size=25)))

    # ---- 1.3
    ep.add("Step three. Many heads look for different things.",
           sec("Step 3", "Many heads look for different things", "Split the width, attend in parallel, glue back"),
           section=s13)
    ep.add("One attention pattern per layer is limiting. A token may need to find its verb and the previous "
           "sentence's subject at the same time. So the width is split into heads: here, eight numbers become two "
           "heads of four, each running the four steps on its own slice.",
           FigureView(f["1.5"], spot=(0.0, 0.0, 0.305, 0.72)))
    ep.add(f"Here is head one on our sentence, with random weights. Rows are the reading token, columns the "
           f"token being read, and grey is the future. The word sat puts {h1[2, 2] * 100:.0f} percent "
           f"on itself, and the word on puts {h1[3, 2] * 100:.0f} percent on sat.",
           FigureView(f["1.5"], spot=(0.395, 0.08, 0.67, 1.0)))
    ep.add(f"Head two reads the same sentence differently: the word the puts {h2[4, 3] * 100:.0f} percent on the "
           "word on. The weights are random, so these patterns mean nothing yet. Training turns them into useful "
           "jobs.",
           FigureView(f["1.5"], spot=(0.725, 0.08, 1.0, 1.0)))
    ep.add(f"Then the head outputs are glued back together, and one more matrix mixes them. GPT-2 small splits "
           f"768 numbers into 12 heads of 64. Llama 3.1 8B splits {LLAMA.d_model:,} into {LLAMA.n_heads} heads "
           f"of {LLAMA.head_dim}.",
           Still(lambda: V.slide_table(["model", "width d", "heads", "numbers per head"], [
               ["TinyGPT2", str(D), str(N_HEADS), str(M.head_dim)], ["GPT-2 small", "768", "12", "64"],
               ["Llama 3.1 8B", f"{LLAMA.d_model:,}", str(LLAMA.n_heads), str(LLAMA.head_dim)]],
               widths=[2.2, 1.4, 1.2, 1.8], size=28)))

    # ---- 1.4
    ep.add("Step four. The MLP, where each token thinks alone.",
           sec("Step 4", "The MLP, where each token thinks alone", "Widen, bend, narrow"), section=s14)
    ep.add("After attention, every token goes through the same small two layer network, on its own. Multiply by "
           "the up matrix and add a bias, bend each number with a curve called GELU, then multiply by the down "
           "matrix and add another bias.",
           Still(lambda: V.slide_equation(eq_mlp, "Widen to 4d, bend with GELU, narrow back to d.")))
    ep.add("The input has d numbers. The up matrix widens it to four d. GELU bends every "
           "number, and the down matrix narrows it back to d. In GPT-2 small, that is 768, up to 3,072, and back "
           "down to 768.", FigureView(f["1.6"], spot=(0.0, 0.1, 0.485, 1.0)))
    ep.add(f"GELU is a soft switch. Positive inputs pass through almost unchanged, and most negative inputs are "
           f"blocked. Near zero it bends smoothly, instead of the sharp corner of the older ReLU. GELU of one is "
           f"{f2(gelu1)}, and GELU of minus one is only {f2(gelu_m1)}.",
           FigureView(f["1.6"], spot=(0.615, 0.0, 1.0, 1.0)))
    ep.add(f"Attention moves information between "
           f"tokens. The MLP works on each token alone, and it is where most of a model's knowledge lives. In "
           f"Llama 3.1 8B, the MLPs hold about {LLAMA_MLP_SHARE * 100:.0f} percent of all weights.",
           Still(lambda: V.slide_callout("idea", "Two halves, two jobs", [
               "**Attention** moves information *between* tokens.",
               "**The MLP** works on each token *alone*: no token looks at another.",
               f"The MLPs hold most of the weights: about **{LLAMA_MLP_SHARE:.0%}** in Llama 3.1 8B."])))

    # ---- 1.5
    ep.add("Step five. The residual stream and LayerNorm.",
           sec("Step 5", "The residual stream and LayerNorm", "Every half-block adds an edit"), section=s15)
    ep.add("Look again at the lines that say x equals x plus something. Neither attention nor the MLP replaces x; "
           "each adds an edit to it. Picture a highway from the embedding to the output. Every half-block takes an "
           "off-ramp, reads the traffic, and merges a small change back in.",
           FigureView(f["1.7"]))
    ep.add(f"Let us watch one token travel. The blue bars are the last token's {D} numbers. At each plus sign, a "
           f"half-block adds its edit, in gold. Each edit has a length between {EDIT_SIZES.min():.2f} and "
           f"{EDIT_SIZES.max():.2f}, against {STREAM_SIZE:.2f} for the whole vector. The vector shifts a little at "
           "every step, but it is never replaced.", Anim(anim_residual, fps=15))
    ep.add("It matters for two reasons. First, training works at depth. The gradients that train each "
           "layer flow straight down the highway, so even 100 layer models still learn.",
           Still(lambda: V.slide_list("Why a highway?", resid_bullets, "bullets", active=0, size=34)))
    ep.add("Second, layers can be lazy. A layer with nothing to add can output almost zero, and the stream passes "
           "through untouched.", Still(lambda: V.slide_list("Why a highway?", resid_bullets, "bullets", active=1,
                                                            size=34)))
    ep.add("Each off-ramp starts with a LayerNorm. It rescales the token's numbers to a mean of zero and a "
           "standard deviation of one, before the layer reads them.",
           FigureView(f["1.7"], spot=(0.065, 0.02, 0.255, 0.8)))
    ep.add(f"Here it is on our last token, whose raw numbers have a standard deviation of only "
           f"{LN_RAW.std():.2f}. Subtract the mean, then divide by the standard deviation, and every layer sees a "
           "steady range, however big the stream grows. Episode three swaps in the cheaper RMSNorm.", Anim(anim_layernorm, fps=15))

    # ---- 1.6
    ep.add("Step six. From the last vector to the next token.",
           sec("Step 6", "From the last vector to the next token", "Logits, probabilities, one pick"), section=s16)
    ep.add("After the last block, a final LayerNorm is applied, and the last vector is multiplied by the transpose "
           "of the token embedding table. That gives one score, called a logit, for every vocabulary entry. GPT-2 "
           "reuses, or ties, the embedding table here instead of learning a separate output matrix.",
           FigureView(f["1.8"], spot=(0.0, 0.3, 0.505, 0.65)))
    ep.add(f"Softmax turns the logits into probabilities. Here are the top eight of TinyGPT2's {VOCAB} "
           f"probabilities for the token after our sentence. Token {top_id} wins, with about "
           f"{top_p * 100:.0f} percent. The model is untrained, so the choice is arbitrary, but the mechanics are "
           "real.", FigureView(f["1.8"], spot=(0.575, 0.0, 1.0, 1.0)))
    ep.add("Then we pick. Greedy decoding takes the most likely token. Sampling draws one at random, using the "
           "probabilities as weights.",
           Still(lambda: V.slide_statement("**Greedy**: take the most likely token.  **Sampling**: draw one at "
                                           "random from the probabilities.", "Either way, one new token comes out.",
                                           size=36)))

    # ---- 1.7
    ep.add("Step seven. Writing text, and why the KV cache exists.",
           sec("Step 7", "Writing text, and why the KV cache exists", "Store the past, compute only the new"),
           section=s17)
    ep.add("To write a reply, the model runs a loop. Predict a token, append it, predict the next. At every step, "
           "the new token needs the keys and values of all earlier tokens, in every layer.",
           FigureView(f["1.9"], spot=(0.0, 0.0, 0.22, 1.0)))
    ep.add(f"But those keys and values never change, because earlier tokens cannot see later ones. So they are "
           f"stored: the KV cache. Watch TinyGPT2 write {N_NEW} tokens. With the cache, each step computes one new "
           f"row of K and V and reuses the rest. Without it, the same steps rebuild {RECOMPUTE_ROWS} rows.",
           Anim(anim_kv, fps=15))
    ep.add("Here is the same idea as a picture, with the new rows dark. The cache grows by one row per token, in "
           "every layer and every key value head, and the new query reads all the stored rows.", FigureView(f["1.9"], spot=(0.255, 0.0, 1.0, 1.0)))
    ep.add(f"Two tests make this exact. Feeding tokens one at a time with a cache gives the same logits as one "
           f"full pass. And the cache grows by one key row and one value row per token, per layer. For our "
           f"{CACHE_ROWS} tokens, that is {CACHE_NUMBERS} numbers.",
           Still(lambda: V.slide_callout("test", t_cache["title"], t_cache["items"], size=24)))
    ep.add("But there is a price. The cache must be kept for the whole conversation, for every layer. For long "
           "chats it becomes bigger than the model itself. That single fact drives episodes four to nine.",
           Still(lambda: V.slide_callout("warn", w_price["title"],
                                         [w_price["items"][0].replace("Chapters 4-9", "Episodes 4 to 9")])))

    # ---- 1.8
    # Narration rounds the part counts (spelled-out exact counts take ~10 spoken words each); the table on
    # screen keeps every exact number, and the counter animation lands on the exact total.
    def mil(n, k=2):
        return f"{n / 1e6:.{k}f} million"
    assert f"{UP / 1e6:.2f}" == f"{DOWN / 1e6:.2f}", "narration says the two MLP matrices are the same size"
    ep.add("Finally, let us count every parameter of GPT-2 small.",
           sec("Count", f"Counting GPT-2 small's {GPT2_TOTAL:,} parameters", "Every weight, part by part"),
           section=s18)
    table = lambda hi: Still(lambda: V.slide_table(PARAM_HEADER, PARAM_ROWS, widths=[3.3, 1.8, 1.6],  # noqa: E731
                                                   highlight=hi, size=20))
    ep.add(f"GPT-2 small has a vocabulary of {_V:,} tokens, a "
           f"width of {_d}, {_L} layers and {_ctx:,} positions. The token embedding alone is about {mil(EMB, 1)} "
           "weights, shared with the output head.", table(0))
    ep.add(f"Inside each layer, one matrix makes the queries, keys and values together, plus a bias: about "
           f"{mil(QKV)} parameters. The attention output matrix adds about {round(WO / 1000)} thousand.", table(2))
    ep.add(f"The MLP's up and down matrices hold about {mil(UP)} each. The two LayerNorms add just {LNS:,} "
           "numbers, a scale and a shift each.", table(4))
    ep.add(f"So one layer holds twelve d squared plus thirteen d: about {mil(LAYER)} parameters. Twelve layers "
           f"make about {mil(_L * LAYER, 1)}.", table(7))
    ep.add(f"Now stack it all up: the embeddings, twelve layers, and a final LayerNorm. The counter lands on "
           f"exactly {GPT2_TOTAL:,}, GPT-2 small's published count. About {EMB / GPT2_TOTAL * 100:.0f} percent of "
           "it is the token embedding table alone.", Anim(anim_params, fps=15))
    ep.add("And the tests check it: the closed form reproduces the published count, and TinyGPT2's own "
           "parameter count matches the same formula for any size.",
           Still(lambda: V.slide_callout("test", t_params["title"], t_params["items"], size=25)))

    # ---- recap
    ep.add("Let us recap. Token rows plus position rows give the residual stream. Attention lets each token read "
           "earlier tokens, and many heads read in different ways. The MLP works on each token alone. Every "
           "half-block reads a normalised copy and adds an edit. The head scores every next token, and the KV "
           "cache stores the past.",
           Still(lambda: V.slide_callout("recap", "Recap", [
               "Token rows + position rows = the residual stream.",
               "Attention: score, mask, softmax, mix the values. Many heads read differently.",
               "The MLP widens, bends with GELU, and narrows, one token at a time.",
               "Every half-block reads a LayerNorm-ed copy and **adds** an edit.",
               "The head scores every token; the KV cache stores the past.",
               f"GPT-2 small: **{GPT2_TOTAL:,}** parameters."], size=25)),
           section="Recap")
    ep.add("Next time, in episode two, these pieces become the three budgets: weight memory, compute per token, "
           "and the KV cache. Every architecture since GPT-2 is trying to spend less of them. See you there.",
           Still(lambda: V.card_section("Next: Episode 2", "The three budgets",
                                        "Weight memory, compute per token, and the KV cache"), full=True))
    return ep
