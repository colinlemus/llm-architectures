"""Episode 4 · Attention's two costs, and FlashAttention (guide Chapter 4).

Every number below is computed from src/llm_arch (budgets, flash_attention, softmax) or read from the chapter's
own recorded blocks (its code listing, table, steps, equation and callouts), never typed by hand.
"""
from __future__ import annotations

import ast
import re

import matplotlib
import numpy as np

from guide import ch_attention
from guide.draw import COL, tint
from llm_arch import budgets
from llm_arch.attention import flash_attention
from llm_arch.common import causal_mask, scaled_dot_product_attention, softmax
from tutor import visuals as V
from tutor.core import ease
from tutor.episode import Anim, Episode, FigureView, Still
from tutor.recorder import record

KEY, ORDER, CHAPTER = "04", 4, ch_attention.attention_costs
WORDS = (1350, 2000)

INK, MUTED, NAVY, GOLD, ACCENT = V.INK, V.MUTED, V.NAVY, V.GOLD, V.ACCENT
TITLE = "Attention's two costs, and FlashAttention"
SUBTITLE = "Why long context is expensive, and how to compute the very same attention faster"
AGENDA = ["Attention's two costs: memory and compute", "The family tree of attention fixes",
          "FlashAttention: work tile by tile", "The online softmax, step by step", "Proof: exactly the same answer"]

# ------------------------------------------------------------------ numbers (all computed)
CFG = budgets.LLAMA_3_1_8B
T_LONG = budgets.LONG_CONTEXT
GPU_GB = budgets.H100_BYTES / 1e9
KV_TOKEN = budgets.kv_cache_bytes_per_token(CFG.n_layers, CFG.n_kv_heads, CFG.head_dim)
KV_KIB = KV_TOKEN / 1024
KV_FULL_GB = budgets.kv_cache_bytes(KV_TOKEN, T_LONG) / 1e9
N_PARAMS = budgets.dense_param_breakdown(CFG)["total"]
WEIGHT_BYTES = budgets.weight_memory_bytes(N_PARAMS)
WEIGHT_GB = WEIGHT_BYTES / 1e9
ATT_PER_KEY = budgets.attention_flops_per_token(CFG.n_layers, CFG.n_heads, CFG.head_dim, 1)
ATT_AT_LONG = budgets.attention_flops_per_token(CFG.n_layers, CFG.n_heads, CFG.head_dim, T_LONG)
ATT_RATIO = ATT_AT_LONG / budgets.matmul_flops_per_token(N_PARAMS)
SCORES_LONG = T_LONG * T_LONG
SCORES_LONG_BYTES = SCORES_LONG * budgets.BF16
DOUBLINGS = [T_LONG >> k for k in range(5, -1, -1)]          # 4,096 ... 131,072: five doublings

# The chapter's FlashAttention run (Figure 4.2): same seed, sizes and call as scripts/guide/ch_attention.py.
T2, B = 96, 16
_g = np.random.default_rng(0)
Q2, K2, V2 = _g.normal(size=(T2, 8)), _g.normal(size=(T2, 8)), _g.normal(size=(T2, 8))
FLASH_OUT, FLASH_STATS = flash_attention(Q2, K2, V2, causal=True, block_q=B, block_k=B)
FLASH_REF, _ = scaled_dot_product_attention(Q2, K2, V2, causal_mask(T2))
FLASH_ERR = float(np.abs(FLASH_OUT - FLASH_REF).max())
NT = T2 // B
SCORES2 = np.where(causal_mask(T2), (Q2 @ K2.T) / np.sqrt(Q2.shape[1]), np.nan)
# tile order exactly as flash_attention loops: query blocks outside, key blocks inside, future tiles skipped
TILE_SEQ = [(i, j, "skip" if j > i else ("diag" if j == i else "full")) for i in range(NT) for j in range(NT)]
if sum(k != "skip" for *_, k in TILE_SEQ) != FLASH_STATS["tiles_computed"] or \
        sum(k == "skip" for *_, k in TILE_SEQ) != FLASH_STATS["tiles_skipped"]:
    raise RuntimeError("tile sweep animation disagrees with flash_attention's own tile counts")


def _sci(x: float) -> tuple[str, int]:
    """4.44e-16 -> ("4.4", 16) for speech."""
    e = int(np.floor(np.log10(x)))
    return f"{x / 10 ** e:.1f}", -e


ERR_MANT, ERR_EXP = _sci(FLASH_ERR)


def _online(s: np.ndarray, v: np.ndarray, tiles=(slice(0, 4), slice(4, 8))) -> list[dict]:
    """The chapter's online-softmax bookkeeping, one dict per tile (same loop as the chapter's table)."""
    out, m, l, acc = [], -np.inf, 0.0, 0.0
    for sl in tiles:
        st, vt = s[sl], v[sl]
        m_new = max(m, st.max())
        corr = np.exp(m - m_new) if np.isfinite(m) else 0.0
        e = np.exp(st - m_new)
        row = dict(sl=sl, m_old=m, m=m_new, corr=corr, l_old=l, acc_old=acc, l_resc=l * corr, acc_resc=acc * corr,
                   e=e, l_add=e.sum(), acc_add=(e * vt).sum())
        l, acc = row["l_resc"] + row["l_add"], row["acc_resc"] + row["acc_add"]
        row.update(l=l, acc=acc, out=acc / l)
        out.append(row)
        m = m_new
    return out


# ------------------------------------------------------------------ animations
def anim_quadratic(s: V.Slide, p: float):
    """The T x T score matrix redraws as T doubles; area x4 each time, with a BF16 memory counter."""
    n = len(DOUBLINGS)
    k = min(int(p * n), n - 1)
    w = min(p * n - k, 1.0)
    T = DOUBLINGS[k]
    grow = ease(min(w / 0.45, 1.0)) if k else 1.0
    s.text(0.6, 0.75, "One head, one layer: one score for every pair of tokens", size=28, style="bold", color=NAVY)
    x0, y0, side = 1.3, 1.75, 6.4
    s.rect(x0, y0, side, side, tint(COL["attn"], 0.5))
    if k:
        ps = side * (1 - 0.5 * grow)
        s.rect(x0, y0, ps, ps, tint(COL["attn"], 0.05))
        if grow > 0.95:
            s.text(x0 + ps / 2, y0 + ps / 2, f"T = {DOUBLINGS[k - 1]:,}", size=22, style="bold", color="white",
                   ha="center", va="center")
            s.text(x0 + side * 0.75, y0 + side * 0.75, "4 ×", size=48, style="bold", color="white", ha="center",
                   va="center")
    s.text(x0 + side / 2, y0 - 0.2, f"{T:,} keys →", size=22, color=MUTED, ha="center")
    s.text(x0 - 0.3, y0 + side / 2, f"← {T:,} queries", size=22, color=MUTED, ha="center", va="center",
           rotation=90)
    mem = T * T * budgets.BF16
    shown = (DOUBLINGS[k - 1] ** 2 * budgets.BF16) * 4 ** grow if k else mem
    fmt = (lambda b: f"{b / 1e6:,.0f} MB" if b < 1e9 else f"{b / 1e9:.1f} GB")  # noqa: E731
    x = 9.0
    s.text(x, 2.1, f"T = {T:,} tokens", size=44, style="bold", color=INK)
    s.text(x, 3.0, f"scores: T × T = {T * T:,}", size=26, color=INK)
    s.text(x, 4.0, f"in BF16, 2 bytes each: {fmt(shown)}", size=28, style="bold", color=COL["warn"])
    s.text(x, 5.0, f"against Sam's {GPU_GB:.0f} GB GPU", size=21, color=MUTED)
    bw = 8.2
    s.box(x, 5.25, bw, 0.7, fc="#eceef2", r=0.06)
    s.box(x, 5.25, max(bw * min(shown / budgets.H100_BYTES, 1), 0.02), 0.7, fc=COL["warn"], r=0.06)
    xw = x + bw * WEIGHT_BYTES / budgets.H100_BYTES
    s.rect(xw - 0.03, 5.1, 0.06, 1.0, COL["weights"])
    s.text(xw, 6.5, f"whole model: {WEIGHT_GB:.1f} GB", size=21, style="bold", color=COL["weights"], ha="center")
    s.text(x, 7.3, "Double T  →  four times the scores", size=24, style="italic", color=INK)
    if k == n - 1 and w > 0.6:
        s.text(x, 7.95, "more than the whole model,", size=22, style="bold", color=COL["warn"])
        s.text(x, 8.5, "for ONE head of ONE layer", size=22, style="bold", color=COL["warn"])


_PURPLES = matplotlib.colormaps["Purples"].copy()
_PURPLES.set_bad("white")
_VLIM = np.nanpercentile(SCORES2, [2, 98])
_KIND = {"full": (tint(COL["attn"], 0.45), COL["attn"]), "diag": (tint(COL["compute"], 0.45), COL["compute"]),
         "skip": ("#e9ebf0", "#c4c9d2")}


def anim_tiles(s: V.Slide, p: float):
    """Tile sweep: 16x16 tiles light up one at a time; only the current tile is on chip."""
    n = len(TILE_SEQ)
    step = min(int(p * n), n)
    done = {(i, j): kind for i, j, kind in TILE_SEQ[:step]}
    cur = TILE_SEQ[step] if step < n else None
    s.text(0.6, 0.75, f"{T2} tokens in {B} × {B} tiles: only the current tile is on chip", size=28, style="bold",
           color=NAVY)
    x0, y0, c = 1.3, 1.75, 1.05
    s.text(x0 + NT * c / 2, y0 - 0.2, "key tiles →", size=22, color=MUTED, ha="center")
    s.text(x0 - 0.3, y0 + NT * c / 2, "← query tiles", size=22, color=MUTED, ha="center", va="center", rotation=90)
    for i in range(NT):
        for j in range(NT):
            fc, ec = _KIND[done[(i, j)]] if (i, j) in done else ("#ffffff", "#d5d9e0")
            s.box(x0 + j * c + 0.04, y0 + i * c + 0.04, c - 0.08, c - 0.08, fc=fc, ec=ec, lw=1.4, r=0.06)
    if cur:
        i, j, kind = cur
        s.box(x0 + j * c + 0.02, y0 + i * c + 0.02, c - 0.04, c - 0.04, fc=tint(GOLD, 0.55), ec=GOLD, lw=4, r=0.06)
    # the on-chip memory with the current tile's real scores
    bx, by = 8.4, 1.4
    s.box(bx, by, 4.5, 4.75, fc=tint(GOLD, 0.85), ec=GOLD, lw=2.5)
    s.text(bx + 0.25, by + 0.5, "on chip: fast SRAM", size=22, style="bold", color="#8a5d0f")
    ax = s.axes(bx + 0.35, by + 0.75, 3.8, 3.8)
    ax.set_zorder(5)                 # figure-level boxes would otherwise cover the axes
    ax.patch.set_alpha(0.0)
    ax.set_xticks([])
    ax.set_yticks([])
    if cur and cur[2] != "skip":
        i, j, _ = cur
        ax.imshow(SCORES2[i * B:(i + 1) * B, j * B:(j + 1) * B], cmap=_PURPLES, vmin=_VLIM[0], vmax=_VLIM[1])
        for sp in ax.spines.values():
            sp.set_color(GOLD)
        s.text(bx, 6.65, f"queries {i * B + 1}–{(i + 1) * B}  ×  keys {j * B + 1}–{(j + 1) * B}", size=21,
               color=INK)
    else:
        ax.axis("off")
        msg = "future tile:\nskipped,\nnothing computed" if cur else "done:\nall rows finished"
        ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=22, color=MUTED, transform=ax.transAxes)
    nc = sum(k != "skip" for k in done.values())
    ns = sum(k == "skip" for k in done.values())
    cx = 13.5
    s.text(cx, 1.85, "tiles computed", size=22, color=MUTED)
    s.text(cx, 2.85, f"{nc}", size=44, style="bold", color=COL["attn"])
    s.text(cx, 3.55, "tiles skipped", size=22, color=MUTED)
    s.text(cx, 4.55, f"{ns}", size=44, style="bold", color=COL["grey"])
    s.text(cx, 5.25, "largest piece held", size=22, color=MUTED)
    s.text(cx, 5.95, f"{FLASH_STATS['max_tile_elements'] if nc else 0} scores", size=28, style="bold", color=INK)
    ly = 7.35
    for lx, kind, label in ((8.4, "full", "full"), (10.0, "diag", "diagonal: mask inside"),
                            (14.4, "skip", "future: skipped")):
        fc, ec = _KIND[kind]
        s.box(lx, ly - 0.38, 0.45, 0.45, fc=fc, ec=ec, lw=1.4, r=0.05)
        s.text(lx + 0.6, ly, label, size=21, color=INK)
    s.text(8.4, 8.25, f"full matrix would be {FLASH_STATS['full_matrix_elements']:,} scores: never stored",
           size=21, style="italic", color=MUTED)


def make_online_anim(s_vals: np.ndarray, v_vals: np.ndarray, rows: list[dict], exact: float):
    """Online softmax on the chapter's worked example, played in three stages (one per beat)."""
    t1, t2 = rows
    sm = softmax(s_vals)
    xs = [3.1 + i * 1.3 + (0.5 if i >= 4 else 0) for i in range(8)]
    cw, ch = 1.15, 0.72
    titles = ["Tile 1 arrives (keys 1 to 4)", "Tile 2 arrives (keys 5 to 8): the maximum goes up",
              "Divide, then compare with the full softmax"]

    def cells(s, y, vals, fmt, active=None, hi=None, fc="#ffffff", ec="#b6bdc9"):
        for i, val in enumerate(vals):
            if val is None:
                continue
            on_hi = hi is not None and i in hi
            on = active is not None and i in active
            s.box(xs[i], y, cw, ch, fc=tint(GOLD, 0.6) if on_hi else (tint(COL["attn"], 0.82) if on else fc),
                  ec=GOLD if on_hi else (ACCENT if on else ec), lw=3 if (on or on_hi) else 1.3, r=0.08)
            s.text(xs[i] + cw / 2, y + ch / 2, fmt(val), size=22, color=INK, ha="center", va="center")

    def state(s, x, w, label, value, work="", hot=False):
        s.box(x, 4.7, w, 2.1, fc=tint(GOLD, 0.8) if hot else "#f4f6fa", ec=GOLD if hot else "#c9ced8", lw=2)
        s.text(x + 0.25, 5.15, label, size=20, color=MUTED)
        s.text(x + 0.25, 5.85, value, size=32, style="bold", color=INK)
        if work:
            s.text(x + 0.25, 6.5, work, size=20, color=MUTED)

    def draw(s: V.Slide, stage: int, q: float):
        s.text(0.6, 0.75, titles[stage], size=30, style="bold", color=NAVY)
        for lab, y in (("score s", 1.75), ("value v", 2.65), ("exp(s − m)", 3.55)):
            s.text(0.6, y + 0.5, lab, size=22, style="bold", color=INK)
        s.text(xs[0] + 2 * 1.3, 1.6, "tile 1", size=20, color=MUTED, ha="center")
        s.text(xs[4] + 2 * 1.3, 1.6, "tile 2", size=20, color=MUTED, ha="center")
        act = set(range(4)) if stage == 0 else (set(range(4, 8)) if stage == 1 else None)
        hi = None
        if stage == 0 and q > 0.2:
            hi = {int(np.argmax(s_vals[:4]))}
        elif stage == 1 and q > 0.1:
            hi = {4 + int(np.argmax(s_vals[4:]))}
        cells(s, 1.75, s_vals, lambda x: f"{x:g}", act, hi)
        cells(s, 2.65, v_vals, lambda x: f"{x:g}", act)
        # the exponentials row
        e_row = [None] * 8
        resc_hi = None
        if stage == 0 and q > 0.4:
            e_row[:4] = list(t1["e"])
        elif stage == 1:
            e_row[:4] = list(t1["e"] * t2["corr"]) if q >= 0.3 else list(t1["e"])
            resc_hi = set(range(4)) if 0.3 <= q < 0.6 else None
            if q >= 0.55:
                e_row[4:] = list(t2["e"])
        elif stage == 2:
            e_row = list(t1["e"] * t2["corr"]) + list(t2["e"])
        cells(s, 3.55, e_row, lambda x: f"{x:.2f}", hi=resc_hi, fc=tint(COL["compute"], 0.85), ec=COL["compute"])
        # running state
        mv, lv, av, lw_, aw = "−∞", "0", "0", "", ""
        mhot = lhot = ahot = False
        if stage == 0:
            if q > 0.2:
                mv, mhot = f"{t1['m']:.2f}", q < 0.45
            if q > 0.55:
                lv, lw_, lhot = f"{t1['l']:.4f}", " + ".join(f"{e:.2f}" for e in t1["e"]), q < 0.75
            if q > 0.72:
                av, aw, ahot = f"{t1['acc']:.4f}", "Σ exp(s − m) · v", q < 0.9
        elif stage == 1:
            mv = f"{t2['m']:.2f}" if q > 0.1 else f"{t1['m']:.2f}"
            mhot = 0.1 < q < 0.3
            if q < 0.3:
                lv, av = f"{t1['l']:.4f}", f"{t1['acc']:.4f}"
            elif q < 0.6:
                lv, lw_ = f"{t2['l_resc']:.4f}", f"{t1['l']:.4f} × {t2['corr']:.4f}"
                av, aw = f"{t2['acc_resc']:.4f}", f"{t1['acc']:.4f} × {t2['corr']:.4f}"
                lhot = ahot = True
            else:
                lv, lw_ = f"{t2['l']:.4f}", f"{t2['l_resc']:.4f} + {t2['l_add']:.4f}"
                av, aw = f"{t2['acc']:.4f}", f"{t2['acc_resc']:.4f} + {t2['acc_add']:.4f}"
                lhot = ahot = q < 0.85
        else:
            mv, lv, av = f"{t2['m']:.2f}", f"{t2['l']:.4f}", f"{t2['acc']:.4f}"
        state(s, 0.6, 3.6, "m: largest score so far", mv, hot=mhot)
        state(s, 4.5, 6.0, "ℓ: sum of exp(s − m)", lv, lw_, hot=lhot)
        state(s, 10.8, 6.4, "acc: sum of exp(s − m) · v", av, aw, hot=ahot)
        # bottom line
        y = 7.45
        if stage == 0 and q > 0.85:
            s.text(0.6, y, f"if the keys stopped here:  acc / ℓ = {t1['out']:.4f}", size=26, color=INK)
        elif stage == 1 and 0.1 < q < 0.6:
            s.text(0.6, y, f"rescale by exp(m − m') = exp({t1['m']:g} − {t2['m']:g}) = {t2['corr']:.4f}", size=28,
                   style="bold", color="#9a6a12")
        elif stage == 1 and q >= 0.85:
            s.text(0.6, y, f"answer so far:  acc / ℓ = {t2['out']:.4f}", size=26, color=INK)
        elif stage == 2:
            if q > 0.1:
                s.text(0.6, y, f"online, tile by tile:  acc / ℓ = {t2['out']:.4f}", size=26, style="bold",
                       color=COL["attn"])
            if q > 0.45:
                s.text(0.6, y + 0.75, f"full softmax(s) · v, all at once  =  {exact:.4f}", size=26, style="bold",
                       color=COL["out"])
            if q > 0.7:
                s.text(11.6, y + 0.35, "identical ✓", size=34, style="bold", color=COL["out"])
                s.text(11.6, y + 1.0, f"weights exp / ℓ add to {sm.sum():.0f}", size=20, color=MUTED)

    return [Anim(lambda s, p, k=k: draw(s, k, p), fps=15) for k in range(3)]


# ------------------------------------------------------------------ custom stills
def slide_gpu_memory():
    s = V.Slide()
    s.text(0.6, 0.75, "A GPU has two kinds of memory", size=30, style="bold", color=NAVY)
    s.box(0.6, 1.4, 9.4, 6.3, fc=tint(COL["weights"], 0.88), ec=COL["weights"], lw=2.5)
    s.text(1.0, 2.1, "Main GPU memory (HBM)", size=30, style="bold", color=COL["weights"])
    s.text(1.0, 2.85, f"large: {GPU_GB:.0f} GB on Sam's card", size=24, color=INK)
    s.text(1.0, 3.5, "but relatively slow to reach", size=24, color=INK)
    for i, name in enumerate(["Q", "K", "V", "output"]):
        s.box(1.0 + i * 2.15, 4.6, 1.9, 1.3, fc="#ffffff", ec=COL["weights"], lw=1.5)
        s.text(1.95 + i * 2.15, 5.25, name, size=26, style="bold", color=INK, ha="center", va="center")
    s.text(1.0, 6.85, "the warehouse across town", size=22, style="italic", color=MUTED)
    s.text(10.85, 4.15, "⇄", size=60, color=MUTED, ha="center", va="center")
    s.box(11.7, 2.3, 5.5, 4.5, fc=tint(GOLD, 0.8), ec=GOLD, lw=2.5)
    s.text(12.05, 3.0, "On-chip memory (SRAM)", size=25, style="bold", color="#8a5d0f")
    s.text(12.05, 3.7, "tiny, but very fast", size=23, color=INK)
    s.text(12.05, 4.3, "right next to the arithmetic", size=23, color=INK)
    for i in range(6):
        s.box(12.05 + i * 0.8, 4.85, 0.6, 0.6, fc=tint(COL["compute"], 0.4), ec=COL["compute"], lw=1.2, r=0.05)
    s.text(12.05, 6.25, "the workbench beside you", size=22, style="italic", color=MUTED)
    s.text(0.6, 8.35, "Every trip between the two costs time.", size=24, style="bold", color=INK)
    return s.image()


def slide_three_equations(tex: str):
    tex = tex.replace(r"\max_j s_j", r"\max_j\, s_j")          # a little air between max and its argument
    parts = [t.strip().rstrip(",") for t in tex.split(r"\quad")]
    s = V.Slide()
    s.text(0.6, 0.75, "The three updates, when a new tile arrives", size=30, style="bold", color=NAVY)
    for i, t in enumerate(parts):
        s.text(s.w / 2, 2.4 + i * 1.9, f"${t.strip(',').strip()}$", size=38, ha="center", va="center")
    s.rich(1.5, 7.6, "Old sums are **rescaled** by $e^{m-m'}$ whenever the maximum goes up.", size=24,
           color=MUTED, width=s.w - 3, align="center")
    return s.image()


# ------------------------------------------------------------------ the episode
def build() -> Episode:
    doc = record(CHAPTER)
    f_fam, f_tiles = doc.figure_by_tag("4.1"), doc.figure_by_tag("4.2")
    bullets = doc.of_kind("bullets")[0]["items"]
    steps = doc.of_kind("steps")[0]["items"]
    eq_tex = doc.of_kind("equation")[0]["tex"]
    code = doc.of_kind("code")[0]
    table = doc.of_kind("table")[0]
    callouts = {c["callout"]: c for c in doc.of_kind("callout")}

    # the worked example's inputs, read from the chapter's own code listing
    found = dict(re.findall(r"^(\w+) = (\[.*\])$", code["text"], re.M))
    s_vals, v_vals = np.array(ast.literal_eval(found["s"])), np.array(ast.literal_eval(found["v"]))
    rows = _online(s_vals, v_vals)
    t1, t2 = rows
    exact = float(softmax(s_vals) @ v_vals)
    flash_one, _ = flash_attention(np.ones((1, 1)), s_vals[:, None], v_vals[:, None], causal=False, block_q=1,
                                   block_k=4)           # d = 1, so the scores are exactly s
    if not (np.isclose(t2["out"], exact, atol=1e-12) and np.isclose(flash_one[0, 0], exact, atol=1e-12)):
        raise RuntimeError("online softmax worked example does not match softmax / flash_attention")
    if f"**{exact:.4f}**" not in str(table["rows"][-1]):
        raise RuntimeError("chapter table's final value differs from the computed softmax result")
    on_a, on_b, on_c = make_online_anim(s_vals, v_vals, rows, exact)

    ep = Episode("4", TITLE, speech=[
        (r"FlashAttention's", "flash attention's"), (r"FlashAttention", "flash attention"),
        (r"\bSRAM\b", "S RAM"), (r"\bHBM\b", "H B M"), (r"ℓ", "ell"), (r"\bKV\b", "K V"),
        (r"\bMHA\b", "M H A"), (r"\bMQA\b", "M Q A"), (r"\bGQA\b", "G Q A"), (r"\bMLA\b", "M L A"),
        (r"\bDSA\b", "D S A"), (r"\bKDA\b", "K D A"), (r"\bDeltaNet\b", "Delta Net"),
    ])
    card = lambda active=None: Still(lambda: V.card_episode("4", TITLE, SUBTITLE, AGENDA, active), full=True)  # noqa: E731
    sec = lambda k, t, line: Still(lambda: V.card_section(k, t, line), full=True)  # noqa: E731

    # ---- opening
    ep.add("Welcome back. This is episode four: attention's two costs, and FlashAttention. Attention is the part "
           "of the model that lets every token look back at the others. It is also the part whose bill keeps "
           "growing as a conversation gets longer. Today we see exactly why, and we learn the first fix that "
           "almost everyone switches on.", card())
    ep.add("Here is the plan. First, the two costs of attention: the memory it keeps, and the compute it spends. "
           "Second, a family tree of the fixes that later episodes cover. Third, FlashAttention, which works tile "
           "by tile, and fourth, the trick that makes it possible: the online softmax, with real numbers. And fifth, "
           "the proof that it gives exactly the same answer.", card(0))
    ep.add("First, a quick look back. In episode zero we saw that softmax only cares about differences between "
           "scores, so code subtracts the largest score first. In episode one, each token's query was scored "
           "against every earlier key, and those keys and values were kept in the KV cache. And in episode two we "
           f"met Sam, who serves Llama 3.1 8B on one {GPU_GB:.0f} gigabyte GPU, and found two costs that grow "
           "with context.",
           Still(lambda: V.slide_callout("recap", "Last time", [
               "**Episode 0**: softmax only cares about *differences*, so code subtracts the max first.",
               "**Episode 1**: each query is scored against every earlier key; keys and values are kept in the "
               "**KV cache**.",
               f"**Episode 2**: Sam serves Llama 3.1 8B on one {GPU_GB:.0f} GB GPU; two costs grow with context."],
               size=26)))
    ep.add("Both of those costs belong to attention. The first is memory: the KV cache. Every past token's keys "
           "and values, for every layer, are kept for the whole conversation. For Sam's model that is "
           f"{KV_KIB:.0f} KiB per token. At the full context of {T_LONG:,} tokens, one conversation's cache "
           f"is about {KV_FULL_GB:.1f} gigabytes.",
           Still(lambda: V.slide_list("Two costs that grow with context", bullets, "bullets", active=0)))
    ep.add("The second cost is compute. A token at position t compares its query against t keys. The work is "
           "four, times the layers, times the heads, times the head size, times t. Twice the context means twice "
           "the work for every token. And during prefill, when the model reads a whole prompt of T tokens, "
           "attention scores all T by T pairs.",
           Still(lambda: V.slide_list("Two costs that grow with context", bullets, "bullets", active=1)))
    ep.add(f"Let us put Sam's numbers in. {CFG.n_layers} layers, {CFG.n_heads} heads and a head size of "
           f"{CFG.head_dim} give {ATT_PER_KEY:,.0f} FLOPs for every key a token reads. At position "
           f"{T_LONG:,}, that is about {ATT_AT_LONG / 1e9:.0f} billion FLOPs of attention for a single token, "
           f"roughly {ATT_RATIO:.0f} times the work of all its weight matrices.",
           Still(lambda: V.slide_equation(
               rf"4\cdot L\cdot H\cdot hd\cdot t = 4\times{CFG.n_layers}\times{CFG.n_heads}\times{CFG.head_dim}"
               r"\times t = " + f"{ATT_PER_KEY:,.0f}".replace(",", "{,}") + r"\,t",
               f"Llama 3.1 8B at t = {T_LONG:,}: about **{ATT_AT_LONG / 1e9:.1f} GFLOPs** of attention per "
               f"token, about {ATT_RATIO:.1f} × its weight matmuls ({2 * N_PARAMS / 1e9:.1f} GFLOPs).", size=36)))
    ep.add("Now the matrix itself: for one head in one layer, the scores form a T by T grid, one score for every "
           "pair of tokens. Watch what happens each time T doubles. The grid gets twice as wide and twice as "
           f"tall, so it holds four times as many scores. At {T_LONG:,} tokens there are about "
           f"{SCORES_LONG / 1e9:.0f} billion scores. Stored in BF16, at two bytes each, that is "
           f"{SCORES_LONG_BYTES / 1e9:.0f} gigabytes, more than the whole {WEIGHT_GB:.0f} gigabyte "
           "model, for a single head of a single layer.", Anim(anim_quadratic, fps=15))
    ep.add("And space is only half of the problem. Simply writing that matrix out to GPU memory and reading it "
           "back would be the slowest part of the whole computation. The arithmetic is quick. Moving the numbers "
           "back and forth is what costs time.",
           Still(lambda: V.slide_statement("Writing the T × T matrix to memory and reading it back would be "
                                           "**the slowest part** of the whole computation.",
                                           "The cost is moving numbers, not multiplying them.")))

    # ---- 4.1
    s1 = "4.1  The family tree of attention fixes"
    ep.add("Part one. The family tree of attention fixes.",
           sec("Part 1", "The family tree of attention fixes",
               "Four ways to change the model, and one way to compute the same thing faster"), section=s1)
    ep.add("Everything from here to episode nine attacks one or both of these costs. It helps to see the whole "
           "family first. At the top sits ordinary softmax attention, the kind we built in episode one. Below it "
           "are four branches, and every one of them changes the model itself.",
           FigureView(f_fam, spot=(0.33, 0.0, 0.67, 0.19)))
    ep.add("Branch one: store less per token. Every token is kept, but its keys and values get smaller. MQA and "
           "GQA share keys and values between heads, in episode five. MLA compresses them, in episode six. This "
           "branch cuts the KV cache.", FigureView(f_fam, spot=(0.0, 0.33, 0.245, 0.77)))
    ep.add("Branch two: read fewer tokens. Sliding windows and chunks limit how far back each token looks. That "
           "is episode seven. Fewer tokens to keep and fewer to read, so this branch cuts both the KV cache and "
           "the compute.", FigureView(f_fam, spot=(0.252, 0.33, 0.495, 0.77)))
    ep.add("Branch three: a fixed size memory. Instead of a cache that grows with every token, the model keeps a "
           "summary that stays the same size however long the text gets. Linear attention, DeltaNet, KDA and "
           "Mamba work this way, in episode eight. Again, both costs shrink.",
           FigureView(f_fam, spot=(0.505, 0.33, 0.748, 0.77)))
    ep.add("Branch four: keep all, read the best. Every token is still stored, but each query reads only the few "
           "that matter most. DSA, block sparse and compressed attention live here, in episode nine. This mainly "
           "cuts compute, and some versions trim the cache too.",
           FigureView(f_fam, spot=(0.755, 0.33, 1.0, 0.77)))
    ep.add("And then the dashed box at the bottom: FlashAttention, the subject of this episode. It changes nothing "
           "about the model. It computes exactly the same attention, just faster. Picture it this way: the four "
           "branches change the recipe, while FlashAttention reorganises the kitchen.",
           FigureView(f_fam, spot=(0.15, 0.84, 0.85, 1.0)))

    # ---- 4.2
    s2 = "4.2  FlashAttention: never build the whole matrix"
    ep.add("Part two. FlashAttention: never build the whole matrix.",
           sec("Part 2", "FlashAttention: never build the whole matrix",
               "Tiles, fast on-chip memory, and the online softmax"), section=s2)
    ep.add("To see why it helps, we need one fact about GPUs. A GPU has a large but relatively slow main memory, "
           f"{GPU_GB:.0f} gigabytes on Sam's card. Right next to its arithmetic units it also has a tiny, very "
           "fast on-chip memory. Think of a big warehouse across town, and a small workbench beside you.",
           Still(slide_gpu_memory))
    ep.add("FlashAttention keeps the work on that workbench. It processes attention tile by tile: a block of "
           "queries against a block of keys at a time. Each tile's scores are computed on chip, used straight "
           "away, and dropped. The full T by T matrix is never written to main memory.",
           Still(lambda: V.slide_callout("idea", "Tile by tile", [
               "Take a **block of queries** and a **block of keys**: one tile of scores.",
               "Compute it in fast on-chip memory, use it at once, then drop it.",
               "The full T × T matrix is **never** written to main memory."])))
    ep.add(f"Watch it run on the chapter's example: {T2} tokens, cut into tiles of {B} by {B}. Only the current "
           "tile sits on chip. Tiles below the diagonal are full: every query there may see every key. Tiles on "
           "the diagonal need the causal mask inside them. And tiles above the diagonal hold only future keys, so "
           "they are skipped without computing anything.", Anim(anim_tiles, fps=15))
    ep.add("Here is the same run as the chapter draws it, produced by the project's flash attention function. "
           "Purple tiles are full, orange tiles sit on the diagonal and need the mask, and grey tiles are future "
           f"tiles that were never computed. That makes {FLASH_STATS['tiles_computed']} tiles computed, and "
           f"{FLASH_STATS['tiles_skipped']} skipped.", FigureView(f_tiles, spot=(0.0, 0.0, 0.38, 1.0)))
    ep.add("Now the memory. The largest piece ever held at once is one tile: "
           f"{FLASH_STATS['max_tile_elements']} scores. The full matrix would have been "
           f"{FLASH_STATS['full_matrix_elements']:,} scores. The tile stays the same size however long the text "
           "gets, while the full matrix grows with T squared.",
           FigureView(f_tiles, cam=(0.46, 0.0, 1.0, 0.66), spot=(0.48, 0.05, 1.0, 0.27)))
    ep.add("Future tiles are skipped entirely under the causal mask, so the work above the diagonal is never done. "
           "Diagonal tiles are computed with the mask applied inside, so no token ever peeks at a later one.",
           FigureView(f_tiles, cam=(0.46, 0.0, 1.0, 0.66), spot=(0.48, 0.28, 1.0, 0.49)))
    ep.add("And the result. The biggest difference between FlashAttention's output and ordinary softmax "
           f"attention is {ERR_MANT} times ten to the minus {ERR_EXP}. That is rounding noise in the last digits "
           "of a floating point number. It really is the same attention.",
           FigureView(f_tiles, cam=(0.46, 0.0, 1.0, 0.66), spot=(0.48, 0.50, 1.0, 0.60)))
    ep.add("But wait. How can we work tile by tile at all? Softmax needs the whole row before it can hand out a "
           "single weight: it needs the largest score, and it needs the total. A tile only sees a slice of the "
           "row. The trick that solves this is called the online softmax.",
           Still(lambda: V.slide_statement("Softmax needs the **whole row** (its max and its total) before any "
                                           "weight is known.", "A tile sees only part of the row. The fix: the "
                                           "online softmax.")))
    ep.add("For each query row, we keep three running values. m is the largest score seen so far. ℓ is the "
           "running total of e to the score minus m. And the accumulator is the running sum of those same "
           "exponentials, each times its value vector.",
           Still(lambda: V.slide_callout("idea", "Three running values per query row", [
               "**m**: the largest score seen so far",
               "**ℓ**: the sum of exp(score − m)",
               "**acc**: the sum of exp(score − m) · v"])))
    ep.add("When a new tile arrives, step one: compute the tile's scores and find its largest one. The new "
           "maximum, m prime, is the bigger of the old m and the tile's max.",
           Still(lambda: V.slide_list("The online softmax, step by step", steps, "steps", size=30, active=0)))
    ep.add("Step two. If the maximum went up, the old sums were computed against the wrong reference point. So "
           "we rescale them, multiplying both ℓ and the accumulator by e to the power m minus m prime. This is "
           "episode zero's trick again: only differences between scores matter.",
           Still(lambda: V.slide_list("The online softmax, step by step", steps, "steps", size=30, active=1)))
    ep.add("Step three. Add the tile's own contributions: e to each score minus m prime goes into ℓ, and the "
           "same weights times the values go into the accumulator.",
           Still(lambda: V.slide_list("The online softmax, step by step", steps, "steps", size=30, active=2)))
    ep.add("Step four. After the last tile, the output is the accumulator divided by ℓ. This is exactly softmax "
           "of the scores times V. Nothing was approximated.",
           Still(lambda: V.slide_list("The online softmax, step by step", steps, "steps", size=30, active=3)))
    ep.add("Here are the three updates written out. The new maximum. The new total: the old total rescaled, plus "
           "the tile's exponentials. And the new accumulator: the old one rescaled, plus the tile's exponentials "
           "times their values.", Still(lambda: slide_three_equations(eq_tex)))
    ep.add(f"Let us run it by hand. One query and {len(s_vals)} keys, with these scores s and these values v. "
           f"We process them as two tiles of {t1['sl'].stop - t1['sl'].start} keys each.",
           Still(lambda: V.slide_code(code["text"], code["title"], size=32)))
    ep.add(f"Tile one arrives with keys one to four. Its largest score is {t1['m']:g}, so m becomes {t1['m']:g}. "
           f"Each key's weight is e to its score minus {t1['m']:g}, which gives this row of exponentials. They add "
           f"up to ℓ equals {t1['l']:.2f}, and weighting the values the same way gives an accumulator of "
           f"{t1['acc']:.2f}. If the keys stopped here, the answer would be {t1['out']:.2f}.", on_a)
    ep.add(f"Now tile two arrives, and it holds a score of {t2['m']:g}. The maximum went up, from {t1['m']:g} to "
           f"{t2['m']:g}. So everything so far was measured against the wrong reference. We rescale it by e to "
           f"the {t1['m']:g} minus {t2['m']:g}, which is about {t2['corr']:.2f}. ℓ shrinks to "
           f"{t2['l_resc']:.2f}, and the accumulator to {t2['acc_resc']:.2f}. Then we add tile two's own terms: "
           f"ℓ becomes {t2['l']:.2f}, and the accumulator {t2['acc']:.2f}.", on_b)
    ep.add(f"Last step: divide, and the accumulator over ℓ gives {t2['out']:.4f}. Now compute ordinary softmax "
           f"over all {len(s_vals)} scores at once, and weight the values. We get {exact:.4f}, the same number. "
           "Nothing was approximated: we only did the bookkeeping in a different order.", on_c)
    ep.add(f"Here is the chapter's table with every number. Look at the rescale column: tile two raised the "
           f"maximum from {t1['m']:g} to {t2['m']:g}, so the old sums were multiplied by about {t2['corr']:.2f} "
           "before the new keys were added. And the last column ends exactly where the full softmax does.",
           Still(lambda: V.slide_table(table["header"], table["rows"], widths=table["widths"], highlight=1,
                                       size=23)))
    ep.add("The project does not just claim this, it tests it. FlashAttention matches softmax attention to within "
           "ten to the minus twelve, for odd sizes and block shapes. The largest thing it ever holds is one tile. "
           "It stays stable even with huge scores, because the running max keeps the exponentials from "
           "overflowing. And it is exact without the causal mask too.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", callouts["test"]["items"], size=23)))
    ep.add("Why does this matter? FlashAttention changes how attention is computed, not what it computes. So Sam "
           "can switch it on today, with the same weights, and it saves time. But notice what it does not fix: the KV "
           "cache is just as big, and every token still does the same attention FLOPs. Everything in episodes "
           "five to nine changes the model itself, and needs a model trained that way.",
           Still(lambda: V.slide_callout("why", "Why it matters", [
               "FlashAttention changes *how* attention is computed, not *what* it computes: Sam can switch it on "
               "today with the same weights.",
               "It saves time, but the **KV cache** and the **4·L·H·hd·t FLOPs** per token remain.",
               "Episodes 5 to 9 change the model itself, and need a model trained that way."], size=25)))

    # ---- recap + outro
    ep.add("To recap: attention has two costs that grow with context: the KV cache in memory, and attention "
           "FLOPs in compute, with a T by T score matrix during prefill. Four families of fixes change the model "
           "to cut those costs. FlashAttention changes nothing in the model: it works tile by tile on chip and "
           "never builds the whole matrix. The online softmax makes that possible with a running max, a running "
           "total, and a rescale whenever the max goes up. And the tests show the answer is the same.",
           Still(lambda: V.slide_callout("recap", "Recap", [
               "Two costs grow with context: the **KV cache** (memory) and **attention FLOPs** (compute), with a "
               "T × T score matrix in prefill.",
               "Four families of fixes change the model; FlashAttention only changes *how* it is computed.",
               "Tile by tile in fast on-chip memory: the full matrix is never built.",
               "Online softmax: running max m, total ℓ, accumulator acc, rescaled by $e^{m-m'}$; exactly "
               "softmax(s)·V."], size=25)), section="Recap")
    ep.add("Next time we start on the first branch of the family tree: sharing keys and values between heads, "
           "with MHA, MQA and GQA. See you in episode five.",
           Still(lambda: V.card_section("Next: Episode 5", "Sharing keys and values: MHA, MQA, GQA",
                                        "The first branch of the family tree: a smaller KV cache"), full=True))
    return ep
