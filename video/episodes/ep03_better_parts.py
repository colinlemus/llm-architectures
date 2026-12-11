"""Episode 3 · Better parts (guide Chapter 3): positions (RoPE, Llama 3.1 scaling, NoPE), RMSNorm, QK-Norm,
SwiGLU and dropping the biases."""
from __future__ import annotations

from functools import partial

import matplotlib
import numpy as np
from matplotlib.colors import Normalize, to_hex

from guide import ch_attention
from guide.draw import COL, tint
from llm_arch import budgets
from llm_arch.common import scaled_dot_product_attention, silu, softmax
from llm_arch.mlp import gelu_mlp_params, swiglu_mlp, swiglu_mlp_params
from llm_arch.norms import layer_norm, qk_norm, rms_norm
from llm_arch.positions import apply_rope, llama3_scale_inv_freq, rope_inv_freq
from tutor import visuals as V
from tutor.core import ease
from tutor.episode import Anim, Episode, FigureView, Still
from tutor.recorder import record

KEY, ORDER, CHAPTER = "03", 3, ch_attention.better_parts
WORDS = (1800, 2300)

INK, MUTED, NAVY, GOLD, ACCENT = V.INK, V.MUTED, V.NAVY, V.GOLD, V.ACCENT
CFG = budgets.LLAMA_3_1_8B


def sp(v: float, nd: int = 2) -> str:
    """A number as the narrator should say it: minus signs spelled out."""
    s = f"{abs(v):.{nd}f}"
    return f"minus {s}" if v < 0 and float(s) != 0 else s


# ------------------------------------------------------------------ numbers (same seeds as the chapter)
# 3.1 order blindness: three words, random embeddings and projections, no causal mask
_g = np.random.default_rng(4)
EMB = {w: _g.normal(size=8) for w in ("dog", "bites", "man")}
WQ, WK, WV = (_g.normal(size=(8, 8)) * 0.5 for _ in range(3))
ORDER_A, ORDER_B = ["dog", "bites", "man"], ["man", "bites", "dog"]


def attn_out(words, rope: bool) -> np.ndarray:
    x = np.stack([EMB[w] for w in words])
    q, k, v = x @ WQ, x @ WK, x @ WV
    if rope:
        pos = np.arange(len(words))
        q, k = apply_rope(q, pos), apply_rope(k, pos)
    return scaled_dot_product_attention(q, k, v)[0]


OUT = {(o, r): attn_out(w, r) for o, w in (("A", ORDER_A), ("B", ORDER_B)) for r in (False, True)}
assert np.allclose(OUT["A", False][0], OUT["B", False][2])          # dog: identical without positions
assert not np.allclose(OUT["A", True][0], OUT["B", True][2])        # dog: different with RoPE

# 3.3 RoPE speeds (head size 16, base 10,000) and the relative-distance score (seed 2, as in Figure 3.3)
INV16 = rope_inv_freq(16)
STEP_RATIO = INV16[0] / INV16[1]
_gq = np.random.default_rng(2)
QV, KV = _gq.normal(size=16), _gq.normal(size=16)
GAP = 2


def rope_score(m: float, n: float) -> float:
    return float(apply_rope(QV[None], [m])[0] @ apply_rope(KV[None], [n])[0])


SCORE_GAP = rope_score(0, GAP)
SHOW_PAIR, M_SLIDE = 1, 10.0      # the pair drawn in the slide animation (pair 0 of this q is short and parallel to k)

# Llama 3.1 scaling (head size 128, base 500,000)
LL_BASE = rope_inv_freq(128, base=500_000.0)
LL_SCALED = llama3_scale_inv_freq(LL_BASE)
N_UNTOUCHED = int(np.sum(LL_SCALED == LL_BASE))
N_SLOWED = int(np.sum(np.isclose(LL_SCALED, LL_BASE / 8)))
N_BLEND = len(LL_BASE) - N_UNTOUCHED - N_SLOWED
WL_FAST, WL_SLOW = 2 * np.pi / LL_BASE[0], 2 * np.pi / LL_BASE[-1]

# 3.4 norms on x = [2, 4, 6, 8]
XV = np.array([2.0, 4.0, 6.0, 8.0])
LN, RN = layer_norm(XV), rms_norm(XV)
MEAN, STD, RMS = XV.mean(), XV.std(), float(np.sqrt(np.mean(XV ** 2)))


def cosine(a, b) -> float:
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


COS_LN, COS_RN = cosine(XV, LN), cosine(XV, RN)

# 3.5 QK-Norm: 8 queries, 6 keys, key 3 made 12 times louder (seed 9)
_gk = np.random.default_rng(9)
QS, KS = _gk.normal(size=(8, 8)), _gk.normal(size=(6, 8))
KS[3] *= 12
W_PLAIN = softmax(QS @ KS.T / np.sqrt(8))
_qn, _kn = qk_norm(QS, KS)
W_NORM = softmax(_qn @ _kn.T / np.sqrt(8))
LOUD_ROWS = [int(i) for i in np.flatnonzero(W_PLAIN[:, 3] > 0.5)]
QUIET_MAX = float(np.delete(W_PLAIN[:, 3], LOUD_ROWS).max())
KEY3_WINS_AFTER = int(np.sum(W_NORM.argmax(1) == 3))

# 3.6 SwiGLU for one token (seed 3, hidden width 8). W_down is not in the chapter: an illustrative one (seed 33).
_gs = np.random.default_rng(3)
XG = _gs.normal(size=6)
WG, WU = _gs.normal(size=(6, 8)), _gs.normal(size=(6, 8))
PRE_GATE, UP = XG @ WG, XG @ WU
GATE = silu(PRE_GATE)
GATED = GATE * UP
W_DOWN = np.random.default_rng(33).normal(size=(8, 6)) / np.sqrt(8)
Y_SWIGLU = swiglu_mlp(XG[None], WG, WU, W_DOWN)[0]
assert np.allclose(Y_SWIGLU, GATED @ W_DOWN)
OPEN = int(np.argmax(GATE))                                      # the wide-open dimmer
SHUT = sorted(int(i) for i in np.argsort(np.abs(GATE))[:2])      # the two dimmers closest to zero

D = CFG.d_model
P_GELU = gelu_mlp_params(D, 4 * D, bias=False)
P_SWIGLU = swiglu_mlp_params(D, 8 * D / 3)  # type: ignore[arg-type]  # 8d/3 is not a whole number for d = 4096
assert P_GELU == P_SWIGLU == 8 * D * D
BIAS_SAVED = gelu_mlp_params(768, 3072) - gelu_mlp_params(768, 3072, bias=False)


# ------------------------------------------------------------------ custom static slides
def slide_pos_table(wall: bool):
    def draw():
        s = V.Slide()
        s.text(0.6, 0.85, "GPT-2: one learned vector per position, added at the entrance", size=28, style="bold",
               color=NAVY)
        toks = ["The", "cat", "sat", "on", "…"]
        rows = ["0", "1", "2", "3", "…", "1,023"]
        for i, t in enumerate(toks):
            x = 0.9 + i * 2.0
            s.box(x, 1.6, 1.7, 0.75, fc=tint(COL["embed"], 0.7), ec=COL["embed"])
            s.text(x + 0.85, 2.0, t, size=24, ha="center", va="center")
            s.text(x + 0.85, 2.75, "+", size=30, ha="center", va="center", color=MUTED)
            s.box(x, 3.15, 1.7, 0.75, fc=tint(COL["gold"], 0.7), ec=COL["gold"])
            s.text(x + 0.85, 3.55, f"pos {rows[i]}" if t != "…" else "…", size=22, ha="center", va="center")
        s.text(0.9, 4.75, "position table (GPT-2: 1,024 rows)", size=22, color=MUTED)
        for i, r in enumerate(rows):
            y = 5.0 + i * 0.5
            s.box(0.9, y, 6.5, 0.42, fc=tint(COL["gold"], 0.8), ec="#c9ced8", lw=1)
            s.text(1.1, y + 0.21, f"row {r}", size=20, va="center")
        if wall:
            s.box(9.2, 4.9, 7.8, 3.3, fc="#fdf2e7", ec=COL["warn"], lw=2.5)
            s.text(9.6, 5.6, "token 1,025 arrives…", size=26, style="bold", color=COL["warn"])
            s.rich(9.6, 6.0, "There is **no row** for it: the model cannot read past its table.", size=24,
                   width=7.0)
        return s.image()
    return Still(draw)


# ------------------------------------------------------------------ animations
RDBU = matplotlib.colormaps["RdBu_r"]
GREENS = matplotlib.colormaps["Greens"]


def _clip(v: float) -> float:
    return min(max(v, 0.0), 1.0)


def _cell(s: V.Slide, x, y, w, h, v, cmap=RDBU, norm=None, fmt="{:.1f}", hi=False, size=20, empty=False):
    """One coloured matrix cell (top-left at x, y) with its value written in it."""
    if empty:
        s.box(x, y, w, h, fc="#f4f6fa", ec="#dde1e8", lw=1.2, r=0.06)
        return
    t = norm(v) if norm is not None else 0.5
    s.box(x, y, w, h, fc=to_hex(cmap(t)), ec=GOLD if hi else "white", lw=4 if hi else 1.2, r=0.06, z=2 if hi else 1)
    dark = abs(t - 0.5) > 0.32 if cmap is RDBU else t > 0.6
    txt = fmt.format(v)
    txt = txt.lstrip("-") if float(txt) == 0 else txt          # no "−0.0"
    s.text(x + w / 2, y + h / 2, txt.replace("-", "−"), size=size, ha="center", va="center",
           color="white" if dark else INK)


def anim_order(s: V.Slide, p: float, rope: bool = False):
    """Swap dog and man: without positions the output rows travel unchanged; with RoPE they change colour."""
    norm = Normalize(-2.0, 2.0)
    s.text(0.6, 0.8, ("With RoPE" if rope else "No positions") + ": swap the words and watch the outputs",
           size=30, style="bold", color=NAVY)
    t = ease(_clip((p - 0.15) / 0.5))
    s.text(0.6, 1.65, "“" + " ".join(ORDER_A if t < 0.5 else ORDER_B) + "”", size=28, style="italic", color=INK)
    s.text(5.2, 2.05, "attention output for each word (8 numbers)", size=20, color=MUTED)
    slots, ch, cw, xw, xc = [2.35, 3.6, 4.85], 0.95, 0.95, 2.7, 5.2
    for i, y in enumerate(slots):
        s.text(0.6, y + ch / 2, f"position {i}", size=20, color=MUTED, va="center")
    arc = np.sin(np.pi * t)
    for w in ("bites", "man", "dog"):
        ia, ib = ORDER_A.index(w), ORDER_B.index(w)
        # dog dips below the middle row and man rises above it, so the two never cover each other mid-swap
        y = slots[ia] + (slots[ib] - slots[ia]) * t + {"dog": 0.62, "man": -0.62, "bites": 0.0}[w] * arc
        dx = {"dog": 0.4, "man": -0.4, "bites": 0.0}[w] * arc
        alpha = 1.0 - 0.75 * arc if w == "bites" else 1.0
        va, vb = OUT["A", rope][ia], OUT["B", rope][ib]
        vals = va + (vb - va) * t
        dog = w == "dog"
        s.box(xw + dx, y, 2.1, ch, fc=tint(GOLD, 0.55) if dog else "#ffffff", ec=GOLD if dog else "#b6bdc9",
              lw=3 if dog else 1.5, alpha=alpha)
        s.text(xw + dx + 1.05, y + ch / 2, w, size=26, style="bold" if dog else "normal", ha="center", va="center",
               color=INK if alpha > 0.6 else "#c9ced8")
        for j, v in enumerate(vals):
            s.box(xc + dx + j * cw, y + 0.04, cw - 0.07, ch - 0.08, fc=to_hex(RDBU(norm(v))), ec="white", lw=1,
                  r=0.05, alpha=alpha)
    row = lambda v: "[" + ", ".join(f"{x:+.2f}" for x in v[:4]).replace("-", "−") + ", …]"  # noqa: E731
    before, after = OUT["A", rope][0], OUT["B", rope][2]
    if p > 0.05:
        s.text(0.6, 6.75, f"dog at position 0:  {row(before)}", size=22, color=INK)
    if p > 0.68:
        s.text(0.6, 7.45, f"dog at position 2:  {row(after)}", size=22, color=INK)
        same = np.allclose(before, after)
        s.text(0.6, 8.35, "identical: the model cannot tell the two sentences apart" if same else
               "different: where a word sits now changes what it reads", size=26, style="bold",
               color=COL["warn"] if same else COL["out"])


def _clock(ax, lim=1.3):
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axis("off")
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), color="#e3e6ec", lw=2)


def _hand(ax, vec, color, lw=5, label=None):
    ax.annotate("", vec, (0, 0), arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=30))
    if label:
        ax.text(*(np.asarray(vec) * 1.2), label, fontsize=26, color=color, fontweight="bold", ha="center",
                va="center")


def anim_rope_hands(s: V.Slide, p: float):
    """Two pairs of the same head (size 16) turning at their own speeds as the position counter climbs."""
    m = 20.0 * p
    s.text(0.6, 0.8, "Each pair is a clock hand with its own speed (head size 16)", size=30, style="bold",
           color=NAVY)
    for pair, x0, col, name in ((0, 0.4, COL["attn"], "fast"), (2, 6.0, COL["compute"], "slow")):
        speed = INV16[pair]
        ax = s.axes(x0, 1.3, 5.2, 5.2)
        _clock(ax)
        for j in range(int(m) + 1):
            a = j * speed
            ax.scatter([np.cos(a)], [np.sin(a)], s=60, color=col, alpha=0.25 + 0.75 * (j == int(m)), zorder=3)
        a = m * speed
        _hand(ax, (np.cos(a), np.sin(a)), col)
        s.text(x0 + 2.6, 7.05, f"pair {pair} ({name}): {speed:g} rad / position", size=21, ha="center",
               style="bold", color=col)
        s.text(x0 + 2.6, 7.75, f"angle = m × {speed:g} = {a:.2f} rad", size=22, ha="center", color=INK)
    s.text(12.2, 2.4, "position m", size=24, color=MUTED)
    s.text(12.2, 4.0, f"{m:.1f}", size=72, style="bold", color=NAVY)
    s.text(12.2, 5.1, f"fast hand: {m * INV16[0] / (2 * np.pi):.2f} turns", size=22, color=COL["attn"])
    s.text(12.2, 5.8, f"slow hand: {m * INV16[2] / (2 * np.pi):.2f} turns", size=22, color=COL["compute"])
    s.rich(12.2, 6.6, "Together the hands give every position its own set of angles.", size=21, color=MUTED,
           width=5.2)


def anim_rope_pair(s: V.Slide, p: float):
    """A query at m and a key at m + 2 slide along together: the angle between them, and the score, stay put."""
    m = M_SLIDE * p
    n = m + GAP
    pair = [SHOW_PAIR, SHOW_PAIR + 8]                  # rotate-half layout: number i pairs with number i + 8
    q2 = apply_rope(QV[None], [m])[0][pair]
    k2 = apply_rope(KV[None], [n])[0][pair]
    scale = 1.0 / max(float(np.linalg.norm(QV[pair])), float(np.linalg.norm(KV[pair])))
    s.text(0.6, 0.8, f"Query at m, key at m + {GAP}: slide both along the text", size=30, style="bold", color=NAVY)
    ax = s.axes(0.4, 1.2, 7.4, 7.4)
    _clock(ax, 1.35)
    aq, ak = np.arctan2(q2[1], q2[0]), np.arctan2(k2[1], k2[0])
    diff = (ak - aq + np.pi) % (2 * np.pi) - np.pi
    arc = np.linspace(aq, aq + diff, 40)
    ax.plot(0.38 * np.cos(arc), 0.38 * np.sin(arc), color=GOLD, lw=5)
    _hand(ax, q2 * scale, COL["attn"], label="q")
    _hand(ax, k2 * scale, COL["out"], label="k")
    s.text(9.0, 1.9, f"query at m = {m:.2f}", size=26, color=COL["attn"], style="bold")
    s.text(9.0, 2.65, f"key at n = {n:.2f}", size=26, color=COL["out"], style="bold")
    s.text(9.0, 3.4, f"distance n − m = {GAP}      angle in pair {SHOW_PAIR} = {diff:+.2f} rad".replace("-", "−"),
           size=22, color=INK)
    s.text(9.0, 4.55, f"score q·k, all 8 pairs = {rope_score(m, n):.2f}", size=30, style="bold", color=NAVY)
    ax2 = V.style_axes(s.axes(9.4, 5.2, 7.6, 2.9), 15)
    ms = np.linspace(0, m, max(int(m * 10), 2))
    ax2.plot(ms, [rope_score(x, x + GAP) for x in ms], color=NAVY, lw=4)
    ax2.set_xlim(0, M_SLIDE)
    ax2.set_ylim(SCORE_GAP - 4, SCORE_GAP + 4)
    ax2.set_xlabel("where the pair sits (m)", fontsize=17, color=MUTED)
    ax2.set_ylabel("score", fontsize=17, color=MUTED)


def anim_norm(s: V.Slide, p: float):
    """LayerNorm: centre then squeeze (the direction turns). RMSNorm: squeeze only (the direction stays)."""
    c = ease(_clip((p - 0.06) / 0.2))
    sc = ease(_clip((p - 0.28) / 0.16))
    r = ease(_clip((p - 0.55) / 0.2))
    ln_now = (1 - sc) * (XV - MEAN * c) + sc * LN
    rn_now = (1 - r) * XV + r * RN
    rows = ((0.35, "LayerNorm (GPT-2)", ln_now, COL["norm"], c > 0,
             "1. subtract the mean (5)" if sc == 0 else f"2. divide by the std ({STD:.3f})"),
            (4.75, "RMSNorm (Llama onward)", rn_now, COL["resid"], r > 0, f"divide by the RMS ({RMS:.3f})"))
    for y0, name, vals, col, started, step in rows:
        s.text(0.6, y0 + 0.45, name, size=26, style="bold", color=col)
        ax = V.style_axes(s.axes(0.9, y0 + 0.75, 8.2, 3.2), 15)
        ax.bar(range(4), XV, color="#eceef2", width=0.6)
        ax.bar(range(4), vals, color=col, width=0.6)
        ax.axhline(0, color="#888", lw=1)
        if name.startswith("Layer") and 0 < c < 1:
            ax.axhline(MEAN * (1 - c), color=COL["warn"], ls="--", lw=2)
        for i, v in enumerate(vals):
            ax.text(i, v + (0.25 if v >= 0 else -0.25), f"{v:.2f}".replace("-", "−"), ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=16)
        ax.set_ylim(-3, 10)
        ax.set_xticks([])
        ang = np.degrees(np.arccos(np.clip(cosine(XV, vals), -1, 1)))
        axc = s.axes(9.6, y0 + 0.45, 3.6, 3.6)
        _clock(axc, 1.35)
        base = np.radians(20)
        _hand(axc, (np.cos(base), np.sin(base)), COL["grey"], lw=4)
        _hand(axc, (np.cos(base + np.radians(ang)), np.sin(base + np.radians(ang))), col, lw=5)
        s.text(13.6, y0 + 1.3, step if started else "x = [2, 4, 6, 8]", size=21, color=INK)
        s.text(13.6, y0 + 2.2, f"angle to x: {ang:.1f}°", size=26, style="bold", color=col)
        s.text(13.6, y0 + 2.9, "direction (grey = x)", size=20, color=MUTED)


def anim_swiglu(s: V.Slide, p: float):
    """One token through SwiGLU: up row, gate row through SiLU, cell-by-cell product, then narrowed by W_down."""
    cw, ch, x0 = 1.1, 0.72, 5.5
    s.text(0.6, 0.45 + 0.36, "token x (6 numbers)", size=21, color=MUTED, va="center")
    for j, v in enumerate(XG):
        _cell(s, x0 + j * cw, 0.45, cw - 0.08, ch, v, norm=Normalize(-3, 3))
    up_n = int(_clip((p - 0.05) / 0.14) * 8.999)
    ga_n = int(_clip((p - 0.2) / 0.14) * 8.999)
    silu_t = ease(_clip((p - 0.36) / 0.12))
    prod_t = _clip((p - 0.5) / 0.26) * 8.999
    prod_n = int(prod_t)
    down = ease(_clip((p - 0.8) / 0.12))
    active = prod_n if 0 < prod_t and prod_n < 8 else None
    s.text(0.6, 1.75 + 0.36, "x · W_up: the features", size=21, color=INK, va="center")
    s.text(0.6, 3.0 + 0.36, "SiLU(gate): the dimmers" if silu_t > 0.5 else "x · W_gate", size=21,
           color=INK, va="center")
    gate_now = PRE_GATE + (GATE - PRE_GATE) * silu_t
    for j in range(8):
        _cell(s, x0 + j * cw, 1.75, cw - 0.08, ch, UP[j], norm=Normalize(-5, 5), empty=j >= up_n,
              hi=active == j)
        _cell(s, x0 + j * cw, 3.0, cw - 0.08, ch, gate_now[j], cmap=GREENS if silu_t > 0.5 else RDBU,
              norm=Normalize(-0.3, GATE.max()) if silu_t > 0.5 else Normalize(-7, 7), empty=j >= ga_n,
              hi=active == j)
    s.text(0.6, 4.5 + 0.36, "dimmer ⊙ feature", size=21, color=INK, va="center")
    for j in range(8):
        _cell(s, x0 + j * cw, 4.5, cw - 0.08, ch, GATED[j], norm=Normalize(-22, 22), empty=j >= prod_n,
              hi=active == j)
    if active is not None:
        s.text(x0 + 8 * cw + 0.3, 3.75, f"{GATE[active]:.2f} × {UP[active]:.2f}".replace("-", "−"), size=22,
               color=INK)
        s.text(x0 + 8 * cw + 0.3, 4.5 + 0.45, f"= {GATED[active]:.2f}".replace("-", "−"), size=26, style="bold",
               color=NAVY)
    if p > 0.78:
        for j in SHUT:
            s.text(x0 + j * cw + (cw - 0.08) / 2, 5.5, "off", size=20, ha="center", color=COL["warn"],
                   style="bold")
    s.text(0.6, 6.55 + 0.36, "× W_down: back to 6 numbers", size=21, color=INK if down > 0 else "#b6bdc9",
           va="center")
    for j in range(6):
        _cell(s, x0 + cw + j * cw, 6.55, cw - 0.08, ch, Y_SWIGLU[j], norm=Normalize(-8, 8), empty=down < 1,
              fmt="{:.1f}")
    if down > 0:
        s.text(x0 + 8 * cw + 0.3, 6.95, "8 → 6", size=28, style="bold", color=NAVY)
        s.text(0.6, 8.15, "(this W_down is an illustrative random matrix; the rows above are the guide's numbers)",
               size=20, style="italic", color=MUTED)


# ------------------------------------------------------------------ the episode
def build() -> Episode:
    doc = record(CHAPTER)
    f31, f32, f33, f34, f35, f36, f37 = (doc.figure_by_tag(f"3.{i}") for i in range(1, 8))
    table = doc.of_kind("table")[0]
    rope_steps, norm_steps = (b["items"] for b in doc.of_kind("steps"))
    eq_rot, eq_rel, eq_mlp = (b["tex"] for b in doc.of_kind("equation"))
    tests = [b["items"] for b in doc.of_kind("callout") if b["callout"] == "test"]
    # One test box per chapter step, in order: order, table, RoPE, Llama scaling, norms, QK-Norm, SwiGLU, biases.
    assert len(tests) == 8, f"expected 8 test callouts in the chapter, found {len(tests)}"
    for i, word in enumerate(("order", "learned_table", "rope", "llama31", "rmsnorm", "qk_norm", "swiglu", "biases")):
        assert any(word in item for item in tests[i]), f"test callout {i} does not mention {word}"
    recap = next(b["items"] for b in doc.of_kind("callout") if b["callout"] == "recap")

    agenda = ["Why attention needs positions", "From a learned table to RoPE",
              "Stretching RoPE: Llama 3.1 scaling, and NoPE", "LayerNorm → RMSNorm, and QK-Norm",
              "GELU MLP → SwiGLU, and no more biases"]
    ep = Episode("3", "Better parts: positions, norms, MLP", speech=[
        (r"\bNoPE\b", "no P E"), (r"\bSiLU\b", "sigh-loo"), (r"\bQwen\b", "kwen"),
        (r"\bGPT-2\b", "G P T two"), (r"\bMLPs\b", "M L Ps"), (r"\bMLP\b", "M L P"), (r"\bLLM\b", "L L M"),
        (r"\b8B\b", "eight B"), (r"\bK3\b", "K three"), (r"\bLlama 3\.1\b", "Llama three point one"),
        (r"\bFlashAttention\b", "flash attention"),
    ])
    card = lambda active=None: Still(lambda: V.card_episode(  # noqa: E731
        "3", "Better parts: positions, norms, MLP", "Four small swaps that separate GPT-2 from Llama", agenda,
        active), full=True)
    sec = lambda k, t, line: Still(lambda: V.card_section(k, t, line), full=True)  # noqa: E731
    callout = lambda kind, title, items: Still(lambda: V.slide_callout(kind, title, items))  # noqa: E731
    test_slide = lambda i: callout("test", "Proved by the tests", tests[i])  # noqa: E731
    rope_list = lambda i: Still(lambda: V.slide_list("RoPE, step by step", rope_steps, "steps", active=i,  # noqa: E731
                                                     size=24))
    norm_list = lambda i: Still(lambda: V.slide_list("Two ways to normalise x = [2, 4, 6, 8]", norm_steps,  # noqa: E731
                                                     "steps", active=i))
    tbl = lambda hl: Still(lambda: V.slide_table(table["header"], table["rows"], table["widths"], highlight=hl,  # noqa: E731
                                                 size=22))
    nope = lambda i: Still(lambda: V.slide_list("NoPE: sometimes, no positions at all", [  # noqa: E731
        "A layer can **skip RoPE** and match purely by content.",
        "Order still leaks in through the causal mask: a token can tell how many tokens it can see.",
        "Llama 4, Mistral Large 4 and Kimi K3 skip RoPE in **every 4th layer**; Qwen kept RoPE everywhere."],
        "bullets", active=i))

    # ---- opening
    ep.add("Welcome back to LLM Architectures, Step by Step. This is episode three: better parts. Between GPT-2 "
           "in 2019 and the Llama models of 2023 onward, almost every lab made the same four small swaps. Each "
           "one is simply a better version of a part we already know.",
           card())
    ep.add("Here is the plan. Why attention needs positions, and how RoPE replaced GPT-2's learned table. How "
           "Llama 3.1 stretches RoPE, and why some layers skip it. Then RMSNorm and QK-Norm. And finally SwiGLU, "
           "and the end of the biases.", card(1))
    ep.add("First, a quick look back. Episode zero showed that a dot product is a match score. Episode one built "
           "the GPT-2 block, with learned positions at the entrance, a LayerNorm before each half, and a GELU MLP. "
           "Today we upgrade exactly those parts.",
           callout("recap", "Last time", [
               "**Episode 0:** a dot product is a match score; softmax turns scores into shares.",
               "**Episode 1:** the GPT-2 block. Query · every key → softmax → a mix of the values.",
               "GPT-2's parts: learned positions at the entrance, LayerNorm, a GELU MLP, biases everywhere."]))
    ep.add("Here is the whole chapter in one table. GPT-2 learns a position table and adds it once, at the "
           "entrance. Llama-style models use RoPE inside every layer, because it works past the training length "
           "and encodes relative distance.", tbl(0))
    ep.add("LayerNorm becomes RMSNorm, sometimes with QK-Norm, for cheaper and steadier training. The MLP gains a "
           "third matrix, so each token gates its own features. And the biases are gone.", tbl(2))

    # ---- 3.1
    s1 = "3.1  The problem: attention cannot see word order"
    ep.add("Part one. The problem: attention cannot see word order.",
           sec("Part 1", "Attention cannot see word order", "Same words, two orders, same outputs"), section=s1)
    ep.add("Look at the attention recipe again. Scores are dot products between rows, and the output is a "
           "weighted mix of rows. Nothing in it says where a row sits in the sentence.",
           Still(lambda: V.slide_equation(r"\mathrm{out} = \mathrm{softmax}\left(\frac{QK^{T}}{\sqrt{hd}}\right)V",
                                          "Dot products and a weighted mix: nothing here says *where* a row sits.")))
    ep.add("Let us test it with three words: dog bites man, with no positions and no causal "
           "mask. Now swap to man bites dog, and watch. Every output row "
           "travels with its word and arrives unchanged.",
           Anim(partial(anim_order, rope=False), fps=15))
    ep.add("Now the same swap with positions added, using RoPE, which we meet in a moment. This time, as the "
           "words move to new places, their outputs change. Dog at the start and dog at the end are no longer "
           "the same thing.", Anim(partial(anim_order, rope=True), fps=15))
    ep.add("Here is the guide's figure. On the left, without positions, find the dog row in each sentence. They "
           "are identical, cell for cell, although dog is the subject in one and the object in the other.",
           FigureView(f31, cam=(0.0, 0.0, 0.5, 1.0)))
    ep.add("On the right, with RoPE, the dog rows differ. Without positions, both sentences give exactly the "
           "same three vectors.", FigureView(f31, cam=(0.5, 0.0, 1.0, 1.0)))
    ep.add("The tests pin this down: permuting the input permutes the output, row for row, and RoPE breaks this "
           "order blindness.", test_slide(0))

    # ---- 3.2
    s2 = "3.2  GPT-2's answer: a learned table of positions"
    ep.add("Part two. GPT-2's answer: a learned table of positions.",
           sec("Part 2", "GPT-2's answer: a learned table of positions",
               "One trained vector per position, added at the entrance"), section=s2)
    ep.add("GPT-2's fix is simple. It learns one extra vector per position and adds it to the token's vector at "
           "the entrance. Token zero gets row zero of the table, token one gets row one, and so on.",
           slide_pos_table(False))
    ep.add("It works, but it has a hard wall. The table has one thousand and twenty four rows. There is no vector "
           "for the next position, so the model simply cannot read a longer text.", slide_pos_table(True))
    ep.add("A test checks that wall directly: asking for one more position than the table has raises an error.",
           test_slide(1))
    ep.add("There is a subtler problem too. The table encodes absolute position: I am word number five hundred. "
           "But language mostly cares about relative position: the word two before me.",
           Still(lambda: V.slide_statement("*I am token 500*   versus   *the word two before me*",
                                           "Absolute position versus relative position: language mostly cares "
                                           "about the second.")))

    # ---- 3.3
    s3 = "3.3  RoPE: rotate queries and keys by their position"
    ep.add("Part three. RoPE: rotate queries and keys by their position.",
           sec("Part 3", "RoPE: rotate queries and keys by their position",
               "Rotary position embedding, inside every attention layer"), section=s3)
    ep.add("Rotary position embedding, RoPE for short, leaves the token's vector alone. Instead, inside every "
           "attention layer, it rotates each query and key by an angle that grows with position. Think of a "
           "clock: the later the token, the further its hands have turned.",
           callout("analogy", "Picture it", [
               "RoPE leaves the token's vector alone and **rotates** each query and key, inside every layer.",
               "Like clock hands: the later the position, the further the hands have turned."]))
    ep.add("Step one: pair up the numbers. Number i of a query is paired with number i plus half the head size. "
           "Each pair is a little two dimensional arrow.", rope_list(0))
    ep.add("Step two: give each pair a speed. With the original base of ten thousand, pair zero turns about one "
           "radian per token, and later pairs turn more and more slowly.", rope_list(1))
    ep.add("Step three: rotate. At position m, each pair turns by m times its speed. A rotation never changes an "
           "arrow's length, only its direction.", rope_list(2))
    ep.add("Step four: score as usual. Turning the query by its position m and the key by its position n is the "
           "same as turning only the key by the difference. So the score depends on content and distance only.", rope_list(3))
    ep.add("Written out, this is the textbook rotation: cosine and sine of m "
           "times the pair's speed, mixing each number with its partner.",
           Still(lambda: V.slide_equation(eq_rot, "Pair i at position m is turned by the angle m·θᵢ.", size=30)))
    ep.add(f"Now the speeds, with a head size of sixteen. Pair zero turns {INV16[0]:.0f} radian per token, so "
           "positions zero to five fan out all the way around the circle. This second hand tells neighbours "
           "apart.", FigureView(f32, spot=(0.0, 0.07, 0.23, 0.8)))
    ep.add(f"Pair six is the hour hand. It turns only {INV16[6]:.3f} radians per token, so even after a thousand "
           f"tokens it has turned just {1000 * INV16[6]:.0f} radian. Slow hands tell far-apart tokens apart.",
           FigureView(f32, spot=(0.33, 0.07, 0.61, 0.8)))
    ep.add(f"The bars show all eight speeds on a log scale. Each pair turns about {STEP_RATIO:.1f} times slower "
           "than the one before: a clock with many hands.", FigureView(f32, spot=(0.63, 0.0, 1.0, 1.0)))
    ep.add("Watch the hands as the position counter climbs. The fast pair spins round and round, while the slow "
           "pair creeps forward. Every position gets its own combination of angles.", Anim(anim_rope_hands, fps=15))
    ep.add(f"Now the key trick. Place a query at position m, and a key {GAP} positions later. Slide both along "
           "together. Both arrows turn by the same amount, so the angle between them never changes, and neither "
           f"does the score: it stays at {SCORE_GAP:.2f} the whole way.",
           Anim(anim_rope_pair, fps=15))
    ep.add("That is this equation. The turned query dotted with the turned key equals the plain query dotted "
           "with the key turned by n minus m. The score depends only on distance.",
           Still(lambda: V.slide_equation(eq_rel, "Rotating both by their positions = rotating only the key by "
                                          "the distance.", size=32)))
    ep.add("The guide checks it with real numbers: one query and one key, placed at every pair of positions, "
           "twelve by twelve. Every diagonal has a single colour, because along a diagonal the distance is the "
           "same.", FigureView(f33, spot=(0.0, 0.0, 0.35, 1.0)))
    ep.add("On the right, queries at positions zero, three and seven, plotted against distance, land exactly on "
           "top of each other.", FigureView(f33, spot=(0.48, 0.0, 1.0, 1.0)))
    ep.add("The tests prove it: RoPE preserves lengths, scores depend only on relative distance, the first pair "
           "spins fastest, and the head size must be even.", test_slide(2))

    ep.add("RoPE has its own limit. A model trained on texts of eight thousand one hundred and ninety two tokens "
           "has never seen its slow hands turn further than that. Llama 3.1 reaches about one hundred and thirty "
           "one thousand tokens by slowing only the slow hands, by eight times.",
           callout("warn", "Stretching the context", [
               "Trained on 8,192-token texts, the slow hands have never turned further than 8,192 positions.",
               "Llama 3.1 reaches 131,072 tokens by **slowing only the slow hands by 8×**."]))
    ep.add("Long distances then map back into angles the model has already seen, while the fast hands, which "
           "carry local detail, stay untouched. A short round of training on long text finishes the job.",
           FigureView(f34))
    ep.add("This figure plots each pair's wavelength, the number of tokens per full turn, for Llama's head size "
           f"of one hundred and twenty eight and base of five hundred thousand. The fastest pair turns once every "
           f"{WL_FAST:.1f} tokens. The slowest takes about {WL_SLOW / 1e6:.1f} million.",
           FigureView(f34, spot=(0.06, 0.1, 1.0, 0.83)))
    ep.add("Pairs whose wavelength is shorter than two thousand and forty eight tokens are left alone: for this "
           f"head, the first {N_UNTOUCHED}.", FigureView(f34, spot=(0.06, 0.48, 0.5, 0.82)))
    ep.add("Pairs longer than eight thousand one hundred and ninety two are slowed fully, by eight times: the "
           f"last {N_SLOWED}. The {N_BLEND} in between are blended smoothly.",
           FigureView(f34, spot=(0.46, 0.1, 1.0, 0.55)))
    ep.add("A test checks that only the slow hands are slowed.", test_slide(3))
    ep.add("Now the opposite idea, NoPE: no positions at all. Because RoPE lives inside each layer, a layer can "
           "skip it and match purely by content. Order still leaks in through the causal mask, because a token "
           "can tell how many tokens it can see.", nope(1))
    ep.add("Llama 4, Mistral Large 4 and Kimi K3 skip RoPE in every fourth layer, which helps those layers pull "
           "facts from anywhere in a long text. Qwen tried it, and kept RoPE everywhere.", nope(2))

    # ---- 3.4
    s4 = "3.4  LayerNorm → RMSNorm"
    ep.add("Part four. LayerNorm becomes RMSNorm.",
           sec("Part 4", "LayerNorm → RMSNorm", "Rescale only, and keep the direction"), section=s4)
    ep.add("Before every attention and every MLP, each token's vector is rescaled, so the layer reads numbers in "
           "a steady range. This is pre-norm. Let us take one vector: two, four, six, eight.", norm_list(None))
    ep.add(f"LayerNorm, used by GPT-2, subtracts the mean, {MEAN:.0f}, divides by the standard deviation, "
           f"{STD:.3f}, then scales and shifts by two learned vectors. The result runs from {sp(LN[0])} to "
           f"{sp(LN[-1])}, centred on zero.", norm_list(0))
    ep.add(f"RMSNorm skips the centring. It divides by the root mean square, {RMS:.3f}, and scales by a learned "
           f"vector. The result runs from {sp(RN[0])} to {sp(RN[-1])}: same direction, steady size.", norm_list(1))
    ep.add("Watch both on the same vector. LayerNorm first slides every bar down by the mean, then squeezes them. "
           "The arrow turns, because the pattern is now centred. RMSNorm only squeezes. Every bar shrinks by the "
           "same factor, and the arrow keeps its direction.", Anim(anim_norm, fps=15))
    ep.add("Here is the guide's figure with the same numbers. On the left, the input: all positive, rising.",
           FigureView(f35, spot=(0.0, 0.0, 0.28, 1.0)))
    ep.add("In the middle, LayerNorm: centred, so half the numbers turned negative. The direction has changed: "
           f"its cosine with the input is only {COS_LN:.2f}.", FigureView(f35, spot=(0.37, 0.0, 0.64, 1.0)))
    ep.add("On the right, RMSNorm: every number shrank by the same factor, so the direction is unchanged. It is "
           "cheaper, with no mean to compute, and trains just as well.",
           FigureView(f35, spot=(0.73, 0.0, 1.0, 1.0)))
    ep.add("The tests check that LayerNorm centres and scales, that RMSNorm only rescales, and that RMSNorm of "
           "ten times x equals RMSNorm of x.", test_slide(4))

    # ---- 3.5
    s5 = "3.5  QK-Norm: stop one loud key from winning every match"
    ep.add("Part five. QK-Norm: stop one loud key from winning every match.",
           sec("Part 5", "QK-Norm: stop one loud key from winning every match",
               "RMSNorm on every query and key, right before scoring"), section=s5)
    ep.add("Scores are dot products, and a dot product grows with length. So a key whose numbers have grown large "
           "gets extreme scores, whatever it means. During training, this makes the loss spike and wobble.",
           callout("warn", "The loud key", [
               "Scores are dot products, so a key with **large numbers** gets extreme scores, whatever its content.",
               "During training this makes the loss spike and wobble."]))
    ep.add("QK-Norm applies RMSNorm to every query and key, per head, right before scoring. Each then has length "
           "equal to the square root of the head size, so after the usual scaling no score can exceed that "
           "square root. No key can shout.",
           Still(lambda: V.slide_equation(r"|\hat{q}| = |\hat{k}| = \sqrt{hd}\quad\Rightarrow\quad "
                                          r"\left|\frac{\hat{q}\cdot\hat{k}}{\sqrt{hd}}\right| \leq \sqrt{hd}",
                                          "QK-Norm: RMSNorm on every query and key, per head, before scoring.",
                                          size=36)))
    loud = ", ".join(f"{W_PLAIN[r, 3]:.2f} in row {r}" for r in LOUD_ROWS)
    ep.add("Here are eight queries over six keys. Key three has been made twelve times louder. Look at its "
           f"column: it takes {loud}, and at most {QUIET_MAX:.2f} anywhere else.",
           FigureView(f36, spot=(0.183, 0.093, 0.226, 0.849)))
    ep.add("Its scores are pushed to the extremes, so each row is nearly all or nothing on key three. Its share "
           "is set by loudness, not by how well its content matches.", FigureView(f36, spot=(0.0, 0.0, 0.33, 1.0)))
    ep.add("After QK-Norm, the weights spread out and depend on direction, which means on content. The largest "
           f"weight is now {W_NORM.max():.2f}, and key three wins "
           f"{'no row at all' if KEY3_WINS_AFTER == 0 else f'{KEY3_WINS_AFTER} rows'}.",
           FigureView(f36, spot=(0.66, 0.0, 1.0, 1.0)))
    ep.add("The tests prove that QK-Norm stops a loud key from winning every match, and that every score stays "
           "within the square root of the head size.", test_slide(5))

    # ---- 3.6
    s6 = "3.6  GELU MLP → SwiGLU"
    ep.add("Part six. The GELU MLP becomes SwiGLU.",
           sec("Part 6", "GELU MLP → SwiGLU", "A gate computed from the token decides what passes"), section=s6)
    ep.add("GPT-2's MLP widens each token, bends every hidden number with one fixed curve, GELU, and narrows it "
           "back. SwiGLU computes two rows from the same token: a gate, passed through SiLU, and the usual up "
           "row. It multiplies them cell by cell, then narrows.",
           Still(lambda: V.slide_equation(eq_mlp, "⊙ means: multiply cell by cell.", size=28)))
    ep.add("SiLU is a smooth switch: x times the sigmoid of x. Large positive inputs pass almost unchanged, and "
           "large negative ones fall to nearly zero. So each token sets its own dimmer for every hidden feature.",
           FigureView(f37, spot=(0.66, 0.0, 1.0, 1.0)))
    ep.add("Let us run one token through it, with a hidden width of eight. First the up row: the features. Then "
           "the gate row, from the same token, pushed through SiLU to make the dimmers. Multiply cell by cell. "
           f"Finally, the down matrix narrows the eight gated features back to the token's {len(XG)} numbers.",
           Anim(anim_swiglu, fps=15))
    ep.add(f"Here are the guide's numbers. Look at feature {OPEN + 1}. Its gate input is {sp(PRE_GATE[OPEN], 1)}, "
           f"so the dimmer is wide open, and the feature value {sp(UP[OPEN], 1)} comes out amplified to "
           f"{sp(GATED[OPEN], 1)}.", FigureView(f37, cam=(0.0, 0.0, 0.54, 1.0), spot=(0.0, 0.0, 0.53, 0.6)))
    ep.add(f"Now features {SHUT[0] + 1} and {SHUT[1] + 1}. Their dimmers are almost exactly zero, so features of "
           f"{sp(UP[SHUT[0]], 1)} and {sp(UP[SHUT[1]], 1)} are switched off for this token. A different token "
           "computes a different gate, and switches different features off.",
           FigureView(f37, cam=(0.0, 0.0, 0.54, 1.0), spot=(0.13, 0.42, 0.39, 0.6)))
    ep.add("A third matrix would cost fifty percent more weights, so SwiGLU shrinks the hidden width from four d "
           "to eight thirds of d. Both MLPs then use eight d squared weights: for d of "
           f"{D:,}, about {P_GELU / 1e6:.0f} million.",
           Still(lambda: V.slide_equation(r"2\cdot d\cdot 4d \;=\; 8d^2 \;=\; 3\cdot d\cdot\frac{8d}{3}",
                                          f"For d = {D:,}: {P_GELU:,} weights either way.", size=40)))
    ep.add(f"Llama 3.1 8B actually picks a wider hidden size, {CFG.ffn_hidden:,}, which is "
           f"{CFG.ffn_hidden / D:.1f} times d, spending more on its MLP. The tests check the equal parameter count, "
           "and that the gate really can switch a feature off.", test_slide(6))

    # ---- 3.7
    s7 = "3.7  Dropping the biases"
    ep.add("Part seven. Dropping the biases.",
           sec("Part 7", "Dropping the biases", "Fewer numbers, no loss in quality"), section=s7)
    ep.add("GPT-2 adds a learned bias vector after nearly every matrix multiply. Modern models drop them all: "
           "fewer numbers to store and train, and no measurable loss in quality. For GPT-2 small, that is "
           f"{BIAS_SAVED:,} numbers in each MLP alone.",
           Still(lambda: V.slide_equation(r"2\cdot 768\cdot 3072\;\mathrm{weights}\;+\;(3072 + 768)\;"
                                          r"\mathrm{biases}",
                                          f"GPT-2 small, one MLP: dropping the biases saves {BIAS_SAVED:,} numbers.",
                                          size=36)))
    ep.add("A small saving, repeated in every layer, and free. A test checks it exactly.", test_slide(7))

    # ---- recap
    ep.add("Let us recap. Attention alone cannot see word order. GPT-2's learned table has a hard wall at its "
           "last row. RoPE rotates queries and keys inside every layer, so scores depend on relative distance. "
           "Llama 3.1 slows the slow pairs to reach longer texts, and NoPE layers skip positions.", callout("recap", "Recap", recap), section="Recap")
    ep.add("RMSNorm rescales without centring, and QK-Norm stops any key from dominating. SwiGLU lets each token "
           "gate its own features, at eight thirds width for equal parameters. And the biases are gone.",
           callout("recap", "Recap", recap))
    ep.add("These are better parts, but attention still has two big costs: it compares every pair of tokens, "
           "and its cache grows with every token. Next time we measure both, and see how FlashAttention computes "
           "exact attention tile by tile. See you there.",
           Still(lambda: V.card_section("Next: Episode 4", "Attention's two costs, and FlashAttention",
                                        "Compute that grows with every pair of tokens, and a cache that grows "
                                        "with every token"), full=True))
    return ep
