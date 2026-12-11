"""Episode 8 · Fixed-size memory: linear attention, DeltaNet, Mamba, hybrids (guide Chapter 8).

Every number below is computed from src/llm_arch (linear_attention, hybrid, budgets) with the same inputs the
chapter's own figures use, or quoted from the chapter text.
"""
from __future__ import annotations

import matplotlib
import numpy as np
from matplotlib.patches import FancyBboxPatch

from guide import ch_memory
from guide.draw import COL
from llm_arch import budgets
from llm_arch.hybrid import hybrid_layer_pattern, hybrid_memory_bytes
from llm_arch.linear_attention import (gated_deltanet_recurrent, gated_linear_attention_recurrent,
                                       kimi_delta_attention_recurrent, linear_attention_parallel,
                                       linear_attention_recurrent, mamba2_scan, state_bytes)
from tutor import visuals as V
from tutor.episode import Anim, Episode, FigureView, Still
from tutor.recorder import record

KEY, ORDER, CHAPTER = "08", 8, ch_memory.linear_family
WORDS = (1800, 2300)

INK, MUTED, NAVY, GOLD, ACCENT = V.INK, V.MUTED, V.NAVY, V.GOLD, V.ACCENT
TITLE = "Fixed-size memory: linear attention, DeltaNet, Mamba, hybrids"
CARD_TITLE = "Fixed-size memory"          # the full title wraps into the card's subtitle line (see report.md)
SUBTITLE = "Linear attention, DeltaNet, Mamba-2 and hybrids: one memory that never grows"
AGENDA = ["Drop the softmax: one fixed-size memory", "The catch: one summary gets muddy",
          "Three fixes: fade, overwrite, fade every row", "Mamba-2 is the same machine",
          "Hybrids: mostly linear, a few full-attention layers"]
CMAP = matplotlib.colormaps["RdBu_r"]
GB = 1e9

# ------------------------------------------------------------------ numbers (same inputs as the chapter)
# Episode 2's running example (Sam's Llama 3.1 8B), for the "last time" bridge and the hybrid animation.
CFG = budgets.LLAMA_3_1_8B
PER_TOK = budgets.kv_cache_bytes_per_token(CFG.n_layers, CFG.n_kv_heads, CFG.head_dim)
PER_TOK_KIB = PER_TOK / 1024
CHAT_GB = budgets.kv_cache_bytes(PER_TOK, budgets.LONG_CONTEXT) / GB

# 8.1: the chapter's seeded 4-token example (figure 8.2)
_g = np.random.default_rng(6)
Q4, K4, V4 = _g.normal(size=(4, 4)), _g.normal(size=(4, 4)), _g.normal(size=(4, 4))
STATES = [linear_attention_recurrent(Q4[:t], K4[:t], V4[:t])[1] for t in range(1, 5)]
OUT4, S4 = linear_attention_recurrent(Q4, K4, V4)
PAR_DIFF = float(np.abs(linear_attention_parallel(Q4, K4, V4) - OUT4).max())
VMAX = float(np.abs(S4).max())
_gs = np.random.default_rng(0)
SIZES = {n: linear_attention_recurrent(_gs.normal(size=(n, 6)), _gs.normal(size=(n, 6)), _gs.normal(size=(n, 5)))[1].shape
         for n in (5, 50, 500)}
assert len(set(SIZES.values())) == 1, "the state must not grow with the text"
STATE_SHAPE = next(iter(SIZES.values()))

# 8.2: two values under the same key (figure 8.3)
KK = np.array([1.0, 0.5, -0.3, 0.2])
KK = KK / np.linalg.norm(KK)
V1, V2 = np.array([1.0, -0.5, 0.8]), np.array([-0.6, 1.0, 0.3])
_Z2 = np.zeros((2, 4))
READ_V1 = KK @ linear_attention_recurrent(np.zeros((1, 4)), KK[None], V1[None])[1]
READ_LIN = KK @ linear_attention_recurrent(_Z2, np.stack([KK, KK]), np.stack([V1, V2]))[1]
READ_ERASE = KK @ gated_deltanet_recurrent(_Z2, np.stack([KK, KK]), np.stack([V1, 0 * V2]), np.ones(2), np.ones(2))[1]
READ_DEL = KK @ gated_deltanet_recurrent(_Z2, np.stack([KK, KK]), np.stack([V1, V2]), np.ones(2), np.ones(2))[1]

# 8.3: one write of 1.0 at token 0, then only fading (figure 8.4 uses a ** n)
FADE_T = 11


def _fade_curve(a: float) -> np.ndarray:
    k = np.zeros((FADE_T, 1))
    v = np.zeros((FADE_T, 1))
    k[0, 0] = v[0, 0] = 1.0
    out, _ = gated_linear_attention_recurrent(np.ones((FADE_T, 1)), k, v, np.full(FADE_T, a))
    return out[:, 0]


FADE = {a: _fade_curve(a) for a in (1.0, 0.6)}
LEFT_06_10 = FADE[0.6][10]
LEFT_098_60 = 0.98 ** 60

# 8.5: Kimi Delta Attention, the chapter's setup (figure 8.6): rows written at tokens 1-4, then only faded
KDA_RATES = np.array([1.0, 0.95, 0.8, 0.5])
_T_KDA = 14
_kseq = np.zeros((_T_KDA, 4))
_kseq[:4] = np.eye(4)
_vseq = np.zeros((_T_KDA, 3))
_vseq[:4] = 1.0
_beta = np.zeros(_T_KDA)
_beta[:4] = 1.0
_alpha = np.tile(KDA_RATES, (_T_KDA, 1))
_alpha[:4] = 1.0
KDA_NORMS = np.array([np.linalg.norm(kimi_delta_attention_recurrent(np.zeros((t, 4)), _kseq[:t], _vseq[:t], _alpha[:t],
                                                                    _beta[:t])[1], axis=1) for t in range(1, _T_KDA + 1)])
KDA_ROW3_LEFT = KDA_NORMS[7, 3] / KDA_NORMS[3, 3]      # row 3 four tokens after its write at token 4

# 8.6: Mamba-2 against gated linear attention, the chapter's seeded inputs
_gm = np.random.default_rng(8)
_x, _B, _C = _gm.normal(size=(10, 3)), _gm.normal(size=(10, 4)), _gm.normal(size=(10, 4))
_dt = _gm.uniform(0.05, 1.5, size=10)
MAMBA_DIFF = float(np.abs(mamba2_scan(_x, _B, _C, _dt, -1.0)[0] -
                          gated_linear_attention_recurrent(_C, _dt[:, None] * _B, _x, np.exp(_dt * -1.0))[0]).max())

# 8.7: hybrids, a 32-layer model with Sam's per-layer cache size (figure 8.8)
N_LAYERS = 32
PER_FULL = budgets.kv_cache_bytes_per_token(1, CFG.n_kv_heads, CFG.head_dim)
LIN_STATE = state_bytes(128, 128, n_heads=32)
LIN_MIB = LIN_STATE / 2 ** 20
CTX_MAX = 1_000_000
PATTERNS = {r: (hybrid_layer_pattern(N_LAYERS, r) if r else ["full"] * N_LAYERS) for r in (0, 3, 7)}
MEM_1M = {r: hybrid_memory_bytes(p, CTX_MAX, PER_FULL, LIN_STATE) / GB for r, p in PATTERNS.items()}
CUT_31 = 1 - MEM_1M[3] / MEM_1M[0]

# ------------------------------------------------------------------ spoken numbers
_DIG = "zero one two three four five six seven eight nine".split()


def spoken(x: float, nd: int | None = 1) -> str:
    """A decimal number the way it should be heard: -0.6 -> 'minus zero point six' (nd=None: shortest form)."""
    s = f"{round(float(x), 3):g}" if nd is None else f"{x:.{nd}f}"
    neg = s.startswith("-") and float(s) != 0
    whole, _, frac = s.lstrip("-").partition(".")
    out = _DIG[int(whole)] if int(whole) < 10 else whole
    if frac:
        out += " point " + " ".join(_DIG[int(c)] for c in frac)
    return ("minus " if neg else "") + out


def spoken_list(xs, nd: int | None = 1) -> str:
    xs = [spoken(x, nd) for x in xs]
    return ", ".join(xs[:-1]) + " and " + xs[-1]


def spoken_tiny(x: float) -> str:
    mant, exp = f"{x:.0e}".split("e")
    return f"{_DIG[int(mant)]} times ten to the minus {abs(int(exp))}"


def _fmt_vec(xs) -> str:
    return "(" + ", ".join(f"{x:.2f}".replace("-", "−") for x in xs) + ")"


# ------------------------------------------------------------------ animation helpers
def _cell(ax, x, y, w, h, val=None, vmax=VMAX, fs=20, ec="#b6bdc9", lw=1.2, fc=None, fmt="{:.2f}"):
    """One rounded cell, bottom-left at (x, y), coloured by its value (red positive, blue negative)."""
    if fc is None:
        fc = "#ffffff" if val is None else CMAP(0.5 + 0.5 * float(np.clip(val / vmax, -1, 1)) * 0.85)
    ax.add_patch(FancyBboxPatch((x + 0.04, y + 0.04), w - 0.08, h - 0.08, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=fc, ec=ec, lw=lw))
    if val is not None:
        strong = abs(val) / vmax > 0.55
        ax.text(x + w / 2, y + h / 2, fmt.format(val).replace("-", "−"), ha="center", va="center", fontsize=fs,
                color="white" if strong else INK)


def _grid(ax, M, x0, ytop, w=1.1, h=0.72, show=None, hi=None, **kw):
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            on = show is None or show(i, j)
            lit = hi is not None and hi(i, j)
            _cell(ax, x0 + j * w, ytop - (i + 1) * h, w, h, M[i, j] if on else None,
                  ec=GOLD if lit else "#b6bdc9", lw=3 if lit else 1.2, **kw)


def anim_writes(s: V.Slide, p: float):
    """Figure 8.2's numbers: four tokens each add one outer product to the same 4 x 4 memory."""
    ax = s.canvas(0.3, 0.3, 17.2, 8.3, (0, 17.2), (0, 8.3))
    stage = min(p * 4, 3.999)
    t = int(stage)
    q = stage - t if p < 1 else 1.0
    outer = np.outer(K4[t], V4[t])
    w, h, top = 1.1, 0.92, 6.15
    ax.text(0.3, 7.75, f"token {t + 1}:  S ← S + k{t + 1}·v{t + 1}ᵀ", fontsize=28, color=NAVY, fontweight="bold")
    lit_kv = q < 0.6
    for j in range(4):
        _cell(ax, 2.0 + j * w, 6.4, w, 0.72, V4[t, j], ec=GOLD if lit_kv else "#b6bdc9", lw=3 if lit_kv else 1.2)
    ax.text(2.0 + 4 * w + 0.15, 6.76, f"v{t + 1}", fontsize=24, color=COL["out"], fontweight="bold", va="center")
    for i in range(4):
        _cell(ax, 0.6, top - (i + 1) * h, w, h, K4[t, i], ec=GOLD if lit_kv else "#b6bdc9", lw=3 if lit_kv else 1.2)
    ax.text(0.6 + w / 2, 1.95, f"k{t + 1}", fontsize=24, color=COL["attn"], fontweight="bold", ha="center")
    rows = 0 if q < 0.12 else min(int((q - 0.12) / 0.4 * 4) + 1, 4)
    _grid(ax, outer, 2.0, top, h=h, show=lambda i, j: i < rows)
    ax.text(2.0 + 2 * w, 1.95, f"k{t + 1}·v{t + 1}ᵀ (what token {t + 1} adds)", fontsize=20, color=MUTED, ha="center")
    ax.text(7.05, top - 2 * h, "+", fontsize=46, color=INK, ha="center", va="center", fontweight="bold")
    written = q >= 0.6
    cur = STATES[t] if written else (STATES[t - 1] if t else np.zeros((4, 4)))
    _grid(ax, cur, 8.0, top, h=h, hi=(lambda i, j: True) if written else None)
    ax.text(8.0 + 2 * w, 6.6, "memory S", fontsize=24, color=COL["kv"], fontweight="bold", ha="center")
    n_seen = t + 1 if written else t
    ax.text(8.0 + 2 * w, 1.95, f"S after token {n_seen}" if n_seen else "S starts empty", fontsize=20, color=MUTED,
            ha="center")
    ax.text(13.3, 5.0, f"tokens read: {n_seen}", fontsize=28, color=INK, fontweight="bold")
    ax.text(13.3, 4.2, "S is still 4 × 4", fontsize=24, color=COL["kv"])
    ax.text(13.3, 3.6, "16 numbers, always", fontsize=22, color=MUTED)
    ax.text(0.3, 0.75, "Nothing is appended: the same 16 numbers are updated.", fontsize=22, color=MUTED,
            style="italic")


def anim_read(s: V.Slide, p: float):
    """Reading is one product: token 4's query weighs the rows of S, o = q · S."""
    ax = s.canvas(0.3, 0.3, 17.2, 8.3, (0, 17.2), (0, 8.3))
    q, o = Q4[3], OUT4[3]
    assert np.allclose(o, q @ S4)
    w, h = 1.1, 0.72
    col = -1 if p < 0.2 else min(int((p - 0.2) / 0.7 * 4), 3)
    done = 4 if p >= 0.9 else max(col, 0) + (1 if col >= 0 and (p - 0.2) / 0.7 * 4 - col > 0.6 else 0)
    ax.text(0.3, 7.75, "Reading:  o = q · S   (with token 4's query)", fontsize=28, color=NAVY, fontweight="bold")
    ax.text(2.2 + w / 2, 6.95, "q₄", fontsize=26, color=COL["attn"], fontweight="bold", ha="center")
    for i in range(4):
        _cell(ax, 2.2, 6.6 - (i + 1) * h, w, h, q[i], ec=COL["attn"], lw=2)
    ax.text(3.65, 6.6 - 2 * h, "×", fontsize=34, color=INK, ha="center", va="center")
    _grid(ax, S4, 4.0, 6.6, hi=(lambda i, j: j == col) if 0 <= col < 4 and p < 0.9 else None)
    ax.text(4.0 + 2 * w, 6.95, "memory S", fontsize=24, color=COL["kv"], fontweight="bold", ha="center")
    ax.text(3.55, 2.18 + h / 2, "o =", fontsize=26, color=INK, ha="center", va="center", fontweight="bold")
    for j in range(4):
        _cell(ax, 4.0 + j * w, 2.18, w, h, o[j] if j < done else None, vmax=np.abs(o).max(),
              ec=GOLD if j == col and p < 0.9 else COL["out"], lw=2.5)
    ax.text(9.8, 6.0, "o = q · S", fontsize=40, color=INK, fontweight="bold")
    ax.text(9.8, 5.1, "q weighs every row of S,", fontsize=22, color=MUTED)
    ax.text(9.8, 4.55, "and the weighted rows add up.", fontsize=22, color=MUTED)
    if 0 <= col < 4:
        terms = [f"({q[i]:.2f})({S4[i, col]:.2f})".replace("-", "−") for i in range(4)]
        ax.text(9.8, 3.4, f"o{col + 1} = {terms[0]} + {terms[1]}", fontsize=20, color=INK)
        ax.text(9.8, 2.8, f"      + {terms[2]} + {terms[3]}", fontsize=20, color=INK)
        if col < done:
            ax.text(9.8, 2.1, f"      = {o[col]:.2f}".replace("-", "−"), fontsize=24, color=COL["out"],
                    fontweight="bold")
    ax.text(0.3, 0.9, "One small product per token, however long the text is.", fontsize=22, color=MUTED,
            style="italic")


def anim_add_vs_replace(s: V.Slide, p: float):
    """Figure 8.3 as a process: write v1, then v2 under the same key; add blurs, the delta rule replaces."""
    xs = np.arange(3)
    if p < 0.3:
        f = p / 0.3
        left = right = READ_V1 * f
        head = "1. write v₁ under the key k"
    elif p < 0.42:
        left = right = READ_V1
        head = "1. both memories read back v₁"
    elif p < 0.78:
        f = min((p - 0.42) / 0.3, 1)
        left = READ_V1 + (READ_LIN - READ_V1) * f
        right = READ_V1 + (READ_ERASE - READ_V1) * min(f * 2, 1) if f < 0.5 else \
            READ_ERASE + (READ_DEL - READ_ERASE) * (f * 2 - 1)
        head = "2. write v₂ under the same key"
    else:
        left, right = READ_LIN, READ_DEL
        head = "3. read the key back"
    s.text(0.6, 0.55, head, size=28, style="bold", color=NAVY)
    s.text(17.3, 0.55, "grey = v₁    purple = v₂    colour = what k reads back", size=20, color=MUTED, ha="right")
    panels = ((0.9, "plain linear attention: add", left, COL["warn"], READ_LIN, "blur: v₁ + v₂"),
              (9.9, "delta rule (β = 1): replace", right, COL["out"], READ_DEL, "exactly v₂"))
    for x0, title, vals, c, final, verdict in panels:
        s.text(x0, 1.35, title, size=26, style="bold", color=c)
        ax = V.style_axes(s.axes(x0, 1.75, 7.2, 5.3), 17)
        ax.bar(xs - 0.27, V1, 0.25, color=COL["grey"])
        if p >= 0.42:
            ax.bar(xs, V2, 0.25, color=COL["attn"])
        ax.bar(xs + 0.27, vals, 0.25, color=c)
        ax.axhline(0, color="#888", lw=1)
        ax.set_ylim(-0.85, 1.35)
        ax.set_xticks(xs, ["dim 1", "dim 2", "dim 3"], fontsize=18)
        if p >= 0.78:
            s.text(x0, 7.95, f"{verdict} = {_fmt_vec(final)}", size=24, style="bold", color=c)
        if x0 > 5 and 0.42 <= p < 0.6:
            s.text(x0, 7.95, "erase what k held ...", size=24, style="italic", color=COL["warn"])
        if x0 > 5 and 0.6 <= p < 0.78:
            s.text(x0, 7.95, "... then write v₂", size=24, style="italic", color=COL["out"])


def anim_fade(s: V.Slide, p: float):
    """One write of 1.0, then the gate is applied at every step: a = 1 keeps it, a = 0.6 lets it fade."""
    n = min(int(p * FADE_T), FADE_T - 1)
    s.text(0.6, 0.55, "one write of 1.0 at token 0, then only the gate is applied", size=26, style="bold",
           color=NAVY)
    rows = ((1.0, 1.25, COL["grey"], "gate = 1 (plain linear attention): nothing fades"),
            (0.6, 5.05, COL["warn"], "gate = 0.6: the write shrinks at every step"))
    for a, y, c, label in rows:
        vals = FADE[a]
        s.text(1.2, y, label, size=24, style="bold", color=c)
        ax = V.style_axes(s.axes(1.2, y + 0.3, 10.4, 2.75), 16)
        ax.bar(np.arange(n + 1), vals[:n + 1], color=c, width=0.65)
        ax.set_xlim(-0.6, FADE_T - 0.4)
        ax.set_ylim(0, 1.2)
        ax.set_xticks(range(FADE_T))
        ax.set_yticks([0, 0.5, 1.0])
        ax.text(n, vals[n] + 0.04, f"{vals[n]:.3f}" if vals[n] < 0.1 else f"{vals[n]:.2f}", ha="center",
                va="bottom", fontsize=17, color=INK)
        s.text(12.6, y + 1.35, f"{vals[n]:.3f}" if vals[n] < 0.1 else f"{vals[n]:.2f}", size=48, style="bold",
               color=c)
        s.text(12.6, y + 2.1, "of the write is left", size=22, color=MUTED)
    s.text(12.6, 4.35, f"tokens later: {n}", size=26, style="bold", color=INK)


def anim_hybrid_cache(s: V.Slide, p: float):
    """Per-layer memory of one conversation: full layers grow with the tokens, linear layers stay flat."""
    T = int(round(CTX_MAX * p))
    top = PER_FULL * CTX_MAX / GB * 1.08
    s.text(0.6, 0.55, f"one conversation, {T:,} tokens, {N_LAYERS} layers", size=26, style="bold", color=NAVY)
    panels = ((0, 1.25, "all full attention: every layer keeps keys and values"),
              (3, 5.0, "3 linear : 1 full (Kimi Linear, Qwen3-Next)"))
    totals = {}
    for r, y, label in panels:
        pat = PATTERNS[r]
        s.text(1.0, y, label, size=24, style="bold", color=INK)
        ax = V.style_axes(s.axes(1.0, y + 0.3, 10.6, 2.85), 15)
        heights = [PER_FULL * T / GB if kind == "full" else max(LIN_STATE / GB, top * 0.018) for kind in pat]
        colors = [COL["attn"] if kind == "full" else COL["kv"] for kind in pat]
        ax.bar(range(1, N_LAYERS + 1), heights, color=colors, width=0.75)
        ax.set_ylim(0, top)
        ax.set_xlim(0.3, N_LAYERS + 0.7)
        ax.set_xticks([])
        ax.set_ylabel("GB per layer", fontsize=15, color=MUTED)
        totals[r] = hybrid_memory_bytes(pat, T, PER_FULL, LIN_STATE) / GB
        s.text(12.4, y + 1.5, f"{totals[r]:.1f} GB", size=44, style="bold",
               color=COL["warn"] if r == 0 else COL["attn"])
        s.text(12.4, y + 2.2, "in total", size=22, color=MUTED)
    if totals[0] > 0 and totals[3] < totals[0]:
        s.text(12.4, 7.95, f"{1 - totals[3] / totals[0]:.0%} less memory", size=30, style="bold", color=COL["kv"])
    s.text(12.4, 8.6, f"green: {LIN_MIB:.0f} MiB each, at any length", size=20, color=COL["kv"])


# ------------------------------------------------------------------ the episode
def build() -> Episode:
    doc = record(CHAPTER)
    f_reg, f_st, f_blur, f_fade, f_delta, f_kda, f_hyb, f_mem = (doc.figure_by_tag(f"8.{i}") for i in range(1, 9))
    tables = doc.of_kind("table")
    eqs = [b["tex"] for b in doc.of_kind("equation")]
    sub_t = lambda cell: cell.replace("_t", "ₜ")  # noqa: E731
    map_rows = [[sub_t(c) for c in r] for r in tables[0]["rows"]]
    family_rows = [[sub_t(c) for c in r] for r in tables[1]["rows"]]

    ep = Episode("8", TITLE, speech=[
        (r"\bDeltaNet\b", "delta net"), (r"\bGLA\b", "G L A"), (r"\bKDA\b", "K D A"), (r"\bMamba-2\b", "Mamba two"),
        (r"\bMLA\b", "M L A"), (r"\bKV\b", "K V"), (r"\bMiB\b", "mebibytes"), (r"\bK3\b", "K three"),
        (r"\bM1\b", "M one"), (r"\bM2\b", "M two"), (r"\bQwen3-Next\b", "Qwen three next"), (r"\bV4\b", "V four"),
        (r"\bGPUs\b", "G P Us"), (r"\bDSA\b", "D S A"), (r"β", "beta"), (r"Δ", "delta "),
        (r"\btimes A\b", "times ay"), (r"\bA is negative\b", "ay is negative"),
    ])
    card = lambda active=None: Still(lambda: V.card_episode("8", CARD_TITLE, SUBTITLE, AGENDA, active),  # noqa: E731
                                     full=True)
    sec = lambda k, t, line: Still(lambda: V.card_section(k, t, line), full=True)  # noqa: E731

    ep.add("Welcome to episode eight. Every method so far still keeps a cache that grows with the text, or throws "
           "old tokens away. Today we replace the growing cache with one memory matrix of fixed size, updated as each "
           "token arrives. The whole family of methods in this episode differs only in how that one matrix is "
           "updated.", card())
    ep.add("Here is the plan. First, we drop the softmax and a fixed-size memory appears. Second, the catch: one "
           "summary gets muddy. Third, three fixes: fade, overwrite, and fade every row at its own speed. Fourth, "
           "Mamba-2 is the same machine. And fifth, hybrids, which mix both kinds of layers.", card(0))
    ep.add("First, a quick look back at three ideas we need. From episode zero: attention scores are dot products, "
           "and softmax turns them into shares. From episode two: Sam's KV cache keeps one key and one value per "
           f"token, per layer. That is {PER_TOK_KIB:.0f} kibibytes per token, so one long conversation costs about "
           f"{CHAT_GB:.0f} gigabytes. And from episode seven: sliding windows cap that cache by forgetting old "
           "tokens, with a few full layers mixed in.",
           Still(lambda: V.slide_callout("recap", "Last time", [
               "**Episode 0:** attention scores are dot products; softmax turns them into shares.",
               f"**Episode 2:** Sam's KV cache: **{PER_TOK_KIB:.0f} KiB per token**, about **{CHAT_GB:.0f} GB** per "
               "long conversation.",
               "**Episode 7:** sliding windows forget old tokens; a few full layers are mixed in.",
               "**Today:** no growing cache at all. One memory of fixed size."])))

    # ---- 8.1
    s1 = "8.1  Drop the softmax and the order of multiplication can change"
    ep.add("Part one. Drop the softmax, and the order of multiplication can change.",
           sec("Part 1", "Drop the softmax and the order of multiplication can change",
               "One small summary instead of a growing cache"), section=s1)
    ep.add("Softmax attention scores the queries against the keys, applies the softmax, and then multiplies by the "
           "values. The softmax sits in the middle, so the full T by T score matrix has to be built first, and it "
           "grows with the square of the text length.",
           Still(lambda: V.slide_equation(r"\mathrm{softmax}(QK^{\top})\,V",
                                          "The softmax sits between Q·Kᵀ and V, so the T × T scores must be formed "
                                          "first.", size=48)))
    ep.add("Now remove the softmax, and use the plain dot products as weights. Then we can move the brackets: Q times "
           "K transposed, then times V, equals Q times the product of K transposed and V. For one token, the output "
           "is its query times a running sum S of each key times its value.",
           Still(lambda: V.slide_equation(eqs[0], "Each token's output is its query times one running summary S.",
                                          size=30)))
    ep.add("Here are both groupings side by side. On the left, softmax attention. The orange block in the middle is "
           "the T by T score matrix, and it grows with T squared.", FigureView(f_reg, spot=(0.0, 0.0, 0.42, 1.0)))
    ep.add("On the right, linear attention. K transposed times V is formed first, and it is a small d by d matrix. "
           "Its size depends only on the head size, never on the text. However long the conversation gets, this "
           "summary stays the same size.", FigureView(f_reg, spot=(0.57, 0.0, 1.0, 1.0)))
    ep.add("Picture it like this. The KV cache keeps every page of the book we have read, so it keeps getting "
           "thicker. Linear attention keeps one summary sheet instead, and adds a little to it after every page. The "
           "sheet never grows, but everything has to fit on it.",
           Still(lambda: V.slide_callout("analogy", "Picture it", [
               "The **KV cache** keeps every page of the book: it keeps getting thicker.",
               "**Linear attention** keeps one summary sheet and adds to it after every page. The sheet never grows, "
               "but everything has to fit on it."])))
    forms = ["**Parallel form (training):** form the T × T matrix of plain dot products, zero out the future, "
             "multiply by V. Fast on GPUs when the whole text is known.",
             "**Recurrent form (serving):** keep S. For each new token, add its outer product k·vᵀ, then read "
             "o = q·S. Memory: one key-size × value-size matrix per head, forever."]
    ep.add("The same computation has two forms, and both are used. In training, the whole text is known, so we use "
           "the parallel form: build the T by T matrix of plain dot products, zero out the future, and multiply by "
           "V. GPUs are fast at exactly that.",
           Still(lambda: V.slide_list("Two forms of the same computation", forms, "bullets", active=0)))
    ep.add("When serving, tokens arrive one at a time, so we use the recurrent form. For each new token, add the "
           "outer product of its key and its value to S, then read the output as the query times S. One small "
           "matrix per head, forever.",
           Still(lambda: V.slide_list("Two forms of the same computation", forms, "bullets", active=1)))
    ep.add("Let us run the recurrent form with real numbers from the project's code: four tokens, with four numbers "
           "in each key and value. The top row shows what each token adds: the outer product of its key and its "
           "value, a four by four grid.", FigureView(f_st, spot=(0.0, 0.0, 1.0, 0.41)))
    ep.add("Now watch the memory fill. Token one writes its key times its value, and S becomes exactly that grid. "
           "Token two adds its own grid on top, cell by cell. Then token three, and then token four. Nothing is ever "
           "appended. The same sixteen numbers just keep being updated.", Anim(anim_writes, fps=15))
    ep.add("That is the bottom row of the guide's figure. Four tokens in, and the memory is still four by four. "
           "After a million tokens, it would still be four by four. It is updated, never extended.",
           FigureView(f_st, spot=(0.0, 0.44, 1.0, 1.0)))
    ep.add("Reading is a single product. Token four's query weighs each row of S, and the weighted rows add up to "
           "the output, one number per column. There is no looking back over earlier tokens at all. The whole past "
           "lives inside S.", Anim(anim_read, fps=15))
    ep.add("Does this shortcut give the same answer as the parallel form? On this example, the two forms differ by "
           f"at most {spoken_tiny(PAR_DIFF)}, pure rounding noise. Another test feeds in five, fifty and five hundred "
           "tokens, and the memory keeps the same size every time.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               f"`test_parallel_and_recurrent_linear_attention_are_identical`: max difference {PAR_DIFF:.0e}.",
               f"`test_state_size_does_not_grow_with_text_length`: {', '.join(str(n) for n in SIZES)} tokens, "
               f"S stays {STATE_SHAPE[0]} × {STATE_SHAPE[1]}."])))

    # ---- 8.2
    s2 = "8.2  The catch: one summary gets muddy"
    ep.add("Part two. The catch: one summary gets muddy.",
           sec("Part 2", "The catch: one summary gets muddy", "Plain linear attention can only add"), section=s2)
    ep.add("Plain linear attention only ever adds. Store a value, v one, under some key. Later, store v two under "
           "the same key. Reading that key now returns v one plus v two: a blur of both. Page one of the book is "
           "still in there, but mixed with everything written since.",
           Still(lambda: V.slide_statement("Plain linear attention only ever **adds**",
                                           "Write v₁ under a key, then v₂ under the same key: reading the key returns "
                                           "v₁ + v₂.")))
    ep.add("Here is that experiment, run on two memories. Both first store v one under a key, and read it back "
           "perfectly. Then we write v two under the same key. On the left, plain addition piles it on top, and we "
           "read back a mixture of both. On the right, the delta rule first erases what the key held, then writes "
           "v two, and reads back exactly the new value.", Anim(anim_add_vs_replace, fps=15))
    ep.add(f"The guide's figure has the numbers. v one is {spoken_list(V1, None)}. v two is {spoken_list(V2, None)}. "
           f"Plain linear attention reads back {spoken_list(READ_LIN, None)}, the orange bars. That is simply the sum, and it matches "
           "neither value.", FigureView(f_blur, cam=(0.0, 0.0, 0.47, 1.0)))
    ep.add("With the delta rule, at a write strength beta of one, the green bars land exactly on v two. The old "
           "value is gone, replaced by the new one.", FigureView(f_blur, cam=(0.54, 0.0, 1.0, 1.0)))
    ep.add("The rest of this episode is about managing that one summary better. Fade old content with a gate, "
           "overwrite instead of adding, or do both. And a test pins the problem down: plain linear attention "
           "cannot overwrite, it can only add.",
           Still(lambda: V.slide_callout("idea", "Three ways to manage one summary", [
               "**Fade** old content with a gate.", "**Overwrite** instead of adding: the delta rule.",
               "**Both** at once.", "Test: `test_plain_linear_attention_cannot_overwrite_only_add`"])))

    # ---- 8.3
    s3 = "8.3  Fix 1: fade old memory with a gate (Gated linear attention, Mamba-2)"
    ep.add("Part three. Fix one: fade old memory with a gate.",
           sec("Part 3 · Fix 1", "Fade old memory with a gate", "Gated linear attention and Mamba-2"), section=s3)
    ep.add("The first fix is simple. Before each write, multiply the whole memory by a gate value between zero and "
           "one. Old content fades a little at every step, so recent tokens dominate the summary. This is gated "
           "linear attention, often called GLA.",
           Still(lambda: V.slide_equation(eqs[1], "Multiply the memory by a gate aₜ between 0 and 1 before each "
                                                  "write.", size=48)))
    ep.add("The gate can be computed from the token itself. A full stop might choose a small gate, which means start "
           "fresh. A word in the middle of a sentence might choose a gate near one, which means keep going.",
           Still(lambda: V.slide_callout("idea", "The token chooses its gate", [
               "A full stop might pick a **small** gate: start fresh.",
               "A word mid-sentence might pick a gate **near 1**: keep going."])))
    ep.add("Watch one write fade. A token writes a value of one, and then only the gate is applied. With a gate of "
           "one, nothing fades: that is plain linear attention. With a gate of zero point six, the value shrinks at every step, and after ten tokens only "
           f"{spoken(LEFT_06_10 * 100)} percent is left.", Anim(anim_fade, fps=15))
    ep.add("Here is the guide's figure, with two more gates in between. Each curve shows how much of token one's "
           "write survives. The grey line at the top is a gate of one, flat forever.",
           FigureView(f_fade))
    ep.add("The orange curve is the gate of zero point six. It drops like a stone: a very short memory.",
           FigureView(f_fade, spot=(0.09, 0.10, 0.30, 0.80)))
    ep.add("Gates close to one give long memories. With zero point nine eight, about "
           f"{LEFT_098_60 * 100:.0f} percent of the write is still there sixty tokens later. The model learns its "
           "gates, so it decides how fast to forget.", FigureView(f_fade, spot=(0.80, 0.45, 0.98, 0.68)))
    ep.add("One extreme is worth a test. A gate of zero wipes the memory completely, so the layer forgets "
           "everything before the current token. The project's tests check exactly that.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_gate_alpha_zero_forgets_everything_before`: a = 0 wipes the memory."])))

    # ---- 8.4
    s4 = "8.4  Fix 2: overwrite with the delta rule (Gated DeltaNet)"
    ep.add("Part four. Fix two: overwrite with the delta rule.",
           sec("Part 4 · Fix 2", "Overwrite with the delta rule", "Gated DeltaNet: erase what the key held, then write"),
           section=s4)
    ep.add("The delta rule treats the memory like a key value store. Before writing a value under a key, it reads "
           "what is currently stored under that key, and erases a fraction beta of it. Then it writes beta of the "
           "new value. Combined with the fading gate, this is Gated DeltaNet, used by Qwen3-Next and Qwen 3.5.",
           Still(lambda: V.slide_equation(eqs[2], "Fade by aₜ, erase a fraction βₜ of what kₜ held, then write βₜ "
                                                  "of the new value.", size=40)))
    ep.add("One step has four moves: fade, erase, write and read. Start with the memory, which has a fixed size. "
           "Move one is the fade we already know: multiply S by the gate.",
           FigureView(f_delta, cam=(0.0, 0.0, 0.382, 1.0)))
    ep.add("The erase step is the new part. The key reads what it currently holds, that is k transposed times S, and "
           "subtracts beta times that from the memory. Because keys are normalised to length one, this read gives "
           "back exactly what the key stored.", FigureView(f_delta, cam=(0.39, 0.0, 0.61, 1.0)))
    ep.add("Then the write adds beta times the outer product of the key and the new value. Beta is the write "
           "strength, between zero and one. At one, the old value is fully replaced. And the read is the same as "
           "before: the query times S.", FigureView(f_delta, cam=(0.617, 0.0, 1.0, 1.0)))
    ep.add("Here is the nicest part. The erase step only touches what is stored along this key. Memories stored "
           "under other keys, at right angles to it, are left alone. Think of a whiteboard where each key has its "
           "own patch: you wipe and rewrite one patch without smudging the others.",
           Still(lambda: V.slide_callout("analogy", "A whiteboard with patches", [
               "Each key has its own **patch** of the memory.",
               "The delta rule wipes and rewrites one patch without smudging the others: keys at right angles are "
               "untouched.",
               "Tests: `test_delta_rule_keeps_other_orthogonal_memories`, `test_delta_rule_overwrites_the_old_value`"
           ])))

    # ---- 8.5
    s5 = "8.5  Fix 3: a separate fade for every row (Kimi Delta Attention)"
    ep.add("Part five. Fix three: a separate fade for every row.",
           sec("Part 5 · Fix 3", "A separate fade for every row", "Kimi Delta Attention"), section=s5)
    ep.add("Gated DeltaNet fades the whole memory by one number. Kimi Delta Attention, used in Kimi Linear and Kimi "
           "K3, uses a vector of fades instead, one for each row of the memory. So a useful row can stay sharp, "
           "while a stale one fades fast.",
           Still(lambda: V.slide_equation(eqs[3], "diag(aₜ): every row of S (every key channel) gets its own fade.",
                                          size=38)))
    ep.add("Here the project's code runs it on a tiny example. Four rows are written at tokens one to four. After "
           "that, nothing new is written; the rows are only faded. Each row has its own fade: "
           f"{spoken_list(KDA_RATES, None)}. "
           "Darker green means a bigger row.", FigureView(f_kda, cam=(0.0, 0.17, 0.53, 0.82)))
    ep.add("The same story as curves. Row zero, with a fade of one, never changes. Row one fades slowly. Row three, "
           "with a fade of one half, keeps only "
           f"{KDA_ROW3_LEFT * 100:.0f} percent of its size four tokens after it was written. Each row keeps its own "
           "forgetting speed.", FigureView(f_kda, cam=(0.6, 0.0, 1.0, 1.0)))
    ep.add("And a test ties it together: give every row the same fade, and Kimi Delta Attention reproduces Gated "
           "DeltaNet exactly.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_kimi_delta_with_equal_channel_decay_is_gated_deltanet`: the same fade on every row reproduces "
               "Gated DeltaNet exactly.", "`test_kimi_delta_fades_each_row_at_its_own_speed`"])))

    # ---- 8.6
    s6 = "8.6  Mamba-2 is the same machine"
    ep.add("Part six. Mamba-2 is the same machine.",
           sec("Part 6", "Mamba-2 is the same machine", "A state space model in linear-attention clothes"), section=s6)
    ep.add("Mamba-2 comes from a different tradition, state space models, but its update is gated linear attention "
           "in disguise. The state h is faded by e to the power delta t times A, then the input is written in. Each "
           "token chooses its own step size, delta t, and A is negative, so the state always decays.",
           Still(lambda: V.slide_equation(eqs[4], "Each token picks its own step size Δtₜ; A < 0, so the state "
                                                  "decays.", size=34)))
    ep.add("Line the names up, and they match one to one. C, how the state is read, is the query. Delta t times B, "
           "where the input is written, is the key. The input x, what gets written, is the value. And e to the "
           "delta t times A, how much old state survives, is the fade gate.",
           Still(lambda: V.slide_table(tables[0]["header"], map_rows, widths=[1.6, 2.6, 2.0], size=26)))
    same = "exactly the same" if MAMBA_DIFF == 0 else f"the same, up to {spoken_tiny(MAMBA_DIFF)}"
    ep.add(f"Run both on the same random inputs, and the outputs are {same}. The interesting part is selectivity. A "
           "big step makes the fade small, so the past is forgotten, and the write large, so this input is taken "
           "seriously. A tiny step keeps the state and ignores the input.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_mamba2_is_gated_linear_attention`: max difference "
               f"{'exactly 0' if MAMBA_DIFF == 0 else f'{MAMBA_DIFF:.0e}'}.",
               "**Big Δt**: exp(Δt·A) is small (forget the past) and the write is large (take this input seriously).",
               "**Tiny Δt**: keep the state, ignore the input.",
               "`test_mamba_needs_a_decaying_state`: A must be negative."])))
    ep.add("Here is the whole family on one slide. Linear attention only adds. Gated linear attention and Mamba-2 "
           "fade, as in Nemotron 3 Ultra. Gated DeltaNet overwrites and fades, as in the Qwen models. And Kimi Delta "
           "Attention fades each row on its own.",
           Still(lambda: V.slide_table(tables[1]["header"], family_rows, widths=[1.6, 2.4, 1.5, 1.6], size=23)))

    # ---- 8.7
    s7 = "8.7  Hybrids: mostly linear, a few full-attention layers"
    ep.add("Part seven. Hybrids: mostly linear layers, plus a few full-attention layers.",
           sec("Part 7", "Hybrids: mostly linear, a few full-attention layers",
               "Fixed memory most of the time, an exact lookup every few layers"), section=s7)
    ep.add("Pure linear attention blurs details, and pure full attention pays an ever growing cache. Teams found a "
           "mix beats both: most layers use a fixed-size memory, and every few layers, a full-attention layer can "
           "look anything up exactly.",
           Still(lambda: V.slide_statement("Most layers: **fixed-size memory**. Every few layers: **full attention**.",
                                           "Pure linear blurs details; pure full attention pays an ever-growing "
                                           "cache.")))
    ep.add("Here are the recipes. Green squares are fixed-size layers, purple ones are full attention, for the first "
           "sixteen layers. Kimi Linear and Kimi K3 use three Kimi Delta Attention layers for every MLA layer. "
           "Qwen3-Next and Qwen 3.5 use three Gated DeltaNet layers for every full one.",
           FigureView(f_hyb, spot=(0.0, 0.0, 1.0, 0.23)))
    ep.add("Nemotron 3 Ultra uses 48 Mamba-2 layers plus 12 attention layers, four to one. And MiniMax M1 went "
           "further, with seven linear layers for every full one.", FigureView(f_hyb, spot=(0.0, 0.25, 1.0, 0.47)))
    ep.add("Then a plot twist. MiniMax M2 went back to full attention in all 62 layers. The reasons given were "
           "weaker multi-hop reasoning, sensitivity to numerical precision, and immature tooling. So a hybrid is a "
           "trade, not a free lunch.", FigureView(f_hyb, spot=(0.0, 0.50, 1.0, 0.60)))
    ep.add(f"Now, what does a hybrid do to memory? Take a {N_LAYERS} layer model, with Sam's per-layer cache size for "
           "every full layer. Each bar is one layer's memory for one conversation. As the conversation grows, every "
           f"full layer climbs, while the linear layers stay flat at {LIN_MIB:.0f} mebibyte each. With three to one, "
           "only a quarter of the bars grow.",
           Anim(anim_hybrid_cache, fps=15, eased=True))
    ep.add(f"The guide's figure plots the totals. At a million tokens, all full attention needs about "
           f"{MEM_1M[0]:.0f} gigabytes per conversation. Three to one needs about {MEM_1M[3]:.0f}, and seven to one "
           f"about {MEM_1M[7]:.0f}. That is a cut of about {CUT_31 * 100:.0f} percent for three to one, and the "
           "tests confirm it.", FigureView(f_mem, spot=(0.86, 0.08, 0.99, 0.80)))
    ep.add("These savings show up in real models. According to the published claims, Kimi Linear and Kimi K3 get up "
           "to 75 percent less KV cache, and up to six times faster decoding at long context.",
           Still(lambda: V.slide_callout("idea", "In real models (as reported)", [
               "Kimi Linear / Kimi K3: up to **75 % less KV cache** and up to **6× faster decoding** at long context.",
               "Test: `test_three_to_one_hybrid_cuts_long_context_memory_by_about_75_percent`",
               "Test: `test_linear_layers_cost_the_same_at_any_length`"], size=24)))

    # ---- recap
    ep.add("Let us recap. Drop the softmax, and attention becomes one fixed-size memory: each token adds the outer "
           "product of its key and value, and reading is one product with the query. Adding alone gets muddy, so "
           "gates fade, the delta rule overwrites, and Kimi Delta Attention fades each row on its own. Mamba-2 is "
           "the same machine under different names. And hybrids cut long-context memory by about three quarters.",
           Still(lambda: V.slide_callout("recap", "Recap", [
               "No softmax: one fixed-size memory S. Write: S += k·vᵀ. Read: o = q·S.",
               "Adding alone gets muddy. **Gate**: fade. **Delta rule**: overwrite. **Kimi Delta**: fade per row.",
               "Mamba-2 is gated linear attention under different names.",
               f"Hybrids (3 linear : 1 full) cut long-context memory by about {CUT_31:.0%}."])), section="Recap")
    ep.add("Next time, we keep full attention, but each token reads only a few of the earlier tokens. Episode nine "
           "is sparse attention: DSA, block sparse attention, and DeepSeek V4. See you there.",
           Still(lambda: V.card_section("Next: Episode 9", "Sparse attention: DSA, block sparse, DeepSeek V4",
                                        "Keep every token, but read only the few that matter"), full=True))
    return ep
