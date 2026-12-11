"""Episode 10 · Mixture of Experts (guide Chapter 10): the router, top-k, total vs active parameters.

Every number below is recomputed exactly the way the chapter computes it (same seeds, same calls), so the
animations show the same token, the same 24 tokens and the same Mixtral counts as figures 10.2 to 10.4.
"""
from __future__ import annotations

import numpy as np

from guide import ch_experts
from guide.draw import COL, tint
from llm_arch import budgets
from llm_arch.moe import (expert_load, make_swiglu_expert, mixtral_8x7b_param_counts, moe_layer,
                          softmax_topk_router)
from tutor import visuals as V
from tutor.episode import Anim, Episode, FigureView, Still
from tutor.recorder import record

KEY, ORDER, CHAPTER = "10", 10, ch_experts.moe
WORDS = (1350, 2000)

INK, MUTED, NAVY, GOLD = V.INK, V.MUTED, V.NAVY, V.GOLD
E_COLORS = ch_experts.E_COLORS

# ------------------------------------------------------------------ numbers (same recipe as the chapter)
_g = np.random.default_rng(5)
D, N_EXP, K = 8, 8, 2
EXPERTS = [make_swiglu_expert(D, 16, seed=s) for s in range(N_EXP)]
X = _g.normal(size=(1, D))
W_R = _g.normal(size=(D, N_EXP))
IDX, W, PROBS = softmax_topk_router(X, W_R, k=K)
LOGITS = (X @ W_R)[0]
OUT, _STATS = moe_layer(X, EXPERTS, IDX, W)
E_OUTS = [EXPERTS[IDX[0, j]](X)[0] for j in range(K)]
MANUAL = sum(W[0, j] * E_OUTS[j] for j in range(K))
DIFF = float(np.abs(OUT[0] - MANUAL).max())
A, B = int(IDX[0, 0]), int(IDX[0, 1])            # zero-based ids of the two winners
WA, WB = float(W[0, 0]), float(W[0, 1])
RUNNER_UP = int(np.argsort(-LOGITS, kind="stable")[2])

T_TOK = 24
XS = _g.normal(size=(T_TOK, D))
IDX_S, W_S, _ = softmax_topk_router(XS, W_R, k=K)
LOAD = expert_load(IDX_S, N_EXP)
MEAN_LOAD = LOAD.mean()
BUSY, IDLE = int(np.argmax(LOAD)), int(np.argmin(LOAD))

MIX = mixtral_8x7b_param_counts()
N_LAYERS = 32                                       # Mixtral's layer count, as in the chapter's figure
TOTAL, ACTIVE, PER_EXPERT = MIX["total"], MIX["active"], MIX["per_expert"]
EXPERT_ALL = N_LAYERS * PER_EXPERT * N_EXP          # all experts, all layers
EXPERT_COL = N_LAYERS * PER_EXPERT                  # one expert slot, all layers
OTHER = TOTAL - EXPERT_ALL                          # attention, embeddings, norms, router
TOTAL_GB = budgets.weight_memory_bytes(TOTAL) / 1e9
ACTIVE_GFLOPS = 2 * ACTIVE / 1e9
ACTIVE_PCT = 100 * ACTIVE / TOTAL
assert abs(OTHER + N_LAYERS * PER_EXPERT * K - ACTIVE) == 0, "active count must be shared part + 2 experts"

b1 = lambda v: f"{v / 1e9:.1f}"                   # noqa: E731  billions, one decimal


def say_num(v: float, nd: int = 1) -> str:
    """A number the way the voice should read it (minus spelled out)."""
    s = f"{abs(v):.{nd}f}"
    return f"minus {s}" if v < 0 else s


# ------------------------------------------------------------------ animation helpers
def _lerp(a, b, q):
    return a + (b - a) * q


def _cells(s: V.Slide, vals, x0, y, w=1.4, h=0.72, fc="#ffffff", ec="#b6bdc9", size=22, bold=False, lw=1.4):
    for i, v in enumerate(vals):
        s.box(x0 + i * w + 0.05, y, w - 0.1, h, fc=fc, ec=ec, lw=lw, r=0.08)
        if v is not None:
            s.text(x0 + i * w + w / 2, y + h / 2, "0.00" if abs(v) < 0.005 else f"{v:+.2f}", size=size, ha="center", va="center", color=INK,
                   style="bold" if bold else "normal")


# ------------------------------------------------------------------ animation 1: router at work
STAGE = (0.30, 0.45, 0.70)          # bars done | top-2 lit | weights done | combine


def anim_router(s: V.Slide, p: float):
    titles = ["① score every expert: logits = x · W_r", "② keep the top 2",
              "③ softmax over the two winners", "④ run the two experts, scale, add"]
    stage = 0 if p < STAGE[0] else (1 if p < STAGE[1] else (2 if p < STAGE[2] else 3))
    s.text(0.6, 0.65, titles[stage], size=30, style="bold", color=NAVY)
    if stage < 3:
        _router_bars(s, p)
        if stage == 2:
            _router_softmax(s, (p - STAGE[1]) / (STAGE[2] - STAGE[1]))
        elif stage == 1:
            s.rich(10.0, 2.4, f"The two largest logits win: **expert {A + 1}** ({LOGITS[A]:.2f}) and "
                              f"**expert {B + 1}** ({LOGITS[B]:.2f}).", size=26, width=7.2)
            s.rich(10.0, 4.6, "The other six get nothing and cost nothing.", size=24, color=MUTED, width=7.2)
        else:
            s.rich(10.0, 2.4, "One small matrix: the token (8 numbers) times W_r (8 × 8) gives **one score per "
                              "expert**.", size=26, width=7.2)
    else:
        _router_combine(s, (p - STAGE[2]) / (1 - STAGE[2]))


def _router_bars(s: V.Slide, p: float):
    ax = V.style_axes(s.axes(1.0, 1.5, 8.2, 6.0), 18)
    grow = min(p / (STAGE[0] - 0.03), 1.0) * N_EXP
    lit = p >= STAGE[0]
    vals = [LOGITS[e] * float(np.clip(grow - e, 0, 1)) for e in range(N_EXP)]
    cols = [COL["mlp"] if (lit and e in (A, B)) else (tint(COL["grey"], 0.45) if lit else COL["grey"])
            for e in range(N_EXP)]
    ax.bar(range(1, N_EXP + 1), vals, color=cols, width=0.7)
    ax.axhline(0, color="#888", lw=1)
    ax.set_ylim(-3.9, 2.3)
    ax.set_xticks(range(1, N_EXP + 1))
    ax.set_xlabel("expert", fontsize=20, color=MUTED)
    for e in range(N_EXP):
        if grow - e >= 1:
            v = LOGITS[e]
            ax.text(e + 1, v + (0.12 if v >= 0 else -0.12), f"{v:.1f}", ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=20, color=INK, fontweight="bold" if (lit and e in (A, B)) else "normal")


def _router_softmax(s: V.Slide, q: float):
    ea, eb = np.exp(LOGITS[A]), np.exp(LOGITS[B])
    x0 = 10.0
    s.text(x0, 2.0, f"exp({LOGITS[A]:.2f}) = {ea:.2f}", size=26, color=INK)
    s.text(x0, 2.75, f"exp({LOGITS[B]:.2f}) = {eb:.2f}", size=26, color=INK)
    if q > 0.2:
        s.text(x0, 3.5, f"total = {ea + eb:.2f}", size=26, color=MUTED)
    r = float(np.clip((q - 0.3) / 0.5, 0, 1))
    if q > 0.3:
        for i, (e, wv) in enumerate(((A, WA), (B, WB))):
            y = 4.4 + i * 1.15
            s.text(x0, y + 0.42, f"expert {e + 1}", size=24, color=INK, va="center")
            s.box(x0 + 2.0, y, 5.2, 0.8, fc="#eceef2", r=0.06)
            s.box(x0 + 2.0, y, max(5.2 * wv * r, 0.02), 0.8, fc=COL["mlp"], r=0.06)
            if r > 0.6:
                s.text(x0 + 2.15 + 5.2 * wv * r, y + 0.42, f"{wv:.3f}", size=24, style="bold", color=INK, va="center")
    if q > 0.85:
        s.text(x0, 7.25, f"{WA:.3f} + {WB:.3f} = {WA + WB:.3f}", size=28, style="bold", color=NAVY)


def _router_combine(s: V.Slide, q: float):
    x0, w = 5.9, 1.4
    rows = [(f"expert {A + 1}(x)", E_OUTS[0], 0.0), (f"expert {B + 1}(x)", E_OUTS[1], 0.2)]
    for i, (lab, vals, t0) in enumerate(rows):
        if q < t0:
            continue
        y = 1.6 + i * 1.5
        s.text(0.6, y + 0.36, lab, size=26, style="bold", color=COL["mlp"], va="center")
        s.text(3.4, y + 0.36, f"× {(WA, WB)[i]:.3f}", size=26, color=INK, va="center")
        _cells(s, vals, x0, y, w=w, fc=tint(COL["mlp"], 0.88), ec=COL["mlp"])
    if q >= 0.4:
        y = 5.0
        s.rect(0.6, y - 0.45, 16.6, 0.03, color="#b6bdc9")
        s.text(0.6, y + 0.36, "output", size=26, style="bold", color=COL["out"], va="center")
        s.text(3.4, y + 0.36, "sum", size=26, color=INK, va="center")
        n = int(np.clip((q - 0.4) / 0.45, 0, 1) * D + 0.999) if q < 0.85 else D
        _cells(s, [OUT[0, i] if i < n else None for i in range(D)], x0, y, w=w, fc=tint(COL["out"], 0.85),
               ec=COL["out"], bold=True, lw=2.2)
        if 0 < n <= D and q < 0.85:
            c = n - 1
            s.text(x0, 6.35, f"column {c + 1}:  {WA:.3f} × ({E_OUTS[0][c]:+.2f})  +  {WB:.3f} × "
                             f"({E_OUTS[1][c]:+.2f})  =  {OUT[0, c]:+.2f}", size=22, color=MUTED)
    if q >= 0.88:
        s.rich(0.6, 6.9, f"The layer's output for this token: a weighted sum of **two** expert outputs. "
                         f"Experts {', '.join(str(e + 1) for e in range(N_EXP) if e not in (A, B))} never ran.",
               size=24, width=16.6)


# ------------------------------------------------------------------ animation 2: token traffic
TOK_X0, TOK_DX, TOK_W, TOK_Y, TOK_H = 0.75, 0.68, 0.6, 1.05, 0.6
EXP_X0, EXP_DX, EXP_W, EXP_Y, EXP_H = 0.9, 2.05, 1.75, 4.9, 1.25
FLY = 0.88                     # share of the animation spent routing; the rest shows the result


def _tok_xy(t):
    return TOK_X0 + t * TOK_DX + TOK_W / 2, TOK_Y + TOK_H


def _exp_xy(e):
    return EXP_X0 + e * EXP_DX + EXP_W / 2, EXP_Y


def anim_traffic(s: V.Slide, p: float):
    pos = min(p / FLY, 1.0) * T_TOK
    cur, within = (int(pos), pos - int(pos)) if pos < T_TOK else (T_TOK, 0.0)
    landed = lambda t: t < cur or (t == cur and within > 0.7)  # noqa: E731
    s.text(0.6, 0.6, f"{T_TOK} tokens, each sent to {K} of {N_EXP} experts", size=28, style="bold", color=NAVY)
    counts = np.zeros(N_EXP, dtype=int)
    for t in range(T_TOK):
        x = TOK_X0 + t * TOK_DX
        done, now = landed(t), t == cur
        s.box(x, TOK_Y, TOK_W, TOK_H, fc=tint(COL["resid"], 0.75) if done else "#ffffff",
              ec=GOLD if now else ("#b6bdc9" if not done else COL["resid"]), lw=3 if now else 1.2, r=0.08)
        s.text(x + TOK_W / 2, TOK_Y + TOK_H / 2, str(t), size=20, ha="center", va="center", color=INK)
        if done:
            for j, e in enumerate(IDX_S[t]):
                s.rect(x + 0.05 + j * 0.27, TOK_Y + TOK_H + 0.08, 0.23, 0.14, color=E_COLORS[e])
                counts[e] += 1
    if cur < T_TOK:                                   # the token in flight
        q = min(within / 0.7, 1.0)
        tx, ty = _tok_xy(cur)
        ax = s.canvas(0, 0, s.w, s.h, (0, s.w), (s.h, 0))
        for e in IDX_S[cur]:
            ex, ey = _exp_xy(e)
            ax.plot([tx, ex], [ty + 0.25, ey], color=tint(E_COLORS[e], 0.5), lw=2.5, zorder=1)
            ax.scatter([_lerp(tx, ex, q)], [_lerp(ty + 0.25, ey, q)], s=420, color=E_COLORS[e], zorder=3,
                       edgecolors="white", linewidths=2)
    final = p >= FLY
    for e in range(N_EXP):
        x = EXP_X0 + e * EXP_DX
        hi = final and e in (BUSY, IDLE)
        s.box(x, EXP_Y, EXP_W, EXP_H, fc=tint(E_COLORS[e], 0.8), ec=GOLD if hi else E_COLORS[e], lw=4 if hi else 2,
              r=0.1)
        s.text(x + EXP_W / 2, EXP_Y + 0.35, f"expert {e + 1}", size=20, ha="center", va="center", color=INK)
        s.text(x + EXP_W / 2, EXP_Y + 0.88, str(counts[e]), size=32, style="bold", ha="center", va="center",
               color=INK)
        for k in range(int(counts[e])):               # one square per token received: a load bar
            s.rect(x + 0.03 + k * 0.21, EXP_Y + EXP_H + 0.2, 0.18, 0.42, color=E_COLORS[e])
        if final:                                     # the even-share mark
            mx = x + 0.03 + MEAN_LOAD * 0.21 - 0.015
            s.rect(mx, EXP_Y + EXP_H + 0.1, 0.03, 0.62, color=INK)
    picks = int(counts.sum())
    s.text(0.6, 8.35, f"picks so far: {picks}  ( = tokens routed × {K})", size=22, color=MUTED)
    if final:
        s.rich(0.6, 2.55, f"{T_TOK} tokens × {K} picks = **{T_TOK * K} picks**. An even share would be "
                          f"**{MEAN_LOAD:g} per expert** (black mark).", size=26, width=16.6)
        s.rich(0.6, 3.35, f"Expert {BUSY + 1} got **{LOAD[BUSY]}**, expert {IDLE + 1} only **{LOAD[IDLE]}**.",
               size=26, width=16.6, color=COL["warn"])


# ------------------------------------------------------------------ animation 3: total vs active
# Figure 10.4's title names a person ("Sam's dimensions"); the camera leaves the title out (spec FR-012, to be safe).
TOT_CAM = (0.0, 0.13, 1.0, 1.0)
BAR_X0, BAR_SCALE =3.3, 13.6 / 50e9          # inches per parameter (50 B fills the bar area)


def anim_total_active(s: V.Slide, p: float):
    s.text(0.6, 0.6, "Mixtral 8×7B: what sits in memory vs what one token computes with", size=28, style="bold",
           color=NAVY)
    rows = [("total", "memory held", 1.9, N_EXP, (0.06, 0.50)), ("active", "compute per token", 5.0, K, (0.52, 0.72))]
    for name, sub, y, n_exp, (t0, t1) in rows:
        s.text(0.6, y + 0.55, name, size=30, style="bold", color=INK, va="center")
        s.text(0.6, y + 1.1, sub, size=20, color=MUTED, va="center")
        s.box(BAR_X0, y, 50e9 * BAR_SCALE, 1.3, fc="#f4f6fa", r=0.04)
        if p > 0.0:
            wo = OTHER * BAR_SCALE * min(p / 0.06, 1.0)
            s.rect(BAR_X0, y, wo, 1.3, color=COL["attn"])
        q = float(np.clip((p - t0) / (t1 - t0), 0, 1)) * n_exp
        for e in range(n_exp):
            f = float(np.clip(q - e, 0, 1))
            if f <= 0:
                continue
            x = BAR_X0 + (OTHER + e * EXPERT_COL) * BAR_SCALE
            s.rect(x, y, EXPERT_COL * BAR_SCALE * f, 1.3, color=COL["mlp"])
            s.rect(x, y, 0.03, 1.3, color="white")
            if f >= 1:
                s.text(x + EXPERT_COL * BAR_SCALE / 2, y + 0.65, f"E{e + 1}" if name == "total" else "chosen", size=20, ha="center", va="center", color="white",
                       style="bold")
    if p > 0.50:
        s.rich(BAR_X0, 1.1, f"**{b1(TOTAL)} B** weights held  ≈  **{TOTAL_GB:.1f} GB** in BF16", size=24)
    if p > 0.72:
        s.rich(BAR_X0, 4.2, f"**{b1(ACTIVE)} B** weights used  ≈  **{ACTIVE_GFLOPS:.1f} GFLOPs** per token",
               size=24)
    s.rect(BAR_X0, 7.2, 0.4, 0.4, color=COL["attn"])
    s.text(BAR_X0 + 0.55, 7.4, f"attention, embeddings, router: {b1(OTHER)} B", size=20, color=MUTED, va="center")
    s.rect(BAR_X0 + 7.6, 7.2, 0.4, 0.4, color=COL["mlp"])
    s.text(BAR_X0 + 8.15, 7.4, f"one expert, all {N_LAYERS} layers: {b1(EXPERT_COL)} B", size=20, color=MUTED,
           va="center")
    if p > 0.85:
        s.rich(0.6, 8.0, f"Each token uses about **{ACTIVE_PCT:.0f} %** of the weights.", size=26, color=NAVY)


# ------------------------------------------------------------------ the episode
def build() -> Episode:
    doc = record(CHAPTER)
    f_moe, f_router, f_seq, f_tot = (doc.figure_by_tag(t) for t in ("10.1", "10.2", "10.3", "10.4"))
    steps = doc.of_kind("steps")[0]["items"]
    # the chapter writes "top-k" inside maths, which mathtext draws as "top minus k": show it as "top k"
    eq_tex = doc.of_kind("equation")[0]["tex"].replace(r"\mathrm{top}-k", r"\mathrm{top}\ k")
    bullets = doc.of_kind("bullets")[0]["items"]
    table = doc.of_kind("table")[0]
    warn = next(c for c in doc.of_kind("callout") if c["callout"] == "warn")
    assert DIFF < 1e-12, "moe_layer must match the hand-computed weighted sum"

    agenda = ["The idea: many expert MLPs and one router", "The router, step by step, with real numbers",
              "Total versus active parameters", "Do experts specialise by topic?"]
    ep = Episode("10", "Mixture of Experts", speech=[
        (r"\bMixtral\b", "mix-trawl"), (r"\btop-k\b", "top k"), (r"\bGPUs\b", "G P Us"), (r"\bGPU\b", "G P U"),
        (r"\bMLPs\b", "M L Ps"), (r"\bMLP\b", "M L P"), (r"\bK3\b", "K three"), (r"\bLlama 4\b", "Llama four"),
        (r"\bLlama 3\b", "Llama three")])
    card = lambda active=None: Still(lambda: V.card_episode(  # noqa: E731
        "10", "Mixture of Experts", "Many experts in memory, only two at work per token", agenda, active), full=True)
    sec = lambda k, t, line: Still(lambda: V.card_section(k, t, line), full=True)  # noqa: E731
    step_slide = lambda i: Still(lambda: V.slide_list("The router in four steps", steps, "steps", active=i))  # noqa: E731
    others = ", ".join(str(e + 1) for e in range(N_EXP) if e not in (A, B))

    # ---- opening
    ep.add("Welcome to episode ten, Mixture of Experts. For the last several episodes we attacked attention. "
           "Today we turn to the other big part of every block, the MLP. We will see a trick that lets a model "
           "hold far more weights without doing more work for each token.", card())
    ep.add("Here is the plan. First, the idea: many expert MLPs, and a router that picks between them. Second, "
           "the router step by step, with real numbers from the project's code. Third, total versus active "
           "parameters, which is the whole point. And fourth, a popular myth about what the experts learn.",
           card(0))
    ep.add("Three earlier ideas carry this episode. From episode zero: softmax turns scores into shares that add "
           "up to one, and a token costs two FLOPs per weight it uses. From episode two: weight memory and "
           "compute per token are separate budgets. And from episode three: the MLP in a modern block is a "
           "SwiGLU, built from three matrices.",
           Still(lambda: V.slide_callout("recap", "What we need from earlier", [
               "**Episode 0**: softmax turns scores into shares that add to 1; a token costs **2 FLOPs per weight** "
               "it uses.",
               "**Episode 2**: weight memory and compute per token are **separate budgets**.",
               "**Episode 3**: the modern MLP is a **SwiGLU**: three matrices."])))
    ep.add("Why go after the MLP? According to the guide, it holds about seventy percent of a model's weights, "
           "and therefore most of the compute per token. If we want a bigger model that is not slower, this is "
           "the part to change.",
           Still(lambda: V.slide_statement("The MLP holds about **70 %** of the weights, and most of the compute "
                                           "per token.", "So that is where Mixture of Experts makes its change.")))
    ep.add("Here is the idea in one picture. Instead of one big MLP, the layer holds eight MLPs, called experts. "
           "A small router looks at each token and sends it to just two of them. This is the design that "
           "Mixtral made popular.", FigureView(f_moe))
    ep.add("Follow one token from the left. It first meets the router. The router gives every expert a score, "
           "and keeps only the two highest. In this sketch it picked experts three and six. Real numbers come "
           "in a moment.", FigureView(f_moe, spot=(0.0, 0.32, 0.32, 0.6)))
    ep.add("Only the two chosen experts run. Each one is a complete MLP, and each turns the token into its own "
           "output vector. The other six never see this token at all, so no compute is spent on them.",
           FigureView(f_moe, spot=(0.42, 0.0, 0.6, 0.93)))
    ep.add("Finally, the two outputs are added together, each multiplied by a weight that says how much the "
           "router trusts that expert. The result carries on through the block, exactly where the ordinary MLP "
           "output would have gone.", FigureView(f_moe, spot=(0.6, 0.27, 1.0, 0.6)))
    ep.add("Here is an everyday picture. Think of a firm with eight consultants, where every job is handled by "
           "just two of them. The firm has to keep all eight on the payroll: that is the memory. But each job "
           "only takes two people's time: that is the compute.",
           Still(lambda: V.slide_callout("analogy", "Picture it", [
               "A firm with **eight consultants**. Every job is handled by **two** of them.",
               "All eight stay on the payroll: that is the **memory**.",
               "Each job takes only two people's time: that is the **compute**."])))

    # ---- 10.1
    s1 = "10.1  The router, step by step"
    ep.add("Part one. The router, step by step.",
           sec("Part 1", "The router, step by step", "Score, keep the top two, weight them, combine"), section=s1)
    ep.add("The router does four things. Step one: score every expert. The router is a single small matrix. "
           "Multiply the token by it and you get one number per expert, called a logit. Eight experts, eight "
           "numbers.", step_slide(0))
    ep.add("Step two: pick the top k. Mixtral uses k equal to two, so it keeps the two largest logits and drops "
           "the rest.", step_slide(1))
    ep.add("Step three: weight them. A softmax over just those two logits gives two weights that add up to "
           "one.", step_slide(2))
    ep.add("Step four: run only the chosen experts on the token, multiply each output by its weight, and add "
           "them up.", step_slide(3))
    ep.add("Here is the same recipe as one formula. The output is a sum over the top k experts. Each term is "
           "that expert's output, times its softmax weight. An expert outside the top k adds nothing, and costs "
           "nothing.", Still(lambda: V.slide_equation(eq_tex, "Only the top-k experts run; their softmax weights "
                                                               "add to 1.", size=34)))
    ep.add(f"Now with real numbers. The project's code makes one token of {D} numbers and a random router "
           f"matrix. Here come the {N_EXP} scores, one per expert. Expert {A + 1} scores highest, at "
           f"{say_num(LOGITS[A])}. Expert {B + 1} comes second, at {say_num(LOGITS[B])}. The two winners light "
           "up, and the other six drop out.",
           Anim(lambda s, p: anim_router(s, p * (STAGE[1] - 1e-3)), fps=15))
    ep.add(f"Next, the softmax, but only over the two winners. We exponentiate both scores, and divide each by "
           f"their total. Expert {A + 1} gets a weight of {WA:.2f}, and expert {B + 1} gets {WB:.2f}. Together "
           "they make exactly one.",
           Anim(lambda s, p: anim_router(s, STAGE[1] + p * (STAGE[2] - STAGE[1] - 1e-3)), fps=15))
    ep.add(f"Last, the combine. Each chosen expert turns the token into a new vector of {D} numbers. We scale "
           f"expert {A + 1}'s output by {WA:.2f}, and expert {B + 1}'s by {WB:.2f}, then add them, number by "
           f"number. That sum is the layer's output for this token. Experts {others} never ran.",
           Anim(lambda s, p: anim_router(s, STAGE[2] + p * (1 - STAGE[2])), fps=15))
    ep.add(f"Here is the same token as the guide draws it. Panel one shows all {N_EXP} logits, with the two "
           f"winners in red. Notice that expert {RUNNER_UP + 1}, at {say_num(LOGITS[RUNNER_UP])}, came close. "
           "But there are only two places.", FigureView(f_router, spot=(0.0, 0.0, 0.5, 1.0)))
    ep.add(f"Panel two is the softmax over the top two: {WA:.2f} and {WB:.2f}. A detail worth seeing: a softmax "
           f"over all {N_EXP} logits would have given expert {A + 1} only {PROBS[0, A]:.2f}. Taking the softmax "
           "over just the winners means the two weights always add up to one.",
           FigureView(f_router, spot=(0.6, 0.0, 1.0, 1.0)))
    diff_words = "exactly zero" if DIFF == 0 else "smaller than one in a trillion"
    ep.add("And the tests check every step. One makes sure the router picks exactly two of eight experts, with "
           "weights that add up to one. Another runs the full layer and compares it with the weighted sum we just "
           f"did by hand: the difference is {diff_words}. A third shows that one expert with k equal to one is "
           "just the ordinary MLP.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_mixtral_router_picks_two_of_eight_and_weights_sum_to_one`",
               f"`test_moe_output_is_the_weighted_sum_of_chosen_experts`: layer vs hand sum differ by "
               f"{DIFF:.0e}",
               "`test_one_expert_with_k1_is_just_a_dense_mlp`: a 1-expert MoE is the ordinary MLP."])))
    ep.add(f"One token is not a sentence, though. Let us send {T_TOK} tokens through the same router. Each "
           "numbered box on top is a token. Watch each one send two dots to its two experts, and watch each "
           "expert's counter go up. Every token makes exactly two picks.",
           Anim(anim_traffic, fps=15))
    ep.add(f"Look at the final counts. That makes {T_TOK * K} picks spread over {N_EXP} experts, so an even "
           f"share would be {MEAN_LOAD:g} each, the black mark. Expert {BUSY + 1} got {LOAD[BUSY]}. Expert "
           f"{IDLE + 1} got only {LOAD[IDLE]}. Nobody told the router to share the work evenly.",
           Anim(anim_traffic, dur=0.1))
    ep.add("Here is the guide's picture of the same routing. Experts are rows and tokens are columns. A coloured "
           "cell means that token went to that expert, and darker red means a bigger weight. Every column has "
           "exactly two coloured cells.", FigureView(f_seq, spot=(0.0, 0.08, 0.56, 0.86)))
    ep.add(f"On the right is the load: tokens per expert, with the even share of {MEAN_LOAD:g} as a dashed line. "
           "Some experts get more tokens than others. Keeping that load even is a real problem in big models, "
           "and it is the main topic of episode eleven.", FigureView(f_seq, spot=(0.66, 0.0, 1.0, 1.0)))

    # ---- 10.2
    s2 = "10.2  Total vs active parameters"
    ep.add("Part two. Total versus active parameters, the reason Mixture of Experts exists.",
           sec("Part 2", "Total versus active parameters", "Memory pays for every expert; compute only for two"),
           section=s2)
    ep.add("Mixture of Experts pulls apart two budgets from episode two. The first is total parameters. Every "
           "expert must sit in memory, because any token might pick it. So total parameters decide weight "
           "memory.", Still(lambda: V.slide_list("Two budgets, pulled apart", bullets, "bullets", active=0)))
    ep.add("The second is active parameters, the weights one token actually uses. Only the chosen experts do any "
           "math, plus the parts every token shares: attention, the embeddings, and the router. So active "
           "parameters decide the compute per token.",
           Still(lambda: V.slide_list("Two budgets, pulled apart", bullets, "bullets", active=1)))
    ep.add("Let us count Mixtral. The model width is four thousand and ninety six, and each expert's hidden "
           "layer is fourteen thousand three hundred and thirty six wide. An expert is a SwiGLU with three "
           f"matrices, so it holds three times the width times the hidden size: about {PER_EXPERT / 1e6:.0f} "
           f"million weights. And there is one set of experts in each of the {N_LAYERS} layers.",
           Still(lambda: V.slide_equation(
               rf"3 \times 4096 \times 14336 = {PER_EXPERT:,}".replace(",", "{,}"),
               f"Weights in one SwiGLU expert, in one layer. Mixtral has {N_LAYERS} layers.", size=40)))
    ep.add(f"Now stack them up. Memory must hold all {N_EXP} experts in all {N_LAYERS} layers, that is "
           f"{b1(EXPERT_ALL)} billion weights, plus {b1(OTHER)} billion for attention, embeddings and the router. "
           f"That is {b1(TOTAL)} billion in total. But a token passes through only two experts per layer, so its "
           f"compute bar stops at {b1(ACTIVE)} billion.", Anim(anim_total_active, fps=15))
    ep.add(f"Turn that into bytes and FLOPs. At two bytes per weight, the memory bar is about {TOTAL_GB:.0f} "
           "gigabytes, more than a single eighty gigabyte GPU can hold. But at two FLOPs per weight, each token "
           f"costs about {ACTIVE_GFLOPS:.0f} GFLOPs, roughly the cost of a thirteen billion parameter dense model.",
           Anim(anim_total_active, dur=0.1))
    ep.add("Here is the guide's version. The purple part, attention, embeddings and router, is the same in both "
           "bars. The red part is the experts, and it is where the bars differ: all eight in memory, but only two "
           "per token in compute.", FigureView(f_tot, cam=TOT_CAM))
    ep.add(f"So Mixtral holds {b1(TOTAL)} billion weights, but each token computes with only {b1(ACTIVE)} "
           f"billion, about {ACTIVE_PCT:.0f} percent of the model. You pay memory for the big number, and compute "
           "for the small one.", FigureView(f_tot, cam=TOT_CAM, spot=(0.0, 0.5, 0.42, 0.78)))
    ep.add(f"The test counts Mixtral matrix by matrix, the same way we just did, and checks both numbers: "
           f"{b1(TOTAL)} billion total, and {b1(ACTIVE)} billion active.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               f"`test_mixtral_total_vs_active_parameters`: **{b1(TOTAL)} B** total, **{b1(ACTIVE)} B** active, "
               "counted matrix by matrix."])))
    tbl = lambda i: Still(lambda: V.slide_table(table["header"], table["rows"],  # noqa: E731
                                                widths=[1.5, 1.6, 1.2, 2.7], highlight=i, size=23))
    ep.add("Mixtral was only the start, and the guide lists two more. Llama 4 Maverick, Meta's first Mixture of "
           "Experts model, holds four hundred billion weights but uses seventeen billion per token. Llama 3 had "
           "stayed dense on purpose, for training stability.", tbl(1))
    ep.add("And Kimi K3 goes much further: two point eight trillion weights, about five point six terabytes in "
           "BF16. It has eight hundred and ninety six experts, and picks sixteen of them. Yet each token computes "
           "with only one hundred and four billion.", tbl(2))

    # ---- 10.3
    s3 = "10.3  Do experts specialise by topic?"
    ep.add("Part three. Do the experts specialise by topic?",
           sec("Part 3", "Do experts specialise by topic?", "And the real catch: memory"), section=s3)
    ep.add("It is tempting to imagine a heart doctor expert and an eye doctor expert, one for each subject. It is "
           "a lovely picture. But when Mixtral's team looked at where tokens actually go, they found no clean "
           "topic split.",
           Still(lambda: V.slide_statement("Is there a *heart doctor* expert and an *eye doctor* expert?",
                                           "Mixtral's team looked: no clean topic split.")))
    ep.add("Instead, routing follows the shape of the text more than its subject: things like syntax, the "
           "indentation in code, and punctuation. So the word expert is a little misleading. Do not expect to "
           "find a biology expert inside.",
           Still(lambda: V.slide_callout("idea", "What routing follows", [
               "The **shape** of the text more than its subject:",
               "syntax, code indentation, punctuation.",
               "So *expert* is a slightly misleading name: there is no clean *biology expert*."])))
    ep.add("And here is the real catch: memory. All experts must be resident, so a big Mixture of Experts model "
           "needs several GPUs just to hold its weights, even though each token touches only a few of them. In "
           "the words of episode two, it trades budget one, memory, for budget two, compute.",
           Still(lambda: V.slide_callout("warn", warn["title"], warn["items"])))

    # ---- recap
    ep.add(f"Let us recap. A Mixture of Experts layer replaces one MLP with many experts and a router. The "
           f"router scores every expert, keeps the top two, and takes a softmax over just those two, so the "
           f"weights add up to one. Only the chosen experts run, and their outputs are added up. Mixtral holds "
           f"{b1(TOTAL)} billion weights, but each token computes with {b1(ACTIVE)} billion. And the experts "
           "follow the shape of text, not its topic.",
           Still(lambda: V.slide_callout("recap", "Recap", [
               "One MLP becomes **many experts** plus a **router**.",
               "Router: score all experts, keep the **top k**, softmax over those k, add the weighted outputs.",
               f"**Total** ({b1(TOTAL)} B) sets memory; **active** ({b1(ACTIVE)} B) sets compute per token.",
               "Load is uneven; experts follow the *shape* of text, not its topic."])), section="Recap")
    ep.add("Next time, in episode eleven: better experts. Finer experts, a shared expert, balancing the uneven "
           "load we just saw, and zero experts. See you there.",
           Still(lambda: V.card_section("Next: Episode 11", "Better experts: fine-grained, shared, balanced, zero",
                                        "Fixing the uneven load and making every expert count"), full=True))
    return ep
