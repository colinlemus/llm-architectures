"""Episode 11 · Better experts (guide Chapter 11): fine-grained, shared, balanced and zero experts.

Every number is computed here from src/llm_arch (moe, frontier) or read back from the chapter's own figure
data (closure variables of its draw functions), and the balancing / zero-expert simulations are re-run with
the chapter's exact seeds and checked against the figure data in build().
"""
from __future__ import annotations

from fractions import Fraction

import matplotlib.patches as mp
import numpy as np

from guide import ch_experts
from guide.ch_experts import E_COLORS
from guide.draw import COL, tint
from llm_arch import frontier
from llm_arch.moe import (expert_combinations, expert_load, make_swiglu_expert, mixtral_8x7b_param_counts,
                          moe_layer, sigmoid_bias_router, switch_aux_loss, update_balance_bias)
from tutor import visuals as V
from tutor.episode import Anim, Episode, FigureView, Still
from tutor.recorder import record

KEY, ORDER, CHAPTER = "11", 11, ch_experts.better_experts
WORDS = (1500, 2150)
TITLE = "Better experts: fine-grained, shared, balanced, zero"

INK, MUTED, NAVY, GOLD, ACCENT = V.INK, V.MUTED, V.NAVY, V.GOLD, V.ACCENT

SPEECH = [(r"\bDeepSeekMoE\b", "deep seek M O E"), (r"\bDeepSeek\b", "deep seek"), (r"\bLongCat\b", "long cat"),
          (r"\bMeituan\b", "may twan"), (r"\bQwen\b", "kwen"), (r"\bGLM\b", "G L M"), (r"\bMiniMax\b", "mini max"),
          (r"\bStepFun\b", "step fun"), (r"\bmHC\b", "M H C"), (r"\bMLPs\b", "M L Ps"), (r"\bMLP\b", "M L P"), (r"\bGPUs\b", "G P Us"),
          (r"\bV3\b", "V three"), (r"\bV4\b", "V four"), (r"\bK2\b", "K two"), (r"\bK3\b", "K three"),
          (r"\b7B\b", "7 B"), (r"\b8B\b", "8 B")]


# ------------------------------------------------------------------ numbers (all computed)
def _say_int(n: int) -> str:
    """Integer below one million as spoken English (so the voice never reads 1820 as a year)."""
    ones = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
            "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
    tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
    if not 0 <= n < 1_000_000:
        raise ValueError(f"_say_int only handles 0 to 999,999, got {n}")

    def small(k):
        if k < 20:
            return ones[k]
        if k < 100:
            return tens[k // 10] + ("" if k % 10 == 0 else " " + ones[k % 10])
        rest = k % 100
        return ones[k // 100] + " hundred" + ("" if rest == 0 else " and " + small(rest))
    if n < 1000:
        return small(n)
    rest = n % 1000
    return small(n // 1000) + " thousand" + ("" if rest == 0 else (" and " if rest < 100 else " ") + small(rest))


LADDER = [(8 * m, 2 * m, m) for m in (1, 2, 4, 8)]            # cut each of 8 experts into m, pick m x more
COMBOS = [expert_combinations(n, k) for n, k, _ in LADDER]
C1, C2 = COMBOS[0], COMBOS[-1]

MIX = mixtral_8x7b_param_counts()
DS3, K3, DSV4 = frontier.MODELS["DeepSeek V3"], frontier.MODELS["Kimi K3"], frontier.MODELS["DeepSeek V4 Pro"]
LONGCAT = frontier.MODELS["LongCat 2.5"]
QWEN_EXPERTS = frontier.MODELS["Qwen 3.5"]["experts"]
KIMI_K2_EXPERTS = 384           # only in the chapter's figure 11.2 data (not in llm_arch.frontier)
MIX_EXPERTS = 8

# Switch Transformer auxiliary loss: the chapter's two cases (N = 8)
N_EXP = 8
AUX_BAL = switch_aux_loss(np.full((32, N_EXP), 1 / N_EXP), np.arange(64).reshape(32, 2) % N_EXP, N_EXP)
_cp = np.zeros((32, N_EXP))
_cp[:, 0] = 1.0
AUX_COL = switch_aux_loss(_cp, np.zeros((32, 1), dtype=int), N_EXP)


def _balance_simulation():
    """The chapter's aux-loss-free balancing run, re-run with its exact seeds, keeping every step's load."""
    gb = np.random.default_rng(11)
    d = 8
    W = np.vstack([0.5 * gb.normal(size=(d, N_EXP)), np.zeros((1, N_EXP))])
    W[-1, :2] = 2.0

    def load_with(bias, n_tokens=256):
        xx = np.hstack([gb.normal(size=(n_tokens, d)), np.ones((n_tokens, 1))])
        ii, _, _ = sigmoid_bias_router(xx, W, 2, bias=bias)
        return expert_load(ii, N_EXP)

    bias = np.zeros(N_EXP)
    before = load_with(bias, 4096)
    hist, loads, biases = [], [], []
    for step in range(400):
        gamma = 0.01 if step < 300 else 0.002
        ld = load_with(bias)
        hist.append(ld.max() / ld.mean())
        loads.append(ld)
        biases.append(bias.copy())
        bias = update_balance_bias(bias, ld, gamma=gamma)
    after = load_with(bias, 4096)
    return before, after, np.array(hist), np.array(loads, dtype=float), np.array(biases)


BEFORE, AFTER, HIST, LOADS, BIASES = _balance_simulation()
IMB_BEFORE, IMB_AFTER = BEFORE.max() / BEFORE.mean(), AFTER.max() / AFTER.mean()
SHARE_12 = BEFORE[:2].sum() / BEFORE.sum() / (2 / N_EXP)      # experts 1+2 vs their fair share
SETTLE = int(np.argmax(HIST < 1.25))                          # first batch with imbalance under 1.25
ANIM_STEPS = 60


def _zero_example():
    """The chapter's zero-expert example: 4 real + 2 zero experts, top-2, hand-made routing."""
    gz = np.random.default_rng(2)
    xz = gz.normal(size=(6, 8))
    ex = [make_swiglu_expert(8, 16, seed=s) for s in range(4)]
    idx = np.array([[0, 1], [0, 4], [4, 5], [2, 3], [5, 4], [1, 5]])
    out, st = moe_layer(xz, ex, idx, np.full((6, 2), 0.5), n_zero_experts=2)
    return xz, idx, out, st["real_expert_calls"]


XZ, IDXZ, OUTZ, CALLS = _zero_example()
N_REAL = 4
ZERO_WORDS = ["The", ",", "the", "eigenvalue", ".", "of"]
CALLS_TOTAL, CALLS_MAX = int(CALLS.sum()), 2 * len(CALLS)
SKIP_TOKEN = int(np.flatnonzero(CALLS == 0)[0])
PASS_DIFF = float(np.abs(OUTZ[SKIP_TOKEN] - XZ[SKIP_TOKEN]).max())

TREND = [(nm, i["total_b"], i["active_b"]) for nm, i in frontier.MODELS.items()
         if "total_b" in i and "active_b" in i and i["total_b"] > 1 and i["total_b"] != i["active_b"]]


def _one_in(name):
    return 1 / frontier.active_fraction(name)


def _closure(block, name):
    fn = block["draw"]
    cells = dict(zip(fn.__code__.co_freevars, fn.__closure__ or ()))
    if name not in cells:
        raise KeyError(f"figure {block['tag']} has no data named {name!r}")
    return cells[name].cell_contents


def _check_against_chapter(figs):
    """Fail loudly if the chapter's figures stop matching the numbers this episode narrates."""
    bal = figs["11.4"]
    if not (np.array_equal(_closure(bal, "before"), BEFORE) and np.array_equal(_closure(bal, "after"), AFTER)
            and np.allclose(_closure(bal, "hist"), HIST)):
        raise ValueError("episode 11: balancing simulation no longer matches figure 11.4")
    if list(_closure(figs["11.5"], "st")["real_expert_calls"]) != list(CALLS):
        raise ValueError("episode 11: zero-expert example no longer matches figure 11.5")
    if list(_closure(figs["11.5"], "words")) != ZERO_WORDS:
        raise ValueError("episode 11: zero-expert words changed in figure 11.5")
    if (_closure(figs["11.1"], "c1"), _closure(figs["11.1"], "c2")) != (C1, C2):
        raise ValueError("episode 11: combination counts no longer match figure 11.1")


# ------------------------------------------------------------------ animations
def _full_canvas(s: V.Slide):
    return s.canvas(0, 0, s.w, s.h, (0, s.w), (0, s.h))      # y runs UP here (0 = bottom)


def anim_combos(s: V.Slide, p: float):
    """Cut 8 experts finer and finer; same shaded share, the combination counter spins up."""
    ax = _full_canvas(s)
    t = p * 4.6
    i = min(int(t), 3)
    within = min(t - i, 1.0) if i < 3 else min((p - 3 / 4.6) * 4.6, 1.0)
    n, k, m = LADDER[i]
    ax.text(0.6, 8.25, f"cut each of 8 experts into {m} piece{'s' if m > 1 else ''}, pick {k}",
            fontsize=28, color=NAVY, fontweight="bold", va="center")
    cols, rows = {1: (8, 1), 2: (8, 2), 4: (8, 4), 8: (16, 4)}[m]
    gx, gy, gw, gh = 0.6, 1.9, 8.2, 5.2
    cw, ch = gw / cols, gh / rows
    rng = np.random.default_rng(1000 * i + int(p * 24))
    on = set(rng.choice(n, k, replace=False).tolist())
    for e in range(n):
        r_, c_ = divmod(e, cols)
        ax.add_patch(mp.Rectangle((gx + c_ * cw + 0.04, gy + gh - (r_ + 1) * ch + 0.04), cw - 0.08, ch - 0.08,
                                  fc=tint(COL["mlp"], 0.3 if e in on else 0.88), ec="white"))
    share = Fraction(k, n)
    ax.text(gx, 1.3, f"{n} experts, each 1/{m} the size  ·  shaded share = {k}/{n} = {share}",
            fontsize=20, color=INK, va="center")
    ax.text(gx, 0.6, "same shaded area = same compute per token", fontsize=20, color=MUTED, style="italic",
            va="center")
    # right: the ladder of counts
    x0 = 10.0
    ax.text(x0, 7.2, "experts", fontsize=20, color=MUTED, va="center")
    ax.text(x0 + 1.9, 7.2, "pick", fontsize=20, color=MUTED, va="center")
    ax.text(17.2, 7.2, "combinations", fontsize=20, color=MUTED, va="center", ha="right")
    q = min(within / 0.6, 1.0)
    if i == 0 or q >= 1.0:
        current = COMBOS[i]                       # exact integer, never a rounded float
    else:
        current = min(int(round(np.exp(np.log(COMBOS[i - 1]) + (np.log(COMBOS[i]) - np.log(COMBOS[i - 1])) * q))),
                      COMBOS[i] - 1)
    for j in range(i + 1):
        y = 6.4 - j * 0.85
        nj, kj, _ = LADDER[j]
        val = COMBOS[j] if j < i else current
        col = COL["mlp"] if j == i else INK
        ax.text(x0 + 0.5, y, f"{nj}", fontsize=24, color=col, va="center", ha="right")
        ax.text(x0 + 2.3, y, f"{kj}", fontsize=24, color=col, va="center", ha="right")
        ax.text(17.2, y, f"{val:,}", fontsize=24, color=col, va="center", ha="right",
                fontweight="bold" if j == i else "normal")
    ax.add_patch(mp.FancyBboxPatch((x0, 0.45), 7.2, 2.0, boxstyle="round,pad=0,rounding_size=0.12",
                                   fc=tint(COL["mlp"], 0.9), ec=COL["mlp"], lw=2))
    ax.text(x0 + 3.6, 1.85, "possible teams for one token", fontsize=20, color=MUTED, ha="center", va="center")
    ax.text(x0 + 3.6, 1.0, f"{current:,}", fontsize=36 if current < 1e12 else 32, color=COL["mlp"],
            fontweight="bold", ha="center", va="center")


def anim_balance(s: V.Slide, p: float):
    """The chapter's simulation: lopsided load bars even out as the per-expert bias is nudged each batch.

    Phase 1 (p < 0.72): batch by batch, steps 0-60. Phase 2: fast-forward to step 400 and morph the bars into
    the chapter's final measurement on a fresh 4,096-token batch (figure 11.4, middle panel)."""
    n_total = len(HIST)
    if p < 0.72:
        f = p / 0.72 * ANIM_STEPS
        s0 = min(int(f), ANIM_STEPS - 1)
        fr = f - s0
        load = LOADS[s0] * (1 - fr) + LOADS[s0 + 1] * fr
        load = load / load.mean()
        bias = BIASES[s0] * (1 - fr) + BIASES[s0 + 1] * fr
        step, q, xmax = s0 + (1 if fr > 0.5 else 0), 0.0, ANIM_STEPS
        title = f"after batch {step}: load per expert (1 = fair share)"
    else:
        q = min((p - 0.72) / 0.2, 1.0)
        step = int(round(ANIM_STEPS + (n_total - 1 - ANIM_STEPS) * q))
        a = LOADS[ANIM_STEPS] / LOADS[ANIM_STEPS].mean()
        load = a + (AFTER / AFTER.mean() - a) * q
        bias = BIASES[step]
        xmax = ANIM_STEPS + (n_total - ANIM_STEPS) * q
        title = (f"after {n_total} nudges, on a fresh batch of {AFTER.sum() // 2:,} tokens" if q >= 1 else
                 f"fast-forward: batch {step}")
    s.text(0.6, 0.65, title, size=26, style="bold", color=NAVY)
    ax = V.style_axes(s.axes(1.1, 1.35, 8.3, 6.3), 18)
    ax.bar(range(1, N_EXP + 1), load, color=E_COLORS, width=0.7)
    ax.axhline(1, color=INK, ls="--", lw=1.5)
    ax.set_ylim(0, 3.3)
    ax.set_xticks(range(1, N_EXP + 1))
    ax.set_xlabel("expert", fontsize=20, color=MUTED)
    s.text(10.6, 1.25, "bias per expert (only used to choose)", size=20, style="bold", color=INK)
    bx = V.style_axes(s.axes(10.9, 1.55, 6.3, 2.6), 16)
    bx.bar(range(1, N_EXP + 1), bias, color=[COL["mlp"] if b < 0 else COL["out"] for b in bias], width=0.7)
    bx.axhline(0, color="#888", lw=1)
    bx.set_ylim(-0.22, 0.22)
    bx.set_xticks(range(1, N_EXP + 1))
    s.text(10.6, 4.95, "imbalance: busiest expert ÷ average", size=20, style="bold", color=INK)
    cx = V.style_axes(s.axes(10.9, 5.25, 6.3, 2.5), 16)
    cx.plot(range(step + 1), HIST[:step + 1], color=COL["attn"], lw=2.5)
    cx.axhline(1, color=INK, ls="--", lw=1.2)
    cx.set_xlim(0, xmax)
    cx.set_ylim(0.8, 3.2)
    cx.set_xlabel("batch", fontsize=16, color=MUTED)
    big = f"{IMB_AFTER:.2f}×" if q >= 1 else f"{HIST[step]:.2f}×"
    cx.text(0.97, 0.78, big, transform=cx.transAxes, ha="right", fontsize=30, color=COL["attn"], fontweight="bold")


def anim_zero(s: V.Slide, p: float):
    """Tokens pick 2 of 4 real + 2 zero experts; zero picks pass straight through; the compute meter lags."""
    ax = _full_canvas(s)
    n = len(ZERO_WORDS)
    t = min(p / 0.9, 1.0) * n
    cur = min(int(t), n - 1)
    within = t - cur if p / 0.9 < 1 else 1.0
    done = [i < cur or (i == cur and within > 0.55) for i in range(n)]
    ty = [7.6 - i * 1.15 for i in range(n)]
    ey = [7.6, 6.45, 5.3, 4.15, 2.4, 1.25]
    names = ["expert 1", "expert 2", "expert 3", "expert 4", "zero expert A", "zero expert B"]
    ax.text(2.3, 8.55, "token", fontsize=20, color=MUTED, va="center", ha="center")
    ax.text(5.9, 8.55, "4 real + 2 zero experts, top 2", fontsize=20, color=MUTED, va="center")
    picks = set(IDXZ[cur].tolist())
    for e in range(6):
        chosen = e in picks
        zero = e >= N_REAL
        fc = (tint(GOLD, 0.55) if zero else tint(COL["mlp"], 0.35)) if chosen else ("#ffffff" if zero else
                                                                                   tint(COL["mlp"], 0.88))
        ax.add_patch(mp.FancyBboxPatch((5.9, ey[e] - 0.38), 3.0, 0.76, boxstyle="round,pad=0,rounding_size=0.1",
                                       fc=fc, ec=GOLD if zero else COL["mlp"], lw=2.5 if chosen else 1.2,
                                       ls="--" if zero else "-"))
        ax.text(7.4, ey[e], names[e], fontsize=20, ha="center", va="center", color=INK,
                fontweight="bold" if chosen else "normal")
    for i, w in enumerate(ZERO_WORDS):
        active = i == cur
        ax.add_patch(mp.FancyBboxPatch((1.2, ty[i] - 0.38), 2.2, 0.76, boxstyle="round,pad=0,rounding_size=0.1",
                                       fc=tint(COL["resid"], 0.75) if active else "#ffffff",
                                       ec=GOLD if active else "#b6bdc9", lw=3 if active else 1.2))
        ax.text(2.3, ty[i], w, fontsize=22, ha="center", va="center", color=INK)
        if done[i]:
            ax.text(0.85, ty[i], f"{CALLS[i]}", fontsize=24, ha="center", va="center", fontweight="bold",
                    color=COL["mlp"] if CALLS[i] else MUTED)
    ax.text(0.85, 8.55, "calls", fontsize=18, color=MUTED, ha="center", va="center")
    for e in IDXZ[cur]:
        zero = e >= N_REAL
        ax.annotate("", (5.85, ey[e]), (3.45, ty[cur]), arrowprops=dict(arrowstyle="-|>", lw=2.5, mutation_scale=22,
                                                                       color=GOLD if zero else COL["mlp"]))
        if within > 0.3:
            ax.annotate("", (10.0, ey[e]), (8.95, ey[e]),
                        arrowprops=dict(arrowstyle="-|>", lw=2.5, mutation_scale=22,
                                        color=GOLD if zero else COL["mlp"]))
            ax.text(10.1, ey[e], "unchanged" if zero else "math", fontsize=18, va="center",
                    color=MUTED if zero else COL["mlp"])
    # compute meter
    mx, mw = 12.0, 5.3
    n_done = sum(done)
    plain = 2 * n_done
    real = int(sum(CALLS[i] for i in range(n) if done[i]))
    ax.text(mx, 7.9, "compute meter: expert calls", fontsize=22, color=NAVY, fontweight="bold", va="center")
    for y, label, val, col in ((6.9, "plain top-2 layer", plain, COL["grey"]),
                               (5.3, "with zero experts", real, COL["mlp"])):
        ax.text(mx, y + 0.35, label, fontsize=20, color=INK, va="center")
        ax.text(mx + mw, y + 0.35, f"{val} of {CALLS_MAX}", fontsize=20, color=col, ha="right", va="center",
                fontweight="bold")
        ax.add_patch(mp.Rectangle((mx, y - 0.45), mw, 0.6, fc="#eceef2", ec="none"))
        ax.add_patch(mp.Rectangle((mx, y - 0.45), mw * val / CALLS_MAX, 0.6, fc=col, ec="none"))
    if p > 0.9:
        ax.text(mx, 3.7, f"{CALLS_TOTAL} of {CALLS_MAX} calls:", fontsize=24, color=INK, va="center")
        ax.text(mx, 3.05, f"{CALLS_TOTAL / CALLS_MAX:.0%} of the expert math", fontsize=24, color=COL["mlp"],
                fontweight="bold", va="center")
        ax.text(mx, 2.3, f"'{ZERO_WORDS[SKIP_TOKEN]}': output − input = {PASS_DIFF:g}", fontsize=20,
                color=MUTED, va="center")


# ------------------------------------------------------------------ the episode
def build() -> Episode:
    doc = record(CHAPTER)
    figs = {t: doc.figure_by_tag(t) for t in ("11.1", "11.2", "11.3", "11.4", "11.5", "11.6")}
    _check_against_chapter(figs)
    f_fine, f_count, f_shared, f_bal, f_zero, f_trend = (figs[t] for t in sorted(figs))

    agenda = ["Fine-grained experts: same compute, far more combinations",
              "The shared expert: a front desk every token visits",
              "Load balancing: avoiding routing collapse",
              "Zero experts: easy tokens skip the math",
              "The trend: total parameters soar, active ones barely move"]
    ep = Episode("11", TITLE, speech=SPEECH)
    # The full title wraps onto two lines at 48 pt and collides with the subtitle in the shared card layout
    # (see report.md), so the card shows the short title and carries the four words in its subtitle.
    card = lambda active=None: Still(lambda: V.card_episode(  # noqa: E731
        "11", "Better experts", "Fine-grained, shared, balanced and zero: four upgrades to Mixture of Experts",
        agenda, active), full=True)
    sec = lambda k, t, line: Still(lambda: V.card_section(k, t, line), full=True)  # noqa: E731
    mix_t, mix_a = MIX["total"] / 1e9, MIX["active"] / 1e9

    # ---- intro
    ep.add("Welcome to episode eleven of LLM Architectures, Step by Step. Last time we met Mixture of Experts. "
           "Today we make those experts better, with four upgrades that turn the basic recipe into the one "
           "behind models like DeepSeek V3 and Kimi K3.", card())
    ep.add("Here is the plan. First, fine-grained experts: cut each expert into smaller pieces. Second, the "
           "shared expert, a front desk that every token visits. Third, load balancing, so that no expert is "
           "overworked while others sit idle.", card(0))
    ep.add("Fourth, zero experts, which let easy tokens skip the math entirely. And finally, the trend that "
           "all of this created across the newest models.", card(3))
    ep.add("First, a quick look back. In episode ten, we replaced the one big MLP with many expert MLPs, and a "
           "router that sends each token to only k of them. That split two budgets apart: total parameters "
           "decide weight memory, and active parameters decide compute. Mixtral holds "
           f"{mix_t:.1f} billion weights, but each token computes with only {mix_a:.1f} billion. And from "
           "episode zero, remember that compute per token is about two FLOPs per weight actually used.",
           Still(lambda: V.slide_callout("recap", "Last time", [
               "**Episode 10:** a router sends each token to only *k* of many expert MLPs.",
               f"Total parameters → memory; active parameters → compute. Mixtral: **{mix_t:.1f} B** total, "
               f"**{mix_a:.1f} B** active.",
               "**Episode 0:** compute per token ≈ 2 FLOPs per weight the token actually uses."])))

    # ---- 11.1
    s1 = "11.1  Fine-grained experts (DeepSeekMoE, 2024)"
    ep.add("Part one. Fine-grained experts, from DeepSeekMoE in 2024.",
           sec("Part 1", "Fine-grained experts (DeepSeekMoE, 2024)", "Same compute, many more ways to combine "
               "knowledge"), section=s1)
    ep.add("With only eight big experts, each one has to cover a mix of unrelated knowledge. The guide calls "
           "this knowledge hybridity. Picture a kitchen with just eight cooks. Each one has to handle pastry, "
           "sauces and grilling, so nobody gets really good at any single thing.",
           Still(lambda: V.slide_callout("analogy", "Knowledge hybridity", [
               "8 big experts → each one must cover a **mix of unrelated knowledge**.",
               "Like a kitchen with only 8 cooks: everyone does pastry, sauces *and* grilling."])))
    ep.add("DeepSeekMoE's fix is simple. Cut every expert into m smaller ones, and pick m times as many. Each "
           "small expert holds one over m of the weights, and we pick m times as many of them. So the compute per "
           "token stays exactly the same.",
           Still(lambda: V.slide_statement("Cut each expert into **m** pieces, pick **m ×** as many",
                                           "Each piece is 1/m the size, so the compute per token is unchanged.")))
    ep.add(f"On the left is the original layout: eight experts, and the router picks two. How many different "
           f"pairs could a token get? Eight choose two, which is just {C1} combinations.",
           FigureView(f_fine, spot=(0.0, 0.0, 0.47, 0.62)))
    ep.add(f"On the right, the same weights are cut into {LADDER[-1][0]} smaller experts, and the router picks "
           f"{LADDER[-1][1]}. The shaded area is the same on both sides, so the compute per token is the same. "
           f"But the number of combinations is now about {C2 / 1e12:.0f} trillion.",
           FigureView(f_fine, spot=(0.52, 0.0, 1.0, 0.62)))
    ep.add(f"Watch the count grow as we cut finer. Cut each expert in two: {LADDER[1][0]} experts, pick "
           f"{LADDER[1][1]}, and there are {_say_int(COMBOS[1])} combinations. Cut in four: {LADDER[2][0]} "
           f"experts, pick {LADDER[2][1]}, about {COMBOS[2] / 1e6:.1f} million. Cut in eight, and the counter "
           f"climbs to about {C2 / 1e12:.0f} trillion. The compute never changed; only the number of ways to mix "
           "knowledge did.", Anim(anim_combos, fps=15))
    ep.add("Why does that help? With so many possible teams, each small expert can afford to focus on a narrow "
           "kind of knowledge, and the router assembles the right team for each token. Instead of eight "
           "all-round cooks, the kitchen now has many specialists, and every dish gets its own crew.",
           Still(lambda: V.slide_callout("idea", "Why more combinations help", [
               "Many small experts can each **specialise** in a narrow kind of knowledge.",
               "The router assembles the right team for each token.",
               f"Same compute: {C1} possible teams → {C2:.2e} possible teams.".replace("e+14", " × 10¹⁴")])))
    ep.add(f"The project's tests check this count. The test called fine grained experts give vastly more "
           f"combinations compares {C1} for the old layout with about {C2 / 1e14:.1f} times ten to the fourteen "
           "for the new one.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_fine_grained_experts_give_vastly_more_combinations`",
               f"{C1} vs {C2 / 1e14:.1f} × 10¹⁴."])))
    ep.add(f"The industry ran with this idea. Mixtral used {MIX_EXPERTS} experts per layer. DeepSeek V3 uses "
           f"{DS3['experts']}, Kimi K2 {KIMI_K2_EXPERTS}, Qwen 3.5 {QWEN_EXPERTS}, and Kimi K3 "
           f"{K3['experts']}. These are the counts as reported for each model.", FigureView(f_count))
    ep.add(f"From {MIX_EXPERTS} to {K3['experts']} is a factor of {K3['experts'] // MIX_EXPERTS}. Each of those "
           f"experts is small, and each token still visits only a handful of them: Kimi K3 picks "
           f"{K3['top_k']} of its {K3['experts']}.", FigureView(f_count, spot=(0.79, 0.09, 0.99, 0.97)))

    # ---- 11.2
    s2 = "11.2  The shared expert: a front desk every token visits"
    ep.add("Part two. The shared expert: a front desk that every token visits.",
           sec("Part 2", "The shared expert: a front desk every token visits",
               "Common knowledge lives in one place, so routed experts can specialise"), section=s2)
    ep.add("Some knowledge is needed by every token. Grammar is the classic example. With routed experts only, "
           "that common knowledge would have to be learned again and again, inside many different experts. "
           "That wastes weights, and it gets in the way of specialising.",
           Still(lambda: V.slide_callout("why", "The problem", [
               "Some knowledge, such as **grammar**, is needed by every token.",
               "With routed experts only, it is **re-learned inside many experts**."])))
    ep.add("Think of a hospital. Every patient first stops at the front desk, which handles the paperwork "
           "everyone needs. Then they are sent on to the specialists they actually need. The shared expert is "
           "that front desk.",
           Still(lambda: V.slide_callout("analogy", "Picture it", [
               "Every patient stops at the **front desk** first: the paperwork everyone needs.",
               "Then on to the **specialists** they actually need.",
               "Shared expert = front desk. Routed experts = specialists."])))
    ep.add("Here is DeepSeek V3's MoE layer. Every token travels down two paths at the same time.",
           FigureView(f_shared))
    ep.add("On top, the shared expert. Every token always visits it, with no router involved. It holds the "
           "common knowledge once, for everyone.", FigureView(f_shared, spot=(0.17, 0.0, 0.84, 0.36)))
    ep.add(f"Below, the router. DeepSeek V3 scores its experts with a sigmoid plus a bias, which we will meet "
           f"in part three, and keeps the top {DS3['top_k']} of {DS3['experts']} small routed experts. These "
           "handle everything specific to this token.", FigureView(f_shared, spot=(0.17, 0.5, 0.79, 1.0)))
    ep.add(f"Finally, the two paths meet. The shared expert's output is added to the weighted outputs of the "
           f"{DS3['top_k']} routed experts. One sum, one output.",
           FigureView(f_shared, spot=(0.8, 0.27, 1.0, 0.62)))
    ep.add(f"Put together, DeepSeek V3 has {DS3['experts']} routed experts plus one shared, picks "
           f"{DS3['top_k']} per token, and ends up with {DS3['total_b']} billion parameters in total but only "
           f"{DS3['active_b']} billion active. That is about one weight in {_one_in('DeepSeek V3'):.0f} doing "
           "work for each token. The guide also reports that an early 16 billion parameter DeepSeekMoE matched "
           "Llama 2 7B with about 40 percent of the compute.",
           Still(lambda: V.slide_table(["DeepSeek V3", "value"], [
               ["routed experts", f"{DS3['experts']}"], ["shared experts", "1 (always on)"],
               ["routed experts picked per token", f"{DS3['top_k']}"],
               ["total parameters (memory)", f"{DS3['total_b']} B"],
               ["active parameters (compute)", f"{DS3['active_b']} B  ≈ 1 weight in "
                                               f"{_one_in('DeepSeek V3'):.0f}"],
               ["DeepSeekMoE 16 B vs Llama 2 7B", "matched it with ≈ 40 % of the compute"]],
               widths=[3.0, 3.0], size=24)))
    ep.add("The tests check the front desk too. Every token gets exactly two routed calls plus one shared call. "
           "And removing the shared expert subtracts exactly its output, nothing more.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_shared_expert_sees_every_token`",
               "Every token: exactly 2 routed + 1 shared expert call.",
               "Removing the shared expert subtracts exactly its output."])))

    # ---- 11.3
    s3 = "11.3  Load balancing: avoiding routing collapse"
    ep.add("Part three. Load balancing, or how to avoid routing collapse.",
           sec("Part 3", "Load balancing: avoiding routing collapse",
               "The auxiliary loss, and DeepSeek V3's loss-free bias"), section=s3)
    loop = ["A few experts happen to be **slightly better** early in training.",
            "So the router sends them **more tokens**.",
            "So they **train more** and get better still.",
            "Soon a handful do all the work; the rest, and their GPUs, **sit idle**."]
    ep.add("Here is the danger. Early in training, a few experts happen to be slightly better. So the router "
           "sends them more tokens. So they train more, and get better still. It is a rich get richer loop.",
           Still(lambda: V.slide_list("Routing collapse: a rich-get-richer loop", loop, "steps", active=2,
                                      size=32)))
    ep.add("Soon a handful of experts do all the work, while the rest, and the GPUs that hold them, sit idle. "
           "We paid memory for every expert, but only a few of them earn their keep.",
           Still(lambda: V.slide_list("Routing collapse: a rich-get-richer loop", loop, "steps", active=3,
                                      size=32)))
    ep.add("The classic fix comes from the Switch Transformer. Add an extra penalty to the training loss, "
           "called the auxiliary loss. For each expert i, f i is the share of picks it received, and P i is its "
           "average router probability. Multiply them, add over all N experts, and multiply by N.",
           Still(lambda: V.slide_equation(
               r"\mathcal{L}_{aux} = N\sum_{i=1}^{N} f_i\,P_i",
               "$f_i$: share of picks sent to expert i.   $P_i$: its average router probability.", size=48)))
    ep.add(f"Let us check it with {N_EXP} experts. If routing is perfectly balanced, every f and every P is one "
           f"eighth. Eight times eight times one sixty-fourth gives exactly {AUX_BAL:.0f}. If one expert takes "
           f"everything, its f and P are both one, and the loss is {AUX_COL:.0f}, which is N. So the penalty "
           "is smallest when the load is even.",
           Still(lambda: V.slide_table(["routing (N = 8)", "$f_i$", "$P_i$", "aux loss"], [
               ["perfectly balanced", "1/8 each", "1/8 each", f"**{AUX_BAL:.2f}**"],
               ["one expert takes all", "1 for expert 1, else 0", "1 for expert 1, else 0", f"**{AUX_COL:.2f}** (= N)"]],
               widths=[2.2, 2.2, 2.2, 1.6], size=24)))
    ep.add("There is a catch. This extra loss pulls the model away from its real job, which is predicting the "
           "next token well. The tests confirm the two endpoints: one when balanced, and large when collapsed.",
           Still(lambda: V.slide_callout("warn", "The catch", [
               "The auxiliary loss competes with the real job: **predicting the next token well**.",
               f"`test_aux_loss_is_one_when_balanced_and_large_when_collapsed`: {AUX_BAL:.2f} vs {AUX_COL:.2f}."])))
    steps = ["**Score:** $s_i$ = sigmoid($x \\cdot W_r$)$_i$ for every expert.",
             "**Choose** the top-k by $s_i + b_i$ (the bias only affects this choice).",
             "**Weight** the chosen experts by $s_i$ / Σ $s_{chosen}$ (no bias here).",
             "**Nudge:** after the batch, $b_i$ ← $b_i$ + γ · sign(mean load − $load_i$)."]
    ep.add("DeepSeek V3 found a way to balance without any extra loss. Give every expert a bias, a single "
           "number. The bias is added to the expert's score only when choosing the top k. After each batch, "
           "nudge the bias of overloaded experts down, and of idle experts up, by a small fixed step.",
           Still(lambda: V.slide_statement("A bias per expert, used **only to choose**",
                                           "Busy experts: bias down. Idle experts: bias up. No extra loss.")))
    ep.add("Step by step. First, score: each expert's score is a sigmoid of the token times the router matrix. "
           "Second, choose the top k by score plus bias. The bias only affects this choice.",
           Still(lambda: V.slide_list("DeepSeek V3's auxiliary-loss-free balancing", steps, "steps", active=1,
                                      size=32)))
    ep.add("Third, weight the chosen experts by their raw scores, divided by the sum of the chosen scores. There "
           "is no bias in this step. So the bias changes who is picked, but never how much their outputs count.",
           Still(lambda: V.slide_list("DeepSeek V3's auxiliary-loss-free balancing", steps, "steps", active=2,
                                      size=32)))
    ep.add("Fourth, nudge. After the batch, each bias moves by a small step called gamma: up if the expert got "
           "less than the average load, down if it got more. It works like a thermostat for each expert.",
           Still(lambda: V.slide_list("DeepSeek V3's auxiliary-loss-free balancing", steps, "steps", active=3,
                                      size=32)))
    ep.add(f"Now the guide's simulation, the same one the test runs. The router strongly favours experts one and "
           f"two. With the bias at zero, those two get about {SHARE_12:.1f} times their fair share, and the "
           f"busiest expert carries {IMB_BEFORE:.2f} times the average load.",
           FigureView(f_bal, cam=(0.0, 0.0, 0.62, 1.0), spot=(0.0, 0.0, 0.27, 1.0)))
    ep.add("Watch the bias at work, one batch at a time. Experts one and two are overloaded, so their bias "
           f"drops. The idle experts get a lift. Within about {SETTLE} batches the bars have nearly levelled "
           "out, and from then on they hover around the dashed line. Then we fast forward to the end of the run.",
           Anim(anim_balance, fps=15))
    ep.add(f"After 400 nudges, measured on a fresh batch of {_say_int(int(AFTER.sum() // 2))} tokens, every expert sits close to "
           f"the dashed line. The imbalance has dropped from {IMB_BEFORE:.2f} to {IMB_AFTER:.2f}.",
           FigureView(f_bal, cam=(0.0, 0.0, 0.62, 1.0), spot=(0.33, 0.0, 0.6, 1.0)))
    ep.add("The right panel tracks the imbalance batch by batch. It falls fast in the first few dozen steps, "
           "then wobbles just above one for the rest of the run, because each batch is a small random sample.",
           FigureView(f_bal, spot=(0.66, 0.0, 1.0, 1.0)))
    ep.add("DeepSeek found better models and better balance with this method. It is now used by DeepSeek, Kimi, "
           "GLM, MiniMax and StepFun. Two tests pin it down: the bias changes who is picked but never how much "
           "they count, and the balancing evens out a lopsided router.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_bias_changes_who_is_picked_but_never_how_much_they_count`",
               "`test_aux_loss_free_balancing_evens_out_a_lopsided_router`",
               "Used by DeepSeek, Kimi, GLM, MiniMax and StepFun."])))

    # ---- 11.4
    s4 = "11.4  Zero experts (Meituan LongCat)"
    ep.add("Part four. Zero experts, from Meituan's LongCat.",
           sec("Part 4", "Zero experts (Meituan LongCat)", "Some tokens skip the expert math entirely"),
           section=s4)
    ep.add("A comma does not need the same math as a hard technical word. Yet in a normal MoE layer, every "
           f"token pays for exactly k experts. LongCat 2.5 changes that by adding {LONGCAT['zero_experts']} zero "
           f"experts beside its {LONGCAT['experts']} real ones.",
           Still(lambda: V.slide_statement("A comma does not need the same math as *eigenvalue*",
                                           f"LongCat 2.5: {LONGCAT['experts']} real experts + "
                                           f"**{LONGCAT['zero_experts']} zero experts**")))
    ep.add("A zero expert has no weights at all. It simply hands the token back unchanged. So it costs no "
           "compute and no memory. The router learns to send easy tokens there, so easy tokens spend less.",
           Still(lambda: V.slide_callout("idea", "What a zero expert is", [
               "**No weights.** It returns the token unchanged.",
               "Costs **no compute** and **no memory**.",
               "The router learns to send **easy tokens** there."])))
    ep.add("Here is a small example run through the project's code: four real experts, two zero experts, and "
           "each token picks two. The first word goes to two real experts. The comma gets one real expert and "
           "one zero expert. The second the picks two zero experts, so it skips the expert math entirely. Watch "
           "the compute meter fall behind the plain layer.", Anim(anim_zero, fps=15))
    ep.add(f"Here is the tally as a chart. Real expert calls per token: "
           f"{', '.join(_say_int(int(c)) for c in CALLS)}. That is {CALLS_TOTAL} calls instead of {CALLS_MAX}, "
           f"so {1 - CALLS_TOTAL / CALLS_MAX:.0%} of the expert math was skipped. The hard word, eigenvalue, "
           "still gets two full experts.", FigureView(f_zero))
    ep.add("The routing here was made by hand for the example; in a real model the router learns it. And the "
           "tokens with zero calls are not lost. A zero expert returns its input, so the token passes through "
           "unchanged. The test called zero experts return the token and cost no math checks exactly this.",
           FigureView(f_zero, spot=(0.33, 0.72, 0.87, 0.99)))
    ep.add("This makes compute per token variable. LongCat Flash, with 560 billion parameters, activates "
           "between 18.6 and 31.3 billion per token, about 27 billion on average.",
           Still(lambda: V.slide_statement("LongCat Flash (560 B): **18.6 B to 31.3 B** active per token",
                                           "about 27 B on average: easy tokens spend less")))

    # ---- 11.5
    s5 = "11.5  The trend"
    ep.add("Part five. The trend.", sec("Part 5", "The trend", "Total parameters soar; active parameters barely "
                                                             "move"), section=s5)
    cam6 = (0.0, 0.085, 1.0, 1.0)
    ep.add("Let us zoom out. This chart plots total parameters across, and active parameters per token up, "
           "both on log scales. The dashed line is a dense model, where active equals total.",
           FigureView(f_trend, cam=cam6))
    ep.add("Llama 3.1 8B and Gemma 4 sit right on the dashed line. They are dense, so every weight works for "
           "every token.", FigureView(f_trend, cam=cam6, spot=(0.2, 0.35, 0.432, 0.56)))
    mixtral = frontier.MODELS["Mixtral 8x7B"]
    ep.add(f"Mixtral stepped off the line: {mixtral['total_b']} billion total, {mixtral['active_b']} billion "
           f"active. That is about one weight in {_one_in('Mixtral 8x7B'):.1f} working for each token.",
           FigureView(f_trend, cam=cam6, spot=(0.41, 0.45, 0.54, 0.57)))
    ep.add("Then the frontier moved far to the right. DeepSeek V3, DeepSeek V4 Pro and Kimi K3 hug the dotted "
           f"line, which marks one weight in 27. Kimi K3 holds {K3['total_b'] / 1000:.1f} trillion parameters, "
           f"but uses only {K3['active_b']} billion per token.",
           FigureView(f_trend, cam=(0.55, 0.2, 1.0, 0.75)))
    rows = [[nm, f"{tot:g} B", f"{act:g} B", f"1 in {_one_in(nm):.1f}" if _one_in(nm) < 10 else
             f"1 in {_one_in(nm):.0f}"] for nm, tot, act in TREND]
    grow_t = K3["total_b"] / mixtral["total_b"]
    grow_a = K3["active_b"] / mixtral["active_b"]
    ep.add(f"Here are the numbers. From Mixtral to Kimi K3, total parameters grew about {grow_t:.0f} fold, from "
           f"{mixtral['total_b']:.0f} billion to {K3['total_b'] / 1000:.1f} trillion. Active parameters grew only "
           f"about {grow_a:.0f} fold, from about {mixtral['active_b']:.0f} billion to {K3['active_b']} billion. "
           "Many models now use about one weight in 20 to 30 per token.",
           Still(lambda: V.slide_table(["model", "total", "active", "weights used per token"], rows,
                                       widths=[2.0, 1.3, 1.3, 2.4], highlight=len(rows) - 1, size=26)))
    ep.add("This is the trade from episode ten, pushed to the limit: memory grows enormously, while compute per "
           "token grows slowly. Fine-grained, shared, balanced and zero experts are the parts these giant "
           "models are built from.",
           Still(lambda: V.slide_statement(f"Total: {mixtral['total_b']:.0f} B → {K3['total_b'] / 1000:.1f} T.  "
                                           f"Active: ≈ {mixtral['active_b']:.0f} B → {K3['active_b']} B.",
                                           "Memory soars; compute per token barely moves.")))

    # ---- recap + outro
    ep.add("Let us recap. Fine-grained experts cut each expert into smaller ones and pick more of them: same "
           "compute, vastly more combinations. A shared expert holds common knowledge once, so routed experts "
           "can specialise. DeepSeek V3's bias balances the load without an extra loss, changing who is picked "
           "but never how much they count. And zero experts let easy tokens skip the math.",
           Still(lambda: V.slide_callout("recap", "Recap", [
               f"**Fine-grained:** cut experts smaller, pick more: same compute, {C1} → {C2:.1e} "
               "combinations.".replace("e+14", " × 10¹⁴"),
               "**Shared expert:** a front desk for common knowledge; routed experts specialise.",
               f"**Bias balancing:** changes *who* is picked, never *how much* they count ({IMB_BEFORE:.2f}× → "
               f"{IMB_AFTER:.2f}×).",
               f"**Zero experts:** easy tokens skip the math ({CALLS_TOTAL} of {CALLS_MAX} calls in our example)."])),
           section="Recap")
    ep.add("So far we have reworked attention and the MLP. Next time we rewire the residual stream itself, with "
           "mHC and attention residuals. See you in episode twelve.",
           Still(lambda: V.card_section("Next: Episode 12", "Rewiring the residual stream",
                                        "mHC and attention residuals"), full=True))
    return ep
