"""Episode 12 · Rewiring the residual stream (guide Chapter 12): hyper-connections, mHC, attention residuals.

Every number is recomputed here with the chapter's own seeds and `llm_arch.residuals`, so the narration,
the animations and the guide's figures always agree.
"""
from __future__ import annotations

import matplotlib.patches as mpatches
import numpy as np
from matplotlib import colormaps

from guide import ch_frontier
from guide.draw import COL, tint
from llm_arch.norms import rms_norm
from llm_arch.residuals import (attention_residual_input, block_attention_residual_input, hyper_connection_layer,
                                is_doubly_stochastic, plain_residual_stream, propagate_through_junctions,
                                sinkhorn_knopp)
from tutor import visuals as V
from tutor.episode import Anim, Episode, FigureView, Still
from tutor.recorder import record

KEY, ORDER, CHAPTER = "12", 12, ch_frontier.residual_stream
WORDS = (1350, 2000)

INK, MUTED, NAVY, GOLD = V.INK, V.MUTED, V.NAVY, V.GOLD
TITLE = "Rewiring the residual stream"
SUBTITLE = "Four lanes, junctions that cannot amplify, and layers that choose what to read"
AGENDA = ["The problem: every edit is added at weight exactly 1",
          "Hyper-connections: four lanes instead of one",
          "mHC: junctions that cannot amplify (DeepSeek V4)",
          "Attention residuals: each layer chooses what to read (Kimi K3)"]
NEXT = ("Next: Episode 13", "New lookup and new output: Engram, MTP, diffusion",
        "A phrase book at the entrance, and more than one token per pass")

SPEECH = [(r"\bmHC\b", "M H C"), (r"\bSinkhorn-Knopp\b", "sink horn nop"), (r"\bSinkhorn\b", "sink horn"),
          (r"\bKimi\b", "kimmy"), (r"\bK3\b", "K three"), (r"\bV4\b", "V four"), (r"\bDeepSeek\b", "Deep Seek"),
          (r"\bGPT-2\b", "G P T two"), (r"\bMLP\b", "M L P"), (r"(?<!')\bd\b", "D"), (r"\bpre\b", "pree"),
          (r"\b1\.000\b", "one point zero zero zero")]

# ------------------------------------------------------------------ numbers (chapter seeds, llm_arch code)
# 12.1 plain stream: 64 layers, each adding a unit-length edit in a random direction
_g = np.random.default_rng(4)
_EDITS = [e / np.linalg.norm(e) for e in (_g.normal(size=32) for _ in range(64))]
STATES = plain_residual_stream(np.zeros(32), [lambda _x, e=e: e for e in _EDITS])
NORMS = np.array([np.linalg.norm(s) for s in STATES])
END_LEN = float(NORMS[-1])
END_SHARE_PCT = 100 / END_LEN

# 12.2 hyper-connection write step (the test's post = [1, 0, 0.5, 0])
HC_POST = [1.0, 0.0, 0.5, 0.0]
HC_BEFORE = np.ones((4, 3))
HC_AFTER = hyper_connection_layer(HC_BEFORE, lambda _x: np.ones(3), pre=[0.25] * 4, post=HC_POST,
                                  junction=np.eye(4))
AMP_60 = 1.1 ** 60

# 12.3 Sinkhorn-Knopp on the chapter's 4 x 4 junction
RAW = np.round(np.random.default_rng(7).normal(size=(4, 4)) * 1.2, 1)
J = sinkhorn_knopp(RAW, 500)   # fixed 500 rounds, as the on-screen label says (the default stops at tol)
J_OK = is_doubly_stochastic(J)
J_SPEC = float(np.linalg.norm(J, 2))
SK_ROWS1 = sinkhorn_knopp(RAW, 0) / sinkhorn_knopp(RAW, 0).sum(1, keepdims=True)   # panel 2: rows divided once


def _row_miss(k: int) -> float:
    """Worst row sum's distance from 1 after k full rounds (columns are exactly 1 after each round)."""
    return float(np.abs(sinkhorn_knopp(RAW, k).sum(1) - 1).max())


SK_STAGES = [("the learned numbers (raw)", RAW, "raw", 0),
             ("step 1: exponentiate, so all are positive", sinkhorn_knopp(RAW, 0), "exp", 0)]
for _k in range(1, 6):
    _m = sinkhorn_knopp(RAW, _k - 1)
    SK_STAGES.append(("step 2: divide each row by its sum", _m / _m.sum(1, keepdims=True), "rows", _k))
    SK_STAGES.append(("step 3: divide each column by its sum", sinkhorn_knopp(RAW, _k), "cols", _k))
SK_STAGES.append(("500 rounds later: the junction J", J, "done", 500))

# 12.3 amplification race: 64 junctions slightly above the identity, raw vs after Sinkhorn
_gg = np.random.default_rng(0)
_RAWS = [np.log(np.eye(4) + np.abs(_gg.normal(0, 0.05, (4, 4)))) for _ in range(64)]
_H0 = _gg.normal(size=(4, 16))
FREE = np.array(propagate_through_junctions(_H0, [np.exp(r) for r in _RAWS]))
FREE = FREE / FREE[0]
MHC = np.array(propagate_through_junctions(_H0, [sinkhorn_knopp(r) for r in _RAWS]))
MHC = MHC / MHC[0]
FREE_STRETCH = float(np.mean([np.linalg.norm(np.exp(r), 2) for r in _RAWS]))

# 12.4 attention residuals over 12 earlier outputs (embedding + layers 1-11)
_ga = np.random.default_rng(9)
PREV = _ga.normal(size=(12, 16))
_, W_PICK = attention_residual_input(PREV, 5 * rms_norm(PREV[1]))
_ga.normal(size=16)                                   # the chapter's random-query draw, kept for the same stream
_, W_BLK, N_BLOCKS = block_attention_residual_input(PREV, _ga.normal(size=16), block_size=4)
NAMES12 = ["emb"] + [str(i) for i in range(1, 12)]


def _pct(x: float) -> str:
    return f"{100 * x:.0f} percent"


# ------------------------------------------------------------------ animations
def anim_stream(s: V.Slide, p: float):
    """The plain residual stream growing layer by layer (plain_residual_stream, 64 unit edits)."""
    k = min(int(round(p * 64)), 64)
    s.text(0.6, 0.7, "64 layers, each adding an edit of length exactly 1", size=28, style="bold", color=NAVY)
    ax = V.style_axes(s.axes(1.2, 1.3, 9.4, 6.2), 17)
    xs = np.arange(65)
    ax.plot(xs, np.sqrt(xs), color=COL["grey"], ls="--", lw=2, label="√layer")
    ax.plot(xs[:k + 1], NORMS[:k + 1], color=COL["resid"], lw=4, label="length of the stream")
    ax.scatter([k], [NORMS[k]], s=140, color=COL["resid"], zorder=3)
    ax.set_xlim(0, 65)
    ax.set_ylim(0, 8.5)
    ax.set_xlabel("layer", fontsize=18, color=MUTED)
    ax.legend(fontsize=17, frameon=False, loc="upper left")

    x0 = 11.6
    s.text(x0, 1.7, f"after layer {k}", size=30, style="bold", color=INK)
    s.text(x0, 2.7, f"stream length  {NORMS[k]:.2f}", size=26, color=COL["resid"])
    share = 1 / NORMS[k] if k else 1.0
    s.text(x0, 3.5, f"newest edit's share  {share:.0%}", size=26, color=COL["warn"])
    scale = 0.75
    s.text(x0, 4.7, "the stream", size=20, color=MUTED)
    s.box(x0, 4.95, max(NORMS[k], 0.02) * scale, 0.55, fc=COL["resid"])
    s.text(x0, 6.15, "one edit", size=20, color=MUTED)
    s.box(x0, 6.4, 1.0 * scale, 0.55, fc=COL["warn"])
    if p > 0.95:
        s.text(x0, 7.9, "each edit becomes a thin sliver", size=22, style="italic", color=INK)


def _cell_grid(ax, M, x0, y0, c, kind, fs=24):
    raw = kind == "raw"
    cmap = colormaps["RdBu_r" if raw else "Greens"]
    lo, hi = (-3.0, 3.0) if raw else (0.0, max(1.0, float(M.max())))
    for r in range(4):
        for cc in range(4):
            v = float(M[r, cc])
            col = cmap((v - lo) / (hi - lo) * (1.0 if raw else 0.85))
            ax.add_patch(mpatches.Rectangle((x0 + cc * c, y0 + r * c), c, c, fc=col, ec="white", lw=2))
            dark = (not raw) and (v - lo) / (hi - lo) > 0.6
            ax.text(x0 + (cc + 0.5) * c, y0 + (r + 0.5) * c, f"{v:.1f}" if raw else f"{v:.2f}", ha="center",
                    va="center", fontsize=fs, color="white" if dark else INK)
    ax.add_patch(mpatches.Rectangle((x0, y0), 4 * c, 4 * c, fc="none", ec="#8a909c", lw=2))


def anim_sinkhorn(s: V.Slide, p: float):
    """Sinkhorn-Knopp on the chapter's 4 x 4 junction: alternate row and column normalisation."""
    n = len(SK_STAGES)
    i = min(int(p * (n + 1)), n - 1)          # the final stage holds for two slots
    title, M, kind, rnd = SK_STAGES[i]
    s.text(0.6, 0.7, "Sinkhorn-Knopp on a real 4 × 4 junction", size=28, style="bold", color=NAVY)
    ax = s.canvas(0.0, 0.0, s.w, s.h, (0, s.w), (s.h, 0))
    c, x0, y0 = 1.3, 1.2, 1.45
    _cell_grid(ax, M, x0, y0, c, kind)
    if kind != "raw":
        rs, cs = M.sum(1), M.sum(0)
        for r in range(4):
            ok = abs(rs[r] - 1) < 0.01
            ax.text(x0 + 4 * c + 0.2, y0 + (r + 0.5) * c, f"{rs[r]:.2f}", va="center", fontsize=22,
                    fontweight="bold" if kind == "rows" else "normal", color=COL["out"] if ok else COL["warn"])
        for cc in range(4):
            ok = abs(cs[cc] - 1) < 0.01
            ax.text(x0 + (cc + 0.5) * c, y0 + 4 * c + 0.4, f"{cs[cc]:.2f}", ha="center", va="center", fontsize=22,
                    fontweight="bold" if kind == "cols" else "normal", color=COL["out"] if ok else COL["warn"])
        ax.text(x0 + 4 * c + 0.2, y0 - 0.25, "row sums", fontsize=17, color=MUTED, va="center")
        ax.text(x0, y0 + 4 * c + 0.95, "column sums", fontsize=17, color=MUTED, va="center")

    x1 = 9.6
    s.rich(x1, 1.5, f"**{title}**", size=26, width=7.8, color=INK)
    if kind in ("rows", "cols"):
        s.text(x1, 3.2, f"round {rnd}", size=26, color=MUTED)
    if kind == "cols":
        s.text(x1, 4.2, f"worst row sum misses 1 by {_row_miss(rnd):.3f}", size=23, color=COL["warn"])
    if kind == "rows":
        s.text(x1, 4.2, "rows are 1 now; the columns drift", size=23, color=MUTED)
    if kind == "done":
        s.text(x1, 3.2, "every row and column sums to 1", size=24, color=COL["out"])
        s.text(x1, 4.0, f"doubly stochastic: {J_OK}", size=24, color=INK)
        s.text(x1, 4.8, f"spectral norm: {J_SPEC:.3f}", size=24, color=INK)
    s.text(x1, 7.3, "orange: not yet 1     green: 1.00", size=20, style="italic", color=MUTED)


def anim_race(s: V.Slide, p: float):
    """Signal size through 64 junctions: unconstrained (slightly above identity) vs the same after Sinkhorn."""
    k = min(int(round(p * 64)), 64)
    s.text(0.6, 0.7, "signal size passing through 64 junctions", size=28, style="bold", color=NAVY)
    ax = V.style_axes(s.axes(1.4, 1.3, 9.6, 6.3), 17)
    xs = np.arange(65)
    ax.plot(xs[:k + 1], FREE[:k + 1], color=COL["warn"], lw=4, label="unconstrained junctions")
    ax.plot(xs[:k + 1], MHC[:k + 1], color=COL["out"], lw=4, label="mHC: same junctions after Sinkhorn")
    ax.scatter([k, k], [FREE[k], MHC[k]], s=120, color=[COL["warn"], COL["out"]], zorder=3)
    ax.set_yscale("log")
    ax.set_xlim(0, 65)
    ax.set_ylim(0.3, 1.5e4)
    ax.set_xlabel("layer", fontsize=18, color=MUTED)
    ax.set_ylabel("size ÷ start (log scale)", fontsize=18, color=MUTED)
    ax.legend(fontsize=16, frameon=False, loc="upper left")

    x0 = 12.0
    s.text(x0, 1.8, f"after layer {k}", size=30, style="bold", color=INK)
    s.text(x0, 3.0, "unconstrained", size=22, color=MUTED)
    s.text(x0, 4.0, f"{FREE[k]:,.1f}×" if FREE[k] < 100 else f"{FREE[k]:,.0f}×", size=44, style="bold",
           color=COL["warn"])
    s.text(x0, 5.2, "mHC", size=22, color=MUTED)
    s.text(x0, 6.2, f"{MHC[k]:.2f}×", size=44, style="bold", color=COL["out"])
    s.text(x0, 7.6, f"average stretch per junction ≈ {FREE_STRETCH:.2f}", size=19, color=MUTED)


def anim_attres(s: V.Slide, p: float):
    """A layer's softmax shares over 12 earlier outputs as its query aligns with layer 1's output.

    The query stays at zero while the narration explains the uniform one-twelfth shares (first ~45 % of
    the beat), then its strength ramps smoothly to 0.6."""
    r = min(max((p - 0.45) / 0.45, 0.0), 1.0)
    strength = 0.6 * r * r * (3 - 2 * r)
    _, w = attention_residual_input(PREV, strength * rms_norm(PREV[1]))
    s.text(0.6, 0.7, "layer 12 chooses what to read from 12 earlier outputs", size=28, style="bold", color=NAVY)
    ax = V.style_axes(s.axes(1.2, 1.4, 10.0, 6.0), 17)
    ax.bar(NAMES12, w, color=[COL["attn"] if i == 1 else tint(COL["attn"], 0.55) for i in range(12)], width=0.7)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("earlier output", fontsize=18, color=MUTED)
    ax.set_ylabel("share of the input", fontsize=18, color=MUTED)
    x0 = 12.2
    s.text(x0, 1.8, "query = strength × layer 1's", size=21, color=MUTED)
    s.text(x0, 2.35, "normalised output", size=21, color=MUTED)
    s.text(x0, 3.4, f"strength  {strength:.2f}", size=30, style="bold", color=INK)
    s.text(x0, 4.6, f"share on layer 1: {w[1]:.0%}", size=26, color=COL["attn"])
    s.text(x0, 5.6, f"sum of shares = {w.sum():.2f}", size=26, style="bold", color=NAVY)


# ------------------------------------------------------------------ the episode
def build() -> Episode:
    doc = record(CHAPTER)
    f_plain, f_hc, f_sk, f_boom, f_att = (doc.figure_by_tag(t) for t in ("12.1", "12.2", "12.3", "12.4", "12.5"))
    ep = Episode("12", TITLE, speech=SPEECH)
    card = lambda active=None: Still(lambda: V.card_episode("12", TITLE, SUBTITLE, AGENDA, active),  # noqa: E731
                                     full=True)
    sec = lambda k, t, line: Still(lambda: V.card_section(k, t, line), full=True)  # noqa: E731

    # ---- intro
    ep.add("Welcome back to LLM Architectures, Step by Step. This is episode twelve: rewiring the residual stream. "
           "Three parts of GPT-2's design survived untouched until 2025 and 2026: the residual stream that carries "
           "each token up the stack, the lookup at the entrance, and the output that writes one token per pass. "
           "Today we rewire the first one.", card())
    ep.add("Here is the plan. First, the problem: every layer's edit is added at weight exactly one, so the stream "
           "keeps growing and early edits get drowned. Second, hyper-connections, which widen the stream into four "
           "lanes. Third, mHC from DeepSeek V4, which only allows lane mixing that cannot amplify.", card(0))
    ep.add("And fourth, attention residuals from Kimi K3, where each layer chooses which earlier outputs to read. "
           "Along the way, every number is computed by the code.", card(3))
    ep.add("First, a quick look back at three ideas we need. In episode one we met the residual stream: each "
           "token's vector travels up the stack, and every attention and MLP half-block adds its edit to it. In "
           "episode zero we saw that softmax turns scores into shares that always add up to one. And in episode "
           "three we met RMSNorm, which rescales a vector to a standard size.",
           Still(lambda: V.slide_callout("recap", "Last time", [
               "**Episode 1:** the residual stream. Every half-block adds its edit: x ← x + f(x).",
               "**Episode 0:** softmax turns scores into shares that always add up to 1.",
               "**Episode 3:** RMSNorm rescales a vector to a standard size."])))

    # ---- 12.1
    s1 = "12.1  The problem: every edit is added at weight exactly 1"
    ep.add("Part one. The problem: every edit is added at weight exactly one.",
           sec("Part 1", "The problem: every edit is added at weight exactly 1",
               "The stream keeps growing, and early edits get drowned"), section=s1)
    ep.add("Here is the rule every model since GPT-2 follows. Each layer reads the stream x, computes an edit, f of "
           "x, and adds it. So x becomes x plus f of x. Notice what is missing: nothing ever scales an edit up or "
           "down. Every edit goes in with a weight of exactly one.",
           Still(lambda: V.slide_equation(r"x_{l+1} = x_l + 1\cdot f_l(x_l)",
                                          "Each layer adds its edit. The weight is always exactly 1.")))
    ep.add("Picture a shared document where every editor may only add a paragraph at the end. Nobody may delete, "
           "shorten or reorder. After sixty four editors the document is long, and one more paragraph barely "
           "changes what the whole thing says.",
           Still(lambda: V.slide_callout("analogy", "Picture it", [
               "A shared document where every editor may only **append** a paragraph: no deleting, no reordering.",
               "After 64 editors, one more paragraph is a small part of a long document."])))
    ep.add("Let us watch it happen with the project's code. We start from an empty stream and run sixty four "
           "layers. Each layer adds an edit of length exactly one, pointing in a random direction. Watch the "
           "stream's length climb, while the newest edit's share keeps shrinking.",
           Anim(anim_stream, fps=15))
    ep.add("Because the edits point in different directions, they partly cancel, so the length grows roughly like "
           "the square root of the layer number. That is the dashed grey line, and the blue stream follows it "
           f"closely. After sixty four layers, the stream is {END_LEN:.1f} times longer than any single edit.",
           FigureView(f_plain, spot=(0.0, 0.0, 0.45, 1.0)))
    ep.add("The right panel shows the consequence. One edit's share of the stream is one divided by the stream's "
           f"length. It starts at one and falls fast. By the last layer, a new edit moves the stream by only about "
           f"{END_SHARE_PCT:.0f} percent.", FigureView(f_plain, spot=(0.53, 0.0, 1.0, 1.0)))
    ep.add("And no later layer can turn an early edit back up. Once layer three's edit is buried under sixty "
           "others, it stays a thin sliver, because everything is added with weight one. The project's tests check "
           "exactly this.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_plain_stream_keeps_growing_so_each_edit_becomes_a_sliver`",
               f"Here: after 64 unit edits the stream is **{END_LEN:.1f}×** longer than one edit, so a late edit "
               f"moves it by only **~{END_SHARE_PCT:.0f} %**."])))
    ep.add("Kimi's paper makes a sharp observation. The plain stream is itself a crude kind of linear attention, "
           "running across layers instead of across tokens: every layer's output is summed with weight one. That "
           "suggests two fixes. Give the stream more room, or let each layer choose what to read.",
           Still(lambda: V.slide_statement(
               "The plain stream is a crude linear attention **across layers**: every output summed with weight 1.",
               "Fix 1: more room (hyper-connections).   Fix 2: choose what to read (attention residuals).",
               size=36)))

    # ---- 12.2
    s2 = "12.2  Hyper-connections: four lanes instead of one"
    steps = ["**Copy** each token's vector into n = 4 lanes (the stream becomes a 4 × d matrix H).",
             "**Read:** a learned mix of the lanes, pre · H, becomes the layer's input.",
             "**Write:** the layer's edit is added back into each lane by a different amount, post_i · edit.",
             "**Trade:** between layers a 4 × 4 junction J mixes the lanes: H ← J·H."]
    ep.add("Part two. Hyper-connections: four lanes instead of one.",
           sec("Part 2", "Hyper-connections: four lanes instead of one", "Learned read, write and mixing weights"),
           section=s2)
    ep.add("The first fix gives the stream more room. Step one: copy each token's vector into four lanes. The "
           "stream stops being one vector of d numbers and becomes a four by d matrix, which we call H.",
           Still(lambda: V.slide_list("One hyper-connection layer", steps, "steps", active=0)))
    ep.add("Step two, read. Before a layer runs, a learned mix of the lanes, called pre, blends the four lanes into "
           "one input vector. The layer itself, attention or MLP, works on that single vector exactly as before.",
           Still(lambda: V.slide_list("One hyper-connection layer", steps, "steps", active=1)))
    ep.add("Step three, write. The layer's edit is added back into each lane by a different amount, set by learned "
           "weights called post. One lane might take the whole edit, another half of it, another none.",
           Still(lambda: V.slide_list("One hyper-connection layer", steps, "steps", active=2)))
    ep.add("Step four, trade. Between layers, a four by four matrix called the junction, J, mixes the lanes, so "
           "content can move from one lane to another.",
           Still(lambda: V.slide_list("One hyper-connection layer", steps, "steps", active=3)))
    ep.add("Put together, a whole layer fits on one line. The new stream is the junction times the old stream, plus "
           "post times the layer's edit. And the layer reads pre times the stream.",
           Still(lambda: V.slide_equation(r"H_{l+1} = J_l\,H_l + \mathrm{post}_l\,f_l(\mathrm{pre}_l\cdot H_l)^{\top}",
                                          "trade the lanes  +  write the edit back (the layer reads a mix of lanes)")))
    ep.add("Here is the picture. Four lanes run from left to right. The purple box is pre: it reads a mix of the "
           "lanes and sends it down to the layer.", FigureView(f_hc, spot=(0.15, 0.0, 0.30, 0.57)))
    ep.add("The red box is the layer, attention or MLP, computing its edit. The green box, post, writes that edit "
           "back into the lanes.", FigureView(f_hc, spot=(0.30, 0.0, 0.69, 1.0)))
    ep.add("Finally, the junction J lets the four lanes trade content before the next layer. Notice that the plain "
           "residual stream is just a special case: one lane, with pre, post and J all equal to one.",
           FigureView(f_hc, spot=(0.77, 0.0, 0.92, 0.57)))
    rows = [[f"lane {i + 1}", f"{HC_POST[i]:g}", f"{HC_BEFORE[i, 0]:g}", f"**{HC_AFTER[i, 0]:g}**"]
            for i in range(4)]
    ep.add("Let us check the write step with real numbers from the code. Every lane starts at one, and "
           "the layer's edit is also one. With post equal to one, zero, one half and zero, lane one takes the whole "
           f"edit and ends at {HC_AFTER[0, 0]:g}. Lane two takes none and stays at {HC_AFTER[1, 0]:g}. Lane three "
           f"takes half and ends at {HC_AFTER[2, 0]:g}.",
           Still(lambda: V.slide_table(["lane", "post weight", "before", "after the write"], rows,
                                       widths=[1.2, 1.2, 1.0, 1.4], size=26)))
    ep.add("That is exactly what the test for this layer checks: lane two receives none of the edit, and lane three "
           "receives half of it.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_hyper_connection_layer_reads_mixes_and_writes`: with post = [1, 0, 0.5, 0], lane 2 receives "
               "none of the edit and lane 3 half of it."])))
    ep.add("So where is the catch? The junction. If J amplifies even a little, say by a factor of one point one per "
           f"layer, then after sixty layers the signal is one point one to the sixtieth power: about "
           f"{round(AMP_60, -2):.0f} times bigger.",
           Still(lambda: V.slide_equation(rf"1.1^{{60}} \approx {AMP_60:.0f}",
                                          "A junction that stretches by just 10 % per layer, sixty times over.")))
    ep.add("DeepSeek reported that in a 27 billion parameter test, the signal grew "
           "about three thousand times, and training became unstable.",
           Still(lambda: V.slide_statement("As reported: in DeepSeek's 27 B test the signal grew about **3000×**, "
                                           "and training became unstable.", "Unconstrained junctions can amplify.")))

    # ---- 12.3
    s3 = "12.3  mHC: only allow junctions that cannot amplify (DeepSeek V4)"
    sk_steps = ["**Exponentiate** every entry, so all are positive.",
                "**Divide each row** by its sum (rows now add to 1, columns don't).",
                "**Divide each column** by its sum (columns add to 1, rows drift slightly).",
                "**Repeat** steps 2-3; both converge to 1 together."]
    ep.add("Part three. mHC: only allow junctions that cannot amplify. This is the version used in DeepSeek V4.",
           sec("Part 3", "mHC: only allow junctions that cannot amplify", "DeepSeek V4 · doubly stochastic, via "
               "Sinkhorn-Knopp"), section=s3)
    ep.add("Manifold-constrained hyper-connections, mHC for short, add one rule. Every junction must be doubly "
           "stochastic. That means three things: no negative entries, every row adds up to one, and every column "
           "adds up to one.",
           Still(lambda: V.slide_callout("idea", "Doubly stochastic", [
               "No negative entries.", "Every **row** adds up to 1.", "Every **column** adds up to 1."])))
    ep.add("Why does that help? Each output lane becomes a weighted average of the input lanes. So the junction can "
           "only shuffle and average the lanes, and it can never make the total bigger. In math terms, its largest "
           "stretch factor, the spectral norm, is exactly one.",
           Still(lambda: V.slide_statement("A doubly stochastic junction can only **shuffle and average** lanes.",
                                           "It never makes the total bigger: its spectral norm is 1.")))
    ep.add("Think of four buckets of water. The junction pours water between the buckets, but it can never add "
           "any. Pour as often as you like: the total never grows.",
           Still(lambda: V.slide_callout("analogy", "Picture it", [
               "Four buckets of water. The junction **pours** water between them but can never **add** any.",
               "However many times you pour, the total never grows."])))
    ep.add("But a learned matrix can hold any numbers at all. How do we turn it into a doubly stochastic one? With "
           "a classic recipe called Sinkhorn-Knopp. Step one: exponentiate every entry, so all of them are positive.",
           Still(lambda: V.slide_list("Sinkhorn-Knopp", sk_steps, "steps", active=0)))
    ep.add("Step two: divide each row by its sum. Now the rows add up to one, but the columns do not.",
           Still(lambda: V.slide_list("Sinkhorn-Knopp", sk_steps, "steps", active=1)))
    ep.add("Step three: divide each column by its sum. Now the columns add up to one, but the rows drift slightly.",
           Still(lambda: V.slide_list("Sinkhorn-Knopp", sk_steps, "steps", active=2)))
    ep.add("Step four: repeat steps two and three. Each round the drift gets smaller, and rows and columns "
           "converge to one together.", Still(lambda: V.slide_list("Sinkhorn-Knopp", sk_steps, "steps", active=3)))
    ep.add("Here it is, running on a real four by four junction. First the raw learned numbers, some of them "
           "negative. Exponentiate, and everything is positive. Then rows, then columns, then rows again. Watch the "
           "small sums: orange means not yet one, green means one. After round one, the worst row sum misses one by "
           f"{_row_miss(1):.2f}. After round three, by only {_row_miss(3):.3f}.",
           Anim(anim_sinkhorn, fps=15))
    ep.add("Here is the same run in the guide, one panel per step. On the left, the learned matrix with its "
           "negative entries. Next to it, the exponentiated matrix: every entry positive, but neither rows nor "
           "columns add up to one.", FigureView(f_sk, cam=(0.0, 0.0, 0.40, 0.87)))
    ep.add("In panel two, every row sum on the right is one, but the column sums below run from "
           f"{SK_ROWS1.sum(0).min():.2f} to {SK_ROWS1.sum(0).max():.2f}. Panel three is the other way round: the "
           "columns are one, and the rows are not.", FigureView(f_sk, cam=(0.40, 0.0, 0.80, 0.87)))
    ep.add("The last panel is the junction J after five hundred rounds in the code. Every row and every column sums "
           f"to one. The code confirms it is doubly stochastic, and its spectral norm comes out at {J_SPEC:.3f}.",
           FigureView(f_sk, cam=(0.60, 0.0, 1.0, 0.87), spot=(0.805, 0.0, 1.0, 0.86)))
    ep.add("Now, why it matters. Take sixty four junctions, each only slightly above the identity: ones on the "
           "diagonal, plus a little positive noise. On average each one stretches the signal by a factor of about "
           f"{FREE_STRETCH:.2f}. Watch the signal pass through all of them, next to the same junctions after "
           "Sinkhorn.", Anim(anim_race, fps=15))
    ep.add("Here is that result in the guide. The orange line is the unconstrained junctions. After sixty four "
           f"layers the signal is {FREE[-1]:,.0f} times bigger. Mind the scale: it is logarithmic, so each grid line "
           "is ten times the one below.", FigureView(f_boom))
    ep.add("The green line is mHC: the very same junctions after Sinkhorn. It never grows. It settles slightly "
           f"lower and ends at {MHC[-1]:.2f} times its starting size.",
           FigureView(f_boom, spot=(0.031, 0.66, 0.99, 0.89)))
    ep.add("DeepSeek V4 uses mHC with four lanes. According to the published figures, it costs about seven percent "
           "more training time. The tests check that Sinkhorn makes a doubly stochastic junction, and that "
           "unconstrained junctions explode past a thousand times while mHC never rises above one.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_sinkhorn_makes_a_doubly_stochastic_junction`",
               "`test_doubly_stochastic_junctions_never_amplify`",
               "`test_unconstrained_junctions_explode_but_mhc_stays_stable`: > 1000× vs never above 1×.",
               "`test_junction_must_be_square`",
               "DeepSeek V4: mHC with 4 lanes, about **7 % more training time** (as reported)."], size=24)))

    # ---- 12.4
    s4 = "12.4  Attention residuals: each layer chooses what to read (Kimi K3)"
    ep.add("Part four. Attention residuals: each layer chooses what to read. This is the approach in Kimi K3.",
           sec("Part 4", "Attention residuals: each layer chooses what to read", "Kimi K3 · a softmax over "
               "earlier layers"), section=s4)
    ep.add("Hyper-connections give the stream more room. Attention residuals take the other path. Instead of "
           "summing every earlier output with weight one, each layer attends over the earlier layers, and picks what "
           "to read.", Still(lambda: V.slide_statement(
               "Don't sum every earlier output with weight 1. **Attend** over them.",
               "Each layer picks which earlier outputs to read.")))
    ep.add("This is the attention we already know, turned sideways: across layers instead of across tokens. Each "
           "layer has one learned query. The keys are the earlier layers' outputs, normalised with RMSNorm. The "
           "values are those same outputs, raw.",
           Still(lambda: V.slide_table(["part", "attention over tokens", "attention residuals (over layers)"], [
               ["query", "the current token", "one learned query per layer"],
               ["keys", "earlier tokens", "earlier layers' outputs, after RMSNorm"],
               ["values", "earlier tokens", "earlier layers' outputs, raw"],
               ["weights", "softmax: shares add up to 1", "softmax: shares add up to 1"]],
               widths=[1.0, 2.2, 3.0], size=24)))
    ep.add("In one line: a layer's input is a weighted sum of the earlier outputs. The weights are a softmax of the "
           "query, dotted with each normalised output.",
           Still(lambda: V.slide_equation(
               r"\mathrm{input}_l = \sum_{i<l} w_i\,v_i,\qquad "
               r"w = \mathrm{softmax}_i\left(q_l\cdot\mathrm{RMSNorm}(v_i)\right)",
               "Earlier outputs v are the values; their normalised versions are the keys.", size=36)))
    ep.add("Two good things follow from the softmax. The shares add up to one, so the input never blows up the way "
           "the plain sum does. And an early layer's edit can come back at full strength deep in the stack, instead "
           "of being a sliver.",
           Still(lambda: V.slide_callout("why", "Why a softmax", [
               "Shares add up to 1, so the input **never blows up** like the plain sum.",
               "An early edit can come back at **full strength** deep in the stack."])))
    ep.add("Let us watch a layer choose. Here are twelve earlier outputs: the embedding, then layers one to eleven. "
           "With a zero query, every output gets the same share, one twelfth. Now we point the query along layer "
           "one's normalised output and turn up its strength. The shares pile onto layer one, and they always add "
           "up to one.", Anim(anim_attres, fps=15))
    ep.add("Here is the guide's figure. On the left, the plain residual: every earlier output enters with weight "
           "one, all of them, always. The layer has no say.", FigureView(f_att, spot=(0.0, 0.0, 0.365, 1.0)))
    ep.add("In the middle, layer twelve reaches back to layer one. With a query aligned to layer one's output, the "
           f"code puts {_pct(W_PICK[1])} of the input on it.", FigureView(f_att, spot=(0.368, 0.0, 0.72, 1.0)))
    ep.add("Attending over every earlier layer, at every layer, adds work. So Kimi K3 uses a block version. It sums "
           "the outputs inside blocks of four layers first, then attends over the blocks. Here, twelve outputs "
           f"become just {N_BLOCKS} blocks.", FigureView(f_att, spot=(0.735, 0.0, 1.0, 1.0)))
    ep.add("And the result, as Kimi reports it: the model matched a baseline trained with one point two five times "
           "the compute, for under two percent slower inference. The tests check that the shares add up to one, and "
           "that a layer can pick an early layer.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_attention_residual_weights_are_shares_that_sum_to_one`",
               "`test_a_layer_can_reach_back_and_pick_an_early_layer`",
               "`test_attention_residual_input_stays_bounded_unlike_the_plain_sum`",
               "`test_block_attention_residuals_attend_over_fewer_items`",
               "Kimi K3 (as reported): matched a baseline with **1.25× the compute**, under **2 % slower** "
               "inference."], size=24)))

    # ---- recap + outro
    ep.add("Let us recap. The plain residual stream adds every edit with weight exactly one, so it grows and each "
           "edit becomes a sliver. Hyper-connections widen it into four lanes, with learned read, write and mixing "
           "weights. mHC, in DeepSeek V4, makes every junction doubly stochastic with Sinkhorn-Knopp, so sixty four "
           "layers cannot blow up the signal. And attention residuals, in Kimi K3, let each layer pick what to read "
           "with a softmax over earlier outputs.",
           Still(lambda: V.slide_callout("recap", "Recap", [
               f"Plain stream: every edit at weight 1, so it grows ({END_LEN:.1f}× after 64 layers) and each edit "
               "becomes a sliver.",
               "Hyper-connections: 4 lanes with learned read (pre), write (post) and mixing (junction J).",
               f"mHC (DeepSeek V4): doubly stochastic junctions via Sinkhorn-Knopp: {FREE[-1]:,.0f}× becomes "
               f"{MHC[-1]:.2f}×.",
               "Attention residuals (Kimi K3): a softmax over earlier outputs; shares add up to 1."], size=25)),
           section="Recap")
    ep.add("That rewires the first of the three parts GPT-2 left untouched. In the next episode we rewire the other "
           "two: the lookup at the entrance, with Engram, and the output, with multi-token prediction and diffusion. "
           "See you there.", Still(lambda: V.card_section(*NEXT), full=True))
    return ep
