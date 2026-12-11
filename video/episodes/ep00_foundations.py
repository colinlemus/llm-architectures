"""Episode 0 · Foundations (guide Chapter 0): vectors, dot products, matmul, softmax, bytes & phases."""
from __future__ import annotations

import numpy as np

from guide import ch_basics
from guide.draw import COL, tint
from llm_arch import budgets
from llm_arch.common import softmax
from tutor import visuals as V
from tutor.episode import Anim, Episode, FigureView, Still
from tutor.recorder import record

KEY, ORDER, CHAPTER = "00", 0, ch_basics.foundations

INK, MUTED, NAVY, GOLD, ACCENT = V.INK, V.MUTED, V.NAVY, V.GOLD, V.ACCENT
CFG = budgets.LLAMA_3_1_8B
N_PARAMS = budgets.dense_param_breakdown(CFG)["total"]
WEIGHT_GB = budgets.weight_memory_bytes(N_PARAMS) / 1e9


# ------------------------------------------------------------------ animations
def _cells(ax, vals, x0, y, w=1.0, h=0.8, fc="#ffffff", ec="#b6bdc9", fs=22, fmt="{:g}", active=None,
           hi=GOLD, bold=False):
    for i, v in enumerate(vals):
        on = active is not None and i in active
        ax.add_patch(__import__("matplotlib").patches.FancyBboxPatch(
            (x0 + i * w + 0.05, y - h / 2), w - 0.1, h, boxstyle="round,pad=0,rounding_size=0.08",
            fc=tint(hi, 0.7) if on else fc, ec=hi if on else ec, lw=2.5 if on else 1.2))
        if v is not None:
            ax.text(x0 + i * w + w / 2, y, fmt.format(v), ha="center", va="center", fontsize=fs, color=INK,
                    fontweight="bold" if bold else "normal")


def anim_dot_sum(s: V.Slide, p: float):
    q, k = np.array([1, 2, 0, -1]), np.array([2, 1, 3, 1])
    ax = s.canvas(0.5, 0.4, 16.8, 8.1, (0, 16.8), (0, 8.1))
    stage = p * 5.2
    ax.text(0.3, 7.3, "multiply number by number, then add", fontsize=26, color=NAVY, fontweight="bold")
    ax.text(0.3, 5.6, "q", fontsize=30, color=COL["attn"], fontweight="bold", va="center")
    ax.text(0.3, 4.4, "k", fontsize=30, color=COL["out"], fontweight="bold", va="center")
    act = {int(stage)} if stage < 4 else None
    _cells(ax, q, 1.2, 5.6, w=1.5, active=act, fs=26)
    _cells(ax, k, 1.2, 4.4, w=1.5, active=act, fs=26)
    prods = [q[i] * k[i] if stage > i + 0.5 else None for i in range(4)]
    ax.text(0.3, 2.9, "×", fontsize=30, color=MUTED, va="center")
    _cells(ax, prods, 1.2, 2.9, w=1.5, fc=tint(COL["compute"], 0.85), ec=COL["compute"], active=act, fs=26)
    for i in range(4):
        if stage > i + 0.5:
            ax.text(1.2 + i * 1.5 + 0.75, 3.55, f"{q[i]}·{k[i]}", ha="center", fontsize=15, color=MUTED)
    if stage > 4.3:
        ax.text(7.8, 2.9, "→   sum  =", fontsize=28, va="center", color=INK)
        ax.text(11.0, 2.9, f"{int(q @ k)}", fontsize=46, va="center", color=COL["compute"], fontweight="bold")
        ax.text(7.8, 1.3, "q · k = 2 + 2 + 0 − 1 = 3", fontsize=24, color=MUTED, va="center")


def anim_dot_rotate(s: V.Slide, p: float):
    qa = np.deg2rad(35)
    ka = qa + 2 * np.pi * p
    q = np.array([np.cos(qa), np.sin(qa)])
    k = np.array([np.cos(ka), np.sin(ka)])
    d = float(q @ k)
    ax = s.axes(0.4, 0.5, 7.6, 7.6)
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), color="#e3e6ec", lw=2)
    ax.annotate("", q, (0, 0), arrowprops=dict(arrowstyle="-|>", color=COL["attn"], lw=5, mutation_scale=30))
    kc = COL["out"] if d > 0.3 else (COL["mlp"] if d < -0.3 else COL["grey"])
    ax.annotate("", k, (0, 0), arrowprops=dict(arrowstyle="-|>", color=kc, lw=5, mutation_scale=30))
    ax.text(*(q * 1.18), "q", fontsize=30, color=COL["attn"], fontweight="bold", ha="center", va="center")
    ax.text(*(k * 1.18), "k", fontsize=30, color=kc, fontweight="bold", ha="center", va="center")
    ax2 = V.style_axes(s.axes(9.2, 3.3, 7.8, 4.6), 15)
    angles = np.linspace(0, 360, 200)
    ax2.plot(angles, np.cos(np.deg2rad(angles)), color="#b6bdc9", lw=3)
    ax2.scatter([360 * p], [d], s=260, color=kc, zorder=3)
    ax2.axhline(0, color="#888", lw=1)
    ax2.set_xlabel("angle between q and k (degrees)", fontsize=17, color=MUTED)
    ax2.set_xticks([0, 90, 180, 270, 360])
    word = "same direction: big positive" if d > 0.7 else ("opposite: negative" if d < -0.7 else
                                                           ("about a right angle: near zero" if abs(d) < 0.3 else
                                                            ("partly aligned" if d > 0 else "partly opposed")))
    s.text(9.2, 1.1, f"q · k = {d:+.2f}", size=48, style="bold", color=kc)
    s.text(9.2, 2.2, word, size=26, color=INK)


X = np.array([1.0, -2.0, 0.5, 3.0])
WM = np.array([[0.5, -1.0, 2.0], [1.0, 0.5, 0.0], [-2.0, 1.0, 1.0], [0.0, 1.5, -0.5]])
Y = X @ WM


def anim_matmul(s: V.Slide, p: float):
    ax = s.canvas(0.3, 0.3, 17.2, 8.3, (0, 17.2), (0, 8.3))
    col = min(int(p * 3.3), 2)
    within = p * 3.3 - col
    ax.text(0.3, 7.7, "x (1 × 4)", fontsize=22, color=MUTED)
    for i, v in enumerate(X):
        _cells(ax, [v], 0.3, 6.6 - i * 0.95, w=1.3, h=0.8, active={0} if within > 0.15 else None, hi=COL["attn"],
               fs=24)
    ax.text(2.0, 4.6, "·", fontsize=40, color=INK, va="center")
    ax.text(3.0, 7.7, "W (4 × 3)", fontsize=22, color=MUTED)
    for i in range(4):
        _cells(ax, WM[i], 3.0, 6.6 - i * 0.95, w=1.3, h=0.8, active={col}, fs=24)
    ax.text(7.2, 4.6, "=", fontsize=40, color=INK, va="center")
    ax.text(8.1, 7.7, "y (1 × 3)", fontsize=22, color=MUTED)
    done = [Y[j] if (j < col or (j == col and within > 0.75) or p > 0.97) else None for j in range(3)]
    _cells(ax, done, 8.1, 6.6, w=1.3, h=0.8, fc=tint(COL["out"], 0.85), ec=COL["out"], active={col}, fs=24,
           bold=True, fmt="{:+.1f}")
    terms = [f"({X[i]:g})·({WM[i, col]:g})" for i in range(4)]
    shown = int(min(max(within, 0) / 0.6 * 4, 4))
    ax.text(8.1, 4.6, f"y{col + 1} =", fontsize=26, color=INK, va="center")
    ax.text(9.5, 4.6, " + ".join(terms[:shown]), fontsize=22, color=INK, va="center")
    if within > 0.75 or p > 0.97:
        ax.text(9.5, 3.6, f"= {Y[col]:+.1f}", fontsize=30, color=COL["out"], fontweight="bold", va="center")
    ax.text(8.1, 1.6, "4 multiplies + 4 adds per output  →  2 FLOPs per weight", fontsize=22, color=MUTED)
    ax.text(8.1, 0.8, "12 weights  →  24 FLOPs for this token", fontsize=22, color=NAVY, fontweight="bold")


S = np.array([2.0, 1.0, 0.1, -1.0])
NAMES = ["A", "B", "C", "D"]


def anim_softmax(s: V.Slide, p: float):
    e, sm = np.exp(S), softmax(S)
    if p < 0.3:
        vals, ylim, title, fmt = S, (-1.5, 8.2), "1. the raw scores s", "{:+.1f}"
        col = COL["grey"]
    elif p < 0.62:
        q = min((p - 0.3) / 0.15, 1)
        vals = S + (e - S) * q
        ylim, title, fmt, col = (-1.5, 8.2), "2. exponentiate: every share becomes positive", "{:.2f}", COL["compute"]
    else:
        q = min((p - 0.62) / 0.2, 1)
        vals = e + (sm - e) * q
        top = 8.2 + (1.05 - 8.2) * q
        ylim, title, fmt, col = (-0.2 * (1 - q), top), f"3. divide by the total ({e.sum():.2f}): shares add to 1", \
            "{:.2f}", COL["attn"]
    s.text(0.6, 0.7, title, size=30, style="bold", color=NAVY)
    ax = V.style_axes(s.axes(1.0, 1.4, 10.5, 6.8), 18)
    ax.bar(NAMES, vals, color=col, width=0.6)
    ax.axhline(0, color="#888", lw=1)
    ax.set_ylim(*ylim)
    span = ylim[1] - ylim[0]
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02 * span if v >= 0 else v - 0.02 * span, fmt.format(v), ha="center",
                va="bottom" if v >= 0 else "top", fontsize=20)
    y = 1.7
    for nm, a, b, c in zip(NAMES, S, e, sm):
        s.text(12.3, y, f"{nm}:  {a:+.1f}", size=22, color=INK if p < 0.3 else MUTED)
        if p >= 0.3:
            s.text(14.2, y, f"→ {b:.2f}", size=22, color=INK if p < 0.62 else MUTED)
        if p >= 0.7:
            s.text(15.9, y, f"→ {c:.2f}", size=22, style="bold", color=COL["attn"])
        y += 0.75
    if p >= 0.85:
        s.text(12.3, y + 0.5, f"sum = {sm.sum():.2f}", size=26, style="bold", color=NAVY)


def anim_temperature(s: V.Slide, p: float):
    m = 0.25 * 20 ** p
    sm = softmax(S * m)
    s.text(0.6, 0.7, "multiply every score by m, then softmax", size=30, style="bold", color=NAVY)
    ax = V.style_axes(s.axes(1.0, 1.4, 10.5, 6.8), 18)
    ax.bar(NAMES, sm, color=[COL["warn"] if i == 0 else COL["attn"] for i in range(4)], width=0.6)
    ax.set_ylim(0, 1.05)
    for i, v in enumerate(sm):
        ax.text(i, v + 0.015, f"{v:.2f}", ha="center", fontsize=20)
    s.text(12.3, 2.2, f"m = {m:.2f}", size=48, style="bold", color=INK)
    s.text(12.3, 3.4, f"winner's share: {sm[0]:.0%}", size=28, color=COL["warn"])
    msg = "spread out: everyone gets some" if m < 0.8 else ("balanced" if m < 2 else "sharp: the winner takes almost all")
    s.rich(12.3, 4.1, msg, size=24, color=MUTED, width=5.0)


def anim_decode(s: V.Slide, p: float):
    n = 6
    toks = ["The", "cat", "sat", "on", "the", "mat"]
    k = min(int(p * n), n - 1)
    within = p * n - k
    s.text(0.6, 0.7, f"decode pass {k + 1}: read every weight to write ONE token", size=28, style="bold", color=NAVY)
    s.text(0.6, 1.8, "prompt + reply so far", size=20, color=MUTED)
    x = 0.6
    written = toks[:k + (1 if within > 0.8 else 0)]
    for i, t in enumerate(["Once", "upon", "a", "time"] + written):
        w = 0.35 + 0.18 * len(t)
        new = i == 4 + k and within > 0.8
        s.box(x, 2.1, w, 0.7, fc=tint(COL["out"], 0.6) if i >= 4 else "#ffffff",
              ec=GOLD if new else ("#b6bdc9" if i < 4 else COL["out"]), lw=3 if new else 1.4)
        s.text(x + w / 2, 2.45, t, size=20, ha="center", va="center")
        x += w + 0.12
    s.text(0.6, 3.6, f"weights read from memory this pass ({WEIGHT_GB:.1f} GB)", size=20, color=MUTED)
    s.box(0.6, 3.9, 16.0, 0.7, fc="#eceef2")
    s.box(0.6, 3.9, 16.0 * min(within / 0.8, 1), 0.7, fc=COL["weights"])
    s.text(0.6, 5.2, "KV cache: one key + value per token, per layer (kept for every later pass)", size=20,
           color=MUTED)
    n_cached = 4 + k + (1 if within > 0.8 else 0)
    for i in range(10):
        on = i < n_cached
        s.box(0.6 + i * 1.0, 5.5, 0.85, 1.6, fc=tint(COL["kv"], 0.35) if on else "#f4f6fa",
              ec=COL["kv"] if on else "#dde1e8", lw=1.4)
    s.text(11.0, 6.3, f"{n_cached} tokens cached", size=26, style="bold", color=COL["kv"], va="center")
    s.text(0.6, 8.2, "Lots of memory traffic, very little math per pass: decode is limited by memory speed.",
           size=21, style="italic", color=INK)


# ------------------------------------------------------------------ the episode
def build() -> Episode:
    doc = record(ch_basics.foundations)
    f_tok, f_dot, f_mm, f_sm, f_ph = (doc.figure_by_tag(t) for t in ("0.1", "0.2", "0.3", "0.4", "0.5"))
    agenda = ["Text becomes rows of numbers", "The dot product: how well do two vectors match?",
              "A matrix multiply is many dot products", "Softmax turns scores into shares",
              "Bytes, FLOPs, and the two phases of serving"]
    ep = Episode("0", "Foundations")
    card = lambda active=None: Still(lambda: V.card_episode("0", "Foundations",  # noqa: E731
                                                            "The five ideas every later chapter leans on",
                                                            agenda, active), full=True)
    sec = lambda k, t, line: Still(lambda: V.card_section(k, t, line), full=True)  # noqa: E731

    ep.add("Welcome to LLM Architectures, Step by Step. This is episode zero, the foundations. Every model in "
           "this series, from GPT-2 to DeepSeek V4 and Kimi K3, is built from a small set of ideas. Before we "
           "touch a single architecture, we make these five ideas completely solid.", card())
    ep.add("Here is the plan. First, how text becomes numbers. Second, the dot product, which measures how well "
           "two vectors match. Third, the matrix multiply, which is where nearly all of a model's work happens. "
           "Fourth, softmax, which turns scores into shares. And fifth, the bytes and the arithmetic that decide "
           "what a model costs to run.", card(0))
    ep.add("You do not need much math for any of this. If you can multiply and add, you can follow every step. "
           "Each idea gets a picture, real numbers computed by the project's code, and a small piece you can "
           "check yourself.", card(0))

    # ---- 0.1
    s1 = "0.1  Text becomes rows of numbers"
    ep.add("Part one. Text becomes rows of numbers.", sec("Part 1", "Text becomes rows of numbers",
                                                          "Tokens, ids and the embedding table"), section=s1)
    ep.add("A model never sees letters. A tokenizer chops the text into pieces called tokens. Here the sentence "
           "is: the cat sat on the mat. Six words, six tokens.", FigureView(f_tok, spot=(0.0, 0.0, 0.70, 0.17)))
    ep.add("Each token gets an id, which is just its row number in the model's vocabulary. The word cat is "
           "token four. The word mat is token fourteen. Notice that the and The are different tokens here, "
           "because capital letters count.", FigureView(f_tok, spot=(0.0, 0.15, 0.70, 0.33)))
    ep.add("Now the important part. The model owns a big table called the embedding table. It has one row for "
           "every token id, and every row holds d numbers. In this toy example, d is eight. Each cell's colour is "
           "a number: red is positive, blue is negative.", FigureView(f_tok, spot=(0.66, 0.0, 1.0, 1.0)))
    ep.add("Reading the text means looking up one row per token. The orange outlines mark the six rows we read. "
           "Nothing clever happens here: it is a lookup, like finding words in a dictionary.",
           FigureView(f_tok, cam=(0.70, 0.0, 1.0, 1.0)))
    ep.add("Stack those rows and you get the matrix x: one row per token, d numbers per row. From this moment "
           "on, each token is a vector, a list of d numbers. Real models use far more than eight. GPT-2 small "
           "uses seven hundred and sixty eight. Llama 3.1 8B uses four thousand and ninety six.",
           FigureView(f_tok, spot=(0.0, 0.42, 0.62, 1.0)))
    ep.add("A good way to picture it: the embedding table is a dictionary where every word's definition is "
           "written as numbers instead of a sentence. The rest of the model edits these definitions in context. "
           "The word bank next to river gets nudged one way. Next to money, it gets nudged another way.",
           Still(lambda: V.slide_callout("analogy", "Picture it", [
               "The embedding table is a dictionary whose definitions are written as numbers.",
               "The rest of the model **edits** each definition in context: *bank* near *river* vs *bank* near "
               "*money*."])))

    # ---- 0.2
    s2 = "0.2  The dot product"
    ep.add("Part two. The dot product, the single most important operation in this whole series.",
           sec("Part 2", "The dot product measures how well two vectors match", "Attention is built on it"),
           section=s2)
    ep.add("Take two vectors, q and k. Multiply them number by number: first with first, second with second, "
           "and so on. Then add up all the products. That one number is the dot product.",
           Anim(anim_dot_sum, dur=7.0, fps=15))
    ep.add("Here q is one, two, zero, minus one, and k is two, one, three, one. The products are two, two, "
           "zero and minus one. They add up to three.", Anim(anim_dot_sum, dur=0.1))
    ep.add("Written as a formula, it is the sum of q i times k i. There is a second way to read the same "
           "number: the length of q, times the length of k, times the cosine of the angle between them. That "
           "second form tells us what the number means.",
           Still(lambda: V.slide_equation(r"q\cdot k = q_1k_1 + q_2k_2 + \cdots + q_dk_d = |q|\,|k|\cos\theta",
                                          "The same number, read two ways: a sum of products, or lengths times "
                                          "the cosine of the angle.")))
    ep.add("Watch what happens as the key k rotates around the query q. When they point the same way, the dot "
           "product is large and positive. At a right angle it drops to zero. When they point in opposite "
           "directions, it becomes negative. Then, as k comes back around, the score climbs again.",
           Anim(anim_dot_rotate, fps=15))
    ep.add("So the dot product is a match score. Same direction means a strong match. Unrelated, meaning at "
           "right angles, gives about zero. Opposite gives a negative score. Here are three keys against one "
           "query, computed by the project's code.", FigureView(f_dot))
    ep.add("Attention, which we build in episode one, is made entirely of this. Each token's query is dotted "
           "with every other token's key, and the scores decide what each token reads. Keep this picture in "
           "mind: a query looking for keys that point the same way.",
           FigureView(f_dot, spot=(0.46, 0.0, 1.0, 1.0)))

    # ---- 0.3
    s3 = "0.3  Matrix multiply"
    ep.add("Part three. A matrix multiply is many dot products, and it costs two FLOPs per weight.",
           sec("Part 3", "A matrix multiply is many dot products", "and it costs 2 FLOPs per weight"), section=s3)
    ep.add("A weight matrix W with d rows and m columns turns a vector of d numbers into a vector of m "
           "numbers. Output number j is simply the dot product of the input with column j of the matrix.",
           Still(lambda: V.slide_equation(r"y_j = \sum_{i=1}^{d} x_i\,W_{ij}\qquad (x: 1\times d,\;\; "
                                          r"W: d\times m,\;\; y: 1\times m)",
                                          "Output j = the input dotted with column j.")))
    ep.add("Let us do one by hand. The input x has four numbers. W has four rows and three columns. For the "
           "first output, we walk down column one: one times a half, minus two times one, a half times minus "
           "two, and three times zero. Then the same for column two, and column three. Every output is one dot "
           "product.", Anim(anim_matmul, fps=15))
    ep.add("Now count the work. Each output needed four multiplies and four adds. That is two operations, two "
           "FLOPs, for every weight in the matrix. Twelve weights, twenty four FLOPs for this token.",
           FigureView(f_mm, spot=(0.6, 0.0, 1.0, 1.0)))
    ep.add("This gives us the rule of thumb used everywhere in this series. Pushing one token through a weight "
           f"matrix costs two FLOPs per weight. Llama 3.1 8B has about {N_PARAMS / 1e9:.2f} billion weights, so "
           "every token it reads or writes costs about sixteen billion FLOPs.",
           Still(lambda: V.slide_callout("idea", "The rule of thumb", [
               "One token through a weight matrix = **2 FLOPs per weight** (one multiply, one add).",
               f"Compute per token ≈ 2 × weights used. Llama 3.1 8B: 2 × {N_PARAMS / 1e9:.2f} B ≈ "
               f"**{2 * N_PARAMS / 1e9:.1f} GFLOPs** per token."])))
    ep.add("And this is exactly the lever that Mixture of Experts pulls in episode ten. If each token only uses "
           "a few of the weights, it only pays for those. The weights still have to exist, but the work per "
           "token shrinks.", Still(lambda: V.slide_statement(
               "Compute per token ≈ 2 × the weights **that token actually uses**",
               "Mixture of Experts (Episode 10) makes each token use only a few of them.")))

    # ---- 0.4
    s4 = "0.4  Softmax"
    ep.add("Part four. Softmax turns scores into shares that add up to one.",
           sec("Part 4", "Softmax turns scores into shares", "Shares are positive and always add up to 1"),
           section=s4)
    ep.add("Attention scores and output logits are just arbitrary numbers. Some are negative, some are big. "
           "Softmax turns them into positive shares that add up to exactly one. The recipe has two moves: "
           "exponentiate each score, then divide by the total.",
           Still(lambda: V.slide_equation(r"\mathrm{softmax}(s)_i = \frac{e^{s_i}}{\sum_j e^{s_j}}",
                                          "Exponentiate, then divide by the total.")))
    ep.add("Here are four scores: two, one, zero point one, and minus one. Step one, exponentiate. Every value "
           "becomes positive, and the gaps between them grow, so the biggest score pulls ahead. Step two, "
           "divide by the total. Now the shares add up to exactly one, and A gets more than half.",
           Anim(anim_softmax, fps=15))
    ep.add("Here is the same thing as computed in the guide, step by step, so you can check every number.",
           FigureView(f_sm))
    ep.add("One more knob matters a lot. If we multiply every score by a number before the softmax, we change "
           "how sharp the result is. A small multiplier spreads the shares out. A big multiplier makes the "
           "winner take almost everything.", Anim(anim_temperature, fps=15, eased=True))
    items = ["**The shares always add to 1.** A head with nothing useful to read must still spend all of its "
             "attention somewhere: the root of *attention sinks* (Episode 7).",
             "**Only differences matter.** Adding the same number to every score changes nothing, so code "
             "subtracts the max first to keep exp() from overflowing. FlashAttention (Episode 4) relies on it.",
             "**Scale matters.** Dot products of long vectors get large and make softmax too eager, which is why "
             "attention divides by $\\sqrt{hd}$ and why QK-Norm (Episode 3) exists."]
    ep.add("Three facts about softmax will come back again and again. First: the shares always add up to one. "
           "A head that has nothing useful to read must still spend all of its attention somewhere. That "
           "innocent fact causes attention sinks, in episode seven.",
           Still(lambda: V.slide_list("Three facts that come back later", items, "bullets", active=0)))
    ep.add("Second: only differences between scores matter. Adding the same number to every score changes "
           "nothing. So real code subtracts the largest score first, to keep the exponentials from overflowing. "
           "FlashAttention, in episode four, relies on exactly this trick.",
           Still(lambda: V.slide_list("Three facts that come back later", items, "bullets", active=1)))
    ep.add("Third: scale matters. Dot products of long vectors get large, and large scores make softmax pick a "
           "single winner too eagerly. That is why attention divides its scores by the square root of the head "
           "size, and why QK norm exists, in episode three.",
           Still(lambda: V.slide_list("Three facts that come back later", items, "bullets", active=2)))

    # ---- 0.5
    s5 = "0.5  Bytes, FLOPs and serving"
    ep.add("Part five. Bytes, FLOPs, and the two phases of serving a chatbot.",
           sec("Part 5", "Bytes, FLOPs, and the two phases of serving", "Why decode is limited by memory"),
           section=s5)
    ep.add("Every number a model stores takes space. Modern models store their weights and caches in a format "
           "called BF16, which uses two bytes per number. So a model's weight memory is simply its number of "
           f"parameters times two bytes. For Llama 3.1 8B, that is about {WEIGHT_GB:.1f} gigabytes.",
           Still(lambda: V.slide_equation(
               r"\mathrm{weight\ memory} = \mathrm{parameters}\times 2\ \mathrm{bytes}\;=\;"
               rf"{N_PARAMS / 1e9:.2f}\,\mathrm{{B}}\times 2 \approx {WEIGHT_GB:.1f}\ \mathrm{{GB}}",
               "BF16 stores every number in 2 bytes.", size=36)))
    ep.add("Three units will appear constantly. A kibibyte is one thousand and twenty four bytes: the KV cache "
           "for one token in Llama 3.1 8B is one hundred and twenty eight of them. A gigabyte is a billion bytes, "
           "the scale of GPU memory, weights and whole caches. And a GFLOP is a billion floating point "
           "operations, the scale of compute per token.",
           Still(lambda: V.slide_table(["unit", "bytes", "used for"], [
               ["KiB (kibibyte)", "1,024", "KV cache per token (Llama 3.1 8B: 128 KiB)"],
               ["GB (gigabyte)", "1,000,000,000", "GPU memory (80 GB), weights (16 GB), whole caches (17 GB)"],
               ["GFLOP", "10⁹ floating point operations", "compute per token (≈ 16 GFLOPs for 8B weights)"]],
               widths=[1.4, 2.0, 3.6], size=24)))
    ep.add("Serving a chatbot happens in two phases, and they hurt in different places. The first is prefill: "
           "the model reads your whole prompt in one big parallel pass. That is a lot of math at once, so "
           "prefill is limited by compute. Attention compares every pair of tokens, T by T scores.",
           FigureView(f_ph, spot=(0.0, 0.0, 0.47, 1.0)))
    ep.add("The second phase is decode: writing the reply, one token per pass. Each pass has to read all of the "
           "weights from memory, just to produce a single token.", FigureView(f_ph, spot=(0.5, 0.0, 1.0, 1.0)))
    ep.add("Watch it run. Every pass sweeps through all sixteen gigabytes of weights, then writes one token. And "
           "every token's keys and values are kept in the KV cache, so later tokens can look back at them. The "
           "cache grows by one entry, in every layer, for every token. Very little math happens per pass, but "
           "a huge amount of memory is read. Decode is limited by memory speed, not by math.",
           Anim(anim_decode, fps=15))
    ep.add("That is the setup for the rest of the series. The weights cost memory. Every token costs compute. "
           "And the KV cache grows with every token you write. Episode two turns these into the three budgets "
           "that every architecture choice is trying to cut.",
           Still(lambda: V.slide_statement("Weights cost **memory**. Tokens cost **compute**. The **KV cache** "
                                           "grows with every token.", "The three budgets: Episode 2.")))

    # ---- recap
    ep.add("Let us recap. Tokens become vectors by looking up rows in the embedding table. Dot products score "
           "how well two vectors match, and a matrix multiply is many dot products, at about two FLOPs per "
           "weight. Softmax turns scores into shares that always add up to one. And weights and caches cost two "
           "bytes per number, while decode is a loop that writes one token per pass.",
           Still(lambda: V.slide_callout("recap", "Recap", [
               "Tokens become vectors by table lookup.",
               "Dot products score matches; a matrix multiply is many dot products, about 2 FLOPs per weight.",
               "Softmax turns scores into shares that always add to 1.",
               "Weights and caches cost 2 bytes per number in BF16; decode is a one-token-per-pass loop."])),
           section="Recap")
    ep.add("In the next episode we assemble all of these pieces into the GPT-2 block, step by step, and watch "
           "a real tiny model read a sentence. See you there.",
           Still(lambda: V.card_section("Next: Episode 1", "The GPT-2 block, step by step",
                                        "Embedding, attention, heads, the MLP, the residual stream and the KV cache"),
                 full=True))
    return ep
