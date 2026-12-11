"""Front matter, Chapter 0 (foundations), Chapter 1 (the GPT-2 block), Chapter 2 (budgets)."""
from __future__ import annotations

import numpy as np

from llm_arch import budgets
from llm_arch.common import causal_mask, gelu, scaled_dot_product_attention, softmax
from llm_arch.gpt2 import TinyGPT2

from .ch_attention import sam_mla_bytes_per_token
from .draw import COL, INK, MUTED, arrow, box, cbox, grid, heat, heat_axes, ican, label, plot_axes, plus, split, tint
from .layout import C, Doc

GB = 1e9
CFG = budgets.LLAMA_3_1_8B

# The map's labels: (where on the block the label points, text, budget chips). Engram is tagged "C" (compute):
# it frees early layers from rebuilding phrases and keeps its tables in cheap host RAM, as Table 2.5 says.
MAP_NOTES = [
    ("emb_top", "Ch 3  RoPE · NoPE (positions inside every layer)", ("C",)),
    ("emb_low", "Ch 13 Engram: hashed phrase lookup beside the embedding", ("C",)),
    ("norm1", "Ch 3  RMSNorm · QK-Norm", ()),
    ("attn+0.55", "Ch 4  FlashAttention (same math, faster)", ("C",)),
    ("attn+0.25", "Ch 5  MQA · GQA (share keys & values)", ("KV",)),
    ("attn-0.05", "Ch 6  MLA (compress keys & values)", ("KV",)),
    ("attn-0.35", "Ch 7  sliding windows · sinks · gates", ("KV", "C")),
    ("attn-0.65", "Ch 8  linear attention · DeltaNet · Mamba · hybrids", ("KV", "C")),
    ("attn-0.95", "Ch 9  sparse attention: DSA · block · compressed", ("C", "KV")),
    ("mlp+0.2", "Ch 3  SwiGLU · no biases", ()),
    ("mlp-0.15", "Ch 10-11  Mixture of Experts (many MLPs, use a few)", ("C",)),
    ("stream", "Ch 12  mHC lanes · attention residuals", ()),
    ("out", "Ch 13  multi-token prediction · diffusion", ("passes",)),
]


# =========================================================================== map
def draw_map(fig, rect, compact=False):
    """The GPT block with every swap in the guide pinned to the part it replaces."""
    ax, H = ican(fig, rect)
    bx, bw = 2.2, 2.6
    top = H - 0.35
    ys = dict(tok=top, emb=top - 0.85)
    box(ax, bx, ys["tok"], bw, 0.42, "token ids", fc="#ffffff", ec=COL["grey"], fs=8)
    cbox(ax, bx, ys["emb"], bw, 0.55, "token embedding\n+ positions", "embed")
    arrow(ax, (bx, ys["tok"] - 0.21), (bx, ys["emb"] + 0.28))
    # layer frame
    fy0, fy1 = ys["emb"] - 0.55, ys["emb"] - 0.55 - 4.15
    box(ax, bx + 0.3, (fy0 + fy1) / 2, bw + 1.5, fy0 - fy1, "", fc="#fafbfd", ec="#b6bdc9", ls="--", lw=1.0, z=0)
    label(ax, bx - bw / 2 - 0.35 + 0.3, fy1 + 0.2, "× N layers", fs=7.5, color=MUTED, ha="left", bold=True)
    sx = bx - bw / 2 - 0.25   # residual stream x
    yn1, ya, yp1 = fy0 - 0.45, fy0 - 1.15, fy0 - 1.75
    yn2, ym, yp2 = fy0 - 2.35, fy0 - 3.05, fy0 - 3.65
    for y, t, k in ((yn1, "Norm", "norm"), (ya, "Attention\n(tokens talk)", "attn"),
                    (yn2, "Norm", "norm"), (ym, "MLP\n(each token thinks)", "mlp")):
        cbox(ax, bx + 0.45, y, bw - 0.4, 0.42 if k == "norm" else 0.6, t, k, fs=7.8)
    for y0, y1 in ((yn1, ya), (yn2, ym)):
        arrow(ax, (bx + 0.45, y0 - 0.21), (bx + 0.45, y1 + 0.3))
    plus(ax, sx, yp1)
    plus(ax, sx, yp2)
    arrow(ax, (bx + 0.45, ya - 0.3), (sx + 0.16, yp1), rad=-0.25)
    arrow(ax, (bx + 0.45, ym - 0.3), (sx + 0.16, yp2), rad=-0.25)
    arrow(ax, (sx, yp1 - 0.25), (bx + 0.45 - (bw - 0.4) / 2, yn2), rad=0.0, color=COL["resid"], lw=0.9)
    arrow(ax, (sx, ys["emb"] - 0.28), (bx + 0.45 - (bw - 0.4) / 2, yn1), color=COL["resid"], lw=0.9)
    ax.plot([sx, sx], [ys["emb"] - 0.28, yp1 + 0.16], color=COL["resid"], lw=3, zorder=1, alpha=0.8)
    ax.plot([sx, sx], [yp1 - 0.16, yp2 + 0.16], color=COL["resid"], lw=3, zorder=1, alpha=0.8)
    ax.plot([sx, sx], [yp2 - 0.16, fy1 - 0.35], color=COL["resid"], lw=3, zorder=1, alpha=0.8)
    label(ax, sx - 0.12, (yp1 + yp2) / 2, "residual stream", fs=7, color=COL["resid"], rotation=90, ha="right")
    yf, yo, yn = fy1 - 0.55, fy1 - 1.25, fy1 - 1.95
    cbox(ax, bx, yf, bw, 0.4, "final Norm", "norm", fs=7.8)
    cbox(ax, bx, yo, bw, 0.55, "output head → probabilities", "out", fs=7.8)
    box(ax, bx, yn, bw, 0.42, "next token", fc="#ffffff", ec=COL["grey"], fs=8)
    arrow(ax, (sx, fy1 - 0.35), (bx - bw / 2, yf), color=COL["resid"], rad=0.2)
    arrow(ax, (bx, yf - 0.2), (bx, yo + 0.28))
    arrow(ax, (bx, yo - 0.28), (bx, yn + 0.21))
    # annotations ------------------------------------------------------------
    block_right = bx + 0.45 + (bw - 0.4) / 2
    anchors = {   # where each MAP_NOTES label points: (y, x of the part it points at)
        "emb_top": (ys["emb"] + 0.1, bx + bw / 2), "emb_low": (ys["emb"] - 0.25, bx + bw / 2),
        "norm1": (yn1, block_right),
        "attn+0.55": (ya + 0.55, block_right), "attn+0.25": (ya + 0.25, block_right),
        "attn-0.05": (ya - 0.05, block_right), "attn-0.35": (ya - 0.35, block_right),
        "attn-0.65": (ya - 0.65, block_right), "attn-0.95": (ya - 0.95, block_right),
        "mlp+0.2": (ym + 0.2, block_right), "mlp-0.15": (ym - 0.15, block_right),
        "stream": (yp2 - 0.5, sx + 0.2), "out": (yo, bx + bw / 2),
    }
    notes = [(anchors[key][0], text, tags, anchors[key][1]) for key, text, tags in MAP_NOTES]
    tx = 5.35
    chip = {"W": ("weights", COL["weights"]), "C": ("compute", COL["compute"]), "KV": ("KV cache", COL["kv"]),
            "passes": ("passes", "#7a4fa3")}
    notes.sort(key=lambda n: -n[0])
    prev = None
    for y, text, tags, x_from in notes:
        ly = y if prev is None else min(y, prev - 0.3)
        prev = ly
        ax.plot([x_from + 0.05, 4.75, tx - 0.08], [y, y, ly], color="#b6bdc9", lw=0.7, zorder=0)
        ax.plot([x_from + 0.05], [y], "o", ms=2.5, color="#8b93a1")
        label(ax, tx, ly, text, fs=7.2, color=INK, ha="left")
        x = tx + len(text) * 0.0 + 0
        for j, tg in enumerate(tags):
            name, c = chip[tg]
            ax.plot([tx - 0.35 + 0.12 * j], [ly], "s", ms=4, color=c, zorder=3)
    # legend of budgets
    ly = 0.25
    label(ax, 5.35, ly + 0.35, "Squares next to a label show which budget that swap cuts:", fs=7.2, ha="left", bold=True)
    x = 5.35
    for key in ("W", "C", "KV"):
        name, c = chip[key]
        box(ax, x + 0.55, ly, 1.1, 0.28, name, fc=tint(c, 0.75), ec=c, fs=6.8, bold=True)
        x += 1.3
    return ax


# =========================================================================== front
def start_here(doc: Doc):
    doc.chapter("", "Start here", "What this guide is, how it is organised, and the one idea behind everything")
    doc.para("This guide is an **unofficial, independent companion** to Zachary Huang's video *Give Me 2 Hours, "
             "I'll Make LLM Architectures Click Forever* (www.youtube.com/watch?v=CRHeytFA65g). It follows the "
             "video's chapters and its running example, and explains every architecture idea in it one step at a "
             "time. It is not affiliated with or endorsed by Zachary Huang: watch his video first, then use this "
             "guide and the code to make each idea concrete.")
    doc.para("Every computed number, heatmap and curve in it comes from the NumPy code in this project "
             "(`src/llm_arch/`), and every mechanism it describes is checked by a test in `tests/`. If a picture "
             "here says two things are equal, a test proves it.")
    doc.callout("warn", "Facts about real models are marked †", [
        "A **†** marks a **reported claim** about a specific model: its size, layout, training choices, speed or "
        "benchmark results, as stated in the source video or by the model's developers. This project cannot "
        "verify those. Its tests check the mechanisms and the arithmetic, not the vendors' numbers.",
        "The sizes of Llama 3.1 8B and GPT-2 small come from their published configs†; everything derived from "
        "them is computed here. Check a model's card before relying on a † fact.",
    ])
    doc.callout("idea", "The one idea of the whole guide", [
        "Almost every large language model released since 2019 is **still GPT-2's block**: attention, then an "
        "MLP, stacked dozens of times, with a residual stream running through.",
        "Each lab swaps **one or two parts** of that block to spend less of one of **three budgets**: "
        "**weight memory**, **compute per token**, and the **KV cache**.",
        "So for every method, ask two questions: *which part did they swap?* and *which budget did it shrink?*",
    ])
    doc.section("How every chapter is built")
    doc.steps([
        "**The problem.** What goes wrong, or what costs too much, with the part we have now.",
        "**The idea.** The fix in one or two sentences, usually with an everyday picture.",
        "**Step by step.** The computation broken into small numbered steps, with a diagram for each, "
        "drawn from real arrays computed by the project's code.",
        "**The numbers.** What it saves, on real model sizes from the video.",
        "**The proof.** The tests that check each claim. Run them yourself and change things to see them fail.",
    ])
    doc.section("The running example: Sam's chatbot")
    doc.para("The video follows one engineer, Sam, who serves **Llama 3.1 8B** on **one 80 GB GPU** and wants "
             "long conversations of up to **131,072 tokens**. Sam's three problems are exactly the three budgets: "
             "the weights must fit (16 GB), every token costs compute, and each long conversation's KV cache "
             "costs 17 GB. Most chapters end by asking: *how many of Sam's conversations fit now?*")
    doc.section("Notation used everywhere")
    doc.table(["symbol", "meaning", "Llama 3.1 8B†"], [
        ["T  or  t", "number of tokens in the text so far (context length); t is one position", "up to 131,072"],
        ["d", "model width: numbers per token in the residual stream", "4,096"],
        ["L", "number of layers (blocks)", "32"],
        ["H", "number of query heads per attention layer", "32"],
        ["hd", "head dimension: numbers per head", "128"],
        ["H_kv", "number of key/value heads (Chapter 5)", "8"],
        ["V", "vocabulary size: how many different tokens exist", "128,256"],
        ["k", "how many items are picked (top-k experts, top-k tokens)", "-"],
        ["BF16", "2-byte number format used to store weights and caches", "2 bytes"],
    ], widths=[1.1, 4.2, 1.5])
    doc.section("How to use this guide with the code")
    doc.code("""git clone https://github.com/colinlemus/llm-architectures
cd llm-architectures
pip install -e ".[dev]"                 # or: pip install numpy matplotlib pytest
python -m pytest -q                     # the whole test suite
python -m pytest tests/test_08_linear_attention.py -v    # one chapter's tests
python scripts/make_diagrams.py         # regenerate docs/diagrams/*.png
python scripts/make_guide_pdf.py        # rebuild this PDF""", title="terminal")
    doc.para("A good way to study: read a chapter here, open its module in `src/llm_arch/`, then break "
             "something on purpose in your own copy and watch a test fail. Each of these breaks was checked to "
             "fail the test named after it (undo it afterwards with `git checkout -- src`):")
    doc.bullets([
        "`causal_mask` (common.py): return all `True` → `test_causal_mask_future_tokens_cannot_change_the_past` "
        "fails, and so do many others.",
        "`flash_attention` (attention.py): drop the rescale by `corr` of the running sums → "
        "`test_flash_attention_equals_softmax_attention` fails.",
        "`mla_attention_naive` (mla.py): apply RoPE to the rebuilt keys K → "
        "`test_absorbed_mla_equals_rebuilding_every_key_and_value` fails (Section 6.3 explains why).",
        "`sigmoid_bias_router` (moe.py): choose experts by the scores without the bias → "
        "`test_aux_loss_free_balancing_evens_out_a_lopsided_router` fails.",
    ])
    doc.para("Appendix A lists every test of the methods and what each one checks.")
    doc.section("How this guide was made")
    doc.para("The code, the tests, this guide's text and figures, and the video course's pipeline were written "
             "with AI assistance (Claude Code, Anthropic's coding agent), directed and reviewed by the maintainer. "
             "The video course's narration is a synthetic voice (Kokoro text-to-speech), not a recording of a "
             "person. That is one more reason every mechanism here is backed by a test you can run: trust the "
             "tests, not the prose.")
    # The map goes last: its 6-inch figure would otherwise leave half of a page empty in the middle of
    # Start here. keep() moves the heading and its intro to the figure's page instead of orphaning them.
    doc.keep(7.2)
    doc.section("The map")
    doc.para("The figure below is the GPT block. Every later chapter replaces one labelled part. Keep coming "
             "back to it: when a chapter feels abstract, find its label here.")
    doc.figure(lambda f, r: draw_map(f, r), height=6.0,
               caption="The GPT block and where each chapter's swap plugs in. Coloured chips at the bottom are the three budgets.")


# =========================================================================== chapter 0
def foundations(doc: Doc):
    doc.chapter("0", "Foundations", "The five ideas every later chapter leans on",
                tags=("vectors", "dot products", "matrix multiply", "softmax", "bytes & FLOPs"))
    doc.para("You do not need much math for this guide, but you do need these five ideas to be solid. "
             "Each later chapter reuses them constantly.")

    # ---------------------------------------------------------------- tokens
    doc.section("0.1  Text becomes rows of numbers")
    doc.para("A model never sees letters. A **tokenizer** chops text into pieces (tokens) and gives each piece "
             "an id. The model owns a big table, the **embedding table**, with one row of `d` numbers per "
             "token id. Reading the text means looking up one row per token. From then on, each token is a "
             "**vector**: a list of `d` numbers (768 in GPT-2 small, 4,096 in Llama 3.1 8B).")
    words = ["The", "cat", "sat", "on", "the", "mat"]
    ids = [17, 4, 11, 9, 2, 14]
    g = np.random.default_rng(7)
    table = g.normal(size=(20, 8))

    def fig_tokens(fig, rect):
        ax, H = ican(fig, rect)
        y_w, y_id = H - 0.4, H - 1.25
        for i, (w, t) in enumerate(zip(words, ids)):
            x = 0.7 + i * 0.95
            box(ax, x, y_w, 0.8, 0.38, w, fc="#ffffff", ec=COL["grey"], fs=8)
            arrow(ax, (x, y_w - 0.2), (x, y_id + 0.18), lw=0.8)
            box(ax, x, y_id, 0.6, 0.32, str(t), fc=tint(COL["embed"], 0.75), ec=COL["embed"], fs=8, bold=True)
        label(ax, 0.1, y_w, "text", ha="left", fs=7, bold=True)
        label(ax, 0.1, y_id - 0.38, "token ids", ha="left", fs=7, bold=True)
        # table
        tx, ty, cell = 6.6, H - 0.25, 0.17
        grid(ax, table, tx, ty, cell=cell, cmap="RdBu_r", vmax=2.5,
             rows=[str(i) for i in range(20)], lfs=4.5, title="embedding table (V rows × d)", tfs=7)
        for t in ids:
            ax.add_patch(__import__("matplotlib").patches.Rectangle((tx, ty - (t + 1) * cell), 8 * cell, cell, fc="none",
                                                                     ec=COL["warn"], lw=1.2, zorder=5))
        # result
        rx, ry = 0.4, H - 2.15
        grid(ax, table[ids], rx + 1.35, ry, cell=0.2, cmap="RdBu_r", vmax=2.5,
             rows=words, lfs=6.5, title="x: one row (vector) per token  (T × d)", tfs=7)
        arrow(ax, (tx - 0.1, ty - 2.0), (rx + 1.35 + 8 * 0.2 + 0.15, ry - 0.5), rad=-0.25, text="look up rows", fs=7)
    doc.figure(fig_tokens, 3.6, "Tokenize, then look up one row of the embedding table per token. "
               "The orange outlines are the rows read. Colours are the numbers in each row (red positive, blue negative).")
    doc.callout("analogy", None, "Think of the embedding table as a dictionary where every word's definition is "
                "written as 768 numbers instead of a sentence. The rest of the model edits these definitions in "
                "context: \"bank\" next to \"river\" gets nudged one way, next to \"money\" another.")

    # ---------------------------------------------------------------- dot products
    doc.section("0.2  The dot product measures \"how well do these match?\"")
    doc.para("Multiply two vectors number by number and add up the results. That single number, the "
             "**dot product**, is large when the vectors point the same way, near zero when they are unrelated, "
             "and negative when they point in opposite directions. Attention (Chapter 1) is built entirely on it: "
             "a token's **query** is dotted with every other token's **key** to decide what to read.")
    doc.equation(r"q\cdot k = q_1k_1 + q_2k_2 + \cdots + q_dk_d = |q|\,|k|\cos\theta")
    q = np.array([1.0, 0.6])
    ks = {"k₁\nsimilar": np.array([0.95, 0.15]), "k₂\nunrelated": np.array([-0.5, 0.85]),
          "k₃\nopposite": np.array([-0.9, -0.5])}

    def fig_dot(fig, rect):
        r1, r2 = split(rect, 2, gap=0.06, weights=[1, 1.25])
        ax = plot_axes(fig, r1, "Three keys against one query")
        ax.set_xlim(-1.2, 1.3)
        ax.set_ylim(-0.8, 1.1)
        ax.set_aspect("equal")
        ax.axhline(0, color="#ccc", lw=0.6)
        ax.axvline(0, color="#ccc", lw=0.6)
        ax.annotate("", q, (0, 0), arrowprops=dict(arrowstyle="-|>", color=COL["attn"], lw=2))
        ax.text(q[0] + 0.04, q[1] + 0.05, "q", color=COL["attn"], fontsize=9, fontweight="bold")
        cols = [COL["out"], COL["grey"], COL["mlp"]]
        for (name, k), c in zip(ks.items(), cols):
            ax.annotate("", k, (0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.5))
            ax.text(k[0] * 1.12, k[1] * 1.12 - 0.05, name.split()[0], color=c, fontsize=8, fontweight="bold", ha="center")
        ax2 = plot_axes(fig, r2, "q · k for each key", ylabel="dot product")
        vals = [float(q @ k) for k in ks.values()]
        ax2.bar(range(3), vals, color=cols)
        ax2.set_xticks(range(3), list(ks.keys()), fontsize=6.5)
        ax2.axhline(0, color="#888", lw=0.7)
        for i, v in enumerate(vals):
            ax2.text(i, v + (0.05 if v >= 0 else -0.12), f"{v:+.2f}", ha="center", fontsize=8)
    doc.figure(fig_dot, 2.6, "Same direction gives a big positive score, a right angle gives about zero, "
               "opposite gives a negative score.")

    # ---------------------------------------------------------------- matmul
    doc.section("0.3  A matrix multiply is many dot products, 2 FLOPs per weight")
    doc.para("A **weight matrix** W with `d` rows and `m` columns turns a vector of `d` numbers into a vector "
             "of `m` numbers. Output number j is the dot product of the input with column j. Every layer in a "
             "transformer is mostly this operation, which is why the weights *are* the model.")
    doc.equation(r"y_j = \sum_{i=1}^{d} x_i\,W_{ij}\qquad (x: 1\times d,\;\; W: d\times m,\;\; y: 1\times m)")
    x = np.array([[1.0, -2.0, 0.5, 3.0]])
    W = np.array([[0.5, -1.0, 2.0], [1.0, 0.5, 0.0], [-2.0, 1.0, 1.0], [0.0, 1.5, -0.5]])
    y = x @ W

    def fig_mm(fig, rect):
        ax, H = ican(fig, rect)
        cell = 0.48
        top = H - 0.45
        grid(ax, x, 0.4, top - 1.0, cell=cell, fmt=".1f", fs=7.5, vmax=3, title="x (1 × 4)")
        label(ax, 2.55, top - 1.25, "×", fs=16, color=INK)
        grid(ax, W, 2.95, top, cell=cell, fmt=".1f", fs=7.5, vmax=3, title="W (4 × 3)")
        ax.add_patch(__import__("matplotlib").patches.Rectangle((2.95 + cell, top - 4 * cell), cell, 4 * cell,
                                                                 fc="none", ec=COL["warn"], lw=2, zorder=6))
        label(ax, 4.75, top - 1.25, "=", fs=16, color=INK)
        grid(ax, y, 5.1, top - 1.0, cell=cell, fmt=".1f", fs=7.5, vmax=3, title="y (1 × 3)")
        ax.add_patch(__import__("matplotlib").patches.Rectangle((5.1 + cell, top - 1.0 - cell), cell, cell,
                                                                 fc="none", ec=COL["warn"], lw=2, zorder=6))
        label(ax, 6.95, top - 0.55, "y₂ = 1·(−1) + (−2)·0.5 + 0.5·1 + 3·1.5", fs=7.5, ha="left", color=INK)
        label(ax, 6.95, top - 0.9, f"    = {y[0, 1]:.1f}", fs=7.5, ha="left", color=INK)
        label(ax, 6.95, top - 1.45, "4 multiplies + 4 adds per column", fs=7.2, ha="left")
        label(ax, 6.95, top - 1.75, "= 2 FLOPs for each of the 12 weights", fs=7.2, ha="left")
        label(ax, 6.95, top - 2.05, "→ 24 FLOPs for this token", fs=7.2, ha="left", bold=True)
    doc.figure(fig_mm, 1.75, "Each output is a dot product of the input with one column (orange). "
               "Every weight is used once: one multiply and one add.")
    doc.callout("idea", "The rule of thumb used all through the guide",
                "Pushing one token through a weight matrix costs **2 FLOPs per weight** (one multiply, one add). "
                "So a model's compute per token is about **2 × (number of weights the token actually uses)**. "
                "An 8-billion-weight dense model spends about 16 billion FLOPs per token. Mixture of Experts "
                "(Chapter 10) works by making each token use only a few of the weights.")

    # ---------------------------------------------------------------- softmax
    doc.section("0.4  Softmax turns scores into shares that add up to 1")
    doc.para("Attention scores and output logits are arbitrary numbers. **Softmax** turns them into positive "
             "shares that add to exactly 1: exponentiate each score, then divide by the total. Bigger scores get "
             "exponentially bigger shares.")
    doc.equation(r"\mathrm{softmax}(s)_i = \frac{e^{s_i}}{\sum_j e^{s_j}}")
    s = np.array([2.0, 1.0, 0.1, -1.0])

    def fig_softmax(fig, rect):
        rs = split(rect, 4, gap=0.05)
        names = ["A", "B", "C", "D"]
        e = np.exp(s)
        p = softmax(s)
        data = [("1. scores s", s, COL["grey"], "{:+.1f}"), ("2. exp(s): all positive", e, COL["compute"], "{:.2f}"),
                (f"3. divide by total ({e.sum():.2f})", p, COL["attn"], "{:.2f}")]
        for r, (t, vals, c, f) in zip(rs[:3], data):
            ax = plot_axes(fig, r, t, fs=7.5)
            ax.bar(names, vals, color=c)
            ax.axhline(0, color="#888", lw=0.6)
            for i, v in enumerate(vals):
                ax.text(i, v + 0.04 * max(abs(vals)) if v >= 0 else v - 0.04 * max(abs(vals)), f.format(v),
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=6.5)
            ax.set_ylim(min(0, vals.min() * 1.45), vals.max() * 1.25)
        ax = plot_axes(fig, rs[3], "scale changes sharpness", fs=7.5)
        for mult, c in ((0.5, "#9aa1ad"), (1, COL["attn"]), (4, COL["warn"])):
            ax.plot(names, softmax(s * mult), "o-", color=c, ms=3, lw=1.2, label=f"softmax({mult:g}·s)")
        ax.legend(fontsize=6, frameon=False)
    doc.figure(fig_softmax, 2.4, "Softmax step by step. Right: multiplying all scores by a bigger number makes the "
               "winner take almost everything; a smaller number spreads the shares out.")
    doc.bullets([
        "**The shares always add to 1.** A head that has nothing useful to read must still spend all of its "
        "attention somewhere. This innocent fact causes *attention sinks* (Chapter 7).",
        "**Only differences matter.** Adding the same number to every score changes nothing, so code subtracts "
        "the largest score first to keep `exp()` from overflowing. FlashAttention (Chapter 4) relies on this.",
        "**Scale matters.** Dot products of long vectors get large, which would make softmax pick one winner "
        "too eagerly. That is why attention divides scores by $\\sqrt{hd}$, and why QK-Norm (Chapter 3) exists.",
    ])

    # ---------------------------------------------------------------- bytes
    doc.section("0.5  Bytes, FLOPs, and the two phases of serving")
    doc.para("Every number the model stores takes space. Modern models store weights and caches in **BF16**: "
             "2 bytes per number. So a model's weight memory is simply `parameters × 2 bytes`.")
    doc.table(["unit", "size", "used for"], [
        ["KiB (kibibyte)", "1,024", "KV cache per token (Llama 3.1 8B: 128 KiB)"],
        ["GB (gigabyte)", "1,000,000,000", "GPU memory (80 GB), weights (16 GB), whole caches (17 GB)"],
        ["GFLOP", "10⁹ floating point operations", "compute per token (≈ 16 GFLOPs for 8B weights)"],
    ], widths=[1.4, 2.0, 3.6])
    doc.para("Serving a chatbot happens in two phases, and the budgets hurt differently in each:")

    def fig_phases(fig, rect):
        ax, H = ican(fig, rect)
        cy = H / 2 + 0.1
        label(ax, 2.3, H - 0.2, "PREFILL: read the whole prompt", fs=8, bold=True, color=INK)
        for i in range(6):
            box(ax, 0.55 + i * 0.7, cy + 0.55, 0.55, 0.32, f"t{i + 1}", fc="#fff", ec=COL["grey"], fs=7)
            arrow(ax, (0.55 + i * 0.7, cy + 0.38), (0.55 + i * 0.7, cy - 0.1), lw=0.8)
        cbox(ax, 2.3, cy - 0.38, 4.3, 0.5, "one big parallel pass over all tokens", "attn", fs=7.5)
        label(ax, 2.3, cy - 1.0, "lots of math at once: limited by compute", fs=7, italic=True)
        label(ax, 2.3, cy - 1.3, "(attention compares every pair: T × T scores)", fs=7, italic=True)
        label(ax, 7.4, H - 0.2, "DECODE: write one token per pass", fs=8, bold=True, color=INK)
        for i in range(4):
            x = 5.6 + i * 1.2
            cbox(ax, x, cy - 0.15, 0.95, 0.5, f"pass {i + 1}", "out", fs=7)
            box(ax, x, cy + 0.6, 0.6, 0.3, f"tok {i + 1}", fc="#fff", ec=COL["grey"], fs=6.5)
            arrow(ax, (x, cy + 0.1), (x, cy + 0.45), lw=0.8)
            if i < 3:
                arrow(ax, (x + 0.3, cy + 0.6), (x + 1.2 - 0.48, cy - 0.15), rad=-0.3, lw=0.8, color=COL["grey"])
        label(ax, 7.4, cy - 1.0, "each pass reads ALL the weights to make 1 token:", fs=7, italic=True)
        label(ax, 7.4, cy - 1.3, "limited by memory speed, not math", fs=7, italic=True)
    doc.figure(fig_phases, 2.3, "Prefill processes the prompt in parallel. Decode is a loop that writes one token "
               "per pass and must keep every earlier token's keys and values around (the KV cache).")
    doc.callout("recap", None, [
        "Tokens become vectors by table lookup.",
        "Dot products score matches; a matrix multiply is many dot products, about 2 FLOPs per weight.",
        "Softmax turns scores into shares that always add to 1.",
        "Weights and caches cost 2 bytes per number in BF16; decode is a one-token-per-pass loop.",
    ])


# =========================================================================== chapter 1
def gpt_block(doc: Doc):
    doc.chapter("1", "The GPT-2 block, step by step", "Video 01:31-21:36 · src/llm_arch/gpt2.py · tests/test_02_gpt2.py",
                tags=("embedding", "attention", "multi-head", "MLP", "residual stream", "KV cache"))
    doc.para("GPT-2 (2019) is the skeleton of every model in this guide. It is short enough to write in about "
             "100 lines of NumPy, which is exactly what `TinyGPT2` in `src/llm_arch/gpt2.py` is. This chapter walks "
             "one piece of text through it.")
    doc.code("""x = token_embedding[tokens] + position_embedding[0:T]       # (T, d)
repeat N times:
    x = x + Attention(LayerNorm(x))    # tokens talk to each other (causal)
    x = x + MLP(LayerNorm(x))          # each token thinks alone
logits = LayerNorm(x) @ token_embedding.T                    # (T, V)
next_token = argmax(logits[-1])  (or sample from softmax(logits[-1]))""", title="the whole model")

    def fig_overview(fig, rect):
        ax, H = ican(fig, rect)
        y = H / 2
        xs = [0.55, 1.95, 3.45, 4.95, 6.45, 7.95, 9.3]
        items = [("tokens\n(T ids)", None), ("embed\n+ position", "embed"), ("LayerNorm\n→ Attention", "attn"),
                 ("+", "resid"), ("LayerNorm\n→ MLP", "mlp"), ("+", "resid"), ("head →\nnext token", "out")]
        for x, (t, k) in zip(xs, items):
            if t == "+":
                plus(ax, x, y, r=0.22)
            elif k is None:
                box(ax, x, y, 0.95, 0.75, t, fc="#fff", ec=COL["grey"], fs=7.2)
            else:
                cbox(ax, x, y, 1.25, 0.75, t, k, fs=7.2)
        for a, b in zip(xs[:-1], xs[1:]):
            arrow(ax, (a + 0.5, y), (b - 0.55 if b not in (xs[3], xs[5]) else b - 0.24, y), lw=1)
        # skip connections
        arrow(ax, (xs[1] + 0.3, y + 0.38), (xs[3], y + 0.22), rad=-0.45, color=COL["resid"], lw=1.2,
              text="copy (skip)", fs=6.5, toff=(0, 0.42))
        arrow(ax, (xs[3] + 0.1, y + 0.2), (xs[5], y + 0.22), rad=-0.45, color=COL["resid"], lw=1.2,
              text="copy (skip)", fs=6.5, toff=(0, 0.42))
        ax.add_patch(__import__("matplotlib").patches.FancyBboxPatch((2.65, y - 0.75), 4.65, 1.95,
                     boxstyle="round,pad=0,rounding_size=0.1", fc="none", ec="#b6bdc9", ls="--", lw=1))
        label(ax, 4.95, y - 0.6, "one block, repeated N times (12 in GPT-2 small, 32 in Llama 3.1 8B)", fs=7)
    doc.figure(fig_overview, 1.75, "The whole model. The dashed block repeats. Blue arrows are the residual "
               "stream: each half-block adds an edit to a copy of its input.")

    # ---------------------------------------------------------------- step 1
    m = TinyGPT2(vocab_size=20, d_model=8, n_heads=2, n_layers=2, max_len=16, seed=3)
    toks = np.array([17, 4, 11, 9, 2, 14])
    words = ["The", "cat", "sat", "on", "the", "mat"]
    doc.section("1.1  Step 1: look up tokens, add positions")
    doc.para("Each token id selects a row of the token embedding table (Chapter 0). GPT-2 also owns a second "
             "table with one learned row per **position** (0, 1, 2, … up to 1,023) and simply adds it. Without it "
             "the model could not tell \"dog bites man\" from \"man bites dog\" (Chapter 3 shows why, and replaces "
             "this table with RoPE).")

    def fig_embed(fig, rect):
        ax, H = ican(fig, rect)
        te, pe = m.wte[toks], m.wpe[:6]
        vm = np.abs(te + pe).max()
        top = H - 0.4
        cell = 0.27
        grid(ax, te, 0.9, top, cell, vmax=vm, rows=words, title="token rows wte[ids]", tfs=7)
        label(ax, 3.4, top - 0.8, "+", fs=16, color=INK)
        grid(ax, pe, 3.85, top, cell, vmax=vm, rows=[f"pos {i}" for i in range(6)], title="position rows wpe[0:6]", tfs=7)
        label(ax, 6.35, top - 0.8, "=", fs=16, color=INK)
        grid(ax, te + pe, 6.95, top, cell, vmax=vm, rows=words, title="x: the residual stream (T × d)", tfs=7)
    doc.figure(fig_embed, 2.25, "Real numbers from TinyGPT2 (d = 8). Note the two \"the\" rows: same token row, "
               "different position row, so the sums differ.")

    # ---------------------------------------------------------------- attention
    doc.section("1.2  Step 2: attention, the part where tokens talk")
    doc.para("Attention lets each token pull in information from earlier tokens. Every token produces three "
             "vectors from its own row using three weight matrices:")
    doc.bullets([
        "a **query** q = x·W_q: *what am I looking for?*",
        "a **key** k = x·W_k: *what do I contain?*",
        "a **value** v = x·W_v: *what do I hand over if someone picks me?*",
    ])
    doc.para("Then each token scores its query against every key, turns the scores into shares with softmax, "
             "and takes that share-weighted mix of the values. Here it is with real numbers: 5 tokens, model "
             "width 4, one head of width 3.")
    g = np.random.default_rng(11)
    X = np.round(g.normal(size=(5, 4)), 1)
    Wq, Wk, Wv = (np.round(g.normal(scale=0.7, size=(4, 3)), 1) for _ in range(3))
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    S = Q @ K.T / np.sqrt(3)
    mask = causal_mask(5)
    O, A = scaled_dot_product_attention(Q, K, V, mask)
    toks5 = ["t1", "t2", "t3", "t4", "t5"]

    def fig_qkv(fig, rect):
        ax, H = ican(fig, rect)
        top = H - 0.35
        c = 0.36
        grid(ax, X, 0.55, top, c, fmt=".1f", fs=6, rows=toks5, title="x  (5 tokens × 4)", tfs=7)
        for i, (Wm, M, nm, col) in enumerate(((Wq, Q, "Q = x·W_q", COL["attn"]), (Wk, K, "K = x·W_k", COL["compute"]),
                                             (Wv, V, "V = x·W_v", COL["out"]))):
            x0 = 3.0 + i * 2.45
            grid(ax, M, x0, top, c, fmt=".1f", fs=6, title=nm, tfs=7, outline=col)
            arrow(ax, (0.55 + 4 * c + 0.05, top - 0.9), (x0 - 0.05, top - 0.9 - 0.12 * i), lw=0.8, color=col)
        label(ax, 5.5, top - 5 * c - 0.35, "three learned matrices turn every token row into a query, a key and a value",
              fs=7, italic=True)
    doc.figure(fig_qkv, 2.45, "Step 2a: queries, keys and values. Each row belongs to one token.")
    doc.steps([
        "**Score every pair.** S = Q·Kᵀ / √3. Entry (i, j) says how well token i's query matches token j's key. "
        "Dividing by the square root of the head width keeps the scores in a sensible range.",
        "**Hide the future (causal mask).** Token i may only read tokens 1…i. Future entries are set to −∞ so "
        "softmax gives them zero share. This is what lets the model be trained to predict the next token: it can't peek.",
        "**Softmax each row.** Each row of scores becomes shares that add up to 1: the attention weights A.",
        "**Mix the values.** Output row i = Σⱼ A[i, j]·V[j]: a blend of the values it paid attention to.",
    ])

    def fig_attn(fig, rect):
        ax, H = ican(fig, rect)
        top = H - 0.35
        c = 0.36
        grid(ax, S, 0.5, top, c, fmt=".1f", fs=5.6, rows=toks5, cols=toks5, title="① scores S = QKᵀ/√3", tfs=7)
        grid(ax, np.where(mask, S, np.nan), 2.95, top, c, fmt=".1f", fs=5.6, cols=toks5, title="② mask the future", tfs=7,
             vmax=np.abs(S).max())
        grid(ax, A, 5.4, top, c, fmt=".2f", fs=5.2, cmap="Purples", vmin=0, vmax=1, cols=toks5, mask=mask,
             title="③ softmax rows → A", tfs=7)
        grid(ax, O, 7.85, top, c, fmt=".1f", fs=6, title="④ output = A·V", tfs=7, outline=COL["out"])
        for x0, x1 in ((0.5 + 5 * c, 2.95), (2.95 + 5 * c, 5.4), (5.4 + 5 * c, 7.85)):
            arrow(ax, (x0 + 0.05, top - 0.9), (x1 - 0.05, top - 0.9), lw=1)
        label(ax, 5.4 + 2.5 * c, top - 5 * c - 0.45, "every row adds up to 1", fs=7, italic=True)
        label(ax, 2.95 + 2.5 * c, top - 5 * c - 0.45, "grey = −∞ (can't read)", fs=7, italic=True)
    doc.figure(fig_attn, 2.5, "Steps ①–④ with the real numbers. Row t5 of A shows how the last token splits "
               "its attention over all five tokens.")
    doc.equation(r"\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{hd}} + \mathrm{mask}\right)V")
    doc.callout("test", None, [
        "`test_causal_mask_future_tokens_cannot_change_the_past`: change token 5 and the outputs for tokens 1-4 "
        "do not move at all.",
        "`test_attention_rows_sum_to_one_and_ignore_the_future`: every row of A adds up to exactly 1 and puts "
        "zero weight on later tokens.",
    ])

    # ---------------------------------------------------------------- multi-head
    doc.section("1.3  Step 3: many heads look for different things")
    doc.para("One attention pattern per layer is limiting: a token may need to find its verb *and* the previous "
             "sentence's subject at the same time. So the width is split into **heads**. GPT-2 small splits "
             "d = 768 into 12 heads of 64 numbers; Llama 3.1 8B splits 4,096 into 32 heads of 128. Each head runs "
             "steps ①–④ on its own slice with its own pattern, the head outputs are glued back together, and one "
             "more matrix W_o mixes them.")
    gh = np.random.default_rng(5)
    xh = m.wte[toks] + m.wpe[:6]
    xh = (xh - xh.mean(1, keepdims=True)) / xh.std(1, keepdims=True)
    maps = []
    for _h in range(2):
        qh, kh = xh @ gh.normal(scale=1.0, size=(8, 4)), xh @ gh.normal(scale=1.0, size=(8, 4))
        maps.append(scaled_dot_product_attention(qh, kh, kh, causal_mask(6))[1])

    def fig_heads(fig, rect):
        r_left, r_mid, r_right = split(rect, 3, gap=0.03, weights=[1.25, 1.0, 1.0])
        ax, H = ican(fig, r_left, width_units=4.0)
        c = 0.38
        cols = [COL["attn"]] * 4 + [COL["compute"]] * 4
        label(ax, 2.0, H - 0.25, "one token's q (d = 8)", fs=7, bold=True, color=INK)
        for i in range(8):
            ax.add_patch(__import__("matplotlib").patches.Rectangle((0.5 + i * c, H - 0.9), c, c, fc=tint(cols[i], 0.4),
                                                                     ec="white", lw=1))
        label(ax, 0.5 + 2 * c, H - 1.15, "head 1", fs=7, color=COL["attn"], bold=True)
        label(ax, 0.5 + 6 * c, H - 1.15, "head 2", fs=7, color=COL["compute"], bold=True)
        label(ax, 2.0, H - 1.6, "split into H slices of hd numbers", fs=6.8, italic=True)
        label(ax, 2.0, H - 1.9, "each slice does its own attention", fs=6.8, italic=True)
        label(ax, 2.0, H - 2.4, "outputs: concat → · W_o", fs=6.8, italic=True)
        for r, h, cm in ((r_mid, 0, "Purples"), (r_right, 1, "Oranges")):
            a = heat_axes(fig, r)
            heat(a, maps[h], f"head {h + 1}", cmap=cm, vmin=0, vmax=1, fmt=".2f", fs=5.5,
                 mask=causal_mask(6))
            a.set_xticks(range(6), words, fontsize=6, rotation=45)
            a.set_yticks(range(6), words, fontsize=6)
    doc.figure(fig_heads, 2.6, "Two heads with different (random) weights read the same sentence differently. "
               "Rows: the reading token; columns: the token read; grey: the future. Training turns such differences "
               "into useful jobs, such as one head tracking the previous word and another the sentence's subject.")

    # ---------------------------------------------------------------- mlp
    doc.section("1.4  Step 4: the MLP, where each token thinks alone")
    doc.para("After attention, every token goes through the same small two-layer network *on its own*: widen "
             "from d to 4d numbers, bend each number with a curve (GELU), shrink back to d. No token looks at "
             "another here. The MLP is where most of a model's *knowledge* lives: in Llama 3.1 8B the MLPs hold "
             "about **70 %** of all weights.")
    doc.equation(r"\mathrm{MLP}(x) = \mathrm{GELU}(x\,W_{up} + b_{up})\,W_{down} + b_{down}")

    def fig_mlp(fig, rect):
        r1, r2 = split(rect, 2, gap=0.07, weights=[1.35, 1])
        ax, H = ican(fig, r1, width_units=6)
        cy = H / 2
        heights = [(0.6, "x\nd", COL["resid"]), (2.0, "up\n4d", COL["mlp"]), (2.0, "GELU\n4d", COL["mlp"]),
                   (0.6, "down\nd", COL["resid"])]
        xs = [0.6, 2.1, 3.6, 5.1]
        for x, (h, t, c) in zip(xs, heights):
            box(ax, x, cy, 0.7, h, t, fc=tint(c, 0.7), ec=c, fs=7, bold=True)
        for a, b in zip(xs[:-1], xs[1:]):
            arrow(ax, (a + 0.38, cy), (b - 0.38, cy))
        label(ax, 1.35, cy + 1.15, "× W_up (d × 4d)", fs=6.5)
        label(ax, 4.35, cy + 1.15, "× W_down (4d × d)", fs=6.5)
        label(ax, 3.0, 0.15, "GPT-2 small: 768 → 3,072 → 768", fs=6.8, italic=True)
        ax2 = plot_axes(fig, r2, "GELU: a soft switch", xlabel="input", ylabel="output")
        z = np.linspace(-4, 3, 200)
        ax2.plot(z, gelu(z), color=COL["mlp"], lw=2, label="GELU")
        ax2.plot(z, np.maximum(z, 0), color=COL["grey"], lw=1, ls="--", label="ReLU (hard switch)")
        ax2.legend(fontsize=6.5, frameon=False)
    doc.figure(fig_mlp, 2.3, "The MLP widens, bends, and narrows. GELU lets positive signals through, "
               "blocks most negative ones, and is smooth near zero.")

    # ---------------------------------------------------------------- residual
    doc.section("1.5  Step 5: the residual stream and LayerNorm")
    doc.para("Notice the `x = x + …` lines. Neither attention nor the MLP replaces x; each computes an **edit** "
             "that is *added* to it. Picture a highway (the **residual stream**) running from the embedding to the "
             "output. Every half-block takes an off-ramp, reads the traffic, and merges a small change back in. "
             "Two reasons this matters:")
    doc.bullets([
        "**Training works at depth.** Gradients flow straight down the highway, so 100-layer models still learn.",
        "**Layers can be lazy.** A layer that has nothing to add can output almost zero and the stream passes untouched.",
    ])
    doc.para("Each off-ramp starts with a **LayerNorm**, which rescales the token's numbers to mean 0 and standard "
             "deviation 1 before the layer reads them, so every layer sees inputs in a steady range no matter how "
             "big the stream has grown. Chapter 3 swaps it for the cheaper RMSNorm, and Chapter 12 rewires the "
             "highway itself.")

    def fig_stream(fig, rect):
        ax, H = ican(fig, rect)
        y = H / 2 - 0.1
        ax.plot([0.3, 9.7], [y, y], color=COL["resid"], lw=5, alpha=0.75, solid_capstyle="round", zorder=1)
        label(ax, 0.3, y - 0.35, "embedding", fs=7, ha="left", color=COL["resid"], bold=True)
        label(ax, 9.7, y - 0.35, "to the output head", fs=7, ha="right", color=COL["resid"], bold=True)
        for i, (t, k) in enumerate([("Attn 1", "attn"), ("MLP 1", "mlp"), ("Attn 2", "attn"), ("MLP 2", "mlp"),
                                    ("…", None)]):
            x = 1.4 + i * 1.85
            if k is None:
                label(ax, x + 0.4, y + 0.9, "… × N", fs=8, bold=True)
                continue
            cbox(ax, x + 0.4, y + 0.95, 1.1, 0.45, t, k, fs=7)
            box(ax, x - 0.15, y + 0.42, 0.55, 0.22, "Norm", fc=tint(COL["norm"], 0.7), ec=COL["norm"], fs=5.8)
            arrow(ax, (x - 0.5, y + 0.05), (x - 0.15, y + 0.3), lw=0.8, rad=-0.2)
            arrow(ax, (x - 0.1, y + 0.53), (x + 0.1, y + 0.75), lw=0.8)
            arrow(ax, (x + 0.85, y + 0.75), (x + 1.05, y + 0.16), lw=0.8, rad=-0.2)
            plus(ax, x + 1.1, y, r=0.15)
            label(ax, x + 1.5, y + 0.5, "+ edit", fs=6, italic=True, color=MUTED)
    doc.figure(fig_stream, 1.75, "The residual stream: a highway of d numbers per token. Every half-block reads a "
               "normalised copy and adds its edit back.")

    # ---------------------------------------------------------------- output
    doc.section("1.6  Step 6: from the last vector to the next token")
    doc.para("After the last block, a final LayerNorm is applied and the stream is multiplied by the **transpose of "
             "the token embedding table**: one score (a *logit*) per vocabulary entry, measuring how well the final "
             "vector matches each token's row. GPT-2 reuses (\"ties\") the embedding table here instead of learning a "
             "separate output matrix. Softmax turns logits into probabilities, and the next token is the most likely "
             "one (greedy) or a random draw from them (sampling).")
    logits = m.forward(toks)
    p = softmax(logits[-1])
    order = np.argsort(-p)[:8]

    def fig_head(fig, rect):
        r1, r2 = split(rect, 2, gap=0.06, weights=[1.2, 1])
        ax, H = ican(fig, r1, width_units=5.5)
        cy = H / 2
        steps = [("last vector\n(d)", "resid"), ("· wteᵀ\nlogits (V)", "out"), ("softmax\nprobs (V)", "attn"),
                 ("pick one\n→ token", "out")]
        for i, (t, k) in enumerate(steps):
            cbox(ax, 0.65 + i * 1.4, cy, 1.15, 0.8, t, k, fs=6.8)
            if i:
                arrow(ax, (0.65 + (i - 1) * 1.4 + 0.6, cy), (0.65 + i * 1.4 - 0.6, cy))
        ax2 = plot_axes(fig, r2, "TinyGPT2: next-token probabilities", ylabel="probability")
        ax2.bar([f"id {i}" for i in order], p[order], color=[COL["out"]] + [COL["grey"]] * 7)
        ax2.tick_params(axis="x", labelsize=6, rotation=45)
    doc.figure(fig_head, 2.2, "The output head. Right: top-8 of the 20 probabilities from TinyGPT2 for the token "
               "after \"The cat sat on the mat\". It is untrained, so the choice is arbitrary but the mechanics are real.")

    # ---------------------------------------------------------------- kv cache
    doc.section("1.7  Step 7: writing text, and why the KV cache exists")
    doc.para("To write a reply, the model runs a loop: predict a token, append it, predict the next. At step t "
             "the new token needs the keys and values of *all* earlier tokens, in every layer. Those never change "
             "(earlier tokens can't see later ones), so recomputing them every step would be wasted work. Instead "
             "they are stored: the **KV cache**. Each step adds one row of keys and one row of values per layer, "
             "and the new token's query reads all the stored rows.")

    def fig_cache(fig, rect):
        ax, H = ican(fig, rect)
        top = H - 0.3
        g2 = np.random.default_rng(2)
        kv = g2.normal(size=(5, 4))
        for s in range(4):
            x0 = 0.35 + s * 2.45
            label(ax, x0 + 0.85, top, f"step {s + 1}: write token {s + 2}", fs=7.2, bold=True, color=INK)
            n = s + 2
            for r in range(n):
                new = r == n - 1
                for j in range(4):
                    ax.add_patch(__import__("matplotlib").patches.Rectangle(
                        (x0 + 0.1 + j * 0.2, top - 0.5 - (r + 1) * 0.22), 0.2, 0.22,
                        fc=tint(COL["cache"], 0.15 if new else 0.65), ec="white", lw=0.6))
                    ax.add_patch(__import__("matplotlib").patches.Rectangle(
                        (x0 + 1.0 + j * 0.2, top - 0.5 - (r + 1) * 0.22), 0.2, 0.22,
                        fc=tint(COL["compute"], 0.15 if new else 0.65), ec="white", lw=0.6))
            label(ax, x0 + 0.5, top - 0.35, "K cache", fs=6.3, color=COL["cache"], bold=True)
            label(ax, x0 + 1.4, top - 0.35, "V cache", fs=6.3, color=COL["compute"], bold=True)
            qy = top - 0.5 - (n + 0.9) * 0.22 - 0.25
            box(ax, x0 + 0.5, qy, 0.7, 0.28, "new q", fc=tint(COL["attn"], 0.6), ec=COL["attn"], fs=6.3, bold=True)
            arrow(ax, (x0 + 0.5, qy + 0.15), (x0 + 0.5, top - 0.5 - n * 0.22 - 0.02), lw=0.8, color=COL["attn"])
            label(ax, x0 + 0.95, 0.25, f"{n} rows stored", fs=6.5, italic=True)
        _ = kv
    doc.figure(fig_cache, 2.45, "The KV cache grows by one row per token (dark rows are new), in every layer and "
               "every key/value head. Nothing is recomputed; the new query reads all stored rows.")
    doc.callout("test", None, [
        "`test_kv_cache_decoding_gives_identical_logits`: feeding tokens one at a time through `forward_step` with "
        "a cache gives exactly the same logits as one full `forward` pass (to 1e-10).",
        "`test_kv_cache_grows_linearly_one_token_at_a_time`: after 8 tokens the cache holds exactly "
        "8 × 2 × layers × d numbers, one key row and one value row per token per layer.",
    ])
    doc.callout("warn", "The price", "The cache must be kept for the whole conversation, for every layer. For long "
                "chats it becomes bigger than the model itself. That single fact drives Chapters 4-9.")

    # ---------------------------------------------------------------- params
    doc.section("1.8  Counting GPT-2 small's 124,439,808 parameters")
    d, V, Lr, ctx = 768, 50257, 12, 1024
    parts = [
        ("token embedding (tied with output)", "V × d", V * d),
        ("position embedding", "1024 × d", ctx * d),
        ("attention: W_qkv + bias", "d × 3d + 3d", 3 * d * d + 3 * d),
        ("attention: W_o + bias", "d × d + d", d * d + d),
        ("MLP: W_up + bias", "d × 4d + 4d", 4 * d * d + 4 * d),
        ("MLP: W_down + bias", "4d × d + d", 4 * d * d + d),
        ("two LayerNorms (γ, β each)", "4d", 4 * d),
        ("one layer in total", "12d² + 13d", 12 * d * d + 13 * d),
        ("× 12 layers", "", Lr * (12 * d * d + 13 * d)),
        ("final LayerNorm", "2d", 2 * d),
    ]
    total = V * d + ctx * d + Lr * (12 * d * d + 13 * d) + 2 * d
    assert total == TinyGPT2.expected_num_params(V, d, Lr, ctx) == 124_439_808
    doc.para("Counting weights by hand is the best way to make the block concrete. With V = 50,257, d = 768, "
             "12 layers and 1,024 positions:")
    doc.table(["part", "shape", "parameters"],
              [[a, b, f"{c:,}"] for a, b, c in parts] + [["**total**", "", f"**{total:,}**"]],
              widths=[3.3, 1.8, 1.6], align=["left", "left", "right"])
    doc.callout("test", None, "`test_real_gpt2_small_parameter_count`: the closed form "
                "V·d + 1024·d + L·(12d² + 13d) + 2d reproduces GPT-2 small's published 124,439,808, and "
                "`TinyGPT2.num_params()` matches the formula for any size.")


# =========================================================================== chapter 2
def three_budgets(doc: Doc):
    doc.chapter("2", "The three budgets", "Video 01:31-21:36 · src/llm_arch/budgets.py · tests/test_01_budgets.py",
                tags=("weight memory", "compute per token", "KV cache", "Sam's GPU"))
    doc.para("Every swap in this guide exists to spend less of one of three budgets. This chapter measures all "
             "three on Sam's model, Llama 3.1 8B, using `src/llm_arch/budgets.py`.")
    p = budgets.dense_param_breakdown(CFG)
    per_tok = budgets.kv_cache_bytes_per_token(CFG.n_layers, CFG.n_kv_heads, CFG.head_dim)
    w_bytes = budgets.weight_memory_bytes(p["total"])
    mm = budgets.matmul_flops_per_token(p["total"])

    def fig_three(fig, rect):
        ax, H = ican(fig, rect)
        cards = [
            ("1  WEIGHT MEMORY", COL["weights"], "bytes to hold every parameter", "params × 2 bytes",
             f"8.03 B × 2 = {w_bytes / GB:.1f} GB", "paid once"),
            ("2  COMPUTE PER TOKEN", COL["compute"], "math to write one token", "≈ 2 × active params\n+ attention (grows)",
             f"≈ {mm / 1e9:.0f} GFLOPs + attention", "paid every token"),
            ("3  KV CACHE", COL["kv"], "stored keys & values of past tokens",
             "2 × L × H_kv × hd × 2 bytes\nper token", f"128 KiB/token → {per_tok * budgets.LONG_CONTEXT / GB:.1f} GB/chat",
             "paid per conversation"),
        ]
        for i, (t, c, what, f, v, when) in enumerate(cards):
            x = 1.65 + i * 3.35
            box(ax, x, H / 2, 3.1, H - 0.2, "", fc=tint(c, 0.88), ec=c, lw=1.4)
            box(ax, x, H - 0.4, 3.1, 0.4, t, fc=c, ec=c, fs=7.6, bold=True, color="white")
            label(ax, x, H - 0.95, what, fs=7, italic=True)
            label(ax, x, H / 2 - 0.05, f, fs=7.2, color=INK)
            label(ax, x, 0.75, v, fs=7.4, bold=True, color=INK)
            label(ax, x, 0.38, when, fs=6.6, color=c, bold=True)
    doc.figure(fig_three, 2.0, "The three budgets, with Sam's numbers (Llama 3.1 8B in BF16).")

    doc.section("2.1  Budget 1: weight memory")
    doc.para("The parameters must sit in GPU memory the whole time. Here is Llama 3.1 8B's published "
             "configuration† and where its weights live, counted matrix by matrix by `dense_param_breakdown`:")
    doc.table(["setting", "value", "meaning"], [
        ["vocab_size", f"{CFG.vocab_size:,}", "rows in the embedding table"],
        ["d_model", f"{CFG.d_model:,}", "numbers per token in the stream"],
        ["n_layers", str(CFG.n_layers), "blocks stacked"],
        ["n_heads / n_kv_heads", f"{CFG.n_heads} / {CFG.n_kv_heads}", "query heads / key-value heads (GQA, Chapter 5)"],
        ["head_dim", str(CFG.head_dim), "numbers per head"],
        ["ffn_hidden", f"{CFG.ffn_hidden:,}", "SwiGLU hidden width (Chapter 3)"],
    ], widths=[1.8, 1.3, 3.7])
    d, L = CFG.d_model, CFG.n_layers
    doc.table(["part", "formula", "parameters", "share"], [
        ["attention", "L·(d·32·128 + 2·d·8·128 + 32·128·d)", f"{p['attention']:,}", f"{p['attention'] / p['total']:.1%}"],
        ["MLP (SwiGLU)", "L · 3 · d · 14,336", f"{p['mlp']:,}", f"{p['mlp'] / p['total']:.1%}"],
        ["token embedding", "V · d", f"{p['embedding']:,}", f"{p['embedding'] / p['total']:.1%}"],
        ["output head (not tied)", "V · d", f"{p['lm_head']:,}", f"{p['lm_head'] / p['total']:.1%}"],
        ["norms", "2·L·d + d", f"{p['norms']:,}", f"{p['norms'] / p['total']:.3%}"],
        ["**total**", "", f"**{p['total']:,}**", "100%"],
    ], widths=[1.5, 2.9, 1.5, 0.9], align=["left", "left", "right", "right"])

    def fig_w(fig, rect):
        ax = plot_axes(fig, rect, "Where the 8.03 B weights live", xlabel="billions of parameters")
        parts = ["mlp", "attention", "embedding", "lm_head", "norms"]
        names = ["MLP", "attention", "embedding", "output head", "norms"]
        vals = [p[k] / 1e9 for k in parts]
        cols = [COL["mlp"], COL["attn"], COL["embed"], COL["out"], COL["norm"]]
        ax.barh(names[::-1], vals[::-1], color=cols[::-1])
        for i, v in enumerate(vals[::-1]):
            ax.text(v + 0.05, i, f"{v:.2f} B", va="center", fontsize=7)
    doc.figure(fig_w, 1.9, f"MLPs dominate. At 2 bytes per weight the model needs {w_bytes / GB:.1f} GB before it "
               "has read a single token.")
    doc.callout("test", None, ["`test_llama_3_1_8b_has_about_8_billion_parameters`: exactly 8,030,261,248.",
                               "`test_mlp_holds_about_70_percent_of_the_weights`: the video's 70 % claim.",
                               "`test_weight_memory_is_16_gb_in_bf16` and `test_compute_per_token_is_two_flops_per_weight`."])

    doc.section("2.2  Budget 2: compute per token")
    doc.para("Each token passes through every weight matrix once: about **2 FLOPs per weight** (Chapter 0), so "
             f"≈ {mm / 1e9:.1f} GFLOPs for Sam's model. Attention adds a second, *growing* term: a token at position "
             "t compares its query with t keys and mixes t values, in every head of every layer:")
    doc.equation(r"\mathrm{FLOPs}_{attn}(t) = L\cdot H\cdot(\,2\,t\,hd\;[q\cdot k\;\mathrm{scores}] + "
                 r"2\,t\,hd\;[\mathrm{mix\;values}]\,) = 4\,L\,H\,hd\,t")
    cross = mm / (4 * L * CFG.n_heads * CFG.head_dim)

    def fig_flops(fig, rect):
        ax = plot_axes(fig, rect, "Compute to write ONE token at position t", xlabel="context position t (thousand tokens)",
                       ylabel="GFLOPs per token")
        t = np.linspace(0, budgets.LONG_CONTEXT, 200)
        att = budgets.attention_flops_per_token(L, CFG.n_heads, CFG.head_dim, 1) * t
        ax.plot(t / 1e3, np.full_like(t, mm) / 1e9, color=COL["weights"], lw=2, label="weight matmuls (fixed)")
        ax.plot(t / 1e3, att / 1e9, color=COL["compute"], lw=2, label="attention (grows with t)")
        ax.plot(t / 1e3, (att + mm) / 1e9, color=INK, lw=1, ls="--", label="total")
        ax.axvline(cross / 1e3, color=COL["grey"], lw=0.8, ls=":")
        ax.text(cross / 1e3 + 1.5, 55, f"attention overtakes\nthe weights at\n≈ {cross / 1e3:.0f}k tokens", fontsize=7)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
    doc.figure(fig_flops, 2.5, "The weight part is the same for every token; the attention part grows linearly "
               "with position. Twice the context, twice the attention work per token.")
    doc.callout("test", None, "`test_attention_flops_grow_linearly_with_context`: doubling the context doubles "
                "the attention FLOPs per token.")

    doc.section("2.3  Budget 3: the KV cache")
    doc.para("From Chapter 1: every past token keeps one key and one value vector per key/value head, in every "
             "layer. Multiply it out factor by factor:")

    def fig_kvchain(fig, rect):
        ax, H = ican(fig, rect)
        y = H / 2 + 0.1
        items = [("2", "K and V"), ("32", "layers"), ("8", "KV heads"), ("128", "head dim"), ("2 B", "BF16")]
        x = 0.15
        for i, (v, n) in enumerate(items):
            box(ax, x + 0.55, y, 1.1, 0.6, v, fc=tint(COL["kv"], 0.75), ec=COL["kv"], fs=11, bold=True)
            label(ax, x + 0.55, y - 0.5, n, fs=7)
            x += 1.1
            if i < len(items) - 1:
                label(ax, x + 0.2, y, "×", fs=12, color=INK)
                x += 0.4
        label(ax, x + 0.3, y, "=", fs=12, color=INK)
        box(ax, x + 1.55, y, 1.9, 0.6, f"{per_tok:,.0f} B\n= 128 KiB / token", fc=COL["kv"], ec=COL["kv"], fs=8.5,
            bold=True, color="white")
    doc.figure(fig_kvchain, 1.3, "Bytes of KV cache per token for Llama 3.1 8B.")
    long_chat = budgets.kv_cache_bytes(per_tok, budgets.LONG_CONTEXT)
    doc.para(f"A full 131,072-token conversation therefore needs 131,072 × 131,072 B = **{long_chat / GB:.2f} GB**: "
             f"more than the {w_bytes / GB:.1f} GB of weights, for a single user.")

    def fig_kvcurve(fig, rect):
        ax = plot_axes(fig, rect, "One conversation's KV cache vs the model's weights", xlabel="context length (thousand tokens)",
                       ylabel="GB")
        t = np.linspace(0, budgets.LONG_CONTEXT, 200)
        ax.plot(t / 1e3, t * per_tok / GB, color=COL["kv"], lw=2.2, label="KV cache (one conversation)")
        ax.axhline(w_bytes / GB, color=COL["weights"], ls="--", lw=1.5, label="weights (16 GB)")
        ax.fill_between(t / 1e3, 0, t * per_tok / GB, color=COL["kv"], alpha=0.12)
        ax.legend(fontsize=7, frameon=False)
    doc.figure(fig_kvcurve, 2.2, "The cache grows one row per token and passes the size of the whole model at "
               "about 122k tokens.")
    doc.callout("test", None, "`test_kv_cache_is_128_kib_per_token_and_17_gb_per_long_conversation`.")

    doc.section("2.4  Sam's GPU: how many long conversations fit?")
    doc.para("Sam has 80 GB. The weights take 16 GB, leaving 64 GB for caches. Each full-length conversation "
             "needs its own cache. `conversations_that_fit` divides and rounds down. The four layouts below are "
             "the subject of Chapters 5 and 6; for now just notice how much the *storage format* of keys and "
             "values decides the answer.")
    layouts = [("MHA: 32 KV heads", budgets.kv_cache_bytes_per_token(32, 32, 128)),
               ("GQA: 8 KV heads (Llama 3.1)", per_tok),
               ("MLA: 512 + 64 latent", sam_mla_bytes_per_token()),
               ("MQA: 1 KV head", budgets.kv_cache_bytes_per_token(32, 1, 128))]

    def fig_gpu(fig, rect):
        ax = plot_axes(fig, rect, "What fills Sam's 80 GB GPU", xlabel="GB", left=1.65)
        for i, (name, bpt) in enumerate(layouts):
            y = len(layouts) - 1 - i
            n = budgets.conversations_that_fit(w_bytes, bpt)
            chat = bpt * budgets.LONG_CONTEXT / GB
            ax.barh(y, w_bytes / GB, color=COL["weights"], height=0.55)
            x = w_bytes / GB
            for c in range(n):
                ax.barh(y, chat, left=x, color=COL["kv"], height=0.55, edgecolor="white", lw=0.6)
                x += chat
            if n == 0:
                ax.barh(y, chat, left=w_bytes / GB, color="none", edgecolor=COL["warn"], height=0.55, ls="--", lw=1.2)
                ax.text(w_bytes / GB + 1, y, f"one chat needs {chat:.0f} GB: doesn't fit", va="center", fontsize=6.5,
                        color=COL["warn"])
            ax.text(-1.5, y, f"{name}", va="center", ha="right", fontsize=7)
            ax.text(81.5, y, f"{n} chats", va="center", fontsize=7.5, fontweight="bold")
        ax.axvline(80, color=INK, lw=1)
        ax.set_yticks([])
        ax.set_xlim(0, 90)
    doc.figure(fig_gpu, 2.3, "Blue: weights. Each green segment is one 131k-token conversation's cache. "
               "The same model fits 0, 3, 13 or 29 conversations depending only on how K and V are stored.")
    doc.callout("test", None, ["`test_sams_gpu_fits_0_then_3_then_29_conversations` (MHA, GQA, MQA).",
                               "`test_mla_on_sams_model_fits_13_conversations` (Chapter 6)."])

    doc.section("2.5  Which swap cuts which budget")
    doc.table(["chapter", "swap", "budget it cuts", "what it costs"], [
        ["3", "RoPE, RMSNorm, SwiGLU, no biases", "a bit of everything", "nothing: pure upgrades"],
        ["4", "FlashAttention", "compute time (memory traffic)", "nothing: same math"],
        ["5", "GQA / MQA", "KV cache", "some quality for MQA"],
        ["6", "MLA", "KV cache", "extra matmuls, a trick for RoPE"],
        ["7", "sliding windows, chunks", "KV cache + attention compute", "far tokens become invisible"],
        ["8", "linear attention, DeltaNet, Mamba", "KV cache + attention compute", "old details blur"],
        ["9", "sparse attention", "attention compute (+ cache in V4)", "a selector must pick well"],
        ["10-11", "mixture of experts", "compute per token", "more weight memory"],
        ["12", "mHC, attention residuals", "quality per FLOP", "a little extra compute"],
        ["13", "Engram", "compute (moves knowledge to cheap memory)", "big lookup tables"],
        ["13", "MTP, diffusion", "passes per reply", "drafts can be wrong"],
    ], widths=[0.8, 2.4, 2.2, 2.0])
