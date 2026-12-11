"""Episode 5 · Sharing keys and values: MHA, MQA, GQA (guide Chapter 5, ch_attention.kv_sharing)."""
from __future__ import annotations

import math

import numpy as np
from matplotlib.patches import FancyBboxPatch

from guide import ch_attention
from guide.draw import COL, tint
from llm_arch import budgets
from llm_arch.attention import grouped_query_attention
from tutor import visuals as V
from tutor.core import ease
from tutor.episode import Anim, Episode, FigureView, Still
from tutor.recorder import record

KEY, ORDER, CHAPTER = "05", 5, ch_attention.kv_sharing
WORDS = (1200, 1750)

INK, MUTED, NAVY, GOLD, ACCENT = V.INK, V.MUTED, V.NAVY, V.GOLD, V.ACCENT

# ------------------------------------------------------------------ numbers (all from src/llm_arch)
CFG = budgets.LLAMA_3_1_8B
H, H_KV, HD, L = CFG.n_heads, CFG.n_kv_heads, CFG.head_dim, CFG.n_layers
GROUP = H // H_KV
N_PARAMS = budgets.dense_param_breakdown(CFG)["total"]
WEIGHT_BYTES = budgets.weight_memory_bytes(N_PARAMS)
WEIGHT_GB = WEIGHT_BYTES / 1e9
GPU_GB = budgets.H100_BYTES / 1e9
FREE_GB = GPU_GB - WEIGHT_GB
CTX = budgets.LONG_CONTEXT
CTX_K = round(CTX / 1000)

LAYOUTS = [("MHA", H), ("GQA", H_KV), ("MQA", 1)]


def _bpt(n_kv: int) -> float:
    return budgets.kv_cache_bytes_per_token(L, n_kv, HD)


BPT = {n: _bpt(n) for _, n in LAYOUTS}                       # bytes per token
KIB = {n: BPT[n] / 1024 for _, n in LAYOUTS}                  # KiB per token
CHAT_GB = {n: budgets.kv_cache_bytes(BPT[n], CTX) / 1e9 for _, n in LAYOUTS}
FITS = {n: budgets.conversations_that_fit(WEIGHT_BYTES, BPT[n]) for _, n in LAYOUTS}
SPARE_GQA = FREE_GB - FITS[H_KV] * CHAT_GB[H_KV]


def _gqa_vs_mha_max_diff() -> float:
    """The chapter's own check: GQA equals MHA whose grouped heads share identical K/V weights."""
    g = np.random.default_rng(1)
    x = g.normal(size=(6, 16))
    Wq, _wk, _wv, Wo = (g.normal(size=(16, 16)) * 0.3 for _ in range(4))   # same draws as the chapter
    Wk2, Wv2 = g.normal(size=(16, 8)) * 0.3, g.normal(size=(16, 8)) * 0.3
    o_gqa, _ = grouped_query_attention(x, Wq, Wk2, Wv2, Wo, n_heads=4, n_kv_heads=2)
    Wk_dup = np.concatenate([Wk2[:, :4], Wk2[:, :4], Wk2[:, 4:], Wk2[:, 4:]], axis=1)
    Wv_dup = np.concatenate([Wv2[:, :4], Wv2[:, :4], Wv2[:, 4:], Wv2[:, 4:]], axis=1)
    o_mha, _ = grouped_query_attention(x, Wq, Wk_dup, Wv_dup, Wo, n_heads=4, n_kv_heads=4)
    return float(np.abs(o_gqa - o_mha).max())


MAX_DIFF = _gqa_vs_mha_max_diff()
DIFF_EXP = math.floor(math.log10(MAX_DIFF)) if MAX_DIFF > 0 else None
DIFF_SPOKEN = ("exactly zero" if DIFF_EXP is None else
               f"about ten to the power of minus {-DIFF_EXP}, which is just rounding")

CODE = f"""q = split_heads(x @ W_q, n_heads)        # ({H:>2}, T, {HD})
k = split_heads(x @ W_k, n_kv_heads)     # ({H_KV:>2}, T, {HD})   <- cached
v = split_heads(x @ W_v, n_kv_heads)     # ({H_KV:>2}, T, {HD})   <- cached
group = n_heads // n_kv_heads            # {GROUP}
k_rep = np.repeat(k, group, axis=0)      # head h reads kv head h // group
v_rep = np.repeat(v, group, axis=0)
out, _ = scaled_dot_product_attention(q, k_rep, v_rep, mask)"""


# ------------------------------------------------------------------ drawing helpers
def _canvas(s: V.Slide):
    """An axes over the whole slide in inches, top-left origin (y grows downward)."""
    return s.canvas(0, 0, s.w, s.h, (0, s.w), (s.h, 0))


def _rbox(ax, x, y, w, h, fc, ec, lw=2.0, r=0.08, alpha=1.0, ls="-", z=2, hatch=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                alpha=alpha, ls=ls, zorder=z, hatch=hatch))


def _phase(p, cuts):
    """Which stage p is in, given (start, end) morph windows: returns (a, b, q) with q the eased morph amount."""
    stage = 0
    for i, (t0, t1) in enumerate(cuts):
        if p < t0:
            return stage, stage, 0.0
        if p < t1:
            return i, i + 1, ease((p - t0) / (t1 - t0))
        stage = i + 1
    return stage, stage, 0.0


# ------------------------------------------------------------------ animation 1: heads merging
STAGES = [H, H_KV, 1]


def anim_heads_merge(s: V.Slide, p: float):
    ax = _canvas(s)
    a, b, q = _phase(p, [(0.22, 0.40), (0.60, 0.78)])
    cur = STAGES[b] if q > 0.5 else STAGES[a]
    x0, cw = 0.7, (s.w - 1.4) / H
    name = {H: "MHA", H_KV: "GQA", 1: "MQA"}[cur]
    ax.text(0.7, 0.75, f"{name}: {H} query heads share {cur} KV head{'s' if cur > 1 else ''}", fontsize=30,
            color=NAVY, fontweight="bold", va="center")
    ax.text(0.7, 1.55, f"{H} query heads (purple): never change", fontsize=20, color=COL["attn"], va="center")

    def span(n_kv, i):
        g = H // n_kv
        j = i // g
        return x0 + j * g * cw + 0.04, g * cw - 0.08

    qy, qh, ky, kh = 1.95, 0.55, 3.75, 0.65
    for i in range(H):
        sx_a, sw_a = span(STAGES[a], i)
        sx_b, sw_b = span(STAGES[b], i)
        sx, sw = sx_a + (sx_b - sx_a) * q, sw_a + (sw_b - sw_a) * q
        qx = x0 + i * cw + cw / 2
        ax.plot([qx, sx + sw / 2], [qy + qh + 0.05, ky - 0.05], color="#8b93a1", lw=1.2, zorder=1)
        _rbox(ax, x0 + i * cw + 0.05, qy, cw - 0.1, qh, tint(COL["attn"], 0.6), COL["attn"], lw=1.5, r=0.06)
        _rbox(ax, sx, ky, sw, kh, tint(COL["kv"], 0.55), COL["kv"], lw=1.8 if q == 0 else 0.8, r=0.06)
    ax.text(0.7, 4.85, f"{cur} KV head{'s' if cur > 1 else ''} (green): the only part that is cached",
            fontsize=20, color=COL["kv"], fontweight="bold", va="center")

    bar_y, bar_h, full = 5.75, 0.8, s.w - 1.4
    width = (BPT[STAGES[a]] + (BPT[STAGES[b]] - BPT[STAGES[a]]) * q) / BPT[H] * full
    _rbox(ax, 0.7, bar_y, full, bar_h, "#eceef2", "none", r=0.05, z=1)
    _rbox(ax, 0.7, bar_y, max(width, 0.05), bar_h, COL["kv"], "none", r=0.05, z=2)
    ax.text(0.7, 7.15, f"KV cache per token: {KIB[cur]:.0f} KiB", fontsize=30, color=INK, fontweight="bold",
            va="center")
    ax.text(0.7, 7.95, f"= 2 (K and V) × {L} layers × {cur} KV head{'s' if cur > 1 else ''} × {HD} numbers × 2 bytes",
            fontsize=21, color=MUTED, va="center")
    ax.text(s.w - 0.7, 7.15, f"{BPT[H] / BPT[cur]:.0f}× smaller than MHA" if cur != H else "the full MHA cache",
            fontsize=24, color=COL["kv"], ha="right", va="center", fontweight="bold")


# ------------------------------------------------------------------ animation 2: np.repeat in a toy model
TOY_H, TOY_KV = 8, 2
TOY_G = TOY_H // TOY_KV


def anim_repeat(s: V.Slide, p: float):
    ax = _canvas(s)
    x0, sw = 1.6, 1.8
    ax.text(0.7, 0.7, f"k_rep = np.repeat(k, group, axis=0)      group = {TOY_H} // {TOY_KV} = {TOY_G}",
            fontsize=24, color=NAVY, family="monospace", fontweight="bold", va="center")
    # the cached KV heads
    ax.text(0.7, 1.95, "cached", fontsize=20, color=COL["kv"], fontweight="bold", va="center")
    src = []
    for j in range(TOY_KV):
        bx = x0 + j * TOY_G * sw + (TOY_G * sw) / 2 - 1.2
        src.append(bx)
        _rbox(ax, bx, 1.6, 2.4, 0.7, tint(COL["kv"], 0.45), COL["kv"], lw=2.5)
        ax.text(bx + 1.2, 1.95, f"KV head {j}", fontsize=22, fontweight="bold", color=INK, ha="center", va="center")
    # copies slide down one by one
    ax.text(0.7, 4.15, "copies", fontsize=20, color=MUTED, va="center")
    t = min(max((p - 0.08) / 0.5, 0), 1)
    for h in range(TOY_H):
        j = h // TOY_G
        k = min(max(t * TOY_H - h, 0), 1)
        if k <= 0:
            continue
        k = ease(k)
        tx, ty = x0 + h * sw + 0.1, 3.8
        fx, fy = src[j] + 0.6, 1.6
        _rbox(ax, fx + (tx - fx) * k, fy + (ty - fy) * k, sw - 0.2, 0.7, tint(COL["kv"], 0.75), COL["kv"],
              lw=1.8, ls="--")
        if k > 0.95:
            ax.text(tx + (sw - 0.2) / 2, ty + 0.35, f"kv {j}", fontsize=21, color=INK, ha="center", va="center")
    # the query heads
    for h in range(TOY_H):
        qx = x0 + h * sw + 0.1
        _rbox(ax, qx, 6.0, sw - 0.2, 0.7, tint(COL["attn"], 0.6), COL["attn"], lw=2)
        ax.text(qx + (sw - 0.2) / 2, 6.35, f"q{h}", fontsize=22, color=INK, ha="center", va="center")
        if p > 0.66:
            ax.annotate("", (qx + (sw - 0.2) / 2, 4.6), (qx + (sw - 0.2) / 2, 5.95),
                        arrowprops=dict(arrowstyle="-|>", color="#8b93a1", lw=2, mutation_scale=22))
    if p > 0.72:
        ax.text(s.w / 2, 7.65, f"query head h reads KV head h // {TOY_G}: heads 0 to 3 read KV head 0, "
                               "heads 4 to 7 read KV head 1", fontsize=22, color=INK, ha="center", va="center")
        ax.text(s.w / 2, 8.35, "The copies are made on the fly. Only the 2 real KV heads are stored.",
                fontsize=22, color=COL["kv"], ha="center", va="center", fontweight="bold")


# ------------------------------------------------------------------ animation 3: conversations on the GPU
def anim_gpu_fill(s: V.Slide, p: float):
    ax = _canvas(s)
    ax.text(0.7, 0.6, f"Sam's {GPU_GB:.0f} GB GPU, filled with full {CTX:,}-token conversations",
            fontsize=28, color=NAVY, fontweight="bold", va="center")
    top, bot = 1.75, 7.45
    scale = (bot - top) / GPU_GB
    wq = min(p / 0.12, 1.0)
    t = min(max((p - 0.15) / 0.65, 0), 1)
    for c, (name, n_kv) in enumerate(LAYOUTS):
        x, bw = 0.9 + c * 5.75, 2.5
        _rbox(ax, x, top, bw, bot - top, "#f4f6fa", INK, lw=2, r=0.04, z=1)
        wh = WEIGHT_GB * scale * wq
        _rbox(ax, x, bot - wh, bw, wh, COL["weights"], "none", r=0.04, z=2)
        if wq >= 1:
            ax.text(x + bw / 2, bot - wh / 2, f"weights\n{WEIGHT_GB:.1f} GB", fontsize=20, color="white",
                    ha="center", va="center", fontweight="bold", zorder=5)
        ch = CHAT_GB[n_kv] * scale
        fits = FITS[n_kv]
        tries = max(fits, 1)
        k = min(tries, int(t * tries + 0.5))
        base = bot - WEIGHT_GB * scale
        overflow = fits == 0 and k >= 1
        for i in range(k):
            y = base - (i + 1) * ch
            if overflow:
                _rbox(ax, x - 0.08, y, bw + 0.16, ch, tint(COL["warn"], 0.55), COL["warn"], lw=2.5, r=0.04, z=3,
                      hatch="//", alpha=0.9)
            else:
                _rbox(ax, x + 0.06, y + 0.012, bw - 0.12, max(ch - 0.024, 0.01), tint(COL["kv"], 0.25), COL["kv"],
                      lw=1.0, r=0.02, z=3)
        tx = x + bw + 0.25
        ax.text(tx, 2.2, name, fontsize=30, fontweight="bold", color=INK, va="center")
        ax.text(tx, 2.85, f"{n_kv} KV head{'s' if n_kv > 1 else ''}", fontsize=20, color=MUTED, va="center")
        ax.text(tx, 3.45, f"{CHAT_GB[n_kv]:.1f} GB", fontsize=22, color=COL["kv"], va="center", fontweight="bold")
        ax.text(tx, 3.95, "per chat", fontsize=20, color=MUTED, va="center")
        if overflow:
            ax.text(tx, 5.2, "0", fontsize=54, fontweight="bold", color=COL["warn"], va="center")
            ax.text(tx, 6.05, "does not fit", fontsize=21, color=COL["warn"], va="center", fontweight="bold")
        elif k:
            ax.text(tx, 5.2, f"{k}", fontsize=54, fontweight="bold", color=COL["kv"], va="center")
            ax.text(tx, 6.05, "fit", fontsize=21, color=COL["kv"], va="center", fontweight="bold")
    ax.text(0.7, 8.25, f"{GPU_GB:.0f} GB − {WEIGHT_GB:.1f} GB of weights leaves {FREE_GB:.1f} GB for caches",
            fontsize=21, color=MUTED, va="center")


# ------------------------------------------------------------------ the episode
TITLE = "Sharing keys and values: MHA, MQA, GQA"
SUBTITLE = "How many key and value heads does each token have to store?"
AGENDA = ["Last time: heads, the KV cache and Sam's GPU",
          "Three layouts: multi-head, multi-query, grouped-query",
          "Grouped-query attention, step by step",
          "What it buys Sam: conversations on one 80 GB GPU",
          "The trade-off: less to store, less to see"]


def build() -> Episode:
    doc = record(CHAPTER)
    f_heads, f_bar = doc.figure_by_tag("5.1"), doc.figure_by_tag("5.2")
    ep = Episode("5", TITLE, speech=[(r"\bMHA\b", "M H A"), (r"\bMQA\b", "M Q A"), (r"\bGQA\b", "G Q A"),
                                     (r"\bMLA\b", "M L A"), (r"\bKV\b", "K V"), (r"\bGPU\b", "G P U")])
    card = lambda active=None: Still(lambda: V.card_episode("5", TITLE, SUBTITLE, AGENDA, active),  # noqa: E731
                                     full=True)
    sec = lambda k, t, line: Still(lambda: V.card_section(k, t, line), full=True)  # noqa: E731

    # ---- title, agenda, bridge
    ep.add("Welcome back to LLM Architectures, Step by Step. This is episode five: sharing keys and values. "
           "It asks one small question with a surprisingly large answer. How many key and value heads does each "
           "token really have to store?", card())
    ep.add("Here is the plan. First, a quick reminder of what we need from earlier episodes. Then three layouts "
           "for attention heads: multi-head, multi-query and grouped-query. Then grouped-query attention step by "
           "step, following the project's code.", card(1))
    ep.add("After that, we measure what it buys Sam, counted in whole conversations on one GPU. And finally, the "
           "price we pay for it.", card(3))
    ep.add("Last time, in short. In episode one we split attention into heads, each with its own query, key and "
           "value, and we kept every token's keys and values in the KV cache. In episode two we met Sam, who "
           f"serves Llama 3.1 8B on one {GPU_GB:.0f} gigabyte GPU, where one full length conversation's cache "
           f"costs about {CHAT_GB[H_KV]:.0f} gigabytes. And episode four named that cache as one of attention's "
           "two costs that keep growing with the context.",
           Still(lambda: V.slide_callout("recap", "Last time", [
               "**Episode 1:** attention is split into heads; every token's keys and values go into the "
               "**KV cache**.",
               f"**Episode 2:** Sam serves Llama 3.1 8B on one {GPU_GB:.0f} GB GPU; one full-length conversation's "
               f"cache costs about {CHAT_GB[H_KV]:.0f} GB.",
               "**Episode 4:** the KV cache is one of attention's two costs that grow with context."])))

    # ---- opening: three layouts (figure 5.1)
    ep.add(f"Sam's model has {H} query heads, each {HD} numbers wide. So the question of this episode is "
           "precise. When a token is written, how many key and value heads does it have to leave behind in the "
           "cache, in every layer?",
           Still(lambda: V.slide_statement(f"Sam's model: **{H} query heads** of {HD} numbers.",
                                           "How many **key/value heads** does each token have to store?")))
    ep.add("Here is the picture, drawn with eight query heads to keep it readable. Purple boxes are query heads, "
           "and green boxes are key and value heads. Only the green boxes are cached. All three layouts compute "
           "attention the same way. They differ only in how many green boxes there are.",
           FigureView(f_heads))
    ep.add("On the left is multi-head attention, or MHA. Every query head has its own key and value head. Eight "
           "query heads, eight KV heads, so each token stores sixteen vectors per layer: eight keys and eight "
           "values. This is the original design, used by GPT-2 and Llama 2 7B.",
           FigureView(f_heads, cam=(0.0, 0.0, 0.325, 1.0)))
    ep.add("Now jump to the other extreme, on the right. Multi-query attention, or MQA, makes all the query "
           "heads share one single key and value head. Eight arrows land on one green box. The cache drops to two "
           "vectors per token per layer: one key and one value. It is the smallest cache possible, but it costs "
           "some quality.", FigureView(f_heads, cam=(0.675, 0.0, 1.0, 1.0)))
    ep.add("The middle is the compromise that won. Grouped-query attention, or GQA, splits the query heads into "
           "groups, and each group shares one key and value head. Here, groups of four share, so there are two KV "
           "heads and four cached vectors.", FigureView(f_heads, cam=(0.335, 0.0, 0.665, 1.0)))
    bullets = [
        "**MHA** (multi-head attention; GPT-2, Llama 2 7B): every query head has its own K and V.",
        "**MQA** (multi-query attention): all query heads share a single K and V. Smallest cache, but it costs "
        "some quality.",
        f"**GQA** (grouped-query attention; Llama 2 70B and every Llama 3): groups of query heads share. Llama 3 "
        f"uses {H_KV} KV heads for {H} query heads, so groups of {GROUP}."]
    ep.add(f"Grouped-query attention is what Llama 2 70B and every Llama 3 model use. Sam's model has {H} query "
           f"heads and {H_KV} KV heads, so each KV head is shared by a group of {GROUP} query heads.",
           Still(lambda: V.slide_list("Three ways to share keys and values", bullets, "bullets", active=2)))
    ep.add("An everyday picture helps. Think of the query heads as students and the KV heads as textbooks. MHA "
           "gives every student their own book. MQA makes the whole class share one book. GQA gives each table of "
           "four students one book. Fewer books make a lighter bag to carry around, and that bag is the cache.",
           Still(lambda: V.slide_callout("analogy", "Picture it", [
               "Query heads are **students**; KV heads are **textbooks**.",
               "MHA: a book per student. MQA: one book for the whole class. GQA: one book per table of four.",
               "Fewer books, a lighter bag to carry: the bag is the **KV cache**."])))
    ep.add(f"Now let us watch it at full size, with Sam's {H} query heads in a row. First, {H} KV heads, one each. "
           f"That is MHA, and the cache bar is full: {KIB[H]:.0f} kibibytes per token. Now the KV heads merge into "
           f"{H_KV} groups of {GROUP}. The bar shrinks to a quarter, {KIB[H_KV]:.0f} kibibytes. Finally they merge "
           f"into a single head, MQA, with just {KIB[1]:.0f} kibibytes per token.",
           Anim(anim_heads_merge, fps=15))

    # ---- 5.1
    s1 = "5.1  Step by step: grouped-query attention"
    ep.add("Part one. Grouped-query attention, step by step.",
           sec("Part 1", "Grouped-query attention, step by step", "Fewer key and value heads, the same attention"),
           section=s1)
    steps = ["Project queries into **H** heads as before, but keys and values into only **H_kv** heads.",
             "Group size = H / H_kv. Query head h reads key/value head $\\lfloor h / \\mathrm{group} \\rfloor$.",
             "Run ordinary attention per query head. Only the H_kv key and value heads go into the cache."]
    ep.add("The recipe has three steps. Step one: project the queries into H heads, exactly as before. But project "
           f"the keys and values into a smaller number of heads. For Sam, that is {H} query heads, and only {H_KV} "
           "key and value heads.", Still(lambda: V.slide_list("Grouped-query attention", steps, "steps", active=0, size=30)))
    ep.add(f"Step two: the group size is the number of query heads divided by the number of KV heads. For Sam, "
           f"{H} over {H_KV} is {GROUP}. Query head h reads KV head h divided by the group size, rounded down. So "
           f"query heads zero to {GROUP - 1} read KV head zero, the next {GROUP} read KV head one, and so on.",
           Still(lambda: V.slide_list("Grouped-query attention", steps, "steps", active=1, size=30)))
    ep.add("Step three: run ordinary attention for every query head, exactly as in episode one. The only thing "
           "that changed is which keys and values each head reads. And only the KV heads go into the cache.",
           Still(lambda: V.slide_list("Grouped-query attention", steps, "steps", active=2, size=30)))
    ep.add(f"Here is the project's code. The queries are split into {H} heads. The keys and values are split into "
           f"only {H_KV} heads each, and those two arrays are what gets cached. The group size is {H} over {H_KV}, "
           f"which is {GROUP}. Then one line, the repeat, copies each KV head {GROUP} times, and ordinary attention "
           "runs on the result.", Still(lambda: V.slide_code(CODE, "src/llm_arch/attention.py", size=24)))
    ep.add("Let us watch that repeat with the small eight head picture. Two KV heads sit in the cache. The repeat "
           "makes four copies of each, one per query head in its group. Now every query head finds its key and "
           "value right below it. The copies exist only for the computation. They are never stored.",
           Anim(anim_repeat, fps=15))
    ep.add("Notice what did not change. Every query head still scores every past token, so the attention compute "
           f"is the same. Only the cache shrinks, by the number of query heads over the number of KV heads. For "
           f"Sam, that is a factor of {GROUP}.",
           Still(lambda: V.slide_statement("Attention compute: **unchanged**. KV cache: **÷ group size**.",
                                           f"Every query head still scores every past token. For Sam the cache "
                                           f"shrinks {GROUP}×.", size=34)))
    diff_txt = "exactly 0" if DIFF_EXP is None else f"{MAX_DIFF:.1e}"
    ep.add("The tests show there is nothing magic here. GQA is exactly MHA in which the heads of a group happen to "
           "share identical key and value weights. The project builds both versions and compares the outputs. The "
           f"largest difference is {DIFF_SPOKEN}. Two more tests check that the cache shrinks by exactly the group "
           "size, and that the query heads must be a whole multiple of the KV heads.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_gqa_equals_mha_with_duplicated_kv_heads`: GQA is MHA where heads in a group happen to share "
               f"identical K/V weights (max difference here: {diff_txt}).",
               "`test_kv_cache_shrinks_by_heads_over_kv_heads`, `test_heads_must_be_a_multiple_of_kv_heads`."],
               size=25)))

    # ---- 5.2
    s2 = "5.2  What it buys Sam"
    ep.add("Part two. What it buys Sam.",
           sec("Part 2", "What it buys Sam", f"Conversations of {CTX:,} tokens on one {GPU_GB:.0f} GB GPU"),
           section=s2)
    ep.add("Let us put real numbers on it. The cache per token is two, for keys and values, times the number of "
           "layers, times the number of KV heads, times the head size, times two bytes. For Sam's model with "
           f"grouped-query attention, that is two times {L} layers, times {H_KV} heads, times {HD} numbers, times "
           f"two bytes. That comes to {KIB[H_KV]:.0f} kibibytes for every single token.",
           Still(lambda: V.slide_equation(
               rf"2 \times {L} \times {H_KV} \times {HD} \times 2\ \mathrm{{bytes}} = {BPT[H_KV]:,.0f}\ "
               rf"\mathrm{{bytes}} = {KIB[H_KV]:.0f}\ \mathrm{{KiB}}",
               "K and V × layers × KV heads × head size × 2 bytes (BF16), per token.", size=38)))
    rows = [[name if n != H_KV else "GQA (Llama 3.1)", str(n), f"{KIB[n]:.0f} KiB", f"{CHAT_GB[n]:.1f} GB",
             str(FITS[n])] for name, n in LAYOUTS]
    table = lambda hi: Still(lambda: V.slide_table(  # noqa: E731
        ["layout", "KV heads", "cache per token", f"per {CTX_K}k chat", f"chats on {GPU_GB:.0f} GB"], rows,
        widths=[1.9, 1.1, 1.6, 1.6, 1.7], highlight=hi, size=24))
    ep.add(f"Now the same model in three layouts. With MHA's {H} KV heads, every token costs {KIB[H]:.0f} "
           f"kibibytes. A full conversation of {CTX_K} thousand tokens costs {CHAT_GB[H]:.1f} gigabytes. Not a "
           "single conversation fits on the GPU.", table(0))
    ep.add(f"With GQA and {H_KV} KV heads, as Llama 3.1 really uses, each token costs {KIB[H_KV]:.0f} kibibytes, "
           f"a conversation costs {CHAT_GB[H_KV]:.1f} gigabytes, and {FITS[H_KV]} conversations fit.", table(1))
    ep.add(f"And with MQA's single KV head, a token costs just {KIB[1]:.0f} kibibytes, a conversation "
           f"{CHAT_GB[1]:.1f} gigabytes, and {FITS[1]} conversations fit at once.", table(2))
    ep.add("Here are the same numbers as bars. The dashed line is the room left beside the weights: "
           f"{GPU_GB:.0f} gigabytes of GPU, minus {WEIGHT_GB:.0f} gigabytes of weights, leaves about "
           f"{FREE_GB:.0f}. The MHA bar alone pokes over that line. With MHA, a single long conversation does not "
           "fit next to the weights.", FigureView(f_bar, spot=(0.09, 0.10, 0.995, 0.30)))
    ep.add(f"The GQA bar is a quarter of that height, and the MQA bar is {H} times smaller than the MHA bar. "
           "Small bars mean many conversations side by side.", FigureView(f_bar, spot=(0.38, 0.60, 0.985, 0.985)))
    ep.add(f"Watch the GPU fill up. Each column is Sam's {GPU_GB:.0f} gigabytes, with {WEIGHT_GB:.0f} gigabytes of "
           "weights at the bottom. Now we add full length conversations one at a time. With MHA, the very first "
           f"one overflows. With GQA, {FITS[H_KV]} fit, with about {SPARE_GQA:.0f} gigabytes to spare. With MQA, "
           f"they keep stacking up, until {FITS[1]} of them fill the space.",
           Anim(anim_gpu_fill, fps=15))
    ep.add("A test rebuilds these headline numbers from first principles: the weights, the bytes per token, and "
           f"the context length. Its name says it all: Sam's GPU fits {FITS[H]}, then {FITS[H_KV]}, then "
           f"{FITS[1]} conversations. No number on these slides was typed in by hand.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_sams_gpu_fits_0_then_3_then_29_conversations`: the headline numbers, from first principles "
               "(weights, bytes per token, context length)."])))
    ep.add("So why not always use MQA? Because fewer KV heads means less room to store distinct information per "
           "token. Fewer heads means less to store and less to read on every step, but each query head can see "
           "less. With one shared head, every query head must read the very same keys and values.",
           Still(lambda: V.slide_callout("warn", "The trade-off", [
               "Fewer KV heads: **less to store** and less to read on every decode step.",
               "But **less room** to store distinct information per token: each head can see less.",
               "MQA's single shared head measurably hurts quality, so GQA's middle ground won."])))
    ep.add("MQA's single shared head measurably hurts quality. That is why GQA's middle ground won: a few KV "
           "heads, each shared by a group. Which leaves a tempting question for next time. Can we keep every "
           "head's own keys and values, and still store less?",
           Still(lambda: V.slide_statement("Keep every head's own K and V, **and** store less?",
                                           "Episode 6: compressing keys and values.")))

    # ---- recap + outro
    ep.add("Let us recap. MHA gives every query head its own key and value head. MQA shares one across all of "
           "them. GQA shares one per group, and query head h reads KV head h divided by the group size. The "
           "attention compute stays the same, and only the cache shrinks, by the group size. For Sam, that turns "
           f"zero long conversations into {FITS[H_KV]}, or into {FITS[1]} with MQA, at some cost in quality.",
           Still(lambda: V.slide_callout("recap", "Recap", [
               "MHA: a KV head per query head. MQA: one shared KV head. GQA: one KV head per group.",
               "Query head h reads KV head $\\lfloor h / \\mathrm{group} \\rfloor$; compute is unchanged.",
               f"Cache per token for Sam: {KIB[H]:.0f} → {KIB[H_KV]:.0f} → {KIB[1]:.0f} KiB.",
               f"Long chats on {GPU_GB:.0f} GB: {FITS[H]} → {FITS[H_KV]} → {FITS[1]}, but fewer heads cost "
               "quality."])), section="Recap")
    ep.add("In the next episode, we compress keys and values instead of sharing them, with multi-head latent "
           "attention, or MLA. See you there.",
           Still(lambda: V.card_section("Next: Episode 6", "Compressing keys and values: MLA",
                                        "A small latent per token, rebuilt into every head's keys and values"),
                 full=True))
    return ep
