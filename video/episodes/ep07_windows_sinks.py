"""Episode 7 · Sliding windows, chunks and attention sinks (guide Chapter 7).

Every number below is computed from src/llm_arch (masks, sinks, budgets) with the same inputs the chapter's own
figures use, or quoted from the chapter text.
"""
from __future__ import annotations

import matplotlib.patches as mpatches
import numpy as np

from guide import ch_attention
from guide.draw import COL, tint
from llm_arch import budgets
from llm_arch.attention import chunked_mask, sliding_window_mask
from llm_arch.common import causal_mask, softmax
from llm_arch.sinks import attention_with_learned_sink, gated_attention, streaming_llm_mask
from tutor import visuals as V
from tutor.episode import Anim, Episode, FigureView, Still
from tutor.recorder import record

KEY, ORDER, CHAPTER = "07", 7, ch_attention.windows_and_sinks
WORDS = (1500, 2150)

INK, MUTED, NAVY, GOLD, ACCENT = V.INK, V.MUTED, V.NAVY, V.GOLD, V.ACCENT
TITLE = "Sliding windows, chunks and attention sinks"
CARD_TITLE = "Sliding windows, chunks and sinks"   # the full title wraps onto the card's subtitle (see report.md)
SUBTITLE = "Read only what is nearby, and keep a safe place to park spare attention"
AGENDA = ["Masks decide who may read whom", "Why windows still work: interleave a few full layers",
          "The trap: attention sinks", "Three fixes: keep the first tokens, an empty chair, a gate"]


def pct(x: float, nd: int = 0) -> str:
    """A share written the way it should be spoken."""
    return f"{x * 100:.{nd}f} percent"


# ------------------------------------------------------------------ numbers (all from src/llm_arch)
# 7.1 masks: the same 16 tokens and window/chunk of 4 as Figure 7.1
T16, WIN = 16, 4
MASKS = [("causal (GPT-2)", causal_mask(T16)), (f"sliding window w = {WIN}", sliding_window_mask(T16, WIN)),
         (f"chunked, chunk = {WIN}", chunked_mask(T16, WIN))]

# 7.2 reach through layers: a toy stack, Gemma-style recipe (5 windowed : 1 full), window 4
RT = 24
RECIPE = ["W"] * 5 + ["F"]


def _reach(recipe, t=RT, w=WIN):
    """For the last token: which input tokens can have reached it after each layer (from the mask functions)."""
    r = np.zeros(t, dtype=bool)
    r[-1] = True
    out = []
    for kind in recipe:
        m = sliding_window_mask(t, w) if kind == "W" else causal_mask(t)
        r = (r.astype(int) @ m.astype(int)) > 0
        out.append(r.copy())
    return out


REACH = _reach(RECIPE)
REACH_N = [int(r.sum()) for r in REACH]
REACH_ALL_W = int(_reach(["W"] * len(RECIPE))[-1].sum())

# 7.2 cache of Sam's model with each recipe (the same formulas as Figure 7.3)
CFG = budgets.LLAMA_3_1_8B
CTX = budgets.LONG_CONTEXT
PER_LAYER = budgets.kv_cache_bytes_per_token(1, CFG.n_kv_heads, CFG.head_dim)
N_L = CFG.n_layers
N_GEMMA_W = N_L * 5 // 6
FULL_B = N_L * PER_LAYER * CTX
GEMMA_B = N_GEMMA_W * PER_LAYER * min(CTX, 1024) + (N_L - N_GEMMA_W) * PER_LAYER * CTX
OSS_B = (N_L // 2) * PER_LAYER * min(CTX, 128) + (N_L - N_L // 2) * PER_LAYER * CTX
WEIGHT_B = budgets.weight_memory_bytes(budgets.dense_param_breakdown(CFG)["total"])
FIT = {k: budgets.conversations_that_fit(WEIGHT_B, b / CTX) for k, b in
       (("full", FULL_B), ("oss", OSS_B), ("gemma", GEMMA_B))}
GB = 1e9

# 7.3 the parking spot: one sink score of 4 among ten tokens (softmax from llm_arch)
PARK = softmax(np.array([4.0] + [0.0] * 9))

# 7.3 Figure 7.4's own head (same seed and scores as the chapter)
T10 = 10
_sc = np.zeros((T10, T10))
_sc[:, 0] = 4.0
_sc += np.random.default_rng(3).normal(scale=0.3, size=(T10, T10))
W_FULL = softmax(np.where(causal_mask(T10), _sc, -np.inf))
W_WIN = softmax(np.where(sliding_window_mask(T10, 4), _sc, -np.inf))
W_STR = softmax(np.where(streaming_llm_mask(T10, 4, 1), _sc, -np.inf))

# 7.4 learned sink: Figure 7.5's own q, k, v
_g = np.random.default_rng(5)
SQ, SK, SV = _g.normal(size=(6, 8)) * 0.3, _g.normal(size=(6, 8)) * 0.3, _g.normal(size=(6, 8))
SMASK = causal_mask(6)


def sink_stats(logit: float):
    out, _, share = attention_with_learned_sink(SQ, SK, SV, SMASK, logit)
    return float(share.mean()), float(np.linalg.norm(out, axis=1).mean())


SINK_AT = {s: sink_stats(s) for s in (-4.0, 0.0, 2.0, 6.0)}

# 7.4 gated attention: the chapter's own example
_ho = np.ones((2, 1, 4))
_xg = np.array([[1.0, -1.0]])
_wg = np.zeros((2, 8))
_wg[0, :4], _wg[0, 4:] = 8.0, -8.0
_, GATE = gated_attention(_ho, _xg, _wg)
GATE_1, GATE_2 = float(GATE[0, 0, 0]), float(GATE[1, 0, 0])


# ------------------------------------------------------------------ animations
BLUE, BLUE_SOFT, BLUE_OFF = "#2b7bba", "#c6dbef", "#f4f7fb"


def _grid(ax, m, row, t):
    rgb = np.zeros((t, t, 3))
    for i in range(t):
        for j in range(t):
            if m[i, j]:
                c = BLUE if i == row else (BLUE_SOFT if i < row else "#e3ecf6")
            else:
                c = BLUE_OFF
            rgb[i, j] = [int(c[k:k + 2], 16) / 255 for k in (1, 3, 5)]
    ax.imshow(rgb, extent=(0, t, t, 0), interpolation="nearest")
    for k in range(t + 1):
        ax.plot([k, k], [0, t], color="white", lw=0.8)
        ax.plot([0, t], [k, k], color="white", lw=0.8)
    ax.add_patch(mpatches.Rectangle((0, row), t, 1, fill=False, ec=GOLD, lw=3.5))
    ax.add_patch(mpatches.Rectangle((0, 0), t, t, fill=False, ec="#8b93a1", lw=1.2))


def anim_window_sweep(s: V.Slide, p: float):
    row = min(int(p * T16), T16 - 1)
    s.text(0.6, 0.55, f"reading token {row + 1} of {T16}: its blue cells are the tokens it may read", size=26,
           style="bold", color=NAVY, va="center")
    for k, (name, m) in enumerate(MASKS):
        x = 0.6 + k * 5.75
        s.text(x + 2.45, 1.25, name, size=23, style="bold", color=INK, ha="center", va="center")
        ax = s.canvas(x, 1.6, 4.9, 4.9, (0, T16), (T16, 0))
        _grid(ax, m, row, T16)
        cols = np.flatnonzero(m[row])
        n = len(cols)
        s.text(x + 2.45, 7.0, f"reads tokens {cols[0] + 1} to {cols[-1] + 1}" if n > 1 else
               f"reads token {cols[0] + 1} only", size=22, color=MUTED, ha="center", va="center")
        s.text(x + 2.45, 7.75, f"cache: {n} token{'s' if n > 1 else ''}", size=28, style="bold",
               color=COL["kv"] if k else COL["warn"], ha="center", va="center")


def anim_reach(s: V.Slide, p: float):
    n_l = len(RECIPE)
    stage = p * (n_l + 0.8)
    shown = min(int(stage), n_l)
    s.text(0.6, 0.55, f"How far back can the last token hear?  ({RT} tokens, window {WIN})", size=26,
           style="bold", color=NAVY, va="center")
    x0, cw, y0, rh = 3.7, 0.48, 1.75, 0.82
    s.text(x0 + 0.25, 1.35, "1", size=17, color=MUTED, ha="center", va="center")
    s.text(x0 + (RT - 0.5) * cw, 1.35, f"{RT}", size=17, color=MUTED, ha="center", va="center")
    s.text(x0 + RT * cw / 2, 1.35, "input tokens", size=17, color=MUTED, ha="center", va="center")
    for li, kind in enumerate(RECIPE):
        y = y0 + li * rh
        on = li < shown
        cur = li == shown - 1
        lab = f"layer {li + 1}: " + ("window" if kind == "W" else "FULL")
        s.text(0.6, y + 0.33, lab, size=22, style="bold" if cur else "normal",
               color=(COL["attn"] if kind == "F" else INK) if on else "#a9b0bc", va="center")
        for j in range(RT):
            lit = on and REACH[li][j]
            fc = (tint(COL["attn"], 0.25) if kind == "F" else tint(COL["kv"], 0.2)) if lit else "#eef0f4"
            if lit and j == RT - 1:
                fc = GOLD
            s.box(x0 + j * cw + 0.03, y + 0.04, cw - 0.06, rh - 0.18, fc=fc, r=0.05)
        if on:
            s.text(x0 + RT * cw + 0.25, y + 0.33, f"{REACH_N[li]} of {RT}", size=22, style="bold" if cur else "normal",
                   color=COL["attn"] if kind == "F" else COL["kv"], va="center")
    if p > 0.9:
        s.text(0.6, 7.25, f"all {n_l} layers windowed:  {REACH_ALL_W} of {RT} tokens can reach the last one", size=23,
               color=MUTED, va="center")
        s.text(0.6, 7.95, f"5 windowed + 1 full:  all {REACH_N[-1]} of {RT}", size=25, style="bold",
               color=COL["attn"], va="center")


SINK_LO, SINK_HI = -4.0, 6.0
_OUT_MAX = float(np.abs(attention_with_learned_sink(SQ, SK, SV, SMASK, SINK_LO)[0][-1]).max()) * 1.15


def anim_sink(s: V.Slide, p: float):
    logit = SINK_LO + (SINK_HI - SINK_LO) * p
    out, real, share = attention_with_learned_sink(SQ, SK, SV, SMASK, logit)
    w_row, o_row = real[-1], out[-1]
    s.text(0.6, 0.5, "Raise the sink logit: spare attention flows to the empty chair", size=26, style="bold",
           color=NAVY, va="center")
    ax = V.style_axes(s.axes(1.0, 1.35, 7.2, 4.6), 16)
    names = [f"t{i + 1}" for i in range(len(w_row))] + ["sink"]
    vals = list(w_row) + [share[-1]]
    ax.bar(names, vals, color=[COL["attn"]] * len(w_row) + [GOLD], width=0.62)
    ax.set_ylim(0, 1.08)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=15, color=INK)
    ax.set_title("attention shares of the last token", fontsize=19, color=INK, fontweight="bold")
    ax2 = V.style_axes(s.axes(10.0, 1.35, 7.0, 4.6), 16)
    ax2.bar(range(len(o_row)), o_row, color=COL["out"], width=0.62)
    ax2.axhline(0, color="#888", lw=1)
    ax2.set_ylim(-_OUT_MAX, _OUT_MAX)
    ax2.set_xticks(range(len(o_row)))
    ax2.set_xticklabels([str(i + 1) for i in range(len(o_row))])
    ax2.set_title("the head's output (8 numbers)", fontsize=19, color=INK, fontweight="bold")
    s.text(1.0, 7.05, "sink logit", size=22, color=MUTED, va="center")
    s.text(8.2, 7.05, f"{logit:+.1f}", size=30, style="bold", color=INK, va="center", ha="right")
    s.box(1.0, 7.65, 7.2, 0.16, fc="#dfe3ea", r=0.08)
    s.box(1.0, 7.65, 7.2 * p, 0.16, fc=GOLD, r=0.08)
    s.box(1.0 + 7.2 * p - 0.22, 7.51, 0.44, 0.44, fc="white", ec=GOLD, lw=3, r=0.22)
    s.text(1.0, 8.35, f"{SINK_LO:+.0f}", size=17, color=MUTED, va="center")
    s.text(8.2, 8.35, f"{SINK_HI:+.0f}", size=17, color=MUTED, va="center", ha="right")
    s.text(10.0, 7.15, f"sink's share: {share[-1]:.0%}", size=30, style="bold", color=GOLD, va="center")
    s.text(10.0, 8.05, f"output size: {np.linalg.norm(o_row):.2f}", size=30, style="bold",
           color=COL["out"], va="center")


def slide_parking():
    s = V.Slide()
    s.text(0.6, 0.55, "Ten tokens, nothing worth reading: token 0 learned to score 4, the rest score 0", size=25,
           style="bold", color=NAVY, va="center")
    ax = V.style_axes(s.axes(1.0, 1.4, 10.0, 6.6), 17)
    ax.bar([str(i) for i in range(len(PARK))], PARK, color=[GOLD] + [COL["attn"]] * (len(PARK) - 1), width=0.62)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("token", fontsize=18, color=MUTED)
    for i, v in enumerate(PARK):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=15, color=INK)
    s.text(12.0, 2.3, f"token 0:  {PARK[0]:.0%}", size=34, style="bold", color=GOLD)
    s.text(12.0, 3.4, f"each other:  {PARK[1]:.1%}", size=28, color=COL["attn"])
    s.text(12.0, 4.4, f"sum = {PARK.sum():.2f}", size=28, color=INK)
    s.rich(12.0, 5.3, "The first token becomes a harmless **parking spot**: an *attention sink*.", size=23,
           width=5.4, color=MUTED)
    return s.image()


# ------------------------------------------------------------------ the episode
def build() -> Episode:
    doc = record(CHAPTER)
    f_mask, f_pat, f_cache, f_sink, f_learn = (doc.figure_by_tag(t) for t in ("7.1", "7.2", "7.3", "7.4", "7.5"))
    ep = Episode("7", TITLE, speech=[
        (r"\bStreamingLLM\b", "streaming L L M"), (r"\bGPT-OSS\b", "G P T O S S"), (r"\bMiMo\b", "mee-mo"),
        (r"\bQwen\b", "chwen"), (r"\bKV\b", "K V"), (r"\bGQA\b", "G Q A"), (r"\bMLA\b", "M L A"),
        (r"\bGLM\b", "G L M"), (r"\bSWE-bench\b", "swee bench"), (r"\bNeurIPS\b", "nur-ips"),
        (r"\bV2\.6\b", "V two point six"), (r"\bGPT-2\b", "G P T two"), (r"\bK3\b", "K three"),
        (r"\bDeltaNet\b", "delta net")])
    card = lambda active=None: Still(lambda: V.card_episode("7", CARD_TITLE, SUBTITLE, AGENDA, active), full=True)  # noqa: E731
    sec = lambda k, t, line: Still(lambda: V.card_section(k, t, line), full=True)  # noqa: E731

    # ---- introduction
    ep.add("Welcome to episode seven. In the last two episodes we made each token's memory smaller. Today's idea "
           "is blunter: read only what is nearby, so that old tokens can be thrown out of the cache. It works "
           "well, but it hides a trap.", card())
    ep.add("Here is the plan. First, masks: the simple grids that decide which tokens each token may read. We meet "
           "three of them: causal, sliding window, and chunked.", card(0))
    ep.add("Second, why a model that only reads nearby tokens can still use a long document. The answer: stack "
           "layers, and mix in a few that see everything.", card(1))
    ep.add("Third, the trap. A head with nothing to read still has to spend its attention somewhere, so it parks it "
           "on the very first token. Throw that token away, and the model breaks.", card(2))
    ep.add("And fourth, three fixes. Never evict the first tokens, give softmax an empty chair, or let each head "
           "turn its own volume down.", card(3))
    ep.add("First, a quick look back at what we need. From episode zero: softmax hands out shares that always add "
           "up to exactly one. From episode two: Sam serves Llama 3.1 8B on one 80 gigabyte GPU, and each long "
           f"conversation's KV cache costs about {FULL_B / GB:.0f} gigabytes: one key and value per token, per "
           "layer. And episodes five and six shrank what each token stores. Today we shrink how "
           "many tokens are stored.",
           Still(lambda: V.slide_callout("recap", "Last time", [
               "**Episode 0:** softmax shares always add up to exactly 1.",
               f"**Episode 2:** Sam's KV cache: one key and value per token, per layer: about "
               f"**{FULL_B / GB:.0f} GB** per long conversation.",
               "**Episodes 5 and 6:** GQA and MLA store *less per token*. Today: store *fewer tokens*."])))

    # ---- 7.1
    s1 = "7.1  Masks decide who may read whom"
    ep.add("Part one. Masks decide who may read whom.",
           sec("Part 1", "Masks decide who may read whom", "Causal, sliding window and chunked"), section=s1)
    ep.add("A mask is a grid. Each row is a token that is reading, and each column is a token it might read. A blue "
           "cell means yes. Here are sixteen tokens, and every grid is drawn by the project's own mask functions.",
           FigureView(f_mask))
    ep.add("The first grid is the causal mask from GPT-2, which we have used all along. Each token reads itself and "
           "everything before it, so the blue fills a triangle. The last token reads all sixteen. The cache, and "
           "the work, keep growing with every token.", FigureView(f_mask, spot=(0.0, 0.0, 0.245, 1.0)))
    ep.add("The second grid is a sliding window of four. Each token reads itself and the three tokens just before "
           "it, and nothing older. The blue shrinks to a narrow band along the diagonal. Mistral, Gemma and "
           "GPT-OSS all use this idea.", FigureView(f_mask, spot=(0.245, 0.0, 0.495, 1.0)))
    ep.add("The third grid is chunked attention, used by Llama 4. The text is cut into blocks of four, and each "
           "token reads back only to the start of its own block. So the blue forms small triangles, and the first "
           "token of every block reads nothing but itself.", FigureView(f_mask, spot=(0.505, 0.0, 0.755, 1.0)))
    ep.add("Now watch a reading token move down the sequence. In the causal grid, its row just keeps getting "
           "longer. In the sliding window, the blue window slides along with the token and never grows past four. "
           "In the chunked grid, the row grows inside a block, then snaps back to a single token at every block "
           "boundary.", Anim(anim_window_sweep, fps=15))
    ep.add("Why bother? Because a token that can never be read again can be deleted. With a window of w tokens, "
           "the cache of that layer stops growing at w tokens, and so does the attention work. Mistral 7B used a "
           "window of four thousand and ninety six. Llama 4 uses chunks of eight thousand one hundred "
           "and ninety two tokens.",
           Still(lambda: V.slide_list("Two ways to read less", [
               "**Sliding window**: each token reads only the last *w* tokens. The cache stops growing at *w* "
               "tokens per layer, and so does the attention compute. Mistral 7B (2023) used *w* = 4,096.",
               "**Chunked**: tokens read back only to the start of their own chunk. Llama 4 uses 8,192-token "
               "chunks."], "bullets", size=31)))
    ep.add("Picture reading a long novel through a slot that only shows the last page. You always know what just "
           "happened, and you never carry the whole book. That is a sliding window. A chunked reader is "
           "different: the slot is wiped clean at the start of every chapter.",
           Still(lambda: V.slide_callout("analogy", "Picture it", [
               "**Sliding window:** reading through a slot that shows only the last page.",
               "**Chunked:** the slot is wiped clean at the start of every chapter."])))
    ep.add("The project's tests pin all of this down. A sliding window never lets a token read more than w tokens. "
           "A window longer than the text is just the causal mask. And chunked attention never reads back past "
           "the start of its chunk.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_sliding_window_reads_at_most_window_tokens`",
               "`test_window_longer_than_text_is_just_causal`",
               "`test_chunked_attention_reads_back_only_to_chunk_start`"])))

    # ---- 7.2
    s2 = "7.2  Why it still works: interleave a few full layers"
    ep.add("Part two. Why does it still work? Interleave a few full layers.",
           sec("Part 2", "Why it still works: interleave a few full layers",
               "Information hops between layers; a few full layers do the long-range lookups"), section=s2)
    ep.add("Here is the worry. With a small window, a token near the end can't see the first page. So how could the "
           "model answer a question about it? Layers stack. A token reads a neighbour a few positions back, and "
           "that neighbour already read further back, in the layer below.",
           Still(lambda: V.slide_statement("A token reads a neighbour, which **already read** its own neighbours "
                                           "one layer earlier.", "So information can hop backwards, layer by layer.")))
    ep.add(f"Watch the reach of the last token grow, layer by layer. We have {RT} tokens and a window of four. Each "
           f"windowed layer lets information hop about one window further back: {REACH_N[0]} tokens, then "
           f"{REACH_N[1]}, then {REACH_N[2]}. After five windowed layers, the last token can have heard from "
           f"{REACH_N[4]} tokens. Then a full attention layer arrives, and in one step it can see all {RT}.",
           Anim(anim_reach, fps=15))
    ep.add(f"Without that full layer, six windowed layers would reach only {REACH_ALL_W} of the {RT}. In general, "
           "after L windowed layers, information can have travelled up to about L times w positions. But being "
           "able to reach a token is not the same as retrieving it exactly. Exact retrieval from far away needs "
           "a layer that can see everything, so modern models interleave windowed layers with a few full ones.",
           Still(lambda: V.slide_statement("After *L* windowed layers, information can have travelled up to "
                                           "**L × w** positions.",
                                           "Exact retrieval from far away still needs a layer that sees everything: "
                                           "so models **interleave** a few full-attention layers.", size=36)))
    ep.add("These are the layer recipes of four real models. W is a sliding window layer, C is a chunked layer, and "
           "F is full attention. We show the first twelve layers of each.", FigureView(f_pat))
    ep.add("Gemma 3 and 4 use five sliding layers, with a window of one thousand and twenty four, for every one "
           "global layer. According to Gemma 3's report, perplexity barely moves even at a ratio of seven to one, "
           "while the cache of the windowed layers stops growing.", FigureView(f_pat, spot=(0.0, 0.0, 1.0, 0.15)))
    ep.add("GPT-OSS alternates one to one. But its windows are tiny: just one hundred and twenty eight tokens.",
           FigureView(f_pat, spot=(0.0, 0.145, 1.0, 0.295)))
    ep.add("Llama 4 uses three chunked layers of eight thousand one hundred and ninety two tokens, with rotary "
           "positions. Then comes one full layer with no position encoding at all.",
           FigureView(f_pat, spot=(0.0, 0.295, 1.0, 0.445)))
    ep.add("And Mistral 7B windowed every single layer, with a window of four thousand and ninety six. No full layers "
           "at all: only the stacking of layers lets it reach further back.",
           FigureView(f_pat, spot=(0.0, 0.445, 1.0, 0.595)))
    ep.add(f"Now the payoff. This chart is an illustration: Sam's {N_L} layer model with each recipe "
           "applied. With every layer full, the cache grows in a straight line, and at the full context of "
           f"{CTX:,} tokens it reaches {FULL_B / GB:.1f} gigabytes.", FigureView(f_cache))
    ep.add(f"With the GPT-OSS style recipe, half the layers stop growing at 128 tokens, so the cache roughly "
           f"halves, to {OSS_B / GB:.1f} gigabytes. With the Gemma style recipe, {N_GEMMA_W} of the {N_L} layers "
           f"stop at 1,024 tokens, and only {N_L - N_GEMMA_W} full layers keep growing: {GEMMA_B / GB:.1f} "
           "gigabytes.", FigureView(f_cache, spot=(0.86, 0.06, 1.0, 0.78)))
    ep.add(f"In Sam's terms: beside about {WEIGHT_B / GB:.0f} gigabytes of weights, his 80 gigabyte GPU holds "
           f"{FIT['full']} long conversations with every layer full, {FIT['oss']} with the one to one recipe, and "
           f"{FIT['gemma']} with the five to one recipe. Windowed layers cap their cache; only the full layers keep "
           "growing.",
           Still(lambda: V.slide_table(["recipe (Sam's 32 layers)", f"KV cache at {CTX:,} tokens",
                                        "conversations that fit"], [
               ["all 32 layers full", f"{FULL_B / GB:.1f} GB", f"{FIT['full']}"],
               ["1 : 1, window 128 (GPT-OSS style)", f"{OSS_B / GB:.1f} GB", f"{FIT['oss']}"],
               ["5 : 1, window 1,024 (Gemma style)", f"{GEMMA_B / GB:.1f} GB", f"**{FIT['gemma']}**"]],
               widths=[3.0, 2.3, 2.1], highlight=2, size=26)))
    ep.add("But windows are not free. Mistral Large 4 used windows of 512 in three of every four layers. It did "
           "worse on long agentic tasks such as SWE-bench, and those layers were turned back into full attention. "
           "GLM saw long-context retrieval collapse with windows. Ratios and window sizes are real trade-offs.",
           Still(lambda: V.slide_callout("warn", "Watch out: windows are not free", [
               "**Mistral Large 4** used windows of 512 in 3 of 4 layers, did worse on long agentic tasks such as "
               "SWE-bench, and turned those layers back into full attention.",
               "**GLM** saw long-context retrieval collapse with windows."])))

    # ---- 7.3
    s3 = "7.3  The trap: attention sinks"
    ep.add("Part three. The trap: attention sinks.",
           sec("Part 3", "The trap: attention sinks", "Softmax must spend all of its attention somewhere"), section=s3)
    ep.add("Remember the first fact about softmax from episode zero: the shares always add up to exactly one. "
           "Attention has no way to say, I found nothing useful here. Every head, in every layer, for every token, "
           "must hand out one whole unit of attention.",
           Still(lambda: V.slide_statement("Softmax must spend **all** of its attention.",
                                           "The shares always add up to 1, even when nothing is worth reading.")))
    ep.add("So what does a head do when nothing is worth reading? Trained models learn a trick: give the very first "
           "token a high score, and park the spare attention there. Say token zero scores four, and nine other "
           f"tokens score zero. Softmax gives token zero {pct(PARK[0])} of the attention, and every other token "
           f"just {pct(PARK[1], 1)}. The first token becomes a harmless parking spot: an attention sink.",
           Still(slide_parking))
    ep.add("Why the first token? Under a causal mask, it is the one token that every later token can always see. "
           "The StreamingLLM paper reported Llama 2 doing this in almost every layer and head. Here is such a head: "
           "ten tokens, real scores near zero, and token zero scoring four. Dark purple means a large share.",
           FigureView(f_sink))
    ep.add("With full causal attention, every row parks most of its attention on token zero. The last row gives it "
           f"{pct(W_FULL[-1, 0])}. The head reads almost nothing from the real tokens, which is exactly what it "
           "wants.", FigureView(f_sink, spot=(0.0, 0.0, 0.285, 1.0)))
    win_last = W_WIN[-1][W_WIN[-1] > 0]
    ep.add("Now slide a window of four past token zero. The first four rows can still see it, and still park. But "
           "from row four on, the parking spot has been evicted. The spare attention is forced onto real tokens: "
           "the last row now spreads it as " + ", ".join(f"{x * 100:.0f}" for x in win_last[:-1]) +
           f" and {win_last[-1] * 100:.0f} percent, over four tokens it doesn't need.",
           FigureView(f_sink, cam=(0.32, 0.0, 0.68, 1.0), spot=(0.35, 0.0, 0.645, 1.0)))
    ep.add("Those tokens' values now get mixed into the output as if they mattered. A head that should have stayed "
           "quiet starts adding noise to the residual stream. Slide a window "
           "past the first token, and the outputs go haywire.",
           Still(lambda: V.slide_callout("why", "Why it breaks", [
               "The parking spot is evicted, so the spare attention lands on **real tokens**.",
               "Their values are mixed into the output as if they mattered: quiet heads become noisy.",
               "Across many heads and layers, the outputs go haywire."])))
    ep.add("Picture a meeting where everyone must speak for exactly one minute. Someone with nothing to add talks "
           "about the weather, which is harmless. Ban the weather as a topic, and they start inventing opinions "
           "about the project.",
           Still(lambda: V.slide_callout("analogy", "Picture it", [
               "Everyone in the meeting must speak for exactly one minute.",
               "With nothing to add, you talk about the **weather**: harmless. Ban the weather, and people start "
               "inventing opinions about the project."])))

    # ---- 7.4
    s4 = "7.4  Three fixes"
    fixes = ["**StreamingLLM (2023):** never evict the first tokens.",
             "**A learned sink:** an empty chair in softmax (GPT-OSS, MiMo V2.6 Pro).",
             "**Gated attention:** a head turns its own volume down (Qwen; NeurIPS 2025 best paper)."]
    fix_list = lambda i: Still(lambda: V.slide_list("Three fixes", fixes, "steps", active=i, size=28))  # noqa: E731
    ep.add("Part four. Three fixes.", sec("Part 4", "Three fixes",
                                          "Keep the parking spot, add an empty chair, or turn the volume down"),
           section=s4)
    ep.add("Fix one is StreamingLLM, from 2023: never evict the first tokens. Keep the first four tokens in the "
           "cache forever, beside the sliding window. No retraining is needed, because the model simply keeps its "
           "parking spot.", fix_list(0))
    ep.add("Here it is with just one kept token, plus a window of four. The parking spot is back. The last row "
           f"again parks {pct(W_STR[-1, 0])} on token zero, and the real tokens get only a sliver each.",
           FigureView(f_sink, spot=(0.715, 0.0, 1.0, 1.0)))
    ep.add("As a mask, it is the sliding window plus a stripe down the left side. Here, two sink tokens plus a "
           "window of four. The cache stays small: just a few extra tokens, kept forever.",
           FigureView(f_mask, spot=(0.765, 0.0, 1.0, 1.0)))
    ep.add("The tests check that StreamingLLM keeps the first tokens forever. And with zero sink tokens, it is "
           "exactly a sliding window.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_streaming_llm_keeps_the_first_tokens_forever`",
               "`test_streaming_llm_without_sinks_is_a_sliding_window`"])))
    ep.add("Fix two is a learned sink: an empty chair. GPT-OSS and MiMo V2.6 Pro use it. Instead of borrowing a "
           "real token as the parking spot, we give softmax one extra slot that belongs to no token at all.",
           fix_list(1))
    ep.add("Here is the formula. The scores of the real tokens, plus one learned sink score, go through one softmax "
           "together. Then the sink's share is simply dropped: it has no value vector, so it contributes nothing. "
           "The real tokens' weights can now add up to less than one.",
           Still(lambda: V.slide_equation(
               r"[w_1,\ldots,w_t,\;w_{sink}] = \mathrm{softmax}([s_1,\ldots,s_t,\;s_{sink}]),\qquad "
               r"\mathrm{out} = \sum_{j=1}^{t} w_j v_j",
               "The sink's share $w_{sink}$ is dropped. The real weights may now add up to **less than 1**.",
               size=34)))
    ep.add(f"Watch the sink logit rise from minus four to plus six. At minus four, the sink takes under one percent, "
           "which is ordinary attention. As the logit rises, the sink soaks up more and more of the "
           "attention. The real tokens' bars shrink, and the head's output fades toward silence.",
           Anim(anim_sink, fps=15, eased=True))
    sh = {k: v[0] for k, v in SINK_AT.items()}
    nm = {k: v[1] for k, v in SINK_AT.items()}
    ep.add("The guide's figure shows the same thing, averaged over six query tokens. The sink's share follows an S "
           f"curve: {pct(sh[0.0])} at a sink logit of zero, {pct(sh[2.0])} at two, and {pct(sh[6.0])} at six.",
           FigureView(f_learn, spot=(0.0, 0.0, 0.445, 1.0)))
    ep.add(f"Meanwhile the size of the head's output falls from {nm[-4.0]:.2f} to {nm[6.0]:.2f}. A head can now "
           "genuinely say: nothing here. The tests check all three regimes. A very low sink is ordinary attention, "
           "a high sink lets a head say nothing, and in between it soaks up the leftover attention.",
           FigureView(f_learn, spot=(0.5, 0.0, 1.0, 1.0)))
    ep.add("Fix three is gated attention, from Qwen, which won a best paper award at NeurIPS 2025. Multiply each "
           "head's output by a gate between zero and one, computed from the token itself. A head with nothing to "
           "say turns its own volume down to zero, so it never needs a sink at all.", fix_list(2))
    ep.add("Sigma is the sigmoid, which squashes any number to between zero and one. In the project's "
           "example, with gate weights of plus and minus eight, the same token keeps head one at "
           f"{pct(GATE_1, 2)} of its volume, and turns head two down to almost exactly zero.",
           Still(lambda: V.slide_equation(
               r"\mathrm{out}_h = \mathrm{Attention}_h(x)\;\odot\;\sigma(x\,W_{gate,h})",
               f"Gate weights ±8, same token: head 1 keeps **{GATE_1:.4f}** of its volume, head 2 drops to "
               f"**{GATE_2:.6f}**.", size=40)))
    ep.add("Does it actually remove the sinks? In Qwen's paper, the first token's share of attention fell from "
           "46.7 percent to 4.8 percent. Gated attention now ships in Qwen 3.5 and Kimi K3.",
           Still(lambda: V.slide_statement("First token's share of attention:  **46.7 %  →  4.8 %**",
                                           "With gated attention, in Qwen's paper. Shipped in Qwen 3.5 and Kimi K3.")))
    ep.add("Here are the three fixes side by side. StreamingLLM keeps a real token as the sink. The learned sink adds an empty chair inside softmax. And the gate lets a head turn itself "
           "down after attention. The tests also check the root cause itself: softmax must spend all of its "
           "attention.",
           Still(lambda: V.slide_table(["fix", "how it works", "used in"], [
               ["StreamingLLM", "keep the first tokens forever, beside the window; no retraining", "2023 paper"],
               ["learned sink", "one extra softmax slot for no token; its share is dropped", "GPT-OSS, MiMo V2.6 Pro"],
               ["gated attention", "σ(x W) gate on each head's output can silence the head", "Qwen 3.5, Kimi K3"]],
               widths=[1.6, 3.6, 2.0], size=25)))

    # ---- recap
    ep.add("Let us recap. Masks decide who may read whom: causal, sliding window, and chunked. Windowed layers cap "
           "their cache, and a few full layers keep long-range retrieval working. But softmax must spend all of its "
           "attention, so heads park it on the first token, and evicting that token breaks the model. The fixes: "
           "keep the first tokens, add an empty chair, or gate each head.",
           Still(lambda: V.slide_callout("recap", "Recap", [
               "Masks decide who may read whom: **causal**, **sliding window** (last *w*), **chunked**.",
               "Windowed layers cap their cache; a few **full layers** keep long-range retrieval working.",
               "Softmax must spend all its attention, so heads park it on token 0: the **attention sink**. "
               "Evict it and outputs go haywire.",
               "Fixes: keep the first tokens (StreamingLLM), an **empty chair** (learned sink), or a **gate**."],
               size=25)), section="Recap")
    ep.add("In the next episode we go one step further: memory that does not grow at all. Linear attention, "
           "DeltaNet, Mamba, and the hybrids that combine them. See you there.",
           Still(lambda: V.card_section("Next: Episode 8", "Fixed-size memory: linear attention, DeltaNet, Mamba, "
                                        "hybrids", "Memory that does not grow with the conversation"), full=True))
    return ep
