"""Episode 2 · The three budgets (guide Chapter 2): weight memory, compute per token, the KV cache."""
from __future__ import annotations

import numpy as np

from guide import ch_basics
from guide.draw import COL, tint
from llm_arch import budgets
from tutor import visuals as V
from tutor.episode import Anim, Episode, FigureView, Still
from tutor.recorder import record

KEY, ORDER, CHAPTER = "02", 2, ch_basics.three_budgets
WORDS = (1350, 2000)

INK, MUTED, NAVY, GOLD, ACCENT = V.INK, V.MUTED, V.NAVY, V.GOLD, V.ACCENT

# ------------------------------------------------------------------ every number comes from llm_arch.budgets
CFG = budgets.LLAMA_3_1_8B
L, NH, NKV, HD = CFG.n_layers, CFG.n_heads, CFG.n_kv_heads, CFG.head_dim
P = budgets.dense_param_breakdown(CFG)                     # has a 'total' key: never sum the dict
N = P["total"]
W_BYTES = budgets.weight_memory_bytes(N)
W_GB = W_BYTES / 1e9
GPU_GB = budgets.H100_BYTES / 1e9
FREE_GB = (budgets.H100_BYTES - W_BYTES) / 1e9
LONG = budgets.LONG_CONTEXT
PER_TOK = budgets.kv_cache_bytes_per_token(L, NKV, HD)
PER_TOK_KIB = PER_TOK / 1024
CHAT_GB = budgets.kv_cache_bytes(PER_TOK, LONG) / 1e9
CROSS_TOK = W_BYTES / PER_TOK                              # tokens at which one chat's cache = all the weights
MM = budgets.matmul_flops_per_token(N)
MM_G = MM / 1e9
A1 = budgets.attention_flops_per_token(L, NH, HD, 1)      # attention FLOPs per position of context
FLOP_CROSS = MM / A1
ATT_LONG_G = budgets.attention_flops_per_token(L, NH, HD, LONG) / 1e9
DOUBLES = (budgets.attention_flops_per_token(L, NH, HD, 2 * 4096)
           / budgets.attention_flops_per_token(L, NH, HD, 4096))
MLP_SHARE = P["mlp"] / N
N_FIT = budgets.conversations_that_fit(W_BYTES, PER_TOK)
LEFT_GB = FREE_GB - N_FIT * CHAT_GB
# the four storage layouts of the chapter's Figure 2.6 (MLA: 512 + 64 latent numbers per layer, from the chapter)
LAYOUTS = {"MHA": budgets.kv_cache_bytes_per_token(L, NH, HD), "GQA": PER_TOK, "MLA": L * (512 + 64) * 2,
           "MQA": budgets.kv_cache_bytes_per_token(L, 1, HD)}
FITS = {k: budgets.conversations_that_fit(W_BYTES, v) for k, v in LAYOUTS.items()}
CHATS_GB = {k: budgets.kv_cache_bytes(v, LONG) / 1e9 for k, v in LAYOUTS.items()}

AGENDA = ["Budget 1: weight memory", "Budget 2: compute per token", "Budget 3: the KV cache",
          "Sam's GPU: how many long conversations fit?", "Which swap cuts which budget"]


def _b(n):
    """Parameters in billions, 2 decimals (as in the guide's figure)."""
    return f"{n / 1e9:.2f}"


def _tex_n(n):
    """A whole number with thousands separators that mathtext does not space out."""
    return f"{n:,.0f}".replace(",", "{,}")


# ------------------------------------------------------------------ animations
PARTS = [("embedding", "embedding", COL["embed"]), ("attention", "attention", COL["attn"]),
         ("mlp", "MLP", COL["mlp"]), ("norms", "norms", COL["norm"]), ("lm_head", "output head", COL["out"])]


def anim_params(s: V.Slide, p: float):
    """The parts of Llama 3.1 8B stack into one bar; then the MLP share is called out."""
    x0, y0, width, hgt = 0.8, 3.3, 16.2, 1.3
    s.text(0.6, 0.75, "Where Llama 3.1 8B's parameters live", size=30, style="bold", color=NAVY)
    s.box(x0, y0, width, hgt, fc="#f4f6fa", ec="#dde1e8", r=0.05)
    stage = p * 6.0
    x, running = x0, 0
    for i, (key, name, col) in enumerate(PARTS):
        q = min(max(stage - i, 0.0), 1.0)
        if q <= 0:
            break
        w = P[key] / N * width
        s.rect(x, y0, max(w * q, 0.003), hgt, col)
        running += P[key] * q
        cx = x + w / 2
        above = i % 2 == 0
        ly = y0 - 0.95 if above else y0 + hgt + 0.55
        if key == "embedding":
            kw = dict(ha="left")
            cx = x
        elif key == "lm_head":
            kw = dict(ha="right")
            cx = x0 + width
        elif key == "norms":
            kw = dict(ha="right")
            cx = x0 + width - 0.2
        else:
            kw = dict(ha="center")
        if q > 0.5:
            value = f"{P[key]:,} (too thin to see)" if key == "norms" else f"{_b(P[key])} B"
            s.text(cx, ly, name, size=22, style="bold", color=col, **kw)
            s.text(cx, ly + 0.42, value, size=20, color=INK, **kw)
        x += w
    s.text(0.8, 6.55, f"running total: {running / 1e9:.2f} B parameters  ×  2 bytes  =  "
                      f"{budgets.weight_memory_bytes(int(running)) / 1e9:.1f} GB", size=26, color=INK)
    if stage > 5.0:
        q = min((stage - 5.0) / 0.5, 1.0)
        mx = x0 + (P["embedding"] + P["attention"]) / N * width
        s.box(mx - 0.06, y0 - 0.1, P["mlp"] / N * width + 0.12, hgt + 0.2, fc="none", ec=GOLD, lw=5 * q, r=0.08)
        s.text(0.8, 7.75, f"MLP = {MLP_SHARE:.1%} of all {N:,} weights", size=32, style="bold",
               color=COL["mlp"], alpha=q)


def anim_flops(s: V.Slide, p: float):
    """Compute to write one token as it moves deeper into the context: a flat weight part + a growing slice."""
    t = p * LONG
    att = A1 * t / 1e9
    ts = np.linspace(0, LONG, 200)
    s.text(0.6, 0.75, "Compute to write ONE token at position t", size=30, style="bold", color=NAVY)
    ax = V.style_axes(s.axes(1.4, 1.4, 9.4, 6.0), 17)
    ax.plot(ts / 1e3, np.full_like(ts, MM_G), color=COL["weights"], lw=4, label="weights (fixed)")
    shown = ts[ts <= t]
    ax.plot(shown / 1e3, A1 * shown / 1e9, color=COL["compute"], lw=4, label="attention (grows)")
    ax.scatter([t / 1e3], [att], s=180, color=COL["compute"], zorder=3)
    ax.set_xlim(0, LONG / 1e3 * 1.03)
    ax.set_ylim(0, (MM + A1 * LONG) / 1e9 * 1.05)
    ax.set_xlabel("position t (thousand tokens)", fontsize=18, color=MUTED)
    ax.set_ylabel("GFLOPs per token", fontsize=18, color=MUTED)
    ax.legend(fontsize=17, frameon=False, loc="upper left")
    if t >= FLOP_CROSS:
        ax.axvline(FLOP_CROSS / 1e3, color=COL["grey"], lw=1.5, ls=":")
        ax.text(FLOP_CROSS / 1e3 + 3, MM_G * 2.3, f"equal at ≈ {FLOP_CROSS / 1e3:.0f}k", fontsize=18, color=INK)
    # stacked bar: this token's bill
    bx = s.axes(11.6, 1.4, 1.9, 6.0)
    bx.set_xlim(0, 1)
    bx.set_ylim(0, (MM + A1 * LONG) / 1e9 * 1.05)
    bx.axis("off")
    bx.bar([0.5], [MM_G], width=0.8, color=COL["weights"])
    bx.bar([0.5], [att], bottom=[MM_G], width=0.8, color=COL["compute"])
    s.text(12.55, 7.85, "this token", size=20, color=MUTED, ha="center")
    s.text(13.9, 2.2, f"t = {t:,.0f}", size=30, style="bold", color=INK)
    s.text(13.9, 3.3, f"weights: {MM_G:.1f}", size=24, color=COL["weights"], style="bold")
    s.text(13.9, 4.1, f"attention: {att:.1f}", size=24, color=COL["compute"], style="bold")
    s.text(13.9, 4.9, f"total: {MM_G + att:.1f} GFLOPs", size=24, color=INK)
    s.text(13.9, 5.9, f"{(MM_G + att) / MM_G:.1f}× the cost", size=24, color=MUTED)
    s.text(13.9, 6.5, "of the first token", size=24, color=MUTED)


def anim_race(s: V.Slide, p: float):
    """One conversation's KV cache grows token by token and crosses the flat weight-memory line."""
    t = p * LONG
    gb = budgets.kv_cache_bytes(PER_TOK, int(t)) / 1e9
    ts = np.linspace(0, LONG, 300)
    s.text(0.6, 0.75, "One conversation's KV cache vs the whole model", size=30, style="bold", color=NAVY)
    ax = V.style_axes(s.axes(1.4, 1.4, 10.4, 6.0), 17)
    ax.axhline(W_GB, color=COL["weights"], ls="--", lw=3.5, label=f"weights ({W_GB:.1f} GB)")
    shown = ts[ts <= t]
    ax.plot(shown / 1e3, shown * PER_TOK / 1e9, color=COL["kv"], lw=4, label="KV cache, one chat")
    ax.fill_between(shown / 1e3, 0, shown * PER_TOK / 1e9, color=COL["kv"], alpha=0.12)
    ax.scatter([t / 1e3], [gb], s=180, color=COL["kv"], zorder=3)
    ax.set_xlim(0, LONG / 1e3 * 1.03)
    ax.set_ylim(0, CHAT_GB * 1.15)
    ax.set_xlabel("tokens in the conversation (thousand)", fontsize=18, color=MUTED)
    ax.set_ylabel("GB", fontsize=18, color=MUTED)
    ax.legend(fontsize=17, frameon=False, loc="upper left")
    if t >= CROSS_TOK:
        ax.scatter([CROSS_TOK / 1e3], [W_GB], s=320, color=GOLD, zorder=4, edgecolor=INK)
        ax.annotate(f"crossing: {CROSS_TOK:,.0f} tokens", (CROSS_TOK / 1e3, W_GB), (6, W_GB * 0.78),
                    fontsize=19, fontweight="bold", color=INK,
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=2))
    # two tanks side by side
    base, top = 7.4, 2.0
    scale = (base - top) / (CHAT_GB * 1.05)
    for i, (name, val, col) in enumerate((("weights", W_GB, COL["weights"]), ("cache", gb, COL["kv"]))):
        x = 12.7 + i * 2.2
        s.box(x, top, 1.6, base - top, fc="#f4f6fa", ec="#dde1e8", r=0.05)
        hh = val * scale
        s.rect(x, base - hh, 1.6, max(hh, 0.002), col)
        s.text(x + 0.8, base + 0.45, name, size=21, style="bold", color=col, ha="center")
        s.text(x + 0.8, top - 0.2, f"{val:.1f} GB", size=21, color=INK, ha="center")
    s.text(12.7, 8.55, f"{t:,.0f} tokens × {PER_TOK_KIB:.0f} KiB", size=20, color=MUTED)


def anim_gpu(s: V.Slide, p: float):
    """Pack Sam's 80 GB GPU: the weights, then one 17 GB conversation after another, until no more fit."""
    x0, y0, hgt = 0.8, 3.2, 1.6
    sc = 15.2 / GPU_GB                                       # inches per GB
    s.text(0.6, 0.75, f"Packing Sam's {GPU_GB:.0f} GB GPU (Llama 3.1 8B, one chat = {LONG:,} tokens)",
           size=28, style="bold", color=NAVY)
    s.box(x0, y0, GPU_GB * sc, hgt, fc="#f4f6fa", ec="#b6bdc9", r=0.05)
    for g in range(0, int(GPU_GB) + 1, 10):
        s.rect(x0 + g * sc - 0.01, y0 + hgt + 0.05, 0.02, 0.15, MUTED)
        s.text(x0 + g * sc, y0 + hgt + 0.6, f"{g}", size=20, color=MUTED, ha="center")
    s.text(x0 + GPU_GB * sc, y0 + hgt + 1.2, f"{GPU_GB:.0f} GB limit", size=22, style="bold", color=INK,
           ha="center")
    s.rect(x0 + GPU_GB * sc - 0.03, y0 - 0.15, 0.06, hgt + 0.3, INK, z=3)
    stages = 2 + N_FIT                                        # weights, N_FIT chats, one that fails
    k = p * (stages + 1)
    # weights
    q = min(k, 1.0)
    s.rect(x0, y0, W_GB * sc * q, hgt, COL["weights"], z=1)
    if q >= 1.0:
        s.text(x0 + W_GB * sc / 2, y0 + hgt / 2 + 0.12, f"weights {W_GB:.1f} GB", size=21, style="bold",
               color="white", ha="center")
    used = W_GB
    for c in range(N_FIT + 1):
        q = min(max(k - 1 - c, 0.0), 1.0)
        if q <= 0:
            break
        x = x0 + used * sc
        drop = (1 - q) * 1.6
        fits = c < N_FIT
        if fits:
            s.rect(x + 0.03, y0 - drop, CHAT_GB * sc - 0.06, hgt, COL["kv"], z=1)
            s.text(x + CHAT_GB * sc / 2, y0 - drop + hgt / 2 + 0.12, f"chat {c + 1}: {CHAT_GB:.1f} GB", size=21,
                   style="bold", color="white", ha="center", zorder=2)
            used += CHAT_GB
        else:
            s.box(x + 0.03, y0 - drop, CHAT_GB * sc - 0.06, hgt, fc=tint(COL["warn"], 0.85), ec=COL["warn"],
                  lw=3, r=0.05, z=1)
            s.text(x + CHAT_GB * sc / 2, y0 - drop + hgt / 2 + 0.12, f"chat {c + 1}?", size=21, style="bold",
                   color=COL["warn"], ha="center", zorder=2)
            if q >= 1:
                s.text(x0, 7.0, f"chat {c + 1} needs {CHAT_GB:.1f} GB, but only {LEFT_GB:.1f} GB are left: "
                                "it doesn't fit.", size=26, color=COL["warn"], style="bold")
    if k >= stages + 0.6:
        s.text(x0, 8.1, f"Sam's GPU holds {N_FIT} long conversations at once.", size=32, style="bold", color=NAVY)


# ------------------------------------------------------------------ the episode
def build() -> Episode:
    doc = record(CHAPTER)
    f_three, f_w, f_flops, f_chain, f_curve, f_gpu = (doc.figure_by_tag(t) for t in
                                                      ("2.1", "2.2", "2.3", "2.4", "2.5", "2.6"))
    ep = Episode("2", "The three budgets", speech=[
        (r"\bKV\b", "K V"), (r"\bGQA\b", "G Q A"), (r"\bMQA\b", "M Q A"), (r"\bMHA\b", "M H A"),
        (r"\bMLA\b", "M L A"), (r"\bMLP\b", "M L P"), (r"\bGPU\b", "G P U"), (r"\bMTP\b", "M T P"),
        (r"\bDeltaNet\b", "delta net"), (r"\bFlashAttention\b", "flash attention")])
    card = lambda active=None: Still(lambda: V.card_episode(  # noqa: E731
        "2", "The three budgets", "Memory, compute and cache: what every architecture swap is trying to cut",
        AGENDA, active), full=True)
    sec = lambda k, t, line: Still(lambda: V.card_section(k, t, line), full=True)  # noqa: E731

    ep.add("Welcome to episode two, the three budgets. Every clever swap in this series exists to spend less of "
           "something. Today we measure exactly what, on one real model.", card())
    ep.add("Here is the plan. First, weight memory: the bytes to hold the model. Second, compute per token: the "
           "arithmetic to write each new token. Third, the KV cache: the memory every conversation eats as it "
           "grows.", card(0))
    ep.add("Then we put all three on one GPU and ask how many long conversations fit. We finish with a map of the "
           "course: which swap cuts which budget, and at what cost.", card(3))
    ep.add("First, a quick look back. In episode zero we learned two rules of thumb: every number takes two bytes "
           "in BF16, and pushing one token through a weight costs two FLOPs. In episode one we met the KV cache: "
           "every token keeps a key and a value in every layer, so later tokens can look back at it. That is all "
           "we need today.",
           Still(lambda: V.slide_callout("recap", "Last time", [
               "**Episode 0:** every stored number costs **2 bytes** in BF16.",
               "**Episode 0:** one token through one weight costs **2 FLOPs** (a multiply and an add).",
               "**Episode 1:** every token keeps a **key and a value in every layer**: the KV cache."])))
    ep.add(f"Meet Sam. Sam runs one model, Llama 3.1 8B, on one GPU with {GPU_GB:.0f} gigabytes of memory. Every number in this episode is computed for "
           "Sam's model by the project's code.",
           Still(lambda: V.slide_statement(f"Sam runs **Llama 3.1 8B** in BF16 on **one {GPU_GB:.0f} GB GPU**",
                                           "Every number in this episode is computed for Sam's setup by "
                                           "`src/llm_arch/budgets.py`.")))
    ep.add("Here are the three budgets side by side. Each one is paid at a different moment, and that timing "
           "matters as much as the size.", FigureView(f_three))
    ep.add(f"Budget one, weight memory, is paid once. The parameters must sit in GPU memory the whole time. "
           f"{_b(N)} billion parameters times two bytes is {W_GB:.1f} gigabytes.",
           FigureView(f_three, spot=(0.0, 0.0, 0.33, 1.0)))
    ep.add(f"Budget two, compute per token, is paid again for every single token. It is about two FLOPs per "
           f"weight, roughly {MM_G:.0f} GFLOPs here, plus an attention term that keeps growing as the "
           "conversation gets longer.", FigureView(f_three, spot=(0.335, 0.0, 0.665, 1.0)))
    ep.add(f"Budget three, the KV cache, is paid per conversation. Every token stores its keys and values, "
           f"{PER_TOK_KIB:.0f} KiB of them, so one full-length chat needs {CHAT_GB:.1f} gigabytes. That is more "
           "than the whole model.", FigureView(f_three, spot=(0.67, 0.0, 1.0, 1.0)))

    # ---- 2.1
    s1 = "2.1  Budget 1: weight memory"
    ep.add("Part one. Budget one, weight memory.",
           sec("Part 1", "Budget 1: weight memory", "Bytes to hold every parameter, paid once"), section=s1)
    ep.add("Think of the weights as a library that must stay open on the desk. One question or a thousand, the "
           "whole library is there before the first word is read.",
           Still(lambda: V.slide_callout("analogy", "Picture it", [
               "The weights are a **library that must stay open on the desk**.",
               "One question or a thousand: the whole library is there before the first word is read."])))
    ep.add(f"Here is Sam's model. A vocabulary of about {CFG.vocab_size // 1000} thousand "
           f"tokens. Each token is a vector of {CFG.d_model:,} numbers, passing through {L} layers. There are "
           f"{NH} query heads but only {NKV} key value heads, a trick we unpack in episode five. Each head works "
           f"with {HD} numbers, and the MLP widens to {CFG.ffn_hidden:,} inside.",
           Still(lambda: V.slide_table(["setting", "value", "meaning"], [
               ["`vocab_size`", f"{CFG.vocab_size:,}", "rows in the embedding table"],
               ["`d_model`", f"{CFG.d_model:,}", "numbers per token in the stream"],
               ["`n_layers`", f"{L}", "blocks stacked"],
               ["`n_heads` / `n_kv_heads`", f"{NH} / {NKV}", "query heads / key-value heads (GQA, Episode 5)"],
               ["`head_dim`", f"{HD}", "numbers per head"],
               ["`ffn_hidden`", f"{CFG.ffn_hidden:,}", "SwiGLU hidden width (Episode 3)"]],
               widths=[2.2, 1.3, 3.5], size=24)))

    d = CFG.d_model
    part_rows = [
        ["attention", f"L·(d·{NH}·{HD} + 2·d·{NKV}·{HD} + {NH}·{HD}·d)", f"{P['attention']:,}",
         f"{P['attention'] / N:.1%}"],
        ["MLP (SwiGLU)", f"L · 3 · d · {CFG.ffn_hidden:,}", f"{P['mlp']:,}", f"{P['mlp'] / N:.1%}"],
        ["token embedding", "V · d", f"{P['embedding']:,}", f"{P['embedding'] / N:.1%}"],
        ["output head (not tied)", "V · d", f"{P['lm_head']:,}", f"{P['lm_head'] / N:.1%}"],
        ["norms", "2·L·d + d", f"{P['norms']:,}", f"{P['norms'] / N:.3%}"],
        ["**total**", "", f"**{N:,}**", "100%"]]
    parts = lambda hl: Still(lambda: V.slide_table(["part", "formula", "parameters", "share"], part_rows,  # noqa: E731
                                                   widths=[2.1, 3.5, 1.7, 1.0], highlight=hl, size=22))
    ep.add(f"Now count the parameters, part by part. Attention needs four matrices in every layer: queries, keys, "
           f"values and the output. The key and value matrices are smaller, because there are only {NKV} KV "
           f"heads. Across {L} layers, attention comes to {_b(P['attention'])} billion parameters.", parts(0))
    ep.add(f"The MLP is the giant. SwiGLU uses three matrices per layer, each {d:,} by {CFG.ffn_hidden:,}. Times "
           f"{L} layers, that is {_b(P['mlp'])} billion parameters, about {MLP_SHARE * 100:.0f} percent of the whole "
           "model.", parts(1))
    ep.add(f"The embedding table and the output head each hold one row of {d:,} numbers per vocabulary token, "
           f"{_b(P['embedding'])} billion each. Llama does not tie them together, so we pay twice. And the norms "
           "are tiny, a rounding error.", parts(2))
    ep.add("Watch the parts stack into one bar. The embedding, then attention, then the MLP, which takes most of "
           "the bar on its own. Then the norms, too thin to see, and finally the output head. The total matches "
           "the parameter count of Llama 3.1 8B digit for digit.", Anim(anim_params, fps=15))
    ep.add("Here is the same breakdown in the guide. The MLP bar dwarfs everything else, and it is where Mixture "
           "of Experts, in episode ten, makes its changes.",
           FigureView(f_w, spot=(0.0, 0.135, 1.0, 0.27)))
    ep.add("And notice the bottom row: the norms read zero point zero zero billion. Norms come back in episode "
           "three, but for memory they cost almost nothing.", FigureView(f_w, spot=(0.0, 0.645, 0.4, 0.76)))
    ep.add(f"So budget one is parameters times two bytes: {_b(N)} billion times two is {W_GB:.1f} gigabytes. It "
           "is spent before the first token is read, and stays spent while the model is loaded.",
           Still(lambda: V.slide_equation(
               rf"\mathrm{{weight\ memory}} = {_b(N)}\,\mathrm{{B}} \times 2\ \mathrm{{bytes}} = "
               rf"{W_GB:.1f}\ \mathrm{{GB}}", "Paid once, before the first token, for as long as the model is "
                                              "loaded.", size=36)))
    ep.add("None of this is hand waving. The project's tests check the exact parameter count, that the MLP holds "
           f"about {MLP_SHARE * 100:.0f} percent of the weights, that the weights take {W_GB:.0f} gigabytes in BF16, "
           "and that compute is two FLOPs per weight.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               f"`test_llama_3_1_8b_has_about_8_billion_parameters`: exactly **{N:,}**.",
               f"`test_mlp_holds_about_70_percent_of_the_weights`: {MLP_SHARE:.1%}.",
               "`test_weight_memory_is_16_gb_in_bf16` and `test_compute_per_token_is_two_flops_per_weight`."],
               size=24)))

    # ---- 2.2
    s2 = "2.2  Budget 2: compute per token"
    ep.add("Part two. Budget two, compute per token.",
           sec("Part 2", "Budget 2: compute per token", "A fixed part for the weights, and a part that grows"),
           section=s2)
    ep.add(f"Every time the model writes a token, that token flows through every weight matrix once. From episode "
           f"zero, that costs two FLOPs per weight, one multiply and one add. So for Sam's model, the weight part "
           f"is about {MM_G:.1f} GFLOPs, for every token, whether it is the first one or the hundred thousandth.",
           Still(lambda: V.slide_equation(
               rf"\mathrm{{FLOPs}}_{{weights}} = 2 \times {_b(N)}\,\mathrm{{B}} \approx {MM_G:.1f}\ "
               r"\mathrm{GFLOPs}", "The same for every token: one multiply and one add per weight.", size=38)))
    ep.add("But attention adds a second term that grows. A token at position t compares its query with t keys, "
           "then mixes t values weighted by those scores. Both steps cost two FLOPs per number in the head, in "
           "every head of every layer.",
           Still(lambda: V.slide_equation(
               r"\mathrm{FLOPs}_{attn}(t) = L\cdot H\cdot(\,2\,t\,hd\;[q\cdot k\;\mathrm{scores}] + "
               r"2\,t\,hd\;[\mathrm{mix\;values}]\,) = 4\,L\,H\,hd\,t",
               "Scores against t keys, then a weighted mix of t values, in every head of every layer.", size=30)))
    ep.add(f"Put in Sam's numbers: four, times {L} layers, times {NH} heads, times {HD}. That is about "
           f"{A1 / 1000:.0f} thousand FLOPs for every earlier token the new token looks back at. Small for one "
           "position, but it is multiplied by t.",
           Still(lambda: V.slide_equation(
               rf"4 \cdot {L} \cdot {NH} \cdot {HD} \cdot t = {_tex_n(A1)}\,t\ \ \mathrm{{FLOPs}}",
               "Per token written, for every position of context it looks back over.", size=40)))
    ep.add(f"Now watch a token move deeper into the conversation. The blue part, the weights, never changes. The "
           f"orange attention slice starts at nothing and grows in a straight line. Around position "
           f"{FLOP_CROSS / 1000:.0f} thousand it matches the weights, and by the end of a full-length chat it is "
           f"more than {int(ATT_LONG_G / MM_G)} times bigger.", Anim(anim_flops, fps=15))
    ep.add("Here is the guide's version of the same picture. The flat blue line is the weight matrix multiplies. The orange "
           "line is attention, and the dashed line is the total cost of writing one token at that position.",
           FigureView(f_flops))
    ep.add(f"The dotted line marks where attention overtakes the weights, at about {FLOP_CROSS / 1000:.0f} "
           "thousand tokens. Past that point, a token spends more of its arithmetic looking back than passing "
           "through the model's own weights.", FigureView(f_flops, spot=(0.25, 0.22, 0.47, 0.75)))
    ep.add("The rule to remember: twice the context, twice the attention work per token. The tests check exactly "
           "that. Episodes four, seven, eight and nine all go after this growing slice.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_attention_flops_grow_linearly_with_context`: doubling the context multiplies the attention "
               f"FLOPs per token by {DOUBLES:.0f}.",
               "**Twice the context, twice the attention work per token.**"])))

    # ---- 2.3
    s3 = "2.3  Budget 3: the KV cache"
    ep.add("Part three. Budget three, the KV cache.",
           sec("Part 3", "Budget 3: the KV cache", "Bytes stored per token, paid per conversation"), section=s3)
    ep.add("When a token is processed, its key and value vectors are saved, so later tokens can attend to it "
           "without recomputing them. That saved pile is the KV cache. Picture a notebook where every token writes "
           "one line, and nothing is erased until the conversation ends.",
           Still(lambda: V.slide_callout("analogy", "Picture it", [
               "The KV cache is a **notebook**: every token of the conversation writes **one line**.",
               "Nothing is erased until the conversation ends, and every conversation has its own notebook."])))
    ep.add(f"How big is one line? Multiply it out factor by factor: two, because we store a key and a value, then "
           f"{L} layers, {NKV} KV heads, and {HD} numbers per head. Finally, two bytes per number, in BF16.",
           FigureView(f_chain, cam=(0.0, 0.0, 0.75, 1.0)))
    ep.add(f"The product is {PER_TOK:,.0f} bytes, exactly {PER_TOK_KIB:.0f} KiB, for every single token. Notice "
           f"that only the {NKV} KV heads count here, not the {NH} query heads. That detail will matter a lot in a "
           "moment.", FigureView(f_chain, cam=(0.435, 0.0, 1.0, 1.0), spot=(0.785, 0.0, 1.0, 0.72)))
    ep.add(f"Now take a full-length conversation of {LONG:,} tokens. The cache is {LONG:,} times {PER_TOK:,.0f} bytes, which is {CHAT_GB:.2f} "
           f"gigabytes. That is more than the {W_GB:.1f} gigabytes of weights, for a single user.",
           Still(lambda: V.slide_equation(
               rf"{_tex_n(LONG)} \times {_tex_n(PER_TOK)}\ \mathrm{{B}} = {CHAT_GB:.2f}\ \mathrm{{GB}}\ >\ "
               rf"{W_GB:.1f}\ \mathrm{{GB\ of\ weights}}",
               "One full-length conversation, one user.", size=38)))
    ep.add("Let us watch it grow. Each new token adds one more line to the cache. The green line climbs steadily "
           f"toward the blue line, the weights of the entire model. At about {int(CROSS_TOK // 1000)} thousand "
           "tokens, one conversation's cache becomes bigger than the model itself.", Anim(anim_race, fps=15))
    ep.add(f"Here it is in the guide. A straight line, because every token costs the same {PER_TOK_KIB:.0f} KiB. "
           "The shaded area is memory that belongs to one person's chat, and nobody else's.", FigureView(f_curve))
    ep.add(f"And there is the crossing point, just past {int(CROSS_TOK // 1000)} thousand tokens. Beyond it, a "
           "single conversation needs more memory than the eight billion parameter model that serves it.",
           FigureView(f_curve, spot=(0.82, 0.08, 0.97, 0.30)))
    ep.add(f"The tests pin both numbers down. Every token costs {PER_TOK_KIB:.0f} KiB, and one long conversation "
           f"costs about {CHAT_GB:.0f} gigabytes.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_kv_cache_is_128_kib_per_token_and_17_gb_per_long_conversation`.",
               f"{PER_TOK_KIB:.0f} KiB per token; {CHAT_GB:.2f} GB for one {LONG:,}-token conversation."])))

    # ---- 2.4
    s4 = "2.4  Sam's GPU: how many long conversations fit?"
    ep.add("Part four. Sam's GPU. How many long conversations fit?",
           sec("Part 4", "Sam's GPU: how many long conversations fit?", "Weights first, then one cache per chat"),
           section=s4)
    ep.add(f"Sam has {GPU_GB:.0f} gigabytes. The weights take {W_GB:.1f}, leaving {FREE_GB:.1f} gigabytes for "
           f"caches. Each full-length conversation needs its own {CHAT_GB:.1f} gigabytes. So we divide, and round "
           "down, because half a conversation is no use to anyone.",
           Still(lambda: V.slide_equation(
               rf"\left\lfloor \frac{{{GPU_GB:.0f} - {W_GB:.1f}}}{{{CHAT_GB:.1f}}} \right\rfloor = "
               rf"\left\lfloor {FREE_GB / CHAT_GB:.2f} \right\rfloor = {N_FIT}",
               "`conversations_that_fit` divides the free memory by one chat's cache and rounds down.", size=40)))
    ep.add(f"Let us pack the GPU. First the weights, in blue. Then one conversation, two, three. The fourth does "
           f"not fit: only {LEFT_GB:.0f} gigabytes are left, and it needs {CHAT_GB:.0f}. So Sam can serve just "
           f"{N_FIT} long conversations at once.", Anim(anim_gpu, fps=15))
    ep.add(f"Here is the guide's figure. The second row is Sam's model exactly as it ships: blue weights, "
           f"{FITS['GQA']} green conversations, and some space left over.",
           FigureView(f_gpu, spot=(0.0, 0.305, 1.0, 0.445)))
    ep.add(f"Now the twist. The top row is the same model with classic multi head attention: {NH} KV heads "
           f"instead of {NKV}. The cache is {LAYOUTS['MHA'] / PER_TOK:.0f} times larger, about "
           f"{CHATS_GB['MHA']:.0f} gigabytes per chat. Not even one long conversation fits.",
           FigureView(f_gpu, spot=(0.0, 0.12, 1.0, 0.255)))
    ep.add(f"The third row stores a small compressed latent instead of full keys and values. That is MLA, from "
           f"episode six, and it fits {FITS['MLA']} conversations.",
           FigureView(f_gpu, spot=(0.0, 0.49, 1.0, 0.63)))
    ep.add(f"And the bottom row keeps just one KV head. That is MQA. Each chat needs only about "
           f"{CHATS_GB['MQA']:.0f} gigabytes, and {FITS['MQA']} of them fit.",
           FigureView(f_gpu, spot=(0.0, 0.675, 1.0, 0.81)))
    ep.add(f"Same weights, same GPU. {FITS['MHA']}, {FITS['GQA']}, {FITS['MLA']} or {FITS['MQA']} conversations, "
           "depending only on how keys and values are stored. That is why episodes five and six are all about the "
           "KV cache.", FigureView(f_gpu))
    ep.add(f"The tests check this too. MHA fits {FITS['MHA']}, GQA fits {FITS['GQA']}, and MQA fits "
           f"{FITS['MQA']} conversations, while MLA fits {FITS['MLA']}.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               f"`test_sams_gpu_fits_0_then_3_then_29_conversations`: MHA {FITS['MHA']}, GQA {FITS['GQA']}, "
               f"MQA {FITS['MQA']}.",
               f"`test_mla_on_sams_model_fits_13_conversations` (Episode 6): {FITS['MLA']}."])))

    # ---- 2.5
    s5 = "2.5  Which swap cuts which budget"
    ep.add("Part five. Which swap cuts which budget. This is the map for the rest of the course.",
           sec("Part 5", "Which swap cuts which budget", "And what each swap costs"), section=s5)
    hdr = ["episode", "swap", "budget it cuts", "what it costs"]
    rows_a = [["3", "RoPE, RMSNorm, SwiGLU, no biases", "a bit of everything", "nothing: pure upgrades"],
              ["4", "FlashAttention", "compute time (memory traffic)", "nothing: same math"],
              ["5", "GQA / MQA", "KV cache", "some quality for MQA"],
              ["6", "MLA", "KV cache", "extra matmuls, a trick for RoPE"],
              ["7", "sliding windows, chunks", "KV cache + attention compute", "far tokens become invisible"]]
    rows_b = [["8", "linear attention, DeltaNet, Mamba", "KV cache + attention compute", "old details blur"],
              ["9", "sparse attention", "attention compute (+ cache in V4)", "a selector must pick well"],
              ["10-11", "mixture of experts", "compute per token", "more weight memory"],
              ["12", "mHC, attention residuals", "quality per FLOP", "a little extra compute"],
              ["13", "Engram", "compute (moves knowledge to cheap memory)", "big lookup tables"],
              ["13", "MTP, diffusion", "passes per reply", "drafts can be wrong"]]
    tab = lambda rows, hl: Still(lambda: V.slide_table(hdr, rows, widths=[0.9, 2.5, 2.4, 2.2],  # noqa: E731
                                                       highlight=hl, size=23))
    ep.add("Episode three's upgrades, RoPE, RMSNorm, SwiGLU and dropping biases, help a bit of everything and "
           "cost nothing. FlashAttention, in episode four, does the very same math with less memory traffic, so "
           "it costs nothing either.", tab(rows_a, 0))
    ep.add("Episodes five and six go after the KV cache. GQA and MQA share keys and values between heads, and "
           "MQA gives up some quality. MLA compresses them, at the price of extra matrix multiplies and a trick "
           "for RoPE.", tab(rows_a, 2))
    ep.add("Episode seven's sliding windows and chunks cut both the cache and attention compute. The price is "
           "that far away tokens become invisible.", tab(rows_a, 4))
    ep.add("Episode eight's linear attention, DeltaNet and Mamba cut the same two budgets, but old details blur. "
           "Sparse attention, in episode nine, cuts attention compute, but a selector must pick the right tokens.",
           tab(rows_b, 0))
    ep.add("Mixture of experts, in episodes ten and eleven, cuts compute per token, and pays for it with more "
           "weight memory. Episode twelve buys more quality per FLOP for a little extra compute.", tab(rows_b, 2))
    ep.add("Finally, episode thirteen moves knowledge into big lookup tables. It also writes several tokens per "
           "pass, with drafts that can be wrong.", tab(rows_b, 5))
    ep.add("Notice the last column. Apart from a few pure upgrades, every swap pays for its savings somewhere. "
           "Every episode from here on is one row of this table.",
           Still(lambda: V.slide_statement("Every swap cuts one budget **and pays somewhere else**",
                                           "Each later episode is one row of this table.")))

    # ---- recap
    ep.add(f"Let us recap. Weight memory is parameters times two bytes: {W_GB:.1f} gigabytes for Sam's model, paid "
           f"once, mostly in the MLP layers. Compute per token is two FLOPs per weight, plus an attention term that "
           f"grows with position. The KV cache is {PER_TOK_KIB:.0f} KiB per token and passes the whole model at "
           f"about {int(CROSS_TOK // 1000)} thousand tokens. And Sam's {GPU_GB:.0f} gigabyte GPU holds only "
           f"{N_FIT} long conversations.",
           Still(lambda: V.slide_callout("recap", "Recap", [
               f"**Weight memory** = parameters × 2 bytes = **{W_GB:.1f} GB**, paid once; the MLP holds "
               f"{MLP_SHARE:.0%}.",
               f"**Compute per token** ≈ 2 FLOPs per weight ({MM_G:.1f} GFLOPs) + attention that grows with "
               "position.",
               f"**KV cache** = {PER_TOK_KIB:.0f} KiB per token: one chat passes the weights at "
               f"≈ {int(CROSS_TOK // 1000)}k tokens.",
               f"Sam's {GPU_GB:.0f} GB GPU: **{N_FIT} long conversations**. MHA {FITS['MHA']}, MLA {FITS['MLA']}, "
               f"MQA {FITS['MQA']}."], size=25)),
           section="Recap")
    ep.add("In the next episode we start upgrading. Episode three swaps in better parts for the block: positions, "
           "norms and the MLP. See you there.",
           Still(lambda: V.card_section("Next: Episode 3", "Better parts: positions, norms, MLP",
                                        "RoPE, RMSNorm, SwiGLU and no biases"), full=True))
    return ep
