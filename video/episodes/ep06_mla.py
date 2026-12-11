"""Episode 6 · Compressing keys and values: MLA (guide Chapter 6).

Multi-head Latent Attention: store one small latent per token, rebuild every head's keys and values from it,
fold the rebuild into the query (absorption), carry position in a separate small RoPE key, and count the cache.
Every number comes from llm_arch.mla / llm_arch.budgets or is quoted from the chapter text.
"""
from __future__ import annotations

import matplotlib.patches as mpatches
import numpy as np

from guide import ch_attention
from guide.draw import COL, tint
from llm_arch import budgets
from llm_arch.mla import (gqa_values_per_token_per_layer, init_mla, mla_attention_absorbed, mla_attention_naive,
                          mla_values_per_token_per_layer)
from llm_arch.positions import apply_rope
from tutor import visuals as V
from tutor.episode import Anim, Episode, FigureView, Still
from tutor.recorder import record

KEY, ORDER, CHAPTER = "06", 6, ch_attention.mla_chapter
WORDS = (1350, 2000)

INK, MUTED, NAVY, GOLD = V.INK, V.MUTED, V.NAVY, V.GOLD

# ------------------------------------------------------------------ numbers (code + chapter text)
LATENT, ROPE = 512, 64              # DeepSeek V3 latent and shared rope key (chapter text)
HEAD_DIM = 128                      # per-head key size used in Figure 6.2's cost labels
V3_LAYERS = 61                      # DeepSeek V3 layer count (chapter text)
LLAMA = budgets.LLAMA_3_1_8B
MLA_VALUES = mla_values_per_token_per_layer(LATENT, ROPE)                         # 576
GQA_VALUES = gqa_values_per_token_per_layer(LLAMA.n_kv_heads, LLAMA.head_dim)     # 2048
GQA_BYTES = budgets.kv_cache_bytes_per_token(LLAMA.n_layers, LLAMA.n_kv_heads, LLAMA.head_dim)
GQA_KIB = GQA_BYTES / 1024                                                        # 128
V3_KIB = V3_LAYERS * MLA_VALUES * budgets.BF16 / 1024                             # ~69
SAM_MLA_BYTES = LLAMA.n_layers * MLA_VALUES * budgets.BF16                        # as in test_06_mla
SAM_MLA_KIB = SAM_MLA_BYTES / 1024                                                # 36
WEIGHT_BYTES = budgets.weight_memory_bytes(budgets.dense_param_breakdown(LLAMA)["total"])
FIT_GQA = budgets.conversations_that_fit(WEIGHT_BYTES, GQA_BYTES)                 # 3
FIT_MLA = budgets.conversations_that_fit(WEIGHT_BYTES, SAM_MLA_BYTES)             # 13
CHAT_GB_GQA = budgets.kv_cache_bytes(GQA_BYTES, budgets.LONG_CONTEXT) / 1e9
CHAT_GB_MLA = budgets.kv_cache_bytes(SAM_MLA_BYTES, budgets.LONG_CONTEXT) / 1e9
GPU_GB = budgets.H100_BYTES / 1e9
PER_LAYER_RATIO = GQA_VALUES / MLA_VALUES

# work for one head, one decode step, per past token (multiplies)
REBUILD_PER_TOKEN = LATENT * HEAD_DIM + HEAD_DIM      # rebuild the key, then a 128-number dot product
FOLD_ONCE = HEAD_DIM * LATENT                         # fold W_uk into the query once
ABSORBED_PER_TOKEN = LATENT                           # dot the 512-number latent query with each latent
WORK_RATIO = REBUILD_PER_TOKEN / ABSORBED_PER_TOKEN

# the chapter's toy model (same weights and inputs as Figure 6.2)
_W = init_mla()
_XS = np.random.default_rng(0).normal(size=(10, 32))
MAX_DIFF = float(np.abs(mla_attention_naive(_XS, _W) - mla_attention_absorbed(_XS, _W)).max())
TOY_LATENT, TOY_HEAD = _W.W_dkv.shape[1], _W.W_uk.shape[2]
_C = _XS @ _W.W_dkv
_Q = _XS @ _W.W_q[0]
QI, SI = 9, 3                                          # query of token 10 against the latent of token 4
SCORE_REBUILD = float(_Q[QI] @ (_C[SI] @ _W.W_uk[0]))
SCORE_FOLDED = float((_Q[QI] @ _W.W_uk[0].T) @ _C[SI])
_POS = np.arange(len(_XS))
ROPE_TRUE = float((apply_rope(_Q, _POS) @ apply_rope(_C @ _W.W_uk[0], _POS).T)[QI, SI])
ROPE_FOLDED = float(((apply_rope(_Q, _POS) @ _W.W_uk[0].T) @ _C.T)[QI, SI])


def _clip(v):
    return float(min(max(v, 0.0), 1.0))


def _num(x: float, nd: int) -> str:
    """A signed number written the way it should be spoken."""
    return f"minus {abs(x):.{nd}f}" if x < 0 else f"{x:.{nd}f}"


def _sci_words(x: float) -> str:
    """1e-15 -> 'ten to the minus fifteen' (order of magnitude only)."""
    words = {10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen", 16: "sixteen"}
    e = -int(np.floor(np.log10(x))) if x > 0 else 16
    return f"ten to the minus {words.get(e, str(e))}"


# ------------------------------------------------------------------ animations
def _cells_col(ax, x, y_top, n, h, w, fc, ec, alpha=1.0):
    for i in range(n):
        ax.add_patch(mpatches.Rectangle((x, y_top - (i + 1) * h), w, h * 0.86, fc=fc, ec=ec, lw=1.0, alpha=alpha))


def anim_compress(s: V.Slide, p: float):
    """A token squeezes into the green latent + rope key (cached); per-head K and V unfold, then are dropped."""
    ax = s.canvas(0.3, 0.3, 17.2, 8.3, (0, 17.2), (0, 8.3))
    green, purple, blue = COL["kv"], COL["attn"], COL["resid"]
    # token vector
    ax.text(1.0, 7.75, "token x", ha="center", fontsize=24, fontweight="bold", color=blue)
    ax.text(1.0, 7.3, "d numbers", ha="center", fontsize=17, color=MUTED)
    _cells_col(ax, 0.6, 7.0, 24, 0.27, 0.8, tint(blue, 0.6), blue)
    # squeeze funnels
    q = _clip(p / 0.28)
    x0, x1 = 1.5, 4.0
    xe = x0 + (x1 - x0) * q
    lat_top, lat_bot, rope_top, rope_bot = 6.4, 3.2, 2.2, 1.6
    lerp = lambda a, b: a + (b - a) * q  # noqa: E731
    if q > 0:
        ax.add_patch(mpatches.Polygon([(x0, 7.0), (xe, lerp(7.0, lat_top)), (xe, lerp(2.6, lat_bot)), (x0, 2.6)],
                                      fc=tint(green, 0.7), ec="none", alpha=0.55))
        ax.add_patch(mpatches.Polygon([(x0, 2.4), (xe, lerp(2.4, rope_top)), (xe, lerp(0.52, rope_bot)), (x0, 0.52)],
                                      fc=tint(green, 0.7), ec="none", alpha=0.55))
    a = _clip((p - 0.2) / 0.1)
    if a > 0:
        _cells_col(ax, 4.0, lat_top, 16, (lat_top - lat_bot) / 16, 1.6, green, "white", alpha=a)
        _cells_col(ax, 4.0, rope_top, 2, (rope_top - rope_bot) / 2, 1.6, green, "white", alpha=a)
        ax.text(4.8, lat_bot - 0.4, f"latent c: {LATENT}", ha="center", fontsize=19, fontweight="bold", color=green,
                alpha=a)
        ax.text(4.8, rope_bot - 0.4, f"rope key: {ROPE}", ha="center", fontsize=19, fontweight="bold",
                color=green, alpha=a)
        ax.text(4.8, rope_bot - 0.85, "shared by all heads", ha="center", fontsize=15, color=green, alpha=a)
    if p > 0.3:
        ax.add_patch(mpatches.FancyBboxPatch((3.5, 0.45), 2.6, 6.3, boxstyle="round,pad=0,rounding_size=0.15",
                                             fc="none", ec=green, lw=3, ls="--"))
        ax.text(4.8, 7.2, "CACHED", ha="center", fontsize=24, fontweight="bold", color=green)
        ax.text(4.8, 6.82, f"{LATENT} + {ROPE} = {MLA_VALUES}", ha="center", fontsize=16, color=green)
    # per-head expansion
    if p > 0.38:
        ax.annotate("", (7.0, 4.9), (6.05, 4.9), arrowprops=dict(arrowstyle="-|>", color=purple, lw=3,
                                                                mutation_scale=26))
        ax.text(11.9, 7.75, "rebuilt per head, only when attention runs", ha="center", fontsize=21,
                fontweight="bold", color=purple)
    fade = 1.0 - 0.65 * _clip((p - 0.86) / 0.08)
    heads = [("head 1", 7.3), ("head 2", 9.5), ("head 3", 11.7), ("head h", 14.9)]
    for j, (name, hx) in enumerate(heads):
        g = _clip((p - 0.4 - j * 0.1) / 0.14)
        if g <= 0:
            continue
        n = max(int(round(8 * g)), 1)
        ax.text(hx + 0.85, 7.05, name, ha="center", fontsize=19, color=INK, alpha=fade)
        _cells_col(ax, hx, 6.6, n, 0.36, 0.8, tint(purple, 0.35), purple, alpha=fade)
        _cells_col(ax, hx + 0.9, 6.6, n, 0.36, 0.8, tint(purple, 0.65), purple, alpha=fade)
        if g >= 1:
            ax.text(hx + 0.4, 3.25, "K", ha="center", fontsize=20, fontweight="bold", color=purple, alpha=fade)
            ax.text(hx + 1.3, 3.25, "V", ha="center", fontsize=20, fontweight="bold", color=purple, alpha=fade)
    if p > 0.72:
        ax.text(14.15, 5.2, "…", ha="center", fontsize=30, color=MUTED)
        ax.text(11.9, 2.5, f"K = c · W_uk[h],   V = c · W_uv[h]   ({HEAD_DIM} numbers each)", ha="center",
                fontsize=19, color=INK)
    if p > 0.88:
        ax.text(11.9, 1.55, "used for this step, then thrown away:", ha="center", fontsize=22, style="italic",
                color=INK)
        ax.text(11.9, 0.95, "never stored", ha="center", fontsize=26, fontweight="bold", color=COL["warn"])


def anim_regroup(s: V.Slide, p: float):
    """The same scores two ways: rebuild each key (left) or fold W_uk into the query once (right)."""
    ax = s.canvas(0.3, 0.3, 17.2, 8.3, (0, 17.2), (0, 8.3))
    n_tok = 8
    kf = _clip(p / 0.85) * n_tok
    k = min(int(kf), n_tok)
    active = k if k < n_tok else None
    ax.plot([8.6, 8.6], [0.3, 8.0], color="#d9dde5", lw=2)
    panels = [(0.3, "q · (c · W_uk)ᵀ", "rebuild every key, then score", COL["warn"], False),
              (8.9, "(q · W_ukᵀ) · c", "fold into the query once, then score", COL["out"], True)]
    for x0, head, sub, col, absorbed in panels:
        ax.text(x0, 7.75, head, fontsize=28, fontweight="bold", color=col, va="center")
        ax.text(x0, 7.15, sub, fontsize=19, color=MUTED, va="center")
        if absorbed:
            ax.add_patch(mpatches.FancyBboxPatch((x0, 5.75), 7.6, 0.75, boxstyle="round,pad=0,rounding_size=0.1",
                                                 fc=tint(COL["attn"], 0.6), ec=COL["attn"], lw=2))
            ax.text(x0 + 3.8, 6.12, f"latent query  q · W_ukᵀ  ({LATENT} numbers), made once", ha="center",
                    va="center", fontsize=17, fontweight="bold", color=INK)
        for i in range(n_tok):
            cx = x0 + 0.1 + i * 0.95
            on = i == active
            ax.add_patch(mpatches.FancyBboxPatch((cx, 2.95), 0.8, 1.0, boxstyle="round,pad=0,rounding_size=0.08",
                                                 fc=tint(COL["kv"], 0.45), ec=GOLD if on else COL["kv"],
                                                 lw=3.5 if on else 1.2))
            ax.text(cx + 0.4, 3.45, f"c{i + 1}", ha="center", va="center", fontsize=16, color=INK)
            if i < k:
                if not absorbed:
                    ax.add_patch(mpatches.FancyBboxPatch((cx, 4.15), 0.8, 1.1,
                                                         boxstyle="round,pad=0,rounding_size=0.08",
                                                         fc=tint(COL["attn"], 0.45), ec=COL["attn"], lw=1.2))
                    ax.text(cx + 0.4, 4.7, f"k{i + 1}", ha="center", va="center", fontsize=16, color=INK)
                    ax.add_patch(mpatches.Circle((cx + 0.4, 5.6), 0.2, fc=COL["compute"], ec="none"))
                else:
                    ax.add_patch(mpatches.Circle((cx + 0.4, 4.6), 0.2, fc=COL["compute"], ec="none"))
        ax.text(x0, 2.45, "cached latents", fontsize=17, color=MUTED, va="center")
        work = FOLD_ONCE + k * ABSORBED_PER_TOKEN if absorbed else k * REBUILD_PER_TOKEN
        ax.text(x0, 1.6, f"{work:,}", fontsize=38, fontweight="bold", color=col, va="center")
        ax.text(x0, 0.85, "multiplies so far, one head", fontsize=17, color=MUTED, va="center")
        per = ABSORBED_PER_TOKEN if absorbed else REBUILD_PER_TOKEN
        ax.text(x0 + 4.4, 1.6, f"+{per:,}\nper past token", fontsize=19, color=INK, va="center", linespacing=1.3)
    ax.text(8.6, 0.2, f"tokens scored: {k} of {n_tok}   (orange dots are the same scores on both sides)",
            ha="center", fontsize=18, color=MUTED, va="center")


def anim_cache_bars(s: V.Slide, p: float):
    """Per-layer numbers (2,048 vs 576) morph into whole-model KiB per token (128 vs 69, then Sam's MLA 36)."""
    st1 = _clip(p / 0.3)
    st2 = _clip((p - 0.6) / 0.16)      # the morph starts as the narration says "multiply by the layers"
    third = _clip((p - 0.88) / 0.08)
    stage2 = p >= 0.6
    title = "KV cache per token, whole model" if stage2 else "numbers stored per token, per layer"
    s.text(0.6, 0.75, title, size=30, style="bold", color=NAVY)
    ax = V.style_axes(s.axes(1.0, 1.4, 10.2, 6.2), 18)
    h1 = [1.0, MLA_VALUES / GQA_VALUES]
    h2 = [1.0, V3_KIB / GQA_KIB]
    heights = [(h1[i] + (h2[i] - h1[i]) * st2) * st1 for i in range(2)] + [SAM_MLA_KIB / GQA_KIB * third]
    ax.bar([0, 1, 2], heights, color=[COL["kv"], COL["out"], tint(COL["out"], 0.35)], width=0.62)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(0, 1.2)
    ax.set_yticks([])
    if stage2:
        names = ["Llama 3.1 8B\n32 layers", "DeepSeek V3\n61 layers", "Sam's model\nwith MLA" if third > 0 else ""]
        labels = [f"{GQA_KIB:.0f} KiB", f"{V3_KIB:.0f} KiB", f"{SAM_MLA_KIB:.0f} KiB"] if st2 >= 1 else ["", "", ""]
    else:
        names = ["Llama 3.1 8B\nGQA", "DeepSeek V3\nMLA", ""]
        labels = [f"{int(GQA_VALUES * st1):,}", f"{int(MLA_VALUES * st1):,}", ""]
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(names, fontsize=18)
    for i, (h, lab) in enumerate(zip(heights, labels)):
        if lab and (i < 2 or third > 0.5):
            ax.text(i, h + 0.03, lab, ha="center", va="bottom", fontsize=22, fontweight="bold", color=INK)
    x = 11.9
    s.text(x, 2.0, "per layer", size=22, style="bold", color=MUTED)
    s.text(x, 2.7, f"GQA: 2 × {LLAMA.n_kv_heads} × {LLAMA.head_dim} = {GQA_VALUES:,}", size=22, color=INK)
    s.text(x, 3.35, f"MLA: {LATENT} + {ROPE} = {MLA_VALUES}", size=22, color=INK)
    s.text(x, 4.0, f"≈ {PER_LAYER_RATIO:.1f}× fewer numbers", size=22, style="bold", color=COL["out"])
    if stage2:
        s.text(x, 5.0, "whole model, 2 bytes each", size=22, style="bold", color=MUTED)
        s.text(x, 5.65, f"× {LLAMA.n_layers} layers → {GQA_KIB:.0f} KiB", size=22, color=INK)
        s.text(x, 6.3, f"× {V3_LAYERS} layers → {V3_KIB:.0f} KiB", size=22, color=INK)
    if third > 0.5:
        s.text(x, 7.1, f"Sam's {LLAMA.n_layers} layers with MLA", size=22, color=INK)
        s.text(x, 7.75, f"→ {SAM_MLA_KIB:.0f} KiB per token", size=24, style="bold", color=COL["out"])


# ------------------------------------------------------------------ the episode
AGENDA = ["The big picture: store one small latent per token",
          "Step by step: compress, expand, carry position, score",
          "The absorption trick: never rebuild the keys",
          "The wrinkle: RoPE breaks the trick",
          "The numbers: what MLA would buy Sam"]

SPEECH = [(r"\bMLA\b", "M L A"), (r"\bGQA\b", "G Q A"), (r"\bMQA\b", "M Q A"), (r"\bMHA\b", "M H A"),
          (r"\bDeepSeek\b", "Deep Seek"), (r"\bV3\b", "V three"), (r"\bV2\b", "V two"), (r"\bK2\b", "K two"),
          (r"\bK3\b", "K three"), (r"\bGLM\b", "G L M"), (r"\bW_uk\b", "the up-key matrix"),
          (r"\bKimi\b", "Kee-mee"), (r"\bGPU\b", "G P U")]


def build() -> Episode:
    doc = record(CHAPTER)
    f_mla, f_abs, f_num = (doc.figure_by_tag(t) for t in ("6.1", "6.2", "6.3"))
    ep = Episode("6", "Compressing keys and values: MLA", speech=SPEECH)
    card = lambda active=None: Still(lambda: V.card_episode(  # noqa: E731
        "6", "Compressing keys and values: MLA", "Keep every head's own keys and values, but store them squeezed",
        AGENDA, active), full=True)
    sec = lambda k, t, line: Still(lambda: V.card_section(k, t, line), full=True)  # noqa: E731
    steps = ["**Compress.** Each token's vector is projected down to a latent *c* (512 numbers in DeepSeek V3). "
             "This is what goes in the cache.",
             "**Expand per head.** When attention runs, head *h* rebuilds its key K_h = c·W_uk[h] and value "
             "V_h = c·W_uv[h]. Every head gets its own keys and values, unlike MQA.",
             "**Carry position separately.** A small rotated key k_rope (64 numbers, shared by all heads) is also "
             "cached (why: Part 3).",
             "**Score** = content part + position part, then softmax and mix the values as usual."]
    facts = [f"On Sam's GPU an MLA version of his model would need **{SAM_MLA_KIB:.0f} KiB** per token and fit "
             f"**{FIT_MLA}** long conversations instead of {FIT_GQA}.",
             "Unlike MQA it doesn't cost quality: DeepSeek reports MLA even beat plain MHA.",
             "The 512-number latent now also appears in Kimi K2/K3, GLM 5 and Mistral Large 4."]

    # ---- opening
    ep.add("Welcome to episode six: compressing keys and values. This episode is about Multi-head Latent "
           "Attention, or MLA, which DeepSeek introduced in 2024. Last time we saved memory by letting heads "
           "share their keys and values. DeepSeek asked a sharper question: what if every head keeps its own keys "
           "and values, but we store them compressed?", card())
    ep.add("Here is the plan. First, the big picture: one small latent per token, instead of full keys and values "
           "for every head. Then the four steps of MLA, one at a time.", card(0))
    ep.add("Then the clever part, the absorption trick, which means the keys never actually get rebuilt. Then the "
           "wrinkle: RoPE breaks that trick, and we see the fix. And finally, the numbers on Sam's GPU.",
           card(2))
    ep.add("A quick look back first. In episode five, grouped query attention let groups of query heads share one "
           f"key and value head. That cut Sam's cache to {GQA_KIB:.0f} KiB per token, so {FIT_GQA} long "
           f"conversations fit on his {GPU_GB:.0f} gigabyte GPU. But sharing costs quality. And from episode three, "
           "remember RoPE: it rotates every query and key by an angle that depends on its position.",
           Still(lambda: V.slide_callout("recap", "Where we left off", [
               f"**Episode 5:** GQA shares key/value heads. Sam's cache: **{GQA_KIB:.0f} KiB** per token, "
               f"**{FIT_GQA}** long chats on {GPU_GB:.0f} GB. Sharing costs some quality.",
               "**Episode 3:** RoPE rotates each query and key by an angle set by its position."])))
    ep.add("Here is MLA on one page. A token comes in on the left. It is projected down into two small green boxes, "
           "and only those two green boxes are stored in the cache. Everything purple is rebuilt when it is "
           "needed, and then thrown away.", FigureView(f_mla))
    ep.add("The top green box is the latent, called c. It is the token's vector times one down-projection matrix. "
           f"In DeepSeek V3 it holds {LATENT} numbers, and it carries all of the content that the keys and values "
           "will need.", FigureView(f_mla, spot=(0.14, 0.02, 0.35, 0.33)))
    ep.add(f"The bottom green box is a small position key: {ROPE} numbers, rotated by RoPE. A single copy is shared "
           "by every head. We will see in part three why it has to live on its own.",
           FigureView(f_mla, spot=(0.14, 0.73, 0.35, 1.0)))
    ep.add("Now the purple boxes. Each head rebuilds its own key, by multiplying the latent with its up-key matrix, "
           "and its own value, with an up-value matrix. So every head still has its own keys and values, unlike "
           "multi query attention. They are just never stored.", FigureView(f_mla, spot=(0.40, 0.0, 0.62, 0.41)))
    ep.add("Finally, the score. It is the usual query times key, plus a small position part: a rotated query "
           "times the shared rope key. Then softmax, and mix the values, exactly as in every episode so far.",
           FigureView(f_mla, spot=(0.40, 0.40, 1.0, 0.94)))
    ep.add("A good way to picture it is a zip file. Instead of keeping every head's full copy, we keep one small "
           "compressed file per token, and each head unzips its own view when it reads. The real question is how "
           "to make the unzipping cheap. That is the rest of this episode.",
           Still(lambda: V.slide_callout("analogy", "Picture it", [
               "Keep **one small compressed file** per token, not every head's full copy.",
               "Each head **unzips its own view** when it reads. The trick is making the unzip cheap."])))

    # ---- 6.1
    ep.add("Part one. MLA, step by step.",
           sec("Part 1", "MLA, step by step", "Compress, expand per head, carry position, score"),
           section="6.1  Step by step")
    ep.add(f"Watch one token go through it. Its vector is squeezed into the green latent, {LATENT} numbers, plus "
           f"the small {ROPE} number rope key. Those two go into the cache, and that is all the cache ever holds. "
           "Later, when attention runs, each head unfolds its own key and value from the latent, uses them, and "
           "lets them go.", Anim(anim_compress, fps=15))
    ep.add("Step one: compress. Each token's vector is projected down to the latent c, and this is what goes in "
           "the cache. Think of it as a short summary of the token, small enough to keep for every token of a "
           "very long conversation.", Still(lambda: V.slide_list("MLA in four steps", steps, "steps", active=0)))
    ep.add("Step two: expand per head. When attention runs, head h rebuilds its key as the latent times its "
           "up-key matrix, and its value as the latent times its up-value matrix. That is the big difference from "
           "multi query attention, where every head has to read the same single key.",
           Still(lambda: V.slide_list("MLA in four steps", steps, "steps", active=1)))
    ep.add(f"Step three: carry position separately. A small rotated key of {ROPE} numbers, shared by all heads, is "
           "cached next to the latent. It records where the token sits. Why it must be separate is the whole story "
           "of part three.", Still(lambda: V.slide_list("MLA in four steps", steps, "steps", active=2)))
    ep.add("Step four: score. The score is a content part plus a position part, then softmax and a weighted mix of "
           "the values. From the outside, MLA behaves just like ordinary attention.",
           Still(lambda: V.slide_list("MLA in four steps", steps, "steps", active=3)))

    # ---- 6.2
    ep.add("Part two: the absorption trick. We never rebuild the keys.",
           sec("Part 2", "The absorption trick: never rebuild the keys", "Regroup the multiplication"),
           section="6.2  The absorption trick: never rebuild the keys")
    ep.add("But wait. If the cache only holds latents, then at every decode step each head must rebuild the key "
           "of every past token. In a long conversation that is a mountain of work, repeated for every new token. "
           "It looks like we swapped memory for compute work.",
           FigureView(f_abs, cam=(0.0, 0.0, 0.52, 1.0), spot=(0.0, 0.0, 0.48, 0.47)))
    ep.add("The way out is a simple fact: matrix products can be regrouped. The score of query q against token s "
           "is q dotted with the rebuilt key, and the rebuilt key is the latent times the up-key matrix. Group it "
           "the other way, and it is the query times the up-key matrix, flipped, dotted with the latent.",
           Still(lambda: V.slide_equation(r"q_h\cdot K_{h,s} = q_h\,(c_s W_{uk}[h])^{\top} = "
                                          r"(q_h\,W_{uk}[h]^{\top})\cdot c_s",
                                          "Same numbers, grouped differently: fold W_uk into the query.", size=38)))
    ep.add(f"Let us check it with the guide's small test model, which has a latent of {TOY_LATENT} numbers and "
           f"heads of {TOY_HEAD}. Take head one, the query of token ten, and the latent of token four. Rebuild the "
           f"key first, then dot: {_num(SCORE_REBUILD, 4)}. Fold the matrix into the query first, then dot with "
           f"the latent: {_num(SCORE_FOLDED, 4)}. The same number.",
           Still(lambda: V.slide_callout("numbers", "Check it with the toy model", [
               f"Latent of {TOY_LATENT}, heads of {TOY_HEAD}. Head 1, query of token 10, latent of token 4.",
               f"Rebuild first:  q · (c·W_uk)ᵀ = **{SCORE_REBUILD:.4f}**",
               f"Fold first:  (q·W_ukᵀ) · c = **{SCORE_FOLDED:.4f}**"])))
    ep.add(f"Now watch the work. On the left, for every past token, we rebuild its key: {LATENT} times {HEAD_DIM} "
           f"multiplies, then score it. On the right, we fold the matrix into the query once, then score each "
           f"latent directly, at {LATENT} multiplies a token. The right side pays once up front, then about "
           f"{WORK_RATIO:.0f} times less for every past token.", Anim(anim_regroup, fps=15))
    ep.add("Here is how the guide draws it. The bottom row is the absorbed version: fold the up-key "
           f"matrix into the query once. The query becomes a {LATENT} number latent query, and it is scored "
           "straight against the cached latents.",
           FigureView(f_abs, cam=(0.0, 0.0, 0.52, 1.0), spot=(0.0, 0.5, 0.51, 1.0)))
    ep.add(f"The costs, side by side. Naive: T times {LATENT} times {HEAD_DIM} for every step, growing with the "
           f"conversation. Absorbed: one {HEAD_DIM} by {LATENT} multiply. And the outputs match: the largest "
           f"difference is about {_sci_words(MAX_DIFF)}, which is just rounding.",
           FigureView(f_abs, cam=(0.69, 0.0, 1.0, 1.0)))
    ep.add("The values work the same way. Mix the latents with the attention weights first, then apply the "
           "up-value matrix once at the end. So the keys and values are never built. They exist only as a "
           "recipe.", Still(lambda: V.slide_statement(
               "Keys and values are **never materialised**",
               "Fold W_uk into the query; mix the latents first, then apply W_uv once.")))
    ep.add("And this is exact, not an approximation. A test runs both paths, rebuilding every key and value or "
           "absorbing, and they agree to within ten to the minus ten. A second test checks that the cache holds "
           "only the latent and one shared rope key.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_absorbed_mla_equals_rebuilding_every_key_and_value`: both paths agree to 1e-10.",
               "`test_cache_holds_only_the_latent_and_one_shared_rope_key`."])))

    # ---- 6.3
    ep.add("Part three. The wrinkle: RoPE breaks the trick.",
           sec("Part 3", "The wrinkle: RoPE breaks the trick", "and the fix, decoupled RoPE"),
           section="6.3  The wrinkle: RoPE breaks the trick")
    ep.add("RoPE rotates each key by a matrix R s, which depends on the key's position s. If we rotate the rebuilt "
           "keys, that rotation lands right in the middle of the product, between the query and the up-key "
           "matrix.", Still(lambda: V.slide_equation(r"q_h\cdot(R_s\,K_{h,s}) = q_h\,R_s\,W_{uk}[h]^{\top}\,"
                                                     r"c_s^{\top}",
                                                     "The rotation R_s sits between the query and W_uk.")))
    ep.add("And R s is different for every past token. Token one is turned a little, token one thousand a lot. So "
           "the query times R s times the up-key matrix is a different matrix for every token. There is no single "
           "fixed matrix left to fold into the query once.",
           Still(lambda: V.slide_statement("$R_s$ changes with every position, so there is **no single matrix** "
                                           "to fold in once", "The per-token rebuild would come back.")))
    ep.add("A test shows it with real numbers. In the toy model, rotate the rebuilt keys, and the true score for "
           f"our pair of tokens is {_num(ROPE_TRUE, 2)}. The folded shortcut gives {_num(ROPE_FOLDED, 2)}. They no "
           "longer agree.", Still(lambda: V.slide_callout("test", "Proved by the tests", [
               f"True score, RoPE on the rebuilt keys: **{ROPE_TRUE:.2f}**",
               f"Folded shortcut: **{ROPE_FOLDED:.2f}**",
               "`test_rope_on_the_rebuilt_keys_breaks_absorption`: rotating the rebuilt keys makes the folded "
               "version disagree with the true scores."])))
    ep.add("The fix is called decoupled RoPE: keep content and position apart. The latent carries the content with "
           "no rotation at all, so absorption still works on it. A separate small key, shared by every head, "
           "carries the rotation. And each head adds a small rotated query part to match it.",
           FigureView(f_mla, spot=(0.14, 0.61, 0.62, 1.0)))
    ep.add("So the score has two parts. The content part takes the fast absorbed path through the latent. The position part is so "
           f"small that computing it directly is cheap. We pay {ROPE} extra numbers per token to keep the trick "
           "alive.", Still(lambda: V.slide_equation(
               r"\mathrm{score} = (q_h\,W_{uk}[h]^{\top})\cdot c_s \;+\; q^{\mathrm{rope}}_h\cdot k^{\mathrm{rope}}_s",
               f"Content: absorbed, no rotation.  Position: {ROPE} numbers, rotated, shared by every head.",
               size=36)))

    # ---- 6.4
    ep.add("Part four. The numbers.", sec("Part 4", "The numbers", "Almost twice the layers, about half the cache"),
           section="6.4  The numbers")
    ep.add(f"Let us count. Llama 3.1 8B uses grouped query attention: {LLAMA.n_kv_heads} key heads and "
           f"{LLAMA.n_kv_heads} value heads of {LLAMA.head_dim} numbers, so {GQA_VALUES:,} numbers per token per "
           f"layer. DeepSeek V3 stores {LATENT} plus {ROPE}: {MLA_VALUES} numbers in total. Now multiply by the "
           f"layers, at two bytes for each number. Llama's {LLAMA.n_layers} layers give {GQA_KIB:.0f} KiB per token, and DeepSeek's "
           f"{V3_LAYERS} layers give only about {V3_KIB:.0f}.", Anim(anim_cache_bars, fps=15))
    ep.add(f"Here is the guide's figure. On the left, numbers per token per layer: {GQA_VALUES:,} against "
           f"{MLA_VALUES}, about {PER_LAYER_RATIO:.1f} times fewer.", FigureView(f_num, spot=(0.0, 0.0, 0.45, 1.0)))
    ep.add(f"On the right, the whole model. DeepSeek V3 has {V3_LAYERS} layers, almost twice as many as Llama, and "
           f"still stores only about {V3_KIB:.0f} KiB per token against {GQA_KIB:.0f}. A model with almost twice "
           "the layers stores about half as much per token.", FigureView(f_num, spot=(0.55, 0.0, 1.0, 1.0)))
    ep.add(f"What would it mean for Sam? An MLA version of his {LLAMA.n_layers} layer model would store "
           f"{LLAMA.n_layers} times {MLA_VALUES} numbers, at two bytes each: {SAM_MLA_KIB:.0f} KiB per token. A "
           f"full conversation then takes about {CHAT_GB_MLA:.1f} gigabytes instead of {CHAT_GB_GQA:.1f}. So "
           f"{FIT_MLA} long conversations fit on his GPU, instead of {FIT_GQA}.",
           Still(lambda: V.slide_table(["Sam's model", "cache per token", "per 131k-token chat", "chats on 80 GB"], [
               ["GQA (Llama 3.1)", f"{GQA_KIB:.0f} KiB", f"{CHAT_GB_GQA:.1f} GB", str(FIT_GQA)],
               ["MLA (512 + 64)", f"{SAM_MLA_KIB:.0f} KiB", f"{CHAT_GB_MLA:.1f} GB", str(FIT_MLA)]],
               widths=[1.6, 1.4, 1.6, 1.3], highlight=1, size=26)))
    ep.add("And unlike multi query attention, this saving does not seem to cost quality. DeepSeek reports that MLA "
           "even beat plain multi head attention. That is their published claim, and the guide reports it as such.",
           Still(lambda: V.slide_list("What it buys", facts, "bullets", active=1)))
    ep.add(f"The idea has spread. The same {LATENT} number latent now also appears in Kimi K2 and K3, GLM 5, and "
           "Mistral Large 4.", Still(lambda: V.slide_list("What it buys", facts, "bullets", active=2)))
    ep.add("The tests pin all of this down. One checks that DeepSeek V3's 61 layers of MLA still store less than "
           f"Llama's 32 layers of grouped query attention. Another checks that Sam's MLA model fits {FIT_MLA} "
           "long conversations. And one checks a small detail: the rope key needs an even number of dimensions, because "
           "RoPE rotates numbers in pairs.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_deepseek_v3_mla_stores_less_than_llama_gqa`",
               "`test_mla_on_sams_model_fits_13_conversations`",
               "`test_rope_dim_must_be_even`"])))

    # ---- recap
    ep.add(f"Let us recap. MLA stores one small latent per token, {LATENT} numbers, plus a {ROPE} number rope key, "
           "and rebuilds every head's keys and values from it. The absorption trick regroups the multiplication, "
           "so the keys are never actually rebuilt. RoPE would break that trick, so position travels in its own "
           f"small key. And DeepSeek V3, with {V3_LAYERS} layers, stores about half as much per token as Llama "
           f"with {LLAMA.n_layers}.",
           Still(lambda: V.slide_callout("recap", "Recap", [
               f"MLA caches one **latent** ({LATENT}) + one shared **rope key** ({ROPE}) per token, per layer.",
               "**Absorption:** regroup the product, fold W_uk into the query: keys are never rebuilt.",
               "**Decoupled RoPE:** rotation would break absorption, so position gets its own small key.",
               f"DeepSeek V3: {V3_LAYERS} layers, **{V3_KIB:.0f} KiB** per token vs Llama's {GQA_KIB:.0f} KiB. "
               f"Sam: {FIT_MLA} chats instead of {FIT_GQA}."])),
           section="Recap")
    ep.add("Grouped query attention and MLA both store less per token. In the next episode we try something "
           "blunter: sliding windows, chunks and attention sinks, where old tokens are simply allowed to fall out "
           "of the cache. See you there.",
           Still(lambda: V.card_section("Next: Episode 7", "Sliding windows, chunks and attention sinks",
                                        "Read only what's nearby, and why the first token matters"), full=True))
    return ep
