"""Episode 14 · The frontier, swap by swap (guide Chapter 14): the swap matrix, highlights, configs, convergence."""
from __future__ import annotations

import matplotlib.patches as mp

from guide import ch_frontier
from guide.ch_frontier import GROUP_COL, GROUP_NAME, SWAP_BUDGET
from guide.draw import COL, tint
from llm_arch import budgets, frontier
from tutor import visuals as V
from tutor.episode import Anim, Episode, FigureView, Still
from tutor.recorder import record

KEY, ORDER, CHAPTER = "14", 14, ch_frontier.frontier_chapter
WORDS = (1350, 2150)

INK, MUTED, NAVY, GOLD = V.INK, V.MUTED, V.NAVY, V.GOLD
TITLE = "The frontier, swap by swap"
SUBTITLE = "Today's open models, read as GPT-2's block plus a set of swaps"
AGENDA = ["Who uses what: the swap matrix", "Highlights: the KV cache and compute, in numbers",
          "Reading a model's config file", "Where it is converging", "Course wrap-up"]

# ------------------------------------------------------------------ numbers (all from src/llm_arch or the chapter)
GB = 1e9
MODELS = frontier.MODELS
NAMES = list(MODELS)
N_MODELS = len(MODELS)
BASICS = ("rope", "rmsnorm", "swiglu")
N_BASICS = sum(all(b in MODELS[m]["swaps"] for b in BASICS) for m in NAMES)
N_MOE = sum("moe" in MODELS[m]["swaps"] for m in NAMES)
N_KV = sum(any(SWAP_BUDGET[s] == "kv" for s in MODELS[m]["swaps"]) for m in NAMES)

LLAMA = budgets.LLAMA_3_1_8B
CTX = budgets.LONG_CONTEXT
LLAMA_KV_TOK = budgets.kv_cache_bytes_per_token(LLAMA.n_layers, LLAMA.n_kv_heads, LLAMA.head_dim)
LLAMA_KV_GB = budgets.kv_cache_bytes(LLAMA_KV_TOK, CTX) / GB
FLASH = MODELS["DeepSeek V4 Flash"]
FLASH_KV_GB = budgets.kv_cache_bytes(FLASH["kv_bytes_per_token"], CTX) / GB
KV_RATIO = LLAMA_KV_GB / FLASH_KV_GB
PRO = MODELS["DeepSeek V4 Pro"]
KIMI = MODELS["Kimi K3"]
KIMI_ONE_IN = 1 / frontier.active_fraction("Kimi K3")
GEMMA = MODELS["Gemma 4"]
SHARE = {n: 100 * frontier.active_fraction(n) for n in
         ("Gemma 4", "Mixtral 8x7B", "DeepSeek V3", "DeepSeek V4 Pro", "Kimi K3")}
KV_LORA_RANK, INDEX_TOPK = 512, 2048          # quoted from the chapter's 14.3 config table


def trillion(billions: float) -> str:
    return f"{billions / 1000:g} trillion"


def num(n: float) -> str:
    return f"{int(n):,}"


# ------------------------------------------------------------------ animation 1: the swap matrix fills row by row
GROUPS = list(GROUP_NAME)                      # basics, kv, fix, flops, experts, stream, output
COLS = [s for g in GROUPS for s in frontier.SWAPS if SWAP_BUDGET[s] == g]
SHORT = {"rope": "RoPE", "nope_layers": "NoPE", "rmsnorm": "RMSNorm", "swiglu": "SwiGLU", "gqa": "GQA",
         "mqa_shared_kv": "1 KV head", "mla": "MLA", "sliding_window": "window", "linear_hybrid": "linear",
         "compressed_sparse": "compressed", "learned_sink": "sink", "gated_attention": "gated", "dsa": "DSA",
         "block_sparse": "block", "moe": "MoE", "shared_expert": "shared", "aux_free_bias": "bias bal.",
         "zero_experts": "zero", "mhc": "mHC", "attention_residuals": "attn res", "engram": "Engram",
         "mtp": "MTP", "diffusion": "diffusion"}
GROUP_HEAD = {"basics": ("basics", "Ep 3"), "kv": ("smaller KV cache", "Ep 5-8"),
              "fix": ("attention\nfixes", "Ep 7"), "flops": ("fewer\nreads", "Ep 9"),
              "experts": ("experts", "Ep 10-11"), "stream": ("stream &\nlookup", "Ep 12-13"),
              "output": ("output", "Ep 13")}
MX0, MX1, MGAP = 3.15, 17.5, 0.16
MCW = (MX1 - MX0 - MGAP * (len(GROUPS) - 1)) / len(COLS)
ROW0, RH = 2.95, 0.36


def _col_x(j: int) -> float:
    return MX0 + j * MCW + GROUPS.index(SWAP_BUDGET[COLS[j]]) * MGAP + MCW / 2


def draw_matrix(s: V.Slide, upto: float, cur: int | None = None):
    ax = s.canvas(0, 0, s.w, s.h, (0, s.w), (s.h, 0))
    for g in GROUPS:
        js = [j for j, c in enumerate(COLS) if SWAP_BUDGET[c] == g]
        xa, xb = _col_x(js[0]) - MCW / 2 + 0.03, _col_x(js[-1]) + MCW / 2 - 0.03
        name, eps = GROUP_HEAD[g]
        ax.text((xa + xb) / 2, 1.02, name, ha="center", va="bottom", fontsize=15, fontweight="bold",
                color=GROUP_COL[g], linespacing=1.0)
        ax.text((xa + xb) / 2, 1.3, eps, ha="center", va="center", fontsize=15, color=MUTED)
        ax.add_patch(mp.Rectangle((xa, 1.5), xb - xa, 0.07, color=GROUP_COL[g], lw=0))
    for j, c in enumerate(COLS):
        ax.text(_col_x(j), 2.82, SHORT[c], rotation=90, ha="center", va="bottom", fontsize=14,
                color=GROUP_COL[SWAP_BUDGET[c]])
    for i, m in enumerate(NAMES):
        y = ROW0 + i * RH
        shown = min(max(upto - i, 0.0), 1.0)
        if i % 2 == 0:
            ax.add_patch(mp.Rectangle((0.15, y), MX1 - 0.1, RH, fc="#f3f5f9", ec="none"))
        if cur == i:
            ax.add_patch(mp.FancyBboxPatch((0.15, y + 0.02), MX1 - 0.1, RH - 0.04, boxstyle="round,pad=0,rounding_size=0.06",
                                           fc=tint(GOLD, 0.75), ec=GOLD, lw=2.5))
        ax.text(MX0 - 0.18, y + RH / 2, m, ha="right", va="center", fontsize=18,
                color=INK if shown > 0 else "#c3c8d2", fontweight="bold" if cur == i else "normal")
        if shown > 0:
            for j, c in enumerate(COLS):
                if c in MODELS[m]["swaps"]:
                    r = 0.135 * min(shown * 1.4, 1.0)
                    ax.add_patch(mp.Circle((_col_x(j), y + RH / 2), r, fc=GROUP_COL[SWAP_BUDGET[c]], ec="none"))


def anim_matrix(lo: int, hi: int, delay: float = 0.0):
    """Fill rows lo..hi-1; `delay` holds the first row back while an introductory sentence is spoken."""
    def fn(s: V.Slide, p: float):
        upto = lo + (hi - lo) * min(max((p - delay) / (0.92 - delay), 0.0), 1.0)
        draw_matrix(s, upto, None if p >= 0.999 else min(int(upto), hi - 1))
    return fn


# ------------------------------------------------------------------ animation 2: the config file walk-through
CONFIG_ROWS = [   # (fields [(name, example value)], episode, budget it controls, colour) -- the chapter's 14.3 table
    ([("num_key_value_heads", str(LLAMA.n_kv_heads))], "Ep 5 · MHA / GQA / MQA", "KV cache", COL["kv"]),
    ([("kv_lora_rank", str(KV_LORA_RANK))], "Ep 6 · MLA", "KV cache", COL["kv"]),
    ([("sliding_window", "…")], "Ep 7 · windows", "KV cache + attention FLOPs", COL["kv"]),
    ([("layer_types", '["linear", "full", …]')], "Ep 8 · linear + hybrids", "KV cache", COL["kv"]),
    ([("index_topk", str(INDEX_TOPK))], "Ep 9 · DSA", "attention FLOPs", COL["compute"]),
    ([("n_routed_experts", str(KIMI["experts"])), ("num_experts_per_tok", str(KIMI["top_k"]))],
     "Ep 10-11 · MoE", "compute vs weight memory", COL["compute"]),
    ([("num_nextn_predict_layers", "…")], "Ep 13 · MTP", "passes per reply", COL["out"]),
]
FIELDS = [(f, r) for r, row in enumerate(CONFIG_ROWS) for f in row[0]]
FY0, FDY = 1.8, 0.8


def draw_config(s: V.Slide, cur: int):
    """cur = index of the table row being explained (-1: none yet); rows before it keep their labels."""
    s.text(0.5, 0.5, "config.json", size=24, style="bold", color=NAVY, va="center")
    s.text(3.0, 0.5, "the fields the guide names · example values", size=18, style="italic", color=MUTED,
           va="center")
    s.box(0.4, 0.85, 8.3, 7.8, fc="#f3f4f7", ec="#c9ced8", lw=1.2)
    s.text(0.75, 1.25, "{", size=21, style="code", color="#2b2f38", va="center")
    s.text(0.75, FY0 + len(FIELDS) * FDY - 0.05, "}", size=21, style="code", color="#2b2f38", va="center")
    s.text(9.4, 0.5, "episode   ·   budget it controls", size=20, style="bold", color=MUTED, va="center")
    for k, ((name, val), r) in enumerate(FIELDS):
        y = FY0 + k * FDY
        if r == cur:
            s.box(0.55, y - 0.32, 8.0, 0.64, fc=tint(GOLD, 0.65), ec=GOLD, lw=2)
        s.text(0.95, y, f'"{name}": {val},', size=20, style="code", color=INK if r <= cur else "#4b505c",
               va="center")
    for r, (fields, ep_txt, budget, col) in enumerate(CONFIG_ROWS):
        if r > cur:
            continue
        ks = [k for k, (_, rr) in enumerate(FIELDS) if rr == r]
        yc = FY0 + (ks[0] + ks[-1]) / 2 * FDY
        on = r == cur
        s.box(9.4, yc - 0.36, 8.0, 0.72, fc="#ffffff" if not on else tint(GOLD, 0.8), ec=GOLD if on else "#c9ced8",
              lw=3 if on else 1.2)
        ax = s.canvas(8.55, yc - 0.2, 0.85, 0.4, (0, 1), (0, 1))
        ax.annotate("", (1.0, 0.5), (0.0, 0.5), arrowprops=dict(arrowstyle="-|>", color=GOLD if on else "#b6bdc9",
                                                                 lw=2.5, mutation_scale=18))
        s.text(9.65, yc, ep_txt, size=20, style="bold", color=NAVY, va="center")
        w = 0.25 + len(budget) * 0.135
        s.box(17.25 - w, yc - 0.24, w, 0.48, fc=tint(col, 0.75), ec=col, lw=1.5)
        s.text(17.25 - w / 2, yc, budget, size=17, color=INK, ha="center", va="center")


def anim_config(lo: int, hi: int):
    def fn(s: V.Slide, p: float):
        draw_config(s, lo + min(int(p * (hi - lo)), hi - lo - 1))
    return fn


# ------------------------------------------------------------------ animation 3: the whole course on one block
PARTS = {  # name: (x, y, w, h, colour, label)
    "embed": (7.0, 0.6, 3.6, 0.62, COL["embed"], "embedding lookup"),
    "norm1": (7.7, 1.75, 2.2, 0.42, COL["norm"], "norm"),
    "attn": (7.0, 2.4, 3.6, 1.2, COL["attn"], "attention"),
    "norm2": (7.7, 4.05, 2.2, 0.42, COL["norm"], "norm"),
    "mlp": (7.0, 4.7, 3.6, 1.2, COL["mlp"], "MLP"),
    "out": (7.0, 6.95, 3.6, 0.62, COL["out"], "output head"),
}
ANCHOR = {"attn": (10.6, 3.0), "mlp": (10.6, 5.3), "norm": (7.7, 1.96), "stream": (6.35, 3.85),
          "embed": (7.0, 0.91), "out": (7.0, 7.26), "block": (6.0, 5.45)}
TAGS = [   # (step, part, text, side, top y); step k = episode k + 1
    (0, "block", "Ep 1   the GPT-2 block", "L", 5.2),
    (1, "budgets", "Ep 2   the three budgets", "R", 7.45),
    (2, "attn", "Ep 3   RoPE positions", "R", 0.55),
    (2, "norm", "Ep 3   RMSNorm", "L", 1.71),
    (2, "mlp", "Ep 3   SwiGLU", "R", 4.75),
    (3, "attn", "Ep 4   FlashAttention", "R", 1.15),
    (4, "attn", "Ep 5   GQA / MQA", "R", 1.75),
    (5, "attn", "Ep 6   MLA latents", "R", 2.35),
    (6, "attn", "Ep 7   windows & sinks", "R", 2.95),
    (7, "attn", "Ep 8   linear & hybrids", "R", 3.55),
    (8, "attn", "Ep 9   sparse attention", "R", 4.15),
    (9, "mlp", "Ep 10   experts", "R", 5.35),
    (10, "mlp", "Ep 11   better experts", "R", 5.95),
    (11, "stream", "Ep 12   mHC & attention residuals", "L", 3.6),
    (12, "embed", "Ep 13   Engram lookup", "L", 0.66),
    (12, "out", "Ep 13   MTP & diffusion", "L", 7.0),
]
N_STEPS = 13


def _part_key(part: str) -> list[str]:
    return {"norm": ["norm1", "norm2"], "block": list(PARTS)}.get(part, [part])


def draw_course(s: V.Slide, cur: int):
    """Steps 0..cur are lit; step `cur` is highlighted in gold (cur >= N_STEPS: everything lit, nothing gold)."""
    ax = s.canvas(0, 0, s.w, s.h, (0, s.w), (s.h, 0))
    lit = [t for t in TAGS if t[0] <= cur]
    now = [t for t in TAGS if t[0] == cur]
    now_parts = {k for t in now for k in _part_key(t[1])} - (set(PARTS) if cur == 0 else set())
    swapped = {k for t in lit if t[0] >= 2 for k in _part_key(t[1])}
    stream_now = any(t[1] == "stream" for t in now)
    ax.add_patch(mp.FancyBboxPatch((6.0, 1.5), 5.0, 5.05, boxstyle="round,pad=0,rounding_size=0.15", fc="none",
                                   ec=GOLD if cur == 0 else "#9aa1ad", lw=3.5 if cur == 0 else 1.6, ls="--"))
    ax.text(10.9, 6.38, "× L layers", ha="right", va="center", fontsize=17, color=MUTED)
    ax.text(8.8, 0.32, "tokens in", ha="center", va="center", fontsize=18, color=MUTED)
    ax.text(8.8, 7.95, "next token", ha="center", va="center", fontsize=18, color=MUTED)
    if stream_now:
        ax.plot([6.35, 6.35], [1.22, 6.95], color=GOLD, lw=14, solid_capstyle="round", zorder=1)
    ax.plot([6.35, 6.35], [1.22, 6.95], color=COL["resid"], lw=5, zorder=2)
    ax.plot([6.35, 7.0], [1.22, 1.22], color=COL["resid"], lw=5, zorder=2)
    ax.plot([6.35, 7.0], [6.95, 6.95], color=COL["resid"], lw=5, zorder=2)
    for yy in (3.85, 6.25):
        ax.add_patch(mp.Circle((6.35, yy), 0.2, fc="white", ec=COL["resid"], lw=2.5, zorder=3))
        ax.text(6.35, yy, "+", ha="center", va="center", fontsize=20, color=COL["resid"], fontweight="bold", zorder=4)
    for src, dst in (((7.0, 3.3), (6.55, 3.85)), ((7.0, 5.6), (6.55, 6.25)), ((6.35, 1.96), (7.7, 1.96)),
                     ((6.35, 4.26), (7.7, 4.26))):
        ax.plot([src[0], dst[0]], [src[1], dst[1]], color="#9aa1ad", lw=1.8, zorder=1)
    for k, (x, y, w, h, col, label) in PARTS.items():
        on = k in now_parts
        fc = tint(col, 0.5) if on else (tint(col, 0.68) if k in swapped else tint(col, 0.86))
        ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1", fc=fc,
                                       ec=GOLD if on else col, lw=4 if on else 1.8, zorder=3))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=20 if h > 0.5 else 17, color=INK,
                fontweight="bold" if h > 0.5 else "normal", zorder=4)
    for step, part, text, side, y in lit:
        on = step == cur
        x0, w = (11.55, 5.85) if side == "R" else (0.25, 5.25)
        col = {"budgets": NAVY, "norm": COL["norm"], "block": NAVY, "stream": COL["resid"]}.get(
            part, PARTS.get(part, (0, 0, 0, 0, NAVY))[4])
        ax.add_patch(mp.FancyBboxPatch((x0, y), w, 0.48, boxstyle="round,pad=0,rounding_size=0.08",
                                       fc=tint(GOLD, 0.7) if on else tint(col, 0.85), ec=GOLD if on else col,
                                       lw=3 if on else 1.4, zorder=3))
        ax.text(x0 + 0.18, y + 0.25, text, ha="left", va="center", fontsize=18, color=INK, zorder=4,
                fontweight="bold" if on else "normal")
        if part in ANCHOR:
            ax_, ay = ANCHOR[part]
            tx = x0 if side == "R" else x0 + w
            ax.plot([tx, ax_], [y + 0.24, ay], color=GOLD if on else tint(col, 0.4), lw=2.6 if on else 1.3, zorder=2)
        if part == "budgets":
            for i, (nm, c) in enumerate((("weights", COL["weights"]), ("compute", COL["compute"]),
                                         ("KV cache", COL["kv"]))):
                ax.add_patch(mp.FancyBboxPatch((x0 + i * 1.95, y + 0.62), 1.8, 0.45,
                                               boxstyle="round,pad=0,rounding_size=0.08", fc=tint(c, 0.6), ec=c,
                                               lw=1.4, zorder=3))
                ax.text(x0 + i * 1.95 + 0.9, y + 0.85, nm, ha="center", va="center", fontsize=17, color=INK, zorder=4)


def anim_course(lo: int, hi: int):
    def fn(s: V.Slide, p: float):
        draw_course(s, lo + min(int(p * (hi - lo)), hi - lo - 1))
    return fn


# Spotlights on Figure 14.1, measured on its rendered still (fractions of the trimmed figure). Dot column j sits at
# x = (539 + 77.3 j) / 2331 with a radius of about 0.0095; the rows span y = 0.187 to 0.887. Spots cover dots only, so
# their edges never cut a neighbouring column or the model names (the view adds about 0.007 of padding per side).
def _mx_cols(j0: int, j1: int) -> tuple:
    xc = lambda j: (539 + 77.3 * j) / 2331  # noqa: E731
    return ((xc(j0 - 1) + xc(j0)) / 2 + 0.006, 0.182, (xc(j1) + xc(j1 + 1)) / 2 - 0.006, 0.893)


MX_SPOT_BASICS = _mx_cols(0, 3)        # rope .. swiglu
MX_SPOT_KV = _mx_cols(4, 13)           # gqa .. compressed sparse (the green, brown and purple columns)
MX_SPOT_EXPERTS = _mx_cols(14, 17)     # moe .. zero experts


def _still(draw, *args) -> Still:
    def render():
        s = V.Slide()
        draw(s, *args)
        return s.image()
    return Still(render)


# ------------------------------------------------------------------ the episode
SPEECH = [
    (r"config\.json", "config dot json"), (r"(?<=[a-z])_(?=[a-z])", " "), (r"\bkv lora\b", "K V lora"),
    (r"\bnextn\b", "next N"), (r"\btopk\b", "top K"), (r"\btok\b", "token"), (r"\bn routed\b", "N routed"),
    (r"\bKimi\b", "kimmy"), (r"\bK3\b", "K three"), (r"\bQwen\b", "chwen"), (r"\bDeepSeek\b", "Deep Seek"),
    (r"\bV4\.1\b", "V four point one"), (r"\bV(\d)\b", r"V \1"), (r"\bMiniMax\b", "mini max"),
    (r"\bM(\d)\b", r"M \1"), (r"\bGLM\b", "G L M"), (r"\bGPT-OSS\b", "G P T O S S"), (r"\bGPT-2's\b", "G P T two's"),
    (r"\bGPT-2\b", "G P T two"), (r"\bLongCat\b", "long cat"), (r"\bStepFun\b", "step fun"),
    (r"\bMixtral\b", "mix-trawl"), (r"\bKV\b", "K V"), (r"\bMLA\b", "M L A"), (r"\bMLP\b", "M L P"),
    (r"\bMTP\b", "M T P"), (r"\bmHC\b", "M H C"), (r"\bGQA\b", "G Q A"), (r"\bMQA\b", "M Q A"),
    (r"\bGPU\b", "G P U"), (r"\b8B\b", "8 B"), (r"\bPDF\b", "P D F"), (r"\bEngram\b", "en gram"),
    (r"\bFlashAttention\b", "flash attention"),
]


def build() -> Episode:
    doc = record(CHAPTER)
    f_mx, f_kv = doc.figure_by_tag("14.1"), doc.figure_by_tag("14.2")
    ep = Episode("14", TITLE, speech=SPEECH)
    card = lambda active=None: Still(lambda: V.card_episode("14", TITLE, SUBTITLE, AGENDA, active),  # noqa: E731
                                     full=True)
    sec = lambda k, t, line: Still(lambda: V.card_section(k, t, line), full=True)  # noqa: E731

    # ---- introduction
    ep.add("Welcome to the final episode of LLM Architectures, Step by Step. This is episode fourteen: the "
           "frontier, swap by swap. For thirteen episodes we took GPT-2's block apart, one part at a time, and "
           "learned the swaps people make to each part. Now we put the pieces back together, and read today's "
           "newest open models with everything we know.", card())
    ep.add("Here is the plan. First, who uses what: one big grid of models and swaps. Second, a few highlights, "
           "with real numbers for the KV cache and for compute. Third, how to read a model's config file, so you "
           "can do this on your own. Fourth, where the field is converging, and last, a wrap-up of the whole "
           "course.", card(0))
    ep.add("Before we start, three ideas from earlier episodes. From episode one: GPT-2's block is attention "
           "followed by an MLP, and each one adds its edit to the residual stream. From episode two: every model "
           "spends three budgets, weight memory, compute per token, and the KV cache. And from episodes three to "
           "thirteen: each swap replaces one part of that block, to spend less of one budget.",
           Still(lambda: V.slide_callout("recap", "Last time", [
               "**Episode 1**: GPT-2's block is attention, then an MLP, each adding its edit to the residual stream.",
               "**Episode 2**: three budgets: weight memory, compute per token, and the KV cache.",
               "**Episodes 3 to 13**: each swap replaces one part of the block to spend less of one budget."])))
    ep.add("The big lesson of this chapter fits in one sentence. Every one of today's open models is still "
           "GPT-2's block, with some of this course's swaps switched on. Each lab simply chooses which budget it "
           "wants to spend less on.",
           Still(lambda: V.slide_statement("Every open model today is still **GPT-2's block**, with some swaps "
                                           "switched on.", "Each lab chooses which budget to spend less on.")))

    # ---- 14.1
    s1 = "14.1  Who uses what"
    ep.add("Part one. Who uses what.", sec("Part 1", "Who uses what", "The swap matrix of frontier models"),
           section=s1)
    ep.add("Here is the whole picture in one grid. Each row is a model, and each column is one swap from this "
           "course. A dot means the model uses that swap. These are the published claims as the guide records "
           "them, so check each model card before you rely on a detail.", FigureView(f_mx))
    ep.add("The colour of a dot says which part of the block the swap touches, and so which budget it targets. "
           "Grey is the basics from episode three. Green shrinks the KV cache, brown fixes attention, and purple "
           "cuts attention reads. Red is experts, blue rewires the stream and the lookup, and dark green changes "
           "the output.", FigureView(f_mx, spot=(0.0, 0.905, 1.0, 1.0)))
    ep.add("Now let us fill it in, one model at a time, with the columns grouped by the budget they cut. GPT-2, "
           "from 2019, has no swaps at all: it is our starting point. Llama 3.1 8B adds the basics and grouped "
           "query attention. Mixtral adds experts. DeepSeek V3 brings latent attention, a shared expert, bias "
           "balancing and multi token prediction, and DeepSeek V4 stacks even more.",
           Anim(anim_matrix(0, 6, delay=0.25)))
    ep.add("DeepSeek V4.1 Flash records just one stated fact: an Engram memory. Kimi K3 mixes latent attention "
           "with linear layers, gated attention and attention residuals. MiniMax, Qwen, GLM, Mistral and GPT-OSS "
           "each pick their own mix. Gemma 4 has no red dot at all, because it is dense. And LongCat brings zero "
           "experts, while StepFun predicts extra tokens ahead.", Anim(anim_matrix(6, N_MODELS)))
    ep.add(f"Now read the grid down its columns. The grey columns are filled almost everywhere: RoPE, RMSNorm "
           f"and SwiGLU appear together in {N_BASICS} of the {N_MODELS} rows. The only gaps are GPT-2 itself, and "
           f"the V4.1 row, which records a single fact. These are the near universal basics after GPT-2.",
           FigureView(f_mx, spot=MX_SPOT_BASICS))
    ep.add(f"The red experts columns are just as busy: {N_MOE} of the {N_MODELS} rows use experts. The "
           f"exceptions are GPT-2 and Llama from the older days, Gemma 4, which is dense, and the V4.1 row again. "
           f"Experts are how almost every lab cuts compute per token.",
           FigureView(f_mx, spot=MX_SPOT_EXPERTS))
    ep.add(f"Now the green dots. {N_KV} of the {N_MODELS} rows shrink the KV cache somehow, but they do it in "
           f"different ways: grouped heads, one shared head, latents, windows, linear layers, or compression. "
           f"Same budget, six different answers.", FigureView(f_mx, spot=MX_SPOT_KV))
    ep.add("None of this grid is typed by hand. It is drawn from the frontier module in the project's code. The "
           "tests check that every swap name in it is one the course knows, that there is one row per model, and "
           "that no model claims more active parameters than it has in total.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_every_swap_name_is_known`: every dot is a swap from this course.",
               "`test_swap_matrix_has_a_row_per_model`: one row per model.",
               "`test_active_parameters_never_exceed_total`: active ≤ total, for every model."])))

    # ---- 14.2
    s2 = "14.2  Highlights"
    hl = [f"**DeepSeek V4 Pro** stacks nearly every swap: 4 residual lanes (mHC), compressed sparse attention "
          f"beside a window, one shared KV head, {PRO['top_k']} of {PRO['experts']} experts per token. "
          f"**{PRO['total_b'] / 1000:g} T total, {PRO['active_b']:g} B per token.**",
          f"**DeepSeek V4 Flash** stores about {num(FLASH['kv_bytes_per_token'])} bytes of KV cache per token: a "
          f"full {num(CTX)}-token conversation needs {FLASH_KV_GB:.2f} GB, against {LLAMA_KV_GB:.2f} GB for "
          f"Llama 3.1 8B. The catch: {FLASH['total_b']:g} B parameters need more than one GPU.",
          "**MiniMax** left linear attention after M1's hybrid, went back to full attention in M2, and made it "
          "block-sparse in M3.",
          f"**Kimi K3** is the biggest: {KIMI['total_b'] / 1000:g} T parameters, {KIMI['experts']} experts with "
          f"{KIMI['top_k']} picked, {KIMI['active_b']:g} B active, about 1 weight in {KIMI_ONE_IN:.0f} per token.",
          f"**Gemma 4** is the dense one: every token pays for all {GEMMA['total_b']:g} B weights."]
    hlist = lambda i: Still(lambda: V.slide_list("Highlights", hl, "bullets", active=i, size=24))  # noqa: E731
    ep.add("Part two. Highlights, with real numbers.",
           sec("Part 2", "Highlights", "The KV budget and the compute budget, model by model"), section=s2)
    ep.add(f"DeepSeek V4 Pro stacks nearly every swap. It has four residual lanes, from episode twelve, and "
           f"compressed sparse attention beside a sliding window, with one shared KV head. Each token picks "
           f"{PRO['top_k']} of its {PRO['experts']} experts. So of {trillion(PRO['total_b'])} parameters, only "
           f"{PRO['active_b']:g} billion work on any one token.", hlist(0))
    ep.add(f"DeepSeek V4 Flash is the KV cache champion. It stores about {num(FLASH['kv_bytes_per_token'])} bytes "
           f"of KV cache per token. To see how small that is, we need a yardstick: Sam's model from episode two, "
           f"Llama 3.1 8B.", hlist(1))
    ep.add(f"Two, for keys and values, times {LLAMA.n_layers} layers, times {LLAMA.n_kv_heads} KV heads, times "
           f"{LLAMA.head_dim} numbers per head, times 2 bytes each. That is {num(LLAMA_KV_TOK)} bytes for every "
           f"token. Multiply by a full conversation of {num(CTX)} tokens, and Llama needs {LLAMA_KV_GB:.2f} "
           f"gigabytes of cache.",
           Still(lambda: V.slide_equation(
               rf"$2\times{LLAMA.n_layers}\times{LLAMA.n_kv_heads}\times{LLAMA.head_dim}\times2$ B"
               rf" = {num(LLAMA_KV_TOK)} B per token",
               f"× {num(CTX)} tokens = **{LLAMA_KV_GB:.2f} GB** for one full conversation with Llama 3.1 8B.",
               size=40)))
    ep.add(f"Now Flash. {num(FLASH['kv_bytes_per_token'])} bytes per token, times the same {num(CTX)} tokens, is "
           f"just {FLASH_KV_GB:.2f} gigabytes. That is about {KV_RATIO:.0f} times smaller than Llama's cache, for "
           f"a far bigger model. The KV budget has almost disappeared.", FigureView(f_kv, cam=(0.0, 0.0, 0.52, 1.0)))
    ep.add(f"But there is a catch. Flash has {FLASH['total_b']:g} billion parameters, and they need more than one "
           f"GPU just to sit in memory. So for Sam, with one 80 gigabyte GPU, the next step is a bigger server, not "
           f"a bigger cache. Cutting one budget does not make the others go away.",
           Still(lambda: V.slide_callout("warn", "The catch", [
               f"Flash's KV cache: **{FLASH_KV_GB:.2f} GB** per full conversation.",
               f"Flash's weights: **{FLASH['total_b']:g} B parameters**, more than one GPU just to sit in memory.",
               "Sam's next step is a bigger server, not a bigger cache."])))
    ep.add("MiniMax shows that these choices are not one way streets. Its M1 model was a linear attention "
           "hybrid. M2 went back to full attention, and M3 made that full attention block sparse.", hlist(2))
    ep.add(f"Kimi K3 is the biggest model in the grid: {trillion(KIMI['total_b'])} parameters, with "
           f"{KIMI['experts']} experts and {KIMI['top_k']} picked for each token. Only {KIMI['active_b']:g} billion "
           f"parameters are active, which is about one weight in {KIMI_ONE_IN:.0f} per token.", hlist(3))
    ep.add(f"And Gemma 4 is the dense one. Every token pays for all {GEMMA['total_b']:g} billion of its weights. "
           f"It still trims its KV cache with sliding windows, but it spends compute on every single weight.",
           hlist(4))
    sh = SHARE
    ep.add(f"The right panel shows the compute budget side by side: the share of weights each token actually "
           f"uses. Gemma 4 uses all of them. Mixtral uses about {sh['Mixtral 8x7B']:.0f} percent. DeepSeek V3 uses "
           f"{sh['DeepSeek V3']:.1f} percent, V4 Pro {sh['DeepSeek V4 Pro']:.1f}, and Kimi K3 "
           f"{sh['Kimi K3']:.1f} percent.", FigureView(f_kv, cam=(0.55, 0.0, 1.0, 1.0)))
    ep.add(f"So the two panels tell one story. On the left, the KV budget shrinks by a factor of about "
           f"{KV_RATIO:.0f}. On the right, the compute budget shrinks to a few percent of the weights. Both cuts "
           f"come from swaps we built in this course.", FigureView(f_kv))
    ep.add(f"The tests pin these numbers down. One checks that Flash's cache stays under half a gigabyte, while "
           f"Llama's is {LLAMA_KV_GB:.2f}. Another checks that Kimi K3 uses about one weight in "
           f"{KIMI_ONE_IN:.0f}. And a third checks that Gemma 4 is the only dense model among the new ones.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_deepseek_v4_flash_kv_cache_is_under_half_a_gigabyte_vs_17_for_llama`",
               "`test_kimi_k3_uses_about_one_weight_in_27_per_token`",
               "`test_gemma_4_is_the_dense_one`"], size=24)))

    # ---- 14.3
    s3 = "14.3  Reading a model's config file"
    ep.add("Part three. Reading a model's config file.",
           sec("Part 3", "Reading a model's config file", "Every field names a swap, an episode and a budget"),
           section=s3)
    ep.add("Here is a skill you can use tomorrow. Open any model's config.json, and the swaps are named right "
           "there, as fields. This screen gathers the fields the guide names into one file. It is not one real "
           "model's config: the values are examples taken from the guide.", _still(draw_config, -1))
    ep.add(f"Start at the top. The field num_key_value_heads is grouped query attention, from episode five: fewer "
           f"key and value heads, a smaller KV cache. Next, kv_lora_rank, here {KV_LORA_RANK}, is the latent size "
           f"of MLA, from episode six, and it also shrinks the KV cache. Then sliding_window, from episode seven, "
           f"caps how far back attention looks, which cuts both the cache and attention FLOPs.",
           Anim(anim_config(0, 3)))
    ep.add(f"A list of linear attention layers, or of layer types, tells you the model is a hybrid, from episode "
           f"eight. Those layers keep a fixed size memory instead of a growing cache. Then index_topk, here "
           f"{INDEX_TOPK}, is DeepSeek sparse attention, from episode nine: each token reads only {INDEX_TOPK} "
           f"earlier tokens, which cuts attention FLOPs.", Anim(anim_config(3, 5)))
    ep.add(f"The fields n_routed_experts, here {KIMI['experts']}, and num_experts_per_tok are Mixture of Experts, "
           f"from episodes ten and eleven. They set the trade between compute and weight memory: every expert must "
           f"be stored, but each token pays only for the few it picks. Finally, num_nextn_predict_layers is multi "
           f"token prediction, from episode thirteen, which cuts the number of passes per reply.",
           Anim(anim_config(5, 7)))
    ep.add("Here is the same map as the guide's table. Seven rows, and between them they tell you which swaps a "
           "model uses, and which budget its designers chose to spend less on. Next time a new model comes out, "
           "start with its config.",
           Still(lambda: V.slide_table(["config field", "chapter", "budget it controls"], [
               ["`num_key_value_heads`", "5 MHA / GQA / MQA", "KV cache"],
               [f"`kv_lora_rank` ({KV_LORA_RANK})", "6 MLA", "KV cache"],
               ["`sliding_window`", "7 windows", "KV cache + attention FLOPs"],
               ["`linear_attn_layers` / layer types", "8 linear + hybrids", "KV cache"],
               [f"`index_topk` ({INDEX_TOPK})", "9 DSA", "attention FLOPs"],
               [f"`n_routed_experts` ({KIMI['experts']}), `num_experts_per_tok`", "10-11 MoE",
                "compute vs weight memory"],
               ["`num_nextn_predict_layers`", "13 MTP", "passes per reply"]], widths=[2.8, 1.8, 2.2], size=22)))

    # ---- 14.4
    s4 = "14.4  Where it is converging"
    trends = ["**Experts nearly everywhere**: fine-grained, with a shared expert and bias balancing.",
              "**A compressed or partial KV cache**: latents (MLA), one shared head, windows, or linear layers.",
              "**A mix of attention types** across layers rather than one kind repeated.",
              "**The last GPT-2 leftovers** (stream, lookup, output) are now being rewired too."]
    tlist = lambda i: Still(lambda: V.slide_list("Where it is converging", trends, "bullets", active=i,
                                                         size=30))  # noqa: E731
    btab = [["weight memory", "total parameters", "(MoE makes it worse; Engram moves some to host RAM)"],
            ["compute per token", "active parameters + 4·L·H·hd·t attention",
             "MoE, zero experts, DSA, block sparse, linear layers, windows"],
            ["KV cache", "2·L·H_kv·hd·bytes per token", "GQA/MQA, MLA, windows, linear hybrids, V4 compression"],
            ["passes per reply", "one token per pass", "MTP, diffusion"]]
    btable = lambda i: Still(lambda: V.slide_table(  # noqa: E731
        ["budget", "what grows it", "swaps that cut it"], [[f"**{r[0]}**"] + r[1:] for r in btab],
        widths=[1.3, 2.4, 3.1], highlight=i, size=26))
    ep.add("Part four. Where it is converging.",
           sec("Part 4", "Where it is converging", "Four trends, and the swaps that cut each budget"), section=s4)
    ep.add("Look across the grid and four trends stand out. First, experts nearly everywhere. And not the plain "
           "experts of Mixtral, but fine grained ones, with a shared expert and bias balancing, from episode "
           "eleven.", tlist(0))
    ep.add(f"Second, a compressed or partial KV cache: latents, one shared head, windows, or linear layers. Most "
           f"rows in the grid, {N_KV} of {N_MODELS}, use at least one of these.", tlist(1))
    ep.add("Third, a mix of attention types across layers, rather than one kind repeated. For example, some full "
           "attention layers mixed with windowed or linear ones, chosen layer by layer.", tlist(2))
    ep.add("Fourth, the last GPT-2 leftovers are being rewired too. The residual stream, the lookup at the "
           "entrance and the output at the exit stayed untouched for years, and episodes twelve and thirteen "
           "showed their replacements.", tlist(3))
    ep.add("Now the summary table, one budget at a time. Weight memory grows with the total parameter count. "
           "Almost nothing in this course cuts it: experts actually make it worse, and Engram only moves some of "
           "it out to the host's memory.", btable(0))
    ep.add("Compute per token grows with the active parameters, plus attention, which grows with how far back "
           "each token looks. This budget has the most cuts: experts, zero experts, DeepSeek sparse attention, "
           "block sparse attention, linear layers and windows.", btable(1))
    ep.add("The KV cache grows with the layers, the KV heads and the head size, for every token kept. Grouped and "
           "shared heads, latents, windows, linear hybrids and V4's compression all cut it.", btable(2))
    ep.add("And passes per reply: plain decoding writes one token per pass. Multi token prediction and diffusion "
           "are the two swaps that cut it.", btable(3))

    # ---- recap and course wrap-up
    ep.add(f"Let us recap this episode. The swap matrix shows every frontier model as GPT-2's block plus a set of "
           f"swaps. DeepSeek V4 Flash cuts a full conversation's KV cache to {FLASH_KV_GB:.2f} gigabytes, and Kimi "
           f"K3 uses about one weight in {KIMI_ONE_IN:.0f} per token. A config file names the swaps directly. And "
           f"the field is converging on experts, small KV caches, mixed attention, and a rewired stream, lookup "
           f"and output.",
           Still(lambda: V.slide_callout("recap", "Recap", [
               "Every frontier model is GPT-2's block plus a set of swaps: the swap matrix.",
               f"V4 Flash: **{FLASH_KV_GB:.2f} GB** of KV cache per conversation vs {LLAMA_KV_GB:.2f} GB for Llama "
               f"3.1 8B. Kimi K3: about **1 weight in {KIMI_ONE_IN:.0f}** per token.",
               "A config.json names the swaps directly: each field maps to an episode and a budget.",
               "Converging on experts, small KV caches, mixed attention, and a rewired stream, lookup and output."],
               size=25)), section="Recap")
    ep.add("Now the whole course, on one block. Episode one built GPT-2's block: a lookup, attention and an MLP, "
           "joined by the residual stream, then an output head. Episode two named the three budgets. Episode three "
           "swapped in RoPE, RMSNorm and SwiGLU. Episodes four and five made attention cheaper, with "
           "FlashAttention and shared key and value heads.", Anim(anim_course(0, 5)))
    ep.add("Episode six compressed keys and values into a latent. Episode seven added windows and sinks. Episode "
           "eight replaced some attention layers with a fixed size linear memory. And episode nine taught "
           "attention to read only the tokens that matter.", Anim(anim_course(5, 9)))
    ep.add("Then the MLP: episode ten split it into experts, and episode eleven made those experts finer, shared "
           "and balanced. Episode twelve rewired the residual stream itself. And episode thirteen gave the block "
           "a new lookup with Engram, and a new output with multi token prediction and diffusion.",
           Anim(anim_course(9, N_STEPS)))
    ep.add("So here is the one idea, one last time. Every model is still GPT-2's block, with parts swapped to "
           "spend less of three budgets. When you meet a new method, ask two questions. Which part did they swap? "
           "And which budget did it shrink?",
           Still(lambda: V.slide_statement("Which part did they swap?  Which budget did it shrink?",
                                           "Every model is still GPT-2's block, with parts swapped to spend less "
                                           "of three budgets.")))
    ep.add("To keep learning, open the guide's PDF and the code behind it. Every number in this course is "
           "computed by the functions in the source folder, and every claim is checked by a test you can read and "
           "run yourself. Change a config, rerun the tests, and watch which budget moves.",
           Still(lambda: V.slide_list("Keep learning", [
               "**The guide**: `docs/LLM_Architectures_Guide.pdf`, every chapter of this course in print.",
               "**The code**: `src/llm_arch/` computes every number you heard.",
               "**The tests**: `tests/` checks every claim; run them with `python -m pytest`.",
               "**Try it**: change a config, rerun, and watch which budget moves."], "bullets")))
    ep.add("That is the end of the course. Thank you so much for watching, and for building it up step by step "
           "with me. The guide and its tests are yours to keep exploring. See you at the frontier.",
           Still(lambda: V.card_section("The end of the course", "Thank you for watching",
                                        "Keep exploring with the guide PDF and the tests in tests/"), full=True))
    return ep
