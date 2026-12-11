"""Start Here (guide front matter): the one idea, how episodes are built, Sam's chatbot, the map, notation, code."""
from __future__ import annotations

from guide import ch_basics
from guide.draw import COL, tint
from llm_arch import budgets
from tutor import visuals as V
from tutor.core import ease
from tutor.episode import Anim, Episode, FigureView, Still
from tutor.recorder import record

KEY, ORDER, CHAPTER = "intro", -1, ch_basics.start_here
WORDS = (900, 1450)

INK, MUTED, NAVY, GOLD, ACCENT = V.INK, V.MUTED, V.NAVY, V.GOLD, V.ACCENT
GB = 1e9

# ------------------------------------------------------------------ numbers (all from llm_arch.budgets)
CFG = budgets.LLAMA_3_1_8B
N_PARAMS = budgets.dense_param_breakdown(CFG)["total"]
WEIGHT_BYTES = budgets.weight_memory_bytes(N_PARAMS)
KV_PER_TOKEN = budgets.kv_cache_bytes_per_token(CFG.n_layers, CFG.n_kv_heads, CFG.head_dim)
KV_LONG = budgets.kv_cache_bytes(KV_PER_TOKEN, budgets.LONG_CONTEXT)
FIT = budgets.conversations_that_fit(WEIGHT_BYTES, KV_PER_TOKEN)
GPU_GB = budgets.H100_BYTES / GB
W_GB, KV_GB = WEIGHT_BYTES / GB, KV_LONG / GB
FREE_GB = GPU_GB - W_GB
LEFT_GB = FREE_GB - FIT * KV_GB
KIB = KV_PER_TOKEN / 1024
LONG = budgets.LONG_CONTEXT
P_B = N_PARAMS / 1e9

AGENDA = ["The one idea behind the whole course", "How every episode is built",
          "The running example: Sam's chatbot", "The map of the GPT block", "Notation, code and tests"]
SUBTITLE = "What this course is, how it is organised, and the one idea behind everything"

SPEECH = [
    (r"\bhd\b", "H D"), (r"\bH_kv\b", "H K V"), (r"\bmHC\b", "M H C"), (r"\bllm_arch\b", "L L M arch"),
    (r"\bNumPy\b", "num pie"), (r"(?<!')\bd\b", "D"), (r"(?<!')\bk\b", "K"), (r"(?<!')\bt\b", "T"),
]


# ------------------------------------------------------------------ animation 1: Sam's GPU fills up
def _clip(v: float) -> float:
    return min(max(v, 0.0), 1.0)


def anim_gpu(s: V.Slide, p: float):
    x0, bw, by, bh = 0.8, 16.0, 3.6, 1.7
    sc = bw / GPU_GB
    s.text(0.6, 0.75, f"Sam's GPU: {GPU_GB:.0f} GB of memory", size=30, style="bold", color=NAVY)
    s.text(0.6, 1.3, f"Llama 3.1 8B, conversations of {LONG:,} tokens", size=22, color=MUTED)
    s.box(x0, by, bw, bh, fc="#eceef2", ec="#b6bdc9", lw=1.5, r=0.08)
    for g in range(0, int(GPU_GB) + 1, 20):
        s.rect(x0 + g * sc - 0.01, by + bh, 0.02, 0.15, MUTED)
        s.text(x0 + g * sc, by + bh + 0.5, f"{g} GB", size=20, color=MUTED, ha="center")
    used = 0.0
    # stage times are fractions of the beat, matched to the narration's cue times (see report.md)
    qw = ease(_clip((p - 0.15) / 0.17))
    if qw > 0:
        s.box(x0, by, W_GB * sc * qw, bh, fc=COL["weights"], r=0.08)
        used += W_GB * qw
    if qw > 0.7:
        s.text(x0 + W_GB * sc / 2, by + 0.65, "weights", size=24, style="bold", color="white", ha="center",
               va="center")
        s.text(x0 + W_GB * sc / 2, by + 1.15, f"{W_GB:.1f} GB", size=22, color="white", ha="center", va="center")
    landed = 0
    for i in range(FIT):
        q = ease(_clip((p - 0.37 - i * 0.11) / 0.09))
        if q <= 0:
            continue
        x = x0 + (W_GB + i * KV_GB) * sc
        y = by - (1 - q) * 1.9
        s.box(x + 0.04, y, KV_GB * sc - 0.08, bh, fc=tint(COL["kv"], 0.35), ec=COL["kv"], lw=2.5, r=0.08)
        s.text(x + KV_GB * sc / 2, y + 0.65, f"chat {i + 1}", size=24, style="bold", color=INK, ha="center",
               va="center")
        s.text(x + KV_GB * sc / 2, y + 1.15, f"{KV_GB:.1f} GB", size=22, color=INK, ha="center", va="center")
        used += KV_GB * q
        landed += q >= 1
    q4 = ease(_clip((p - 0.72) / 0.07))
    if q4 > 0:
        x = x0 + (W_GB + FIT * KV_GB) * sc
        y = by - bh - 0.3
        s.box(x + 0.04, y, KV_GB * sc - 0.08, bh, fc=tint(COL["warn"], 0.85), ec=COL["warn"], lw=3, r=0.08,
              alpha=q4)
        if q4 > 0.6:
            s.text(x + KV_GB * sc / 2, y + 0.65, f"chat {FIT + 1}?", size=24, style="bold", color=COL["warn"],
                   ha="center", va="center")
            s.text(x + KV_GB * sc / 2, y + 1.15, f"needs {KV_GB:.1f} GB", size=20, color=COL["warn"],
                   ha="center", va="center")
    if p > 0.8:
        s.text(x0 + (W_GB + FIT * KV_GB) * sc, by + bh + 1.2, f"only {LEFT_GB:.1f} GB left", size=24,
               style="bold", color=COL["warn"])
    s.text(0.6, 7.35, f"conversations that fit: {landed}", size=40, style="bold", color=COL["kv"])
    s.text(17.2, 7.35, f"used {used:.1f} of {GPU_GB:.0f} GB", size=26, color=INK, ha="right")
    if p > 0.9:
        s.text(0.6, 8.2, f"budgets.conversations_that_fit(...) = {FIT}", size=20, style="code", color=MUTED)


# ------------------------------------------------------------------ animation 2: the course roadmap
CHIPS = {"W": ("weights", COL["weights"]), "C": ("compute", COL["compute"]), "KV": ("KV cache", COL["kv"]),
         "P": ("passes", "#7a4fa3")}
# (arc, first episode, last episode, colour, episodes in it, budgets it attacks: chips from the map, Figure 1)
ARCS = [
    ("Foundations", 0, 2, NAVY, "foundations · the GPT-2 block · the three budgets", ("W", "C", "KV")),
    ("Better attention", 3, 7, COL["attn"], "better parts · FlashAttention · sharing K and V · MLA · windows, sinks",
     ("C", "KV")),
    ("Fixed and sparse memory", 8, 9, COL["embed"], "linear attention, DeltaNet, Mamba, hybrids · sparse attention",
     ("KV", "C")),
    ("Experts", 10, 11, COL["mlp"], "Mixture of Experts · better experts", ("C",)),
    ("Frontier", 12, 14, COL["out"], "residual stream · Engram, MTP, diffusion · the frontier, swap by swap",
     ("W", "P")),
]


def draw_roadmap(s: V.Slide, t: float):
    """t runs from 0 to 5: arc i appears as t passes i."""
    s.text(0.6, 0.6, "The course: 15 episodes in five arcs", size=28, style="bold", color=NAVY)
    xs = [1.0 + i * 1.13 for i in range(15)]
    s.rect(xs[0], 1.33, xs[-1] - xs[0], 0.04, "#c9ced8")
    shown = [ease(_clip((t - i) / 0.35)) for i in range(len(ARCS))]
    for ep_no, x in enumerate(xs):
        arc = next(i for i, a in enumerate(ARCS) if a[1] <= ep_no <= a[2])
        s.badge(x, 1.35, ep_no, color=ARCS[arc][3] if shown[arc] > 0.5 else "#c9ced8", size=18)
    for i, (name, lo, hi, col, eps, chips) in enumerate(ARCS):
        q = shown[i]
        if q <= 0:
            continue
        s.rect(xs[lo] - 0.25, 1.78, xs[hi] - xs[lo] + 0.5, 0.08, col, alpha=q)
        y = 2.15 + i * 1.33
        s.box(0.6, y, 16.6, 1.18, fc=tint(col, 0.88), ec=col, lw=1.5, alpha=q)
        s.rect(0.6, y, 0.14, 1.18, col, alpha=q)
        if q < 0.5:
            continue
        rng = f"episodes {lo}–{hi}" if hi - lo > 1 else f"episodes {lo} and {hi}"
        s.rich(1.0, y + 0.1, f"**{name}**  ·  {rng}", size=26, width=10.6)
        s.rich(1.0, y + 0.62, eps, size=20, width=10.6, color=MUTED)
        cx = 17.05 - len(chips) * 1.78
        for tag in chips:
            label, c = CHIPS[tag]
            s.box(cx, y + 0.34, 1.68, 0.5, fc=tint(c, 0.6), ec=c, lw=1.5)
            s.text(cx + 0.84, y + 0.59, label, size=20, style="bold", color=INK, ha="center", va="center")
            cx += 1.78


def roadmap(lo: float, hi: float, cap: float = 5.0):
    """Map beat progress p onto the arc index t, capped so a later arc never shows before its beat.
    lo/hi are tuned so each arc fades in just before its name is spoken (cue times in report.md)."""
    return lambda s, p: draw_roadmap(s, min(lo + (hi - lo) * p, cap))


# ------------------------------------------------------------------ the episode
def _notation_rows(chapter_rows):
    """The chapter's notation table, with the Llama 3.1 8B column recomputed from the config."""
    values = {"T  or  t": f"up to {LONG:,}", "d": f"{CFG.d_model:,}", "L": str(CFG.n_layers),
              "H": str(CFG.n_heads), "hd": str(CFG.head_dim), "H_kv": str(CFG.n_kv_heads),
              "V": f"{CFG.vocab_size:,}", "k": "-", "BF16": f"{budgets.BF16} bytes"}
    rows = []
    for sym, meaning, quoted in chapter_rows:
        if sym not in values:
            raise ValueError(f"notation symbol {sym!r} has no computed value")
        if values[sym] != quoted:
            print(f"WARNING: notation {sym}: code gives {values[sym]!r}, chapter says {quoted!r}")
        rows.append([sym.replace("  or  ", " or "), meaning.replace("(Chapter", "(Episode"), values[sym]])
    return rows


def build() -> Episode:
    doc = record(CHAPTER)
    f_map = doc.figure_by_tag("1")
    idea = doc.of_kind("callout")[0]
    code = doc.of_kind("code")[0]
    notation = _notation_rows(doc.of_kind("table")[0]["rows"])
    if CFG.n_heads * CFG.head_dim != CFG.d_model:
        raise ValueError("H x hd no longer equals d: rewrite the notation check beat")

    ep = Episode("", "Start Here", speech=SPEECH)    # "": no number, so the label and card show just the title
    card = lambda active=None: Still(lambda: V.card_episode("", "Start Here", SUBTITLE, AGENDA, active),  # noqa: E731
                                     full=True)
    sec = lambda k, t, line: Still(lambda: V.card_section(k, t, line), full=True)  # noqa: E731

    # ---- opening
    ep.add("Welcome to LLM Architectures, Step by Step. This is the start here episode: what the course is, how "
           "it is organised, and the one idea behind everything. Every number you will see is computed by a "
           "small NumPy project, and every claim is checked by a test.", card())
    ep.add("Here is the plan. The one idea, how every episode is built, and the running example. Then the map of "
           "the GPT block, and finally the notation and the code.",
           card(0))
    ep.add("Here is the one idea. Almost every large language model released since 2019 is still GPT-2's block: "
           "attention, then an MLP, stacked dozens of times, with a residual stream running through. The labs kept "
           "that block, and swapped pieces of it.",
           Still(lambda: V.slide_callout("idea", "The one idea of the whole course", idea["items"][:2])))
    ep.add("Why swap anything? To spend less of one of three budgets. Weight memory, the bytes that hold the "
           "parameters. Compute per token, the arithmetic every token costs. And the KV cache, memory that grows "
           "with every token of the conversation.",
           Still(lambda: V.slide_list("The three budgets", [
               "**Weight memory**: the bytes that hold the parameters.",
               "**Compute per token**: the arithmetic every token costs.",
               "**KV cache**: memory that grows with every token of the conversation."], "bullets", size=34)))
    ep.add("So for every method in this course, we ask two questions. Which part did they swap? And which budget "
           "did it shrink?", Still(lambda: V.slide_statement(
               "Which part did they swap?  Which budget did it shrink?",
               "Ask both questions of every method in this course.")))
    examples = [["Grouped query attention (Episode 5)", "attention: heads share keys and values", "KV cache"],
                ["Mixture of Experts (Episodes 10 and 11)", "MLP: many MLPs, each token uses a few",
                 "compute per token"]]
    ex_table = lambda hl: Still(lambda: V.slide_table(  # noqa: E731
        ["method", "which part did they swap?", "which budget shrank?"], examples, widths=[2.2, 2.6, 1.4],
        highlight=hl, size=24))
    ep.add("Let us try it once. In episode five, groups of attention heads share keys and values. Part swapped: "
           "attention. Budget shrunk: the KV cache, because fewer keys and values are stored per token.", ex_table(0))
    ep.add("One more. Mixture of Experts replaces the single MLP with many smaller ones, and each token uses only "
           "a few. Part swapped: the MLP. Budget shrunk: compute per token.", ex_table(1))

    # ---- 1. how every episode is built
    s1 = "1  How every episode is built"
    steps = ["**The problem.** What goes wrong, or what costs too much, with the part we have now.",
             "**The idea.** The fix in one or two sentences, usually with an everyday picture.",
             "**Step by step.** The computation in small steps, each with a picture drawn from real arrays "
             "computed by the project's code.",
             "**The numbers.** What it saves, on real model sizes.",
             "**The proof.** The tests that check each claim. Run them yourself, and change things to see them fail."]
    step_slide = lambda i: Still(lambda: V.slide_list("How every episode is built", steps, "steps", active=i,  # noqa: E731
                                                      size=29))
    ep.add("Part one. How every episode is built. Each one follows the same five steps.",
           sec("Part 1", "How every episode is built", "Problem, idea, step by step, numbers, proof"), section=s1)
    ep.add("First, the problem: what goes wrong, or costs too much, with the part we have now. A fix only makes "
           "sense once you feel the pain it removes.", step_slide(0))
    ep.add("Second, the idea: the fix in one or two sentences. It usually comes with an everyday picture to hang "
           "it on.",
           step_slide(1))
    ep.add("Third, the heart of each episode: step by step. Small steps, each with a picture drawn from real "
           "arrays computed by the project's code.", step_slide(2))
    ep.add("Fourth, the numbers: what the fix saves on real model sizes. Very often, we count it in Sam's "
           "conversations, which you are about to meet.", step_slide(3))
    ep.add("And fifth, the proof. Every claim is checked by a test. Run the tests yourself, then change something "
           "and watch them fail.", step_slide(4))

    # ---- 2. Sam's chatbot
    s2 = "2  The running example: Sam's chatbot"
    ep.add("Part two. The running example: Sam's chatbot.",
           sec("Part 2", "The running example: Sam's chatbot", "One model, one GPU, very long conversations"),
           section=s2)
    ep.add(f"This course follows one engineer, Sam. Sam serves Llama 3.1 8B, a model with about {P_B:.2f} billion "
           f"parameters, on one GPU with {GPU_GB:.0f} gigabytes of memory. And Sam wants long conversations, up to "
           f"{LONG:,} tokens each.",
           Still(lambda: V.slide_list("Sam's setup", [
               f"**Model:** Llama 3.1 8B, {P_B:.2f} billion parameters.",
               f"**Hardware:** one GPU with {GPU_GB:.0f} GB of memory.",
               f"**Goal:** conversations of up to {LONG:,} tokens."], "bullets", size=34)))
    ep.add(f"First, the weights must fit. Every parameter is stored in two bytes, so the weights take about "
           f"{W_GB:.1f} gigabytes. That leaves about {FREE_GB:.1f} gigabytes free.",
           Still(lambda: V.slide_equation(
               rf"\mathrm{{weights}} = {P_B:.2f}\,\mathrm{{B}}\times 2\ \mathrm{{bytes}} \approx "
               rf"{W_GB:.1f}\ \mathrm{{GB}}",
               f"{GPU_GB:.0f} GB − {W_GB:.1f} GB leaves **{FREE_GB:.1f} GB** for everything else.")))
    ep.add(f"Second, the KV cache. Every layer keeps a key and a value for every token, so later tokens can look "
           f"back. For Sam's model: 2, for keys and values, times {CFG.n_layers} layers, times "
           f"{CFG.n_kv_heads} key value heads, times {CFG.head_dim} numbers per head, times 2 bytes. That is "
           f"{KIB:.0f} kibibytes for every token.",
           Still(lambda: V.slide_equation(
               rf"2 \times {CFG.n_layers} \times {CFG.n_kv_heads} \times {CFG.head_dim} \times 2\ \mathrm{{bytes}}"
               rf" = {KV_PER_TOKEN:,.0f}\ \mathrm{{bytes}} = {KIB:.0f}\ \mathrm{{KiB}}".replace(",", "{,}"),
               "keys and values × layers × KV heads × head size × bytes, for every token")))
    ep.add(f"Now multiply by one long conversation. {KIB:.0f} kibibytes times {LONG:,} tokens is about "
           f"{KV_GB:.1f} gigabytes, for a single conversation.",
           Still(lambda: V.slide_equation(
               rf"{KIB:.0f}\ \mathrm{{KiB}} \times {LONG:,} \approx {KV_GB:.1f}\ \mathrm{{GB}}".replace(",", "{,}"),
               "The KV cache of **one** long conversation.")))
    ep.add(f"So how many long conversations fit? Watch the memory fill. The weights go in first. Then "
           f"conversations drop in, {KV_GB:.1f} gigabytes each, until a fourth would need {KV_GB:.1f} gigabytes "
           f"and only {LEFT_GB:.1f} are left. The answer is {FIT}.", Anim(anim_gpu, fps=15))
    ep.add(f"Sam's three problems are exactly the three budgets. The weights must fit. Every token costs compute. "
           f"And each long conversation's KV cache costs {KV_GB:.1f} gigabytes. Most episodes end by asking: how "
           f"many of Sam's conversations fit now?",
           Still(lambda: V.slide_statement("How many of Sam's conversations fit now?",
                                           f"Today: **{FIT}**. Weights {W_GB:.1f} GB, KV cache {KV_GB:.1f} GB per "
                                           f"conversation, on one {GPU_GB:.0f} GB GPU.")))

    # ---- 3. the map
    s3 = "3  The map"
    # cameras split the map in gaps between boxes, so no box or label is cut (checked on the contact sheets)
    mid, bottom = (0.0, 0.09, 1.0, 0.588), (0.0, 0.585, 1.0, 1.0)
    ep.add("Part three. The map. This one picture is the whole course.",
           sec("Part 3", "The map", "The GPT block, and the part each episode swaps"), section=s3)
    ep.add("Here is the GPT block. Token ids come in at the top. Then norm, attention, norm and MLP, repeated "
           "for every layer, with the residual stream down the left. At the bottom, "
           "the output head picks the next token.", FigureView(f_map, spot=(0.005, 0.005, 0.43, 0.92)))
    ep.add("Every label on the right is an episode, pinned to the part it replaces. When an episode feels "
           "abstract, come back here and find its label.", FigureView(f_map, spot=(0.455, 0.095, 0.96, 0.83)))
    ep.add("Let us zoom in. At the embedding, episode three changes how positions enter the model, and episode "
           "thirteen adds Engram, a hashed phrase lookup beside the embedding.",
           FigureView(f_map, cam=mid, spot=(0.05, 0.095, 0.955, 0.175)))
    ep.add("Attention is the busiest part. Episode three improves the norms, and episode four makes attention "
           "faster with the same math. Episodes five and six shrink the keys and values it stores. Episodes "
           "seven, eight and nine change which tokens it reads, or replace it with a fixed-size memory.",
           FigureView(f_map, cam=mid, spot=(0.115, 0.215, 0.88, 0.462)))
    ep.add("Just below, in the MLP, episode three swaps in SwiGLU. And episodes ten and eleven replace "
           "the one MLP with many experts, where each token uses only a few.",
           FigureView(f_map, cam=mid, spot=(0.115, 0.50, 0.90, 0.583)))
    ep.add("Now the bottom of the map. Episode twelve rewires the residual stream itself, the blue line on the "
           "left. It adds mHC lanes and attention residuals.",
           FigureView(f_map, cam=bottom, spot=(0.0, 0.592, 0.80, 0.69)))
    ep.add("And episode thirteen changes the output, with multi-token prediction and diffusion. Its purple square "
           "marks a different saving: the number of passes through the model.",
           FigureView(f_map, cam=bottom, spot=(0.05, 0.77, 0.80, 0.85)))
    ep.add("The coloured squares are the budgets. Blue cuts weight memory, orange cuts compute, and green cuts "
           "the KV cache. Labels with no square, like the new norms, improve the block without cutting one of "
           "the three.", FigureView(f_map, cam=bottom, spot=(0.495, 0.915, 0.998, 0.995)))
    ep.add("Now the episodes in order, in five arcs. Foundations, episodes zero to two, builds the "
           "block and defines the three budgets. Better attention, episodes three to seven, cuts compute and the "
           "KV cache. Fixed and sparse memory, episodes eight and nine, goes after the same two budgets in a new "
           "way.", Anim(roadmap(-0.56, 3.32, cap=2.99), fps=15))
    ep.add("Experts, episodes ten and eleven, cuts compute per token. And the frontier, episodes twelve to "
           "fourteen, rewires the stream, adds a new lookup and new outputs, and then shows today's frontier "
           "models swap by swap.", Anim(roadmap(3.1, 6.3), fps=15))

    # ---- 4. notation
    s4 = "4  Notation used everywhere"
    note = lambda hl: Still(lambda: V.slide_table(["symbol", "meaning", "Llama 3.1 8B"], notation,  # noqa: E731
                                                  widths=[1.1, 4.2, 1.5], highlight=hl, size=22))
    ep.add("Part four. A handful of letters appear in every episode, so let us meet them once.", sec("Part 4", "Notation used everywhere", "Nine symbols, with Llama 3.1 8B's values"),
           section=s4)
    ep.add(f"T is the number of tokens so far, the context length: up to {LONG:,} for Sam. A small t means one "
           f"position.", note(0))
    ep.add(f"d is the model width: how many numbers each token carries in the residual stream. For Llama 3.1 8B "
           f"that is {CFG.d_model:,}. L is the number of layers: {CFG.n_layers}.", note(1))
    ep.add(f"H is the number of query heads in each attention layer, {CFG.n_heads} here. And hd, the head "
           f"dimension, is how many numbers each head works with: {CFG.head_dim}.", note(4))
    ep.add(f"A check you can do yourself. {CFG.n_heads} heads times {CFG.head_dim} numbers per head is "
           f"{CFG.n_heads * CFG.head_dim:,}, exactly the model width d.",
           Still(lambda: V.slide_equation(
               rf"H \times hd = {CFG.n_heads} \times {CFG.head_dim} = {CFG.n_heads * CFG.head_dim:,} = d"
               .replace(",", "{,}"), "The heads split each token's numbers between them.")))
    ep.add(f"H_kv is the number of key and value heads: {CFG.n_kv_heads}. It is smaller than H because groups of "
           f"query heads share keys and values, the swap from episode five.", note(5))
    ep.add(f"V is the vocabulary size: {CFG.vocab_size:,} different tokens. Then k is how many items get picked, "
           f"like the top k experts. And BF16 is the two byte format for weights and caches.", note(8))

    # ---- 5. code
    s5 = "5  How to use this course with the code"
    ep.add("Part five. How to follow along in the code.",
           sec("Part 5", "How to use this course with the code", "Run the tests, then break things on purpose"),
           section=s5)
    ep.add("One command runs every test, so every claim in this course is a passing test. You can also run one chapter's tests, regenerate the diagrams, or rebuild the PDF guide.",
           Still(lambda: V.slide_code(code["text"], code["title"], size=22)))
    study = ["Watch an episode, or read its chapter in the PDF.", "Open its module in `src/llm_arch/`.",
             "**Break something on purpose:** remove the causal mask, set a gate to 1, drop the bias.",
             "Run the tests and watch which one fails."]
    ep.add("Here is a good way to study. After an episode, open its module in the llm_arch package and break "
           "something on purpose: remove the causal mask, set a gate to one, or drop a bias. Then watch which test "
           "fails. The appendix of the guide tells you what each test proves.",
           Still(lambda: V.slide_list("A good way to study", study, "steps", size=31)))

    # ---- recap + outro
    ep.add(f"Let us recap. Almost every LLM is still GPT-2's block, with one or two parts swapped to spend less "
           f"weight memory, compute, or KV cache. So ask of every method: which part, and which budget? Sam runs "
           f"Llama 3.1 8B on one {GPU_GB:.0f} gigabyte GPU, and {FIT} long conversations fit today. Every episode "
           f"goes problem, idea, step by step, numbers, proof.",
           Still(lambda: V.slide_callout("recap", "Recap", [
               "Almost every LLM is still **GPT-2's block**, with one or two parts swapped.",
               "Each swap cuts a budget: **weight memory**, **compute per token** or the **KV cache**.",
               f"Sam: Llama 3.1 8B on one {GPU_GB:.0f} GB GPU; **{FIT}** conversations of {LONG:,} tokens fit.",
               "Every episode: problem, idea, step by step, numbers, proof."])),
           section="Recap")
    ep.add("Next, episode zero builds the foundations: vectors, dot products, matrix multiplies, softmax, and the "
           "bytes that decide what a model costs. See you there.",
           Still(lambda: V.card_section("Next: Episode 0", "Foundations",
                                        "Vectors, dot products, matrix multiply, softmax, bytes and the two phases "
                                        "of serving"), full=True))
    return ep
