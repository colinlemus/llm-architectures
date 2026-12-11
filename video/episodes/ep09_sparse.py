"""Episode 9 · Sparse attention: DSA, block sparse, DeepSeek V4 (guide Chapter 9).

Every number below is computed by src/llm_arch/sparse_attention.py with exactly the inputs (seeds, sizes) the
chapter's own figures use, or is quoted from the chapter text (marked "chapter text").
"""
from __future__ import annotations

import matplotlib.patches as mpatches
import numpy as np

from guide import ch_memory
from guide.draw import COL, tint
from llm_arch import budgets
from llm_arch.common import causal_mask
from llm_arch.sparse_attention import (block_select_mask, compress_kv, compressed_sparse_attention,
                                       lightning_indexer, sparse_attention, topk_select_mask)
from tutor import visuals as V
from tutor.episode import Anim, Episode, FigureView, Still
from tutor.recorder import record

KEY, ORDER, CHAPTER = "09", 9, ch_memory.sparse
WORDS = (1350, 2000)

INK, MUTED, NAVY, GOLD, ACCENT = V.INK, V.MUTED, V.NAVY, V.GOLD, V.ACCENT
TITLE = "Sparse attention: DSA, block sparse, DeepSeek V4"
CARD_TITLE = "Sparse attention"          # the full title would wrap onto the card's subtitle
SUBTITLE = "DSA, block sparse and DeepSeek V4: keep every token, read only the few that matter"
AGENDA = ["DSA: a cheap indexer skims everything, then attention reads only the top k",
          "Block sparse: read whole neighbouring blocks, because GPUs love contiguous memory",
          "DeepSeek V4: compress the cache, then read a few summaries plus a window"]


def _runs(row) -> list[tuple[int, int]]:
    """Contiguous runs (first, last) of True cells in a boolean row."""
    runs: list[list[int]] = []
    for j in np.where(row)[0]:
        if runs and j == runs[-1][1] + 1:
            runs[-1][1] = int(j)
        else:
            runs.append([int(j), int(j)])
    return [(a, b) for a, b in runs]


# ------------------------------------------------------------------ 9.1 numbers: same inputs as Figure 9.1
T, TOP = 16, 4
_g = np.random.default_rng(12)
QI, KI = _g.normal(size=(T, 2, 4)), _g.normal(size=(T, 4))
HW = np.abs(_g.normal(size=(T, 2)))
IDX = lightning_indexer(QI, KI, HW)
SEL = topk_select_mask(IDX, TOP)
_q, _k, _v = _g.normal(size=(T, 8)), _g.normal(size=(T, 8)), _g.normal(size=(T, 8))
_, WSP = sparse_attention(_q, _k, _v, SEL)
ROW = 12                                            # the reading token the animation follows
ROW_SCORES = IDX[ROW, :ROW + 1]
PICKS = [int(j) for j in np.where(SEL[ROW])[0]]
BEST = int(np.argmax(ROW_SCORES))                   # the indexer's favourite
ZEROS = [int(j) for j in np.where(ROW_SCORES == 0)[0]]
ATT_BEST = PICKS[int(np.argmax(WSP[ROW, PICKS]))]   # the real attention's favourite among the picks
MAX_READS = int(SEL.sum(1).max())
FULL_ROWS = int(sum(SEL[i].sum() == i + 1 for i in range(T)))   # rows that still read everything they see
TOPK_DSA = 2048                                     # chapter text: "the real attention then reads only the top-k (2,048)"
CTX = budgets.LONG_CONTEXT                          # the context Figure 9.2 is drawn to
RATIO = CTX // TOPK_DSA


def _say_list(nums) -> str:
    nums = [str(n) for n in nums]
    return ", ".join(nums[:-1]) + " and " + nums[-1] if len(nums) > 1 else nums[0]


# ------------------------------------------------------------------ 9.2 numbers: same inputs as Figure 9.3
T2, BLOCK, NBLK = 32, 4, 2
_g2 = np.random.default_rng(3)
_q2, _k2 = _g2.normal(size=(T2, 8)), _g2.normal(size=(T2, 8))
SCAT = topk_select_mask(np.where(causal_mask(T2), _q2 @ _k2.T, -np.inf), BLOCK * NBLK)[T2 - 1]
BLK = block_select_mask(_q2, _k2, BLOCK, NBLK)[T2 - 1]
SCAT_RUNS, BLK_RUNS = _runs(SCAT), _runs(BLK)
N_READ = int(SCAT.sum())
assert N_READ == int(BLK.sum())

# ------------------------------------------------------------------ 9.3 numbers: same inputs as Figure 9.4
T3, R, KK, WIN = 40, 4, 3, 8
_g3 = np.random.default_rng(21)
_k3, _v3 = _g3.normal(size=(T3, 8)), _g3.normal(size=(T3, 8))
_q3 = _k3[9] + _k3[25] + 0.3 * _g3.normal(size=8)
CK, CV, ENDS = compress_kv(_k3, _v3, R)
NG = CK.shape[0]
QPOS = T3 - 1
USABLE = np.where(ENDS <= QPOS)[0]
SCORES3 = CK @ _q3
CHOSEN = [int(c) for c in USABLE[np.argsort(-SCORES3[USABLE], kind="stable")[:KK]]]
_, INFO = compressed_sparse_attention(np.tile(_q3, (T3, 1)), _k3, _v3, R, KK, WIN)
READS3 = int(INFO["reads_per_query"][QPOS])
CACHE3 = int(INFO["cache_entries"])
OVERLAP = (QPOS // R) in CHOSEN and (QPOS // R) * R > QPOS - WIN   # a chosen summary lies inside the window


# ------------------------------------------------------------------ animations
def _cell(ax, x, y, w, h, fc, ec="white", lw=1.0, r=0.06):
    ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                                         lw=lw))


def anim_indexer(s: V.Slide, p: float):
    """One query row of Figure 9.1: skim (scores grow), select (top 4 light up), attend (weights grow)."""
    ax = s.canvas(0.3, 0.15, 17.2, 8.6, (0, 17.2), (0, 8.6))
    x0, cw, base, hmax = 1.75, 0.92, 4.35, 2.55
    top = float(ROW_SCORES.max())
    grow = min(p / 0.5, 1.0) * (ROW + 1)
    picked = p >= 0.56
    attend = min(max((p - 0.7) / 0.22, 0.0), 1.0)
    title = (f"① skim: the indexer scores token {ROW} against every token it can see" if not picked else
             f"② select: keep the {TOP} highest scores" if attend == 0 else
             f"③ attend: ordinary softmax over only those {TOP}")
    ax.text(0.2, 8.2, title, fontsize=26, color=NAVY, fontweight="bold", va="center")
    ax.text(0.2, base + 1.3, "indexer\nscore", fontsize=20, color=MUTED, va="center")
    ax.text(0.2, 3.78, "token", fontsize=20, color=MUTED, va="center")
    for j in range(T):
        x = x0 + j * cw
        if j > ROW:
            _cell(ax, x + 0.04, 3.45, cw - 0.08, 0.65, "#f1f2f5", "#dde1e8")
            ax.text(x + cw / 2, 3.78, str(j), fontsize=20, color="#b6bdc9", ha="center", va="center")
            continue
        on = picked and j in PICKS
        _cell(ax, x + 0.04, 3.45, cw - 0.08, 0.65, tint(GOLD, 0.55) if on else "#ffffff",
              GOLD if on else "#b6bdc9", lw=3 if on else 1.2)
        ax.text(x + cw / 2, 3.78, str(j), fontsize=20, color=INK, ha="center", va="center",
                fontweight="bold" if on else "normal")
        f = min(max(grow - j, 0.0), 1.0)
        if f <= 0:
            continue
        h = ROW_SCORES[j] / top * hmax * f
        col = GOLD if on else ("#c9ced8" if picked else COL["warn"])
        ax.add_patch(mpatches.Rectangle((x + 0.14, base), cw - 0.28, max(h, 0.0), fc=col, ec="none"))
        if f >= 1:
            ax.text(x + cw / 2, base + h + 0.12, f"{ROW_SCORES[j]:.2f}", fontsize=19, ha="center", va="bottom",
                    color=INK if (on or not picked) else "#9aa1ad", fontweight="bold" if on else "normal")
    ax.plot([x0, x0 + (ROW + 1) * cw], [base, base], color="#888", lw=1)
    ax.text(x0 + (ROW + 2.5) * cw, 4.75, "future:\nnot visible", fontsize=20, color=MUTED, ha="center", va="center")
    if attend > 0:
        bx0, bx1 = x0, x0 + (ROW + 1) * cw
        _cell(ax, bx0, 2.3, bx1 - bx0, 0.62, tint(COL["attn"], 0.85), COL["attn"], lw=1.6, r=0.1)
        ax.text((bx0 + bx1) / 2, 2.61, f"softmax attention over these {TOP} keys and values only", fontsize=20,
                ha="center", va="center", color=INK)
        wmax = float(WSP[ROW, PICKS].max())
        for j in PICKS:
            xc = x0 + j * cw + cw / 2
            ax.plot([xc, xc], [3.45, 2.92], color=GOLD, lw=3)
            h = WSP[ROW, j] / wmax * 1.15 * attend
            ax.add_patch(mpatches.Rectangle((xc - 0.3, 2.15 - h), 0.6, h, fc=COL["attn"], ec="none"))
            if attend >= 1:
                ax.text(xc, 2.15 - h - 0.12, f"{WSP[ROW, j]:.2f}", fontsize=20, ha="center", va="top",
                        color=COL["attn"], fontweight="bold")
        ax.text(0.2, 1.45, "attention\nweight", fontsize=20, color=MUTED, va="center")
    if attend >= 1:
        ax.text(16.7, 1.2, f"reads {len(PICKS)} of {ROW + 1} visible tokens", fontsize=24, ha="right",
                color=NAVY, fontweight="bold")
        ax.text(16.7, 0.5, f"weights add up to {WSP[ROW, PICKS].sum():.2f}", fontsize=22, ha="right", color=MUTED)


def anim_cost(s: V.Slide, p: float):
    """Context grows to 128k: full attention's reads climb, DSA's flatten at k (the camera zooms out)."""
    n = max(CTX * p ** 2, 1.0)
    xmax = max(n * 1.12, 6000.0) / 1e3
    ax = V.style_axes(s.axes(1.5, 0.5, 9.6, 6.9), 18)
    t = np.linspace(0, n, 400)
    ax.plot(t / 1e3, t / 1e3, color=COL["warn"], lw=4, label="full attention: every past token")
    ax.plot(t / 1e3, np.minimum(t, TOPK_DSA) / 1e3, color=COL["attn"], lw=4, label=f"DSA: at most {TOPK_DSA:,}")
    ax.scatter([n / 1e3, n / 1e3], [n / 1e3, min(n, TOPK_DSA) / 1e3], s=160, color=[COL["warn"], COL["attn"]],
               zorder=3)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, xmax)
    ax.set_xlabel("context (thousand tokens)", fontsize=19, color=MUTED)
    ax.set_ylabel("tokens read per new token (thousands)", fontsize=19, color=MUTED)
    ax.legend(fontsize=19, frameon=False, loc="upper left")
    dsa = min(n, TOPK_DSA)
    s.text(12.0, 1.0, f"context: {n:,.0f} tokens", size=28, style="bold", color=INK)
    s.text(12.0, 2.1, "full attention reads", size=22, color=MUTED)
    s.text(12.0, 2.75, f"{n:,.0f}", size=34, style="bold", color=COL["warn"])
    s.text(12.0, 3.65, "DSA's main attention reads", size=22, color=MUTED)
    s.text(12.0, 4.3, f"{dsa:,.0f}", size=34, style="bold", color=COL["attn"])
    s.text(12.0, 5.35, f"{n / dsa:.0f}× fewer" if n > TOPK_DSA * 1.05 else "the same, so far", size=32,
           style="bold", color=NAVY)
    s.rich(12.0, 6.2, "The indexer still skims every token, but with a few small heads in cheap 8-bit math.",
           size=20, color=MUTED, width=5.4)


def anim_gather(s: V.Slide, p: float):
    """Figure 9.3's two read patterns fetched run by run: 5 scattered trips versus 2 block trips."""
    ax = s.canvas(0.3, 0.15, 17.2, 8.6, (0, 17.2), (0, 8.6))
    x0, cw = 0.9, 0.48
    clock = p * (len(SCAT_RUNS) + 0.6)
    rows = [(SCAT, SCAT_RUNS, 6.6, f"DSA-style top {N_READ}: scattered single tokens", False),
            (BLK, BLK_RUNS, 3.2, f"block sparse, {NBLK} blocks of {BLOCK}: contiguous runs", True)]
    for m, runs, y, name, ticks in rows:
        ax.text(x0, y + 1.25, name, fontsize=24, fontweight="bold", color=INK, va="center")
        done = min(int(clock), len(runs))
        cur = runs[done] if done < len(runs) else None
        fetched = {j for a, b in runs[:done] for j in range(a, b + 1)}
        for j in range(T2):
            x = x0 + j * cw
            if j in fetched:
                fc, ec, lw = COL["attn"], "white", 1.0
            elif cur is not None and cur[0] <= j <= cur[1]:
                fc, ec, lw = tint(GOLD, 0.35), GOLD, 3.0
            elif m[j]:
                fc, ec, lw = tint(COL["attn"], 0.8), COL["attn"], 1.5
            else:
                fc, ec, lw = "#eceef2", "white", 1.0
            _cell(ax, x + 0.03, y, cw - 0.06, 0.62, fc, ec, lw, r=0.04)
            if ticks and j % BLOCK == 0:
                ax.plot([x, x], [y - 0.12, y + 0.74], color=INK, lw=1.2)
        for a, b in runs[:done] + ([cur] if cur is not None else []):
            xa, xb = x0 + a * cw + 0.03, x0 + (b + 1) * cw - 0.03
            ax.plot([xa, xa, xb, xb], [y + 0.72, y + 0.86, y + 0.86, y + 0.72],
                    color=GOLD if (a, b) == cur else "#b6bdc9", lw=3)
        trips = done + (1 if cur is not None else 0)
        ax.text(x0, y - 0.5, f"trips to memory: {trips}", fontsize=22, color=NAVY, fontweight="bold", va="center")
        if cur is None:
            ax.text(x0 + T2 * cw, y - 0.5, f"done: {int(m.sum())} tokens read in {len(runs)} trips", fontsize=22,
                    ha="right", color=COL["out"], fontweight="bold", va="center")
    ax.text(x0, 1.0, f"Same {N_READ} tokens read in both rows. Picture each contiguous run as one trip to memory.",
            fontsize=22, style="italic", color=MUTED, va="center")


def anim_v4(s: V.Slide, p: float):
    """Figure 9.4 built up: compress groups of 4, score the summaries, keep the top 3, add the window, count."""
    ax = s.canvas(0.3, 0.15, 17.2, 8.6, (0, 17.2), (0, 8.6))
    x0, cw = 0.6, 0.4
    ncomp = min(p / 0.3, 1.0) * NG
    scored = min(max((p - 0.32) / 0.2, 0.0), 1.0)
    picked, window, tally = p >= 0.56, p >= 0.7, p >= 0.84
    title = (f"① compress: every {R} tokens become 1 summary" if scored == 0 else
             "② score the summaries against the query" if not picked else
             f"③ keep the top {KK} summaries" if not window else
             f"④ add the last {WIN} exact tokens, then one softmax over everything")
    ax.text(0.2, 8.25, title, fontsize=26, color=NAVY, fontweight="bold", va="center")
    ax.text(x0, 7.45, f"{T3} tokens; the query is the last one (position {QPOS})", fontsize=20, color=MUTED,
            va="center")
    ty = 6.6
    for j in range(T3):
        gid = j // R
        if window and j > QPOS - WIN:
            fc = COL["out"]
        elif picked and gid in CHOSEN:
            fc = COL["attn"]
        else:
            fc = "#eceef2"
        _cell(ax, x0 + j * cw + 0.02, ty, cw - 0.04, 0.45, fc, r=0.03)
    if window:
        xa, xb = x0 + (QPOS - WIN + 1) * cw, x0 + T3 * cw
        ax.plot([xa, xa, xb, xb], [ty + 0.52, ty + 0.65, ty + 0.65, ty + 0.52], color=COL["out"], lw=3)
        ax.text(xb, 7.45, f"exact window, w = {WIN}", fontsize=20, color=COL["out"], fontweight="bold",
                ha="right", va="center")
    sy, sw, base, scale = 5.25, 1.1, 3.55, 0.12
    for gi in range(NG):
        f = min(max(ncomp - gi, 0.0), 1.0)
        if f <= 0:
            continue
        gx0, gx1 = x0 + gi * R * cw, x0 + (gi + 1) * R * cw
        cx = (gx0 + gx1) / 2
        on = picked and gi in CHOSEN
        lc = GOLD if on else "#b6bdc9"
        ax.plot([gx0 + 0.04, cx - sw / 2 * f], [ty - 0.05, sy + 0.5], color=lc, lw=1.6)
        ax.plot([gx1 - 0.04, cx + sw / 2 * f], [ty - 0.05, sy + 0.5], color=lc, lw=1.6)
        _cell(ax, cx - sw / 2 * f, sy, sw * f, 0.5, tint(COL["attn"], 0.55) if on else "#dfe3ea",
              GOLD if on else "#b6bdc9", lw=3 if on else 1.2, r=0.06)
        if f >= 1:
            ax.text(cx, sy + 0.25, f"s{gi}", fontsize=20, ha="center", va="center", color=INK,
                    fontweight="bold" if on else "normal")
        if scored > 0:
            v = SCORES3[gi] * scored
            h = v * scale
            ax.add_patch(mpatches.Rectangle((cx - 0.35, base if h >= 0 else base + h), 0.7, abs(h),
                                            fc=GOLD if on else ("#c9ced8" if picked else COL["grey"]), ec="none"))
            if scored >= 1:
                ax.text(cx, base + h + (0.1 if h >= 0 else -0.1), f"{SCORES3[gi]:+.1f}", fontsize=19, ha="center",
                        va="bottom" if h >= 0 else "top", color=INK if (on or not picked) else "#9aa1ad")
    if scored > 0:
        ax.plot([x0, x0 + T3 * cw], [base, base], color="#888", lw=1)
    if tally:
        ax.text(x0, 1.55, f"reads:   {KK} summaries + {WIN} exact tokens = {READS3} entries   (full attention: {T3})",
                fontsize=24, color=NAVY, fontweight="bold", va="center")
        ax.text(x0, 0.7, f"stores:  {NG} summaries + {WIN} window tokens = {CACHE3} entries   (full attention: {T3})",
                fontsize=24, color=INK, va="center")


# ------------------------------------------------------------------ the episode
def build() -> Episode:
    doc = record(CHAPTER)
    f_dsa, f_reads, f_block, f_v4 = (doc.figure_by_tag(t) for t in ("9.1", "9.2", "9.3", "9.4"))
    ep = Episode("9", TITLE, speech=[
        (r"\bDSA\b", "D S A"), (r"\bMiniMax\b", "mini max"), (r"\btop-k\b", "top K"), (r"\bKV\b", "K V"),
        (r"\bMQA\b", "M Q A"), (r"\bMLP\b", "M L P"), (r"\bV3\.2\b", "V three point two"), (r"\bV4\b", "V four"),
        (r"\bM3\b", "M three"), (r"\bM2\b", "M two"), (r"\bGLM\b", "G L M"), (r"\bK3\.1\b", "K three point one"),
        (r"\bReLU\b", "ray loo"), (r"\bLongCat\b", "long cat"), (r"\bGPUs\b", "G P Us"), (r"\bGPU\b", "G P U"),
        (r"\bDeepSeek\b", "Deep Seek")])
    card = lambda active=None: Still(lambda: V.card_episode("9", CARD_TITLE, SUBTITLE, AGENDA, active), full=True)  # noqa: E731
    sec = lambda k, t, line: Still(lambda: V.card_section(k, t, line), full=True)  # noqa: E731

    # ---- introduction
    ep.add("Welcome to episode nine, sparse attention. Last time we squeezed the whole past into one small, "
           "blurry memory. Today we take the opposite bet. We keep every single token in the cache, but each new "
           "token reads only the few that matter.", card())
    ep.add("Here is the plan. First, DSA, DeepSeek Sparse Attention. A tiny, cheap scorer skims every past token, "
           "and the real attention reads only the top k.", card(0))
    ep.add("Second, block sparse attention, from MiniMax. Same idea, but it reads whole blocks of neighbouring "
           "tokens, because GPUs are much faster at reading memory in long runs.", card(1))
    ep.add("And third, DeepSeek V4, which combines nearly every idea in this series. It shrinks the cache and "
           "the reading at the same time.", card(2))
    ep.add("First, a quick look back. From episodes zero and two: every decode step reads the whole KV cache, so "
           "long contexts get slow and memory hungry. From episode five: all heads can share one key and value "
           "head. And episodes seven and eight saved memory by throwing information away, with a sliding window "
           "or a fixed-size memory. Today, nothing is thrown away.",
           Still(lambda: V.slide_callout("recap", "Last time", [
               "**Episodes 0 and 2:** every decode step reads the whole KV cache.",
               "**Episode 5:** all heads can share **one** key/value head (MQA).",
               "**Episodes 7 and 8:** a sliding window or a fixed-size memory *throws information away*.",
               "**Today:** keep every token, but *read* only a few."])))

    # ---- 9.1
    s1 = "9.1  DSA: DeepSeek Sparse Attention"
    ep.add("Part one. DSA, DeepSeek Sparse Attention, introduced with DeepSeek V3.2 in late 2025.",
           sec("Part 1", "DSA: DeepSeek Sparse Attention", "DeepSeek V3.2, late 2025: skim everything cheaply, "
               "then read only the top k"), section=s1)
    ep.add("Here is the hard part. To know which tokens matter, it seems you must look at all of them. But looking "
           "at all of them is exactly the cost we want to avoid. The trick is to look twice: once, very cheaply, "
           "at everything, and then carefully at only a few.",
           Still(lambda: V.slide_statement("Choose **which** tokens to read, without reading them all",
                                           "Look cheaply at everything, then carefully at a few.", size=34)))
    ep.add("Picture a researcher in a huge library. They do not read every book to answer one question. They "
           "skim the catalogue cards, which is fast, pull the few most promising books, and read only those. "
           "DSA's catalogue is called the lightning indexer.",
           Still(lambda: V.slide_callout("analogy", "Picture it", [
               "Skim the **catalogue cards** of every book: fast and cheap.",
               "Pull the few most promising books and **read only those** carefully.",
               "DSA's catalogue is the **lightning indexer**."])))
    steps = ["**Skim.** The indexer scores the new token against every past token (cheap: small heads, low "
             "precision).",
             "**Select.** Keep the k highest-scoring past tokens.",
             "**Attend.** Run ordinary softmax attention over only those k tokens' keys and values."]
    ep.add("DSA works in three steps. Step one, skim. The lightning indexer scores the new token against every "
           "past token. It is cheap on purpose: just a few small heads, low precision eight-bit math, and a ReLU.",
           Still(lambda: V.slide_list("DSA in three steps", steps, "steps", active=0)))
    ep.add("Step two, select. Keep the k past tokens with the highest scores. In DeepSeek V3.2, k is two thousand "
           "and forty eight.", Still(lambda: V.slide_list("DSA in three steps", steps, "steps", active=1)))
    ep.add("Step three, attend. Run ordinary softmax attention, the same kind we built in episode one, but over "
           "only those k tokens' keys and values. Every other token is simply skipped.",
           Still(lambda: V.slide_list("DSA in three steps", steps, "steps", active=2)))
    ep.add("Here is the indexer's score for new token t and past token s. Each indexer head takes a dot product "
           "between its small query and the past token's small key. A ReLU clips negative results to zero. Then "
           "a learned weight says how much to trust each head, and the heads are added up.",
           Still(lambda: V.slide_equation(
               r"I_{t,s} = \sum_{h} w_{t,h}\;\mathrm{ReLU}\left(q^{idx}_{t,h}\cdot k^{idx}_{s}\right)",
               "Per indexer head h: a small dot product, clipped at zero, weighted, then summed over heads.")))
    ep.add("Two details matter. Because of the ReLU, a score is never negative: a past token is either somewhat "
           "relevant, or it scores exactly zero. And there is no softmax inside the indexer. It only has to rank "
           "the tokens, not share anything out, so it can stay tiny.",
           Still(lambda: V.slide_callout("idea", "Two details", [
               "**ReLU:** scores are never negative. Irrelevant tokens score exactly 0.",
               "**No softmax in the indexer:** it only has to *rank* tokens, so it can stay tiny."])))
    ep.add(f"Let us watch it on real numbers from the project's code: sixteen tokens, top {TOP}. We follow token "
           f"{ROW}. First the indexer scores the {ROW + 1} tokens it can see. Token {BEST} gets the highest score, "
           f"{ROW_SCORES[BEST]:.2f}, and token {_say_list(ZEROS)} scores exactly zero. Then the {TOP} highest light "
           f"up: tokens {_say_list(PICKS)}. Only those {TOP} go into the real attention.",
           Anim(anim_indexer, fps=15))
    ep.add(f"Now look at the attention weights at the bottom. The indexer liked token {BEST} best, but the real "
           f"attention gives it only {WSP[ROW, BEST]:.2f}, and gives the most, {WSP[ROW, ATT_BEST]:.2f}, to token "
           f"{ATT_BEST}. That is fine. The indexer only decides who gets into the room. The real attention still "
           "decides how much each one counts.", Anim(anim_indexer, dur=0.1))
    ep.add("Here is the same computation for every row at once. Rows are reading tokens, and columns are past "
           "tokens. Panel one shows the indexer scores. The upper right is empty because no token sees its "
           "future, and the many pale cells are scores at or near zero.",
           FigureView(f_dsa, cam=(0.0, 0.0, 0.30, 1.0)))
    ep.add(f"Panel two keeps the top {TOP} in each row. The first {FULL_ROWS} rows keep everything they can see, "
           f"because they have {TOP} tokens or fewer to choose from. After that, every row keeps exactly {TOP}, and "
           "they are scattered: not simply the nearest tokens.",
           FigureView(f_dsa, cam=(0.335, 0.0, 0.665, 1.0)))
    ep.add(f"Panel three is the real attention, run only over the chosen cells. Every row reads at most "
           f"{MAX_READS} tokens, and its shares still add up to one, because the softmax runs over just those.",
           FigureView(f_dsa, cam=(0.70, 0.0, 1.0, 1.0)))
    ep.add(f"Follow row {ROW} across all three panels: its scores, its {TOP} picks, and the attention weights we "
           "just watched being computed. Same row, same numbers.",
           FigureView(f_dsa, spot=(0.0, 0.76, 1.0, 0.82)))
    ep.add(f"Now the payoff. This chart counts how many past tokens the main attention reads for each new token, "
           f"as the context grows to {CTX:,} tokens. Full attention reads all of them, so its line climbs forever. "
           "DSA's line stops at two thousand and forty eight.", FigureView(f_reads))
    ep.add("Watch the two grow side by side. Up to two thousand and forty eight tokens the lines are identical: "
           "DSA simply reads everything. Past that point, DSA goes flat while full attention keeps climbing. At "
           f"the full context, full attention reads {RATIO} times more tokens for every new token.",
           Anim(anim_cost, fps=15))
    ep.add("There is a catch. The indexer still touches every past token, so its cost does keep growing. But it "
           "is tiny, a few small heads in eight-bit math. So the total cost per token stays nearly flat as the "
           "context grows.",
           Still(lambda: V.slide_statement("The expensive attention stops growing at **k** tokens",
                                           "The indexer still touches every token, but it is tiny.")))
    ep.add("The idea has spread quickly. GLM 5 uses it with top two thousand and forty eight, and reports a "
           "128 thousand token context at half the GPU cost. Kimi K3.1, Mistral Large 4 and LongCat 2.5 have "
           "adopted it too.",
           Still(lambda: V.slide_list("Who uses DSA", [
               "**GLM 5:** top-2,048; 128k context at half the GPU cost (as reported)",
               "**Kimi K3.1**", "**Mistral Large 4**", "**LongCat 2.5**"], "bullets")))
    ep.add("As always, tests check the claims. The indexer's scores are causal and never negative. Top k never "
           "reads more than k keys per query. When k is at least as long as the text, it is exactly full "
           "attention. And when attention is peaked, a good indexer loses almost nothing, far less than picking "
           "k tokens at random.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_indexer_scores_are_causal_and_use_relu`, `test_topk_reads_at_most_k_keys_per_query`",
               "`test_topk_larger_than_text_is_full_attention`: with k ≥ T it is exactly full attention.",
               "`test_a_good_indexer_makes_topk_nearly_exact`: far better than k random tokens."], size=24)))

    # ---- 9.2
    s2 = "9.2  Block sparse: MiniMax Sparse Attention"
    ep.add("Part two. Block sparse attention, from MiniMax M3.",
           sec("Part 2", "Block sparse: MiniMax Sparse Attention", "MiniMax M3: pick whole blocks of neighbouring "
               "tokens"), section=s2)
    ep.add("DSA has a hidden problem. Its picks are scattered single tokens: one here, another far away. And GPUs "
           "fetch scattered bits of memory slowly. They are fast at reading long, contiguous runs.",
           Still(lambda: V.slide_statement("GPUs read **long contiguous runs** fast, and **scattered single "
                                           "tokens** slowly", "DSA's picks are scattered.")))
    ep.add("Think of a warehouse picker. Eight items from eight different aisles means eight walks. Two shelves of "
           "four neighbouring items means two walks, even though both orders hold eight items.",
           Still(lambda: V.slide_callout("analogy", "Picture it", [
               "8 items from 8 different aisles: **8 walks**.",
               "2 shelves of 4 neighbouring items: **2 walks**. Same 8 items."])))
    ep.add("So MiniMax M3 scores blocks instead of tokens. It cuts the past into blocks of 128 neighbouring "
           "tokens, scores each block by its average key, and reads whole blocks, always including the query's "
           "own block. According to the published results, M3 decodes fifteen times faster than M2 at a million "
           "tokens.",
           Still(lambda: V.slide_list("Block sparse, step by step", [
               "Cut the past into **blocks of 128** neighbouring tokens.",
               "Score each block against the query using the block's **average key**.",
               "Read **whole blocks**: the query's own block plus the best-scoring earlier ones.",
               "Reported: decoding **15× faster than M2 at a million tokens**."], "steps")))
    ep.add(f"Here is the difference in real code, on {T2} tokens with the same budget of {N_READ} reads. The top row "
           f"is DSA-style top {N_READ}. The last token reads single tokens spread all the way from token "
           f"{SCAT_RUNS[0][0]} to token {SCAT_RUNS[-1][1]}.", FigureView(f_block, spot=(0.0, 0.0, 1.0, 0.29)))
    ep.add(f"The bottom row is block sparse, with {NBLK} blocks of {BLOCK}. The last token reads its own block, "
           f"tokens {BLK_RUNS[-1][0]} to {BLK_RUNS[-1][1]}, plus the best earlier block, tokens {BLK_RUNS[0][0]} "
           f"to {BLK_RUNS[0][1]}. The same {N_READ} tokens of reading, in two contiguous runs.",
           FigureView(f_block, spot=(0.0, 0.31, 1.0, 0.62)))
    ep.add(f"Now picture each contiguous run as one trip to memory, and watch both rows fetch their {N_READ} "
           f"tokens. The scattered picks need {len(SCAT_RUNS)} trips, because only a few happen to sit side by "
           f"side. The blocks need just {len(BLK_RUNS)}. Same amount of reading, far fewer trips.",
           Anim(anim_gather, fps=15))
    ep.add("One warning, for both DSA and block sparse. Neither of them shrinks the cache. Every key is kept, "
           "because any of them could be picked by the next token. They cut the reading, meaning compute and "
           "memory traffic, but not the storage.",
           Still(lambda: V.slide_callout("warn", "Watch out", [
               "Neither DSA nor block sparse shrinks the **cache**: every key is kept, because any of them could "
               "be picked next.",
               "They cut the **reading** (compute and memory traffic), not the **storage**."])))
    ep.add("The tests check that block sparse always selects whole contiguous blocks, and that with every block "
           "selected, it becomes exactly full attention.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_block_sparse_selects_whole_contiguous_blocks`",
               "`test_block_sparse_with_every_block_is_full_attention`"])))

    # ---- 9.3
    s3 = "9.3  DeepSeek V4: shrink the cache and the reading"
    ep.add("Part three. DeepSeek V4, from April 2026, which shrinks the cache and the reading.",
           sec("Part 3", "DeepSeek V4: shrink the cache and the reading", "April 2026: compress, select, add a "
               "window"), section=s3)
    v4 = ["All heads share **one** key/value head (like MQA, Episode 5), four times wider than a normal head.",
          "**Compressed sparse attention** (half the layers): every 4 tokens are squeezed into 1 learned summary "
          "entry, and an indexer reads the best 1,024 entries.",
          "**Heavily compressed attention** (the other half): every 128 tokens become 1 entry, and all entries "
          "are read.",
          "A **sliding window** of the last 128 exact tokens keeps nearby text sharp.",
          "Result at 1M tokens: **27 %** of V3.2's compute per token and **10 %** of its KV cache."]
    vt = "DeepSeek V4 combines nearly every idea so far"
    ep.add("DeepSeek V4 combines nearly every idea in this series. First, all heads share one key and value head, "
           "like multi query attention from episode five. That one head is four times wider than a normal head.",
           Still(lambda: V.slide_list(vt, v4, "bullets", active=0)))
    ep.add("Second, compressed sparse attention, in half of the layers. Every four tokens are squeezed into one "
           "learned summary entry, and an indexer, like DSA's, reads the best one thousand and twenty four "
           "entries.", Still(lambda: V.slide_list(vt, v4, "bullets", active=1)))
    ep.add("Third, heavily compressed attention, in the other half. There, every 128 tokens become one entry, and "
           "all of the entries are read. That is affordable, because there are so few of them.",
           Still(lambda: V.slide_list(vt, v4, "bullets", active=2)))
    ep.add("Fourth, a sliding window of the last 128 exact tokens, like episode seven, so nearby text stays "
           "sharp.", Still(lambda: V.slide_list(vt, v4, "bullets", active=3)))
    ep.add("The result, as reported at a million tokens: twenty seven percent of V3.2's compute per token, and "
           "just ten percent of its KV cache.", Still(lambda: V.slide_list(vt, v4, "bullets", active=4)))
    v4s = ["**Compress.** Each complete group of r tokens becomes one entry: a learned weighted average of its keys "
           "(and of its values). A group can only be used once all its tokens are in the past.",
           "**Select.** Score the summaries against the query and keep the top-k (compressed sparse), or keep them "
           "all (heavily compressed).",
           "**Add the window.** Append the last w exact tokens.",
           "**One softmax** over summaries + window together."]
    ep.add("Here is how one read works. Step one, compress. Each complete group of r tokens becomes one entry: a "
           "learned weighted average of its keys, and of its values. A group is only used once all of its tokens "
           "are in the past, so no summary ever peeks at the future.",
           Still(lambda: V.slide_list("One DeepSeek V4-style read", v4s, "steps", active=0)))
    ep.add("Step two, select. Score the summaries against the query, and keep the top k. In the heavily "
           "compressed layers, simply keep them all.",
           Still(lambda: V.slide_list("One DeepSeek V4-style read", v4s, "steps", active=1)))
    ep.add("Step three, add the window: append the last w exact tokens. And step four: run one softmax over the "
           "summaries and the window together, so they compete for the same attention.",
           Still(lambda: V.slide_list("One DeepSeek V4-style read", v4s, "steps", active=3)))
    ep.add(f"Let us watch a small version with real code: {T3} tokens, groups of {R}, the top {KK} summaries, and "
           f"a window of {WIN}. First, compress: every {R} tokens become one summary, {NG} in all. Next, the query "
           f"scores the summaries, and the best {KK} light up. Finally, the window adds the last {WIN} tokens, "
           "exactly as they are.", Anim(anim_v4, fps=15))
    ep.add(f"Now count. The query reads {KK} summaries plus {WIN} exact tokens: {READS3} entries instead of {T3}. "
           f"And the cache stores {NG} summaries plus the window: {CACHE3} entries instead of {T3}. Both the "
           "reading and the storage shrank.", Anim(anim_v4, dur=0.1))
    ep.add("Here is the chapter's figure of the same read. Grey cells are skipped tokens. Purple cells sit inside "
           "the chosen summaries, and the green cells are the exact window.", FigureView(f_v4))
    if OVERLAP:
        ep.add(f"One detail is worth spotting. The rightmost chosen summary covers the newest {R} tokens, which the "
               "window already holds exactly. It still counts as one entry of its own, so the total stays "
               f"{KK} plus {WIN}, which is {READS3}.",
               FigureView(f_v4, cam=(0.615, 0.24, 1.0, 1.0), spot=(0.885, 0.32, 1.0, 0.58)))
    ep.add(f"So the tally reads {KK} summaries plus {WIN} tokens, {READS3} entries. Compare that with DSA, which "
           f"would still keep all {T3} keys in its cache.",
           FigureView(f_v4, cam=(0.615, 0.24, 1.0, 1.0), spot=(0.62, 0.72, 0.995, 0.97)))
    ep.add("The tests pin this down too. Compression turns r tokens into one entry, and with an even mix, that "
           "entry is exactly the mean. A V4-style read never goes beyond top k plus the window. Summaries never "
           "peek at the future. And with a ratio of one, it reduces to full attention.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_compression_turns_ratio_tokens_into_one_entry`, "
               "`test_compressed_entry_with_uniform_mix_is_the_mean`",
               "`test_v4_style_read_is_bounded_by_topk_plus_window`",
               "`test_compressed_summaries_never_peek_at_the_future`",
               "`test_compressed_sparse_reduces_to_full_attention_at_ratio_one`"], size=24)))
    ep.add("Let us line the three up. DSA and block sparse keep every token in the cache and cut the reading. "
           "DeepSeek V4 cuts both: it compresses the cache into summaries, then reads only a few of them, plus a "
           "window.",
           Still(lambda: V.slide_table(["", "cache stores", "each new token reads", "how it picks"], [
               ["full attention", "every token", "every token", "nothing to pick"],
               ["DSA", "every token", "the top 2,048 tokens", "lightning indexer"],
               ["block sparse", "every token", "whole blocks of 128", "each block's average key"],
               ["DeepSeek V4", "summaries (4 → 1 or 128 → 1) + window", "top 1,024 summaries (or all) + 128-token "
                "window", "indexer over summaries"]], widths=[1.4, 2.2, 2.4, 2.0], size=22, highlight=3)))

    # ---- recap
    ep.add("Let us recap. Sparse attention keeps every token, but reads only the few that matter. DSA's lightning "
           "indexer skims every past token cheaply, and the real attention reads only the top k, so its cost "
           "stops growing at k. Block sparse reads whole contiguous blocks, because GPUs fetch long runs fast. "
           "Neither shrinks the cache. DeepSeek V4 does: it compresses groups of tokens into summaries, and reads "
           "a few of them plus an exact window.",
           Still(lambda: V.slide_callout("recap", "Recap", [
               "**DSA:** a cheap lightning indexer skims everything; attention reads only the top k.",
               "The expensive attention stops growing at **k**; the indexer is tiny.",
               "**Block sparse:** read whole contiguous blocks, because GPUs love long runs.",
               "Neither shrinks the cache. **DeepSeek V4** compresses it, then reads a few summaries + a window."])),
           section="Recap")
    ep.add("Every trick so far has been about attention. In the next episode we turn to the other half of the "
           "block, the MLP, and meet Mixture of Experts, where each token uses only a few of the model's weights. "
           "See you there.",
           Still(lambda: V.card_section("Next: Episode 10", "Mixture of Experts",
                                        "Each token uses only a few of the model's weights"), full=True))
    return ep
