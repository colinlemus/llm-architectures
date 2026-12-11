"""Episode 13 · New lookup and new output: Engram, MTP, diffusion (guide Chapter 13).

Every number is computed here from llm_arch.engram / llm_arch.mtp / llm_arch.diffusion, using the exact
inputs of the chapter's own figures (scripts/guide/ch_frontier.py::lookup_and_output), or quoted from the
chapter text.
"""
from __future__ import annotations

import numpy as np

from guide import ch_frontier
from guide.ch_frontier import MASK, _oracle
from guide.draw import COL, tint
from llm_arch.diffusion import masked_diffusion_decode
from llm_arch.engram import EngramMemory, ngram_hash
from llm_arch.mtp import expected_tokens_per_pass, greedy_decode, speculative_decode, verify_drafts
from tutor import visuals as V
from tutor.episode import Anim, Episode, FigureView, Still
from tutor.recorder import record

KEY, ORDER, CHAPTER = "13", 13, ch_frontier.lookup_and_output
WORDS = (1500, 2150)
TITLE = "New lookup and new output: Engram, MTP, diffusion"
CARD_TITLE = "New lookup and new output"     # the full TITLE wraps onto the subtitle line of the card
SUBTITLE = "Engram, MTP and diffusion: a phrase book at the entrance, drafts at the exit, a block at once"
AGENDA = ["Engram: a giant phrase book at the entrance", "Multi-token prediction: draft ahead, verify in one pass",
          "Diffusion: fill a whole block of text at once"]

INK, MUTED, NAVY, GOLD, ACCENT = V.INK, V.MUTED, V.NAVY, V.GOLD, V.ACCENT
GOOD, BAD = COL["out"], COL["warn"]

SPEECH = [(r"\bEngram\b", "en gram"), (r"\bMTP\b", "M T P"), (r"\b2-gram", "two gram"), (r"\b3-gram", "three gram"),
          (r"\bn-gram", "N gram"), (r"\bDeepSeek\b", "Deep Seek"), (r"\bStepFun\b", "Step Fun"),
          (r"\bV3\b", "V three"), (r"\bV4\.1\b", "V four point one"), (r"\bH100\b", "H one hundred"),
          (r"\bKV\b", "K V"), (r"\bGPT-2\b", "G P T two")]

# ------------------------------------------------------------------ numbers: Engram (same inputs as Figure 13.1)
TABLE = 4096
E_WORDS = ["Diana", ",", "Princess", "of", "Wales", "met", "the", "Princess", "of", "Wales"]
E_IDS = [17, 3, 41, 9, 58, 22, 5, 41, 9, 58]
R2 = [ngram_hash(E_IDS[i - 1:i + 1], TABLE, seed=2) if i >= 1 else None for i in range(len(E_IDS))]
R3 = [ngram_hash(E_IDS[i - 2:i + 1], TABLE, seed=3) if i >= 2 else None for i in range(len(E_IDS))]
_MEM = EngramMemory(table_size=TABLE, d_model=16, orders=(2, 3), seed=0)
_, _READS, _TOUCHED = _MEM.lookup(E_IDS)
E_READS, E_ROWS, E_D = int(_READS.sum()), len(_TOUCHED), _MEM.d_model
assert E_READS == sum(r is not None for r in R2 + R3) and E_ROWS == len({(2, r) for r in R2 if r is not None} |
                                                                         {(3, r) for r in R3 if r is not None})
E_REPEATS = E_READS - E_ROWS
N2, N3 = sum(r is not None for r in R2), sum(r is not None for r in R3)
GAP = 9 - 4                                          # the two "Wales" tokens sit at positions 4 and 9
assert E_WORDS[4] == E_WORDS[9] == "Wales" and (R2[4], R3[4]) == (R2[9], R3[9])


def phrase(toks) -> str:
    return " ".join(toks).replace(" ,", ",")


# ------------------------------------------------------------------ numbers: MTP
def _target(ctx):                    # the chapter's toy "main model"
    return (ctx[-1] * 7 + 3) % 50


def _traced_run(draft, n_new, n_drafts=3):
    """Run the real speculative_decode and record every call, so each pass can be drawn."""
    log = []

    def t(ctx):
        log.append(("t", _target(ctx)))
        return _target(ctx)

    def d(ctx):
        log.append(("d", draft(ctx)))
        return draft(ctx)
    out, passes = speculative_decode(t, d, [1], n_new, n_drafts=n_drafts)
    per, rows, written = 2 * n_drafts + 1, [], 0
    for k in range(passes):
        chunk = log[k * per:(k + 1) * per]
        drafts, targets = [v for _, v in chunk[:n_drafts]], [v for _, v in chunk[n_drafts:]]
        acc = verify_drafts(drafts, targets)[:n_new - written]
        n_ok = next((i for i, (a, b) in enumerate(zip(drafts, targets)) if a != b), n_drafts)
        rows.append(dict(drafts=drafts, targets=targets, acc=acc, n_ok=n_ok))
        written += len(acc)
    return out, passes, rows


G_NEW = 24                                          # Figure 13.2: drafts "wrong at every 4th position"
G_OUT, G_PASSES, G_ROWS = _traced_run(lambda c: _target(c) if len(c) % 4 else 0, G_NEW)
G_REF, G_REF_PASSES = greedy_decode(_target, [1], G_NEW)
assert G_OUT == G_REF
G_ALL_BONUS = all(r["n_ok"] == 3 for r in G_ROWS)    # in this run every pass accepts all 3 drafts + a bonus
A_NEW = 16                                          # animation: a draft that is wrong at every 6th position
A_OUT, A_PASSES, A_ROWS = _traced_run(lambda c: _target(c) if len(c) % 6 else 0, A_NEW)
assert A_OUT == greedy_decode(_target, [1], A_NEW)[0]
A_WRONG = [r for r in A_ROWS if r["n_ok"] < 3]

E1 = expected_tokens_per_pass(0.85, 1)
E1_90 = expected_tokens_per_pass(0.90, 1)
E3 = expected_tokens_per_pass(0.85, 3)
E3_PERFECT = expected_tokens_per_pass(1.0, 3)

# ------------------------------------------------------------------ numbers: diffusion (same inputs as Figure 13.4)
D_LEN, D_STEPS_IN = 32, 8
_TGT = np.arange(D_LEN) % 90
_PRED = _oracle(_TGT)
D_CANVAS, D_HIST, D_STEPS = masked_diffusion_decode(_PRED, D_LEN, D_STEPS_IN, MASK)
D_CONF = [np.asarray(_PRED(h.copy())).max(axis=1) for h in D_HIST[:-1]]
D_PER_PASS = D_LEN // D_STEPS
BIG_LEN, BIG_STEPS = 256, 16                         # the test: 256 tokens in 16 passes
_, _, BIG_PASSES = masked_diffusion_decode(_oracle(np.arange(BIG_LEN) % 90), BIG_LEN, BIG_STEPS, MASK)


# ------------------------------------------------------------------ animations
def _warp(p: float, knots) -> float:
    """Piecewise-linear time map so an animation's stages line up with its narration."""
    xs, ys = zip(*knots)
    return float(np.interp(p, xs, ys))


def anim_phrase_book(s: V.Slide, p: float):
    n = len(E_WORDS)
    # narration lingers on the first tokens, then on the second "Wales": slow, fast, then hold
    stage = min(_warp(p, [(0, 0), (0.40, 1.6), (0.62, 9.0), (0.70, 9.5), (1.0, n + 0.79)]), n + 0.79)
    i = min(int(stage), n - 1)
    f = stage - i if stage < n else 1.0
    s.text(0.6, 0.65, f"slide a window over the text, hash each phrase to a row of a {TABLE:,}-row table",
           size=26, style="bold", color=NAVY)
    x0, step, w = 0.6, 1.66, 1.5
    c2, c3 = COL["attn"], COL["mlp"]
    for j, wd in enumerate(E_WORDS):
        x = x0 + j * step
        seen = j <= i
        s.box(x, 1.15, w, 0.75, fc=tint(COL["embed"], 0.45 if j == i else 0.85) if seen else "#f4f6fa",
              ec=COL["embed"] if seen else "#dde1e8", lw=2.5 if j == i else 1.2)
        s.text(x + w / 2, 1.53, wd, size=22, ha="center", va="center", color=INK if seen else MUTED,
               style="bold" if j == i else "normal")
    if i >= 1:
        s.rect(x0 + (i - 1) * step, 2.05, step + w, 0.13, c2)
    if i >= 2:
        s.rect(x0 + (i - 2) * step, 2.28, 2 * step + w, 0.13, c3)
    show = f > 0.3 or stage >= n
    if i == 0:
        s.text(0.6, 3.05, "Diana: no 2-gram or 3-gram yet (they need earlier tokens)", size=24, color=MUTED)
    else:
        s.text(0.6, 3.05, f"2-gram  “{phrase(E_WORDS[i - 1:i + 1])}”" + (f"  →  row {R2[i]}" if show else ""),
               size=24, style="bold", color=c2)
        if i >= 2:
            s.text(0.6, 3.65, f"3-gram  “{phrase(E_WORDS[i - 2:i + 1])}”" +
                   (f"  →  row {R3[i]}" if show else ""), size=24, style="bold", color=c3)
        else:
            s.text(0.6, 3.65, "3-gram  (needs one more earlier token)", size=24, color=MUTED)
    upto = i + 1 if show else i                      # positions whose reads are done
    for k, (rows, y, col, name) in enumerate(((R2, 5.0, c2, "2-gram table"), (R3, 6.55, c3, "3-gram table"))):
        tx, tw = 3.2, 13.8
        s.text(0.6, y + 0.4, name, size=22, style="bold", color=col, va="center")
        s.box(tx, y, tw, 0.55, fc="#f4f6fa", ec="#c9ced8", lw=1.2, r=0.05)
        s.text(tx, y + 0.95, "row 0", size=20, color=MUTED, va="center")
        s.text(tx + tw, y + 0.95, f"row {TABLE - 1:,}", size=20, color=MUTED, va="center", ha="right")
        past = [r for r in rows[:upto] if r is not None]
        for r in past:
            s.rect(tx + tw * r / TABLE - 0.03, y, 0.06, 0.55, tint(col, 0.45))
        cur = rows[i] if show else None
        if cur is not None:
            again = cur in [r for r in rows[:i] if r is not None]
            hc = GOLD if again else col
            cx = tx + tw * cur / TABLE
            s.rect(cx - 0.06, y - 0.2, 0.12, 0.95, hc, z=3)
            lab = f"row {cur}" + ("  (same row again!)" if again else "")
            s.text(min(max(cx, tx + 1.0), tx + tw - 3.4), y - 0.32, lab, size=22, style="bold", color=hc,
                   ha="left" if cx > tx + tw - 3.4 else "center")
    reads = sum(r is not None for r in R2[:upto] + R3[:upto])
    distinct = len({(2, r) for r in R2[:upto] if r is not None} | {(3, r) for r in R3[:upto] if r is not None})
    s.text(0.6, 8.35, f"reads so far: {reads}      distinct rows: {distinct}", size=26, style="bold", color=INK)
    if stage >= n:
        s.text(10.0, 8.35, f"{E_REPEATS} repeated phrases reuse their rows", size=24, style="italic", color=GOLD)


def anim_draft_verify(s: V.Slide, p: float):
    n = len(A_ROWS)
    # narration explains pass 1, then pass 2, then "and so on": the later passes play quickly at the end
    stage = min(_warp(p, [(0, 0), (0.25, 0.15), (0.52, 1.0), (0.80, 2.0), (1.0, n + 0.59)]), n + 0.59)
    s.text(0.6, 0.6, "draft 3 tokens cheaply, then ONE main-model pass checks them all", size=27, style="bold",
           color=NAVY)
    bx, bw, gap = 2.3, 1.3, 1.45
    s.text(bx, 1.25, "drafts (cheap guesses)", size=20, color=MUTED)
    s.text(bx + 3 * gap, 1.25, "main model adds", size=20, color=MUTED)
    s.text(10.2, 1.25, "written this pass", size=20, color=MUTED)
    s.text(15.0, 1.25, "total", size=20, color=MUTED)
    total = 0
    for k, row in enumerate(A_ROWS):
        if stage < k:
            break
        f = min(stage - k, 1.0)
        y = 1.5 + k * 1.15
        s.text(0.6, y + 0.4, f"pass {k + 1}", size=24, style="bold", color=INK, va="center")
        n_ok, acc = row["n_ok"], row["acc"]
        for d, val in enumerate(row["drafts"]):
            checked = f > 0.22 + 0.14 * d and d <= n_ok
            skipped = d > n_ok and f > 0.22 + 0.14 * n_ok
            ok = d < n_ok
            if checked:
                fc, ec, mark = (tint(GOOD, 0.6), GOOD, " ✓") if ok else (tint(BAD, 0.6), BAD, " ✗")
            else:
                fc, ec, mark = ("#f4f6fa", "#dde1e8", "") if skipped else ("#ffffff", "#9aa3b2", "")
            s.box(bx + d * gap, y, bw, 0.8, fc=fc, ec=ec, lw=2)
            s.text(bx + d * gap + bw / 2, y + 0.4, f"{val}{mark}", size=22, ha="center", va="center",
                   color=MUTED if skipped else INK, style="bold" if checked else "normal")
        if f > 0.72:
            bonus = n_ok == 3
            s.box(bx + 3 * gap, y, bw + 0.3, 0.8, fc=tint(GOLD if bonus else ACCENT, 0.65), ec=GOLD if bonus else ACCENT,
                  lw=2.2)
            s.text(bx + 3 * gap + (bw + 0.3) / 2, y + 0.4, f"{acc[-1]}", size=22, style="bold", ha="center",
                   va="center")
            s.text(bx + 3 * gap + bw + 0.5, y + 0.4, "bonus" if bonus else "fix", size=20, va="center",
                   color=GOLD if bonus else ACCENT, style="bold")
        if f > 0.85:
            total += len(acc)
            why = f"{n_ok} drafts right + bonus" if n_ok == 3 else (f"{n_ok} right, fixed at draft {n_ok + 1}")
            s.text(10.2, y + 0.4, f"+{len(acc)}", size=30, style="bold", color=GOOD, va="center")
            s.text(11.3, y + 0.4, why, size=21, color=INK, va="center")
            s.text(15.0, y + 0.4, f"{total}", size=28, style="bold", color=NAVY, va="center")
    if stage >= n:
        s.text(0.6, 7.65, f"{A_NEW} tokens in {A_PASSES} passes  (one token per pass would take {A_NEW})",
               size=26, style="bold", color=NAVY)
        s.text(0.6, 8.35, "and the text is exactly what normal one-at-a-time decoding writes", size=24,
               style="italic", color=INK)


def anim_diffusion(s: V.Slide, p: float):
    n = D_STEPS
    stage = min(p * (n + 0.5), n + 0.49)
    k = min(int(stage), n - 1)
    f = stage - k if stage < n else 1.0
    done = stage >= n
    cur, nxt = D_HIST[k], D_HIST[k + 1]
    shown = nxt if (f > 0.72 or done) else cur
    masked = np.where(cur == MASK)[0]
    pick = [j for j in range(D_LEN) if cur[j] == MASK and nxt[j] != MASK]
    conf = D_CONF[k]
    s.text(0.6, 0.6, f"a canvas of {D_LEN} masked slots, filled in {D_STEPS} passes", size=28, style="bold",
           color=NAVY)
    sw, x0 = 1.0, 0.9
    for half in range(2):
        y = 1.3 + half * 2.6
        for c in range(16):
            j = half * 16 + c
            x = x0 + c * sw
            new = shown[j] != MASK and cur[j] == MASK and (f > 0.72 or done) and not done
            if shown[j] == MASK:
                fc, txt, tc = "#eceef2", "?", MUTED
            elif new or (done and D_HIST[-2][j] == MASK):
                fc, txt, tc = COL["attn"], str(shown[j]), "white"
            else:
                fc, txt, tc = tint(COL["attn"], 0.6), str(shown[j]), INK
            hl = (not done) and 0.4 < f <= 0.72 and j in pick
            s.box(x, y, sw - 0.12, 0.8, fc=fc, ec=GOLD if hl else "none", lw=4 if hl else 0, r=0.06)
            s.text(x + (sw - 0.12) / 2, y + 0.4, txt, size=22, ha="center", va="center", color=tc,
                   style="bold" if fc == COL["attn"] else "normal")
            if not done and 0.08 < f <= 0.72 and cur[j] == MASK:
                g = min((f - 0.08) / 0.25, 1.0)
                h = 1.25 * conf[j] / 0.95 * g
                s.rect(x + 0.2, y + 2.25 - h, sw - 0.52, h, GOLD if (j in pick and f > 0.4) else tint(COL["attn"], 0.35))
    s.text(0.6, 6.45, "bars: how sure the model is about each masked slot      gold: the surest, kept this pass",
           size=20, color=MUTED)
    if done:
        s.text(0.6, 7.3, f"{D_LEN} tokens in {D_STEPS} passes: {D_PER_PASS} per pass", size=28, style="bold",
               color=NAVY)
        s.text(0.6, 8.1, f"writing left to right, one token per pass, would take {D_LEN} passes", size=24,
               style="italic", color=INK)
    else:
        s.text(0.6, 7.3, f"pass {k + 1} of {D_STEPS}: predict all {masked.size} masked slots at once, keep the "
               f"{len(pick)} surest", size=26, style="bold", color=INK)
        filled = int((shown != MASK).sum())
        s.text(0.6, 8.1, f"filled: {filled} of {D_LEN}   (a filled slot is never un-filled)", size=24, color=MUTED)


# ------------------------------------------------------------------ the episode
def build() -> Episode:
    doc = record(CHAPTER)
    f_eng, f_mtp, f_tpp, f_diff = (doc.figure_by_tag(t) for t in ("13.1", "13.2", "13.3", "13.4"))
    ep = Episode("13", TITLE, speech=SPEECH)
    card = lambda active=None: Still(lambda: V.card_episode("13", CARD_TITLE, SUBTITLE, AGENDA, active),  # noqa: E731
                                     full=True)
    sec =lambda k, t, line: Still(lambda: V.card_section(k, t, line), full=True)  # noqa: E731

    ep.add("Welcome to episode thirteen. So far, every swap in this course has changed something in the middle of "
           "the model: attention, the experts, the residual stream. Today we change the two ends instead. How the "
           "model looks things up on the way in, and how it writes on the way out.", card())
    ep.add("Three ideas. First, Engram, from DeepSeek: a giant phrase book at the entrance, so familiar phrases "
           "do not have to be rebuilt every time. Second, multi-token prediction: draft a few tokens ahead, then "
           "check them all in one pass. Third, diffusion: fill a whole block of text at once.", card(0))
    ep.add("Each one gets a picture, a worked example with real numbers from the project's code, and the tests "
           "that prove it.",
           card(1))
    ep.add("First, a quick look back. In episode twelve we treated the residual stream as the model's shared "
           "notebook, which every layer reads and adds to. Engram writes into that notebook. In episode ten, "
           "Mixture of Experts made compute conditional: each token pays only for the experts it uses. And in "
           "episode zero we saw that decoding is limited by memory: each pass reads every weight to write a "
           "single token. Keep those three in mind.",
           Still(lambda: V.slide_callout("recap", "Last time", [
               "**Episode 12:** the residual stream is a shared notebook every layer reads and adds to.",
               "**Episode 10:** Mixture of Experts made **compute** conditional.",
               "**Episode 0:** decoding is memory-bound: every pass reads every weight to write one token."])))

    # ---- 13.1 Engram
    s1 = "13.1  Engram: a giant phrase book at the entrance (DeepSeek)"
    ep.add("Part one. Engram, a giant phrase book at the entrance.",
           sec("Part 1", "Engram: a giant phrase book at the entrance", "DeepSeek's lookup tables for whole phrases"),
           section=s1)
    ep.add("GPT-2 looks up one token at a time. So a familiar phrase, like Diana, Princess of Wales, arrives as "
           "separate pieces. The first six or so layers have to assemble those pieces into one idea, and they "
           "redo that work every single time the phrase appears.",
           Still(lambda: V.slide_statement("GPT-2 looks up **one token at a time**",
                                           "A familiar phrase is rebuilt from pieces by the first ~6 layers, "
                                           "every time it appears.")))
    ep.add("Think of a traveller with a phrase book. For a common phrase, they do not translate word by word. "
           "They look up the whole phrase and read the answer. Engram gives the model that phrase book, right "
           "at the entrance.",
           Still(lambda: V.slide_callout("analogy", "Picture it", [
               "A traveller doesn't translate *“where is the station”* word by word.",
               "They look up the **whole phrase** in a phrase book. Engram is that phrase book, at the entrance."])))
    steps = ["**Take the n-gram** ending at the current token: the last 2 tokens, and the last 3.",
             f"**Hash it** to a row number in a fixed-size table ({TABLE:,} rows here). The same phrase always lands "
             "on the same row.",
             f"**Read** one row per table: a vector of d numbers ({E_D} in this example).",
             "**Gate and add:** g = sigmoid(similarity of the hidden state and the memory); "
             "stream ← stream + g · memory."]
    ep.add("Here is the recipe in four steps. Step one: take the n-gram ending at the current token. An n-gram is "
           "just the last few tokens. Engram uses the last two tokens, and the last three.",
           Still(lambda: V.slide_list("Engram in four steps", steps, "steps", active=0)))
    ep.add(f"Step two: hash that phrase to a row number. A hash is a fixed recipe that mixes the token ids into "
           f"one number between zero and {TABLE - 1:,}. Nothing is learned here. The same phrase always gives the "
           "same row, wherever it appears in the text.",
           Still(lambda: V.slide_list("Engram in four steps", steps, "steps", active=1)))
    ep.add("This is the whole hash function from the project's code. Start from a seed. For each token id, "
           "multiply by a big number, add the id, and keep the remainder. The last remainder picks the row.",
           Still(lambda: V.slide_code(
               "def ngram_hash(ngram, table_size, seed=0):\n"
               "    h = (seed * 1_000_003 + 0x9E3779B97F4A7C15) % P\n"
               "    for tok in ngram:\n"
               "        h = (h * 1_099_511_628_211 + tok + 1) % P\n"
               "    return h % table_size          # a row number",
               "src/llm_arch/engram.py  (P = 2^61 - 1)", size=24)))
    ep.add(f"Step three: read one row from each table. A row is a vector of d numbers, sixteen in this small "
           "example. Step four: gate it and add it to the residual stream.",
           Still(lambda: V.slide_list("Engram in four steps", steps, "steps", active=2)))
    ep.add("The gate is a sigmoid of how well the current hidden state and the memory row agree. If the memory "
           "fits the context, the gate opens toward one and the row is added. If it clashes, the gate closes "
           "toward zero. Either way, the stream is only added to, never replaced.",
           Still(lambda: V.slide_equation(r"g=\sigma\!\left(\frac{\mathrm{rms}(h)\cdot\mathrm{rms}(m)}{\sqrt{d}}"
                                          r"\right),\qquad h \leftarrow h + g\,m",
                                          "h: the hidden state in the residual stream. m: the memory rows read for "
                                          "this token.", size=38)))
    ep.add(f"Now watch it run on the chapter's ten-token example. The window slides along. At each token, the "
           f"last two tokens are hashed into the two-gram table, and the last three into the three-gram table. "
           f"Diana has nothing before it, so it reads nothing. From Princess "
           f"on, every token reads two rows. When the second of Wales arrives, look closely: it lands on row "
           f"{R2[9]}, the same row it used the first time. And Princess of Wales lands on row {R3[9]} again.",
           Anim(anim_phrase_book, fps=15))
    ep.add("Here is the same example as drawn in the guide. Each token shows the row its two-gram hashes to, and "
           "the row its three-gram hashes to. The dashes are the positions where there are not enough earlier "
           "tokens yet.", FigureView(f_eng))
    ep.add(f"Zoom in on the first Wales. The two-gram, of Wales, hashes to row {R2[4]}. The three-gram, Princess "
           f"of Wales, hashes to row {R3[4]}.",
           FigureView(f_eng, cam=(0.0, 0.0, 0.591, 0.42), spot=(0.445, 0.03, 0.53, 0.40)))
    ep.add(f"And at the second Wales, {GAP} tokens later, we get exactly the same two rows, {R2[9]} and {R3[9]}. "
           "The phrase book entry for Princess of Wales is found again, without any layer rebuilding it.",
           FigureView(f_eng, cam=(0.418, 0.0, 1.0, 0.42), spot=(0.868, 0.03, 0.955, 0.40)))
    ep.add(f"Now count. {N2} tokens have a two-gram and {N3} have a three-gram, so the ten tokens trigger "
           f"{E_READS} reads. But only {E_ROWS} distinct rows are touched, because {E_REPEATS} phrases repeat: "
           "Princess of, of Wales, and Princess of Wales. Repeated phrases reuse rows.",
           FigureView(f_eng, spot=(0.26, 0.44, 0.80, 0.53)))
    ep.add(f"At the bottom is what happens to each row once it is read: a row of {E_D} numbers, times the gate g, "
           "added into the residual stream.", FigureView(f_eng, spot=(0.155, 0.79, 0.995, 0.98)))
    bul = ["**Memory becomes conditional**, the way MoE made compute conditional: only rows for phrases that "
           "actually appear are read (one row per table per token), so the tables can live in ordinary host RAM.",
           "**No layer is skipped:** Engram adds to the stream, it never replaces it. Early layers are simply freed "
           "from rebuilding familiar phrases.",
           "As reported, a 27 B model with Engram beat an MoE with the same parameters and compute. DeepSeek V4.1 "
           "Flash carries **196 B parameters** of Engram tables."]
    ep.add("Three things follow. First, memory becomes conditional, just as Mixture of Experts made compute "
           "conditional. Each token reads only one row per table, for the phrases that actually appear. So the "
           "tables can be huge and live in ordinary host memory, not on the GPU.",
           Still(lambda: V.slide_list("Why it matters", bul, "bullets", active=0)))
    ep.add("Second, no layer is skipped. Engram adds to the stream and never replaces it. The early layers still "
           "run. They are simply freed from rebuilding familiar phrases.",Still(lambda: V.slide_list("Why it matters", bul, "bullets", active=1)))
    ep.add("Third, it seems to pay off. As reported, a twenty seven billion parameter model with Engram beat a "
           "Mixture of Experts model with the same parameters and the same compute. And DeepSeek V4.1 Flash "
           "carries one hundred and ninety six billion parameters of Engram tables.",
           Still(lambda: V.slide_list("Why it matters", bul, "bullets", active=2)))
    ep.add("The tests pin this down. The hash is deterministic and always inside the table. The same phrase "
           "reads the same row anywhere. Reads are sparse. And Engram only ever adds to the stream.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_hash_is_deterministic_and_in_range`",
               "`test_same_phrase_reads_the_same_row_anywhere_in_the_text`",
               "`test_reads_are_sparse_one_row_per_order_per_token`",
               "`test_engram_adds_to_the_stream_and_never_replaces_it`"], size=25)))

    # ---- 13.2 MTP
    s2 = "13.2  Multi-token prediction: draft ahead, verify in one pass"
    ep.add("Part two. Multi-token prediction: draft ahead, and verify in one pass.",
           sec("Part 2", "Multi-token prediction: draft ahead, verify in one pass",
               "More than one token per pass, with identical output"), section=s2)
    ep.add("Recall episode zero. Decoding one token is limited by memory. Each pass spends its time reading every "
           "weight, while the arithmetic units sit mostly idle. So checking three or four tokens in that same "
           "pass costs almost nothing extra. Multi-token prediction, or MTP, cashes in on exactly that.",
           Still(lambda: V.slide_statement("A decode pass is **memory-bound**",
                                           "Checking 3 or 4 tokens in the same pass costs almost nothing extra.")))
    ep.add("Picture a fast junior writer and a careful senior editor. The junior drafts the next few words. The "
           "editor reads them all in one go, keeps the ones they agree with, and fixes the first one they do not. "
           "The editor's reading time is the expensive part, and it is spent once.",
           Still(lambda: V.slide_callout("analogy", "Picture it", [
               "A fast junior writer **drafts** the next few words.",
               "A careful editor **checks them all in one read**, keeps what they agree with, and fixes the first "
               "mistake."])))
    mtp_steps = ["**Draft.** Small extra layers guess the next few tokens cheaply (DeepSeek V3: 1 extra layer; "
                 "StepFun Step 5 preview: 3).",
                 "**Verify.** The main model runs **one** pass over context + drafts. Because attention is causal, "
                 "that single pass gives its own prediction after every prefix.",
                 "**Accept** drafts while they match the main model's predictions.",
                 "**Correct** at the first mismatch with the main model's own token (or, if all matched, add a "
                 "bonus token)."]
    ep.add("Step one: draft. Small extra layers guess the next few tokens cheaply. DeepSeek V3 uses one extra "
           "layer. The StepFun Step 5 preview uses three.",
           Still(lambda: V.slide_list("Multi-token prediction in four steps", mtp_steps, "steps", active=0)))
    ep.add("Step two: verify. The main model runs one pass over the context plus all the drafts. Because "
           "attention is causal, each position only sees what came before it. So that one pass gives the main "
           "model's own prediction after every prefix, all at once.",
           Still(lambda: V.slide_list("Multi-token prediction in four steps", mtp_steps, "steps", active=1)))
    ep.add("Step three: accept drafts for as long as they match the main model's predictions. Step four: at the "
           "first mismatch, throw away that draft and everything after it, and write the main model's own token "
           "instead. If every draft matched, the main model adds one bonus token of its own.",
           Still(lambda: V.slide_list("Multi-token prediction in four steps", mtp_steps, "steps", active=3)))
    w0 = A_WRONG[0]
    ep.add(f"Let us watch a real run of the project's speculative decode function. The toy draft here is wrong "
           f"at every sixth position. In pass one, all three drafts are right, so we keep them and the main model "
           f"adds a bonus token: four tokens from one pass. In pass two, the second draft is wrong. We keep the "
           f"first, the main model writes its own token in place of the mistake, and that pass writes "
           f"{len(w0['acc'])}. And so on, pass after pass.",
           Anim(anim_draft_verify, fps=15))
    ep.add(f"Add it up. {A_NEW} tokens in {A_PASSES} passes, where one token per pass would have taken {A_NEW}. "
           "And the text is exactly what normal decoding writes, because every kept token was checked by the "
           "main model.", Anim(anim_draft_verify, dur=0.1))
    ep.add(f"The guide's figure runs the same machinery for {G_NEW} tokens. Normal decoding needs {G_REF_PASSES} "
           f"passes, one per token.", FigureView(f_mtp, spot=(0.0, 0.0, 1.0, 0.36)))
    ep.add(f"With three drafts per pass, it needs only {G_PASSES}, and the output is identical. Each colour run is "
           f"one pass of the main model.", FigureView(f_mtp, spot=(0.0, 0.43, 1.0, 0.79)))
    if G_ALL_BONUS:
        ep.add("Zoom in on the first two passes. This draft is wrong at every fourth position, but with three "
               "drafts per pass, that fourth slot always falls to the main model itself. So the three darker "
               "squares are accepted drafts, and the lighter one is the bonus token. Every pass writes four, the "
               "best case.", FigureView(f_mtp, cam=(0.0, 0.57, 0.328, 0.775)))
    else:
        ep.add("Zoom in on the first two passes. The darker squares are accepted drafts, and the lighter one is "
               "the main model's own token.", FigureView(f_mtp, cam=(0.0, 0.57, 0.328, 0.775)))
    ep.add("That is the key property. Drafts change how many passes it takes, never what gets written. A bad "
           "draft only costs speed, never quality.",
           Still(lambda: V.slide_statement("Drafts change **how many passes** it takes, never **what gets written**.",
                                           "A wrong draft costs speed, never quality.")))
    ep.add("How much do we gain on average? If each draft is right with chance p, the first draft counts with "
           "chance p. The second only counts if the first was also right, so p squared. The third, p cubed. Add "
           "one for the token the main model always writes, and we get one plus p plus p squared, and so on.",
           Still(lambda: V.slide_equation(r"\mathrm{tokens\ per\ pass} = 1 + p + p^2 + \cdots + p^{n}",
                                          "p: the chance each draft is right. n: drafts per pass. Each draft only "
                                          "counts if all earlier ones were right.")))
    ep.add(f"Some numbers. One draft that is right eighty five percent of the time gives one plus point eight "
           f"five, which is {E1:.2f} tokens per pass. Three drafts at eighty five percent give {E3:.2f}. And three "
           f"perfect drafts give {E3_PERFECT:.0f}, the best case we just saw.",
           Still(lambda: V.slide_table(["drafts per pass", "chance each is right", "tokens per pass"], [
               ["1", "85 %", f"1 + 0.85 = **{E1:.2f}**"],
               ["1", "90 %", f"**{E1_90:.2f}**"],
               ["3", "85 %", f"1 + 0.85 + 0.85² + 0.85³ = **{E3:.2f}**"],
               ["3", "100 %", f"**{E3_PERFECT:.0f}**"]], widths=[1.4, 1.6, 3.2], size=26)))
    ep.add("Here is the whole picture. The horizontal axis is the chance each draft is right. The vertical axis "
           "is tokens written per main-model pass. Each curve is a different number of drafts. More drafts help "
           "only when they are usually right.", FigureView(f_tpp))
    ep.add(f"The shaded band is DeepSeek V3's reported acceptance, eighty five to ninety percent, with one draft. "
           f"That gives {E1:.2f} to {E1_90:.2f} tokens per pass, the roughly one point eight times speed-up quoted "
           "in the chapter.", FigureView(f_tpp, spot=(0.81, 0.11, 0.87, 0.80)))
    ep.add("The tests check every claim. A correct prefix is accepted, then corrected. The output is identical to "
           "greedy decoding. Three perfect drafts write forty tokens in ten passes. Useless drafts cost no extra "
           "passes. And DeepSeek V3's acceptance gives about one point eight.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               "`test_verify_accepts_correct_prefix_then_corrects`",
               "`test_speculative_decoding_output_is_identical_to_greedy`",
               "`test_perfect_three_drafts_write_four_tokens_per_pass`: 40 tokens in 10 passes.",
               "`test_useless_drafts_cost_no_extra_passes`, `test_mtp_module_shapes`",
               "`test_deepseek_v3_acceptance_gives_about_1_8x_tokens_per_pass`"], size=23)))

    # ---- 13.3 Diffusion
    s3 = "13.3  Diffusion: fill a whole block of text at once"
    ep.add("Part three. Diffusion: fill a whole block of text at once.",
           sec("Part 3", "Diffusion: fill a whole block of text at once", "Most confident tokens first"), section=s3)
    ep.add("Every model so far writes left to right, one token after another. Diffusion text models, like Google's "
           "Gemini Diffusion and Diffusion Gemma, do something different. They start from a canvas of two hundred "
           "and fifty six mask placeholders, and refine the whole canvas at once.",
           Still(lambda: V.slide_statement("Start from a canvas of **256 [MASK] placeholders**",
                                           "and refine the whole canvas at once, instead of writing left to right.")))
    ep.add("Think of a crossword. You do not fill it in order. You write the answers you are sure of first, and "
           "each filled square makes its neighbours easier. Diffusion fills text the same way.",
           Still(lambda: V.slide_callout("analogy", "Picture it", [
               "In a crossword you fill the answers you're **sure of first**, not in order.",
               "Every filled square makes its **neighbours easier**."])))
    d_steps = ["**Predict** a token for every masked position at once (one forward pass).",
               "**Keep** the predictions the model is most sure about; leave the rest masked.",
               "**Repeat** (Diffusion Gemma uses up to 48 steps) until the canvas is full.",
               "**Commit** the finished canvas to the KV cache and start the next canvas."]
    ep.add("Step one: predict a token for every masked position at once. That is one forward pass. Step two: "
           "keep only the predictions the model is most sure about, and leave the rest masked.",
           Still(lambda: V.slide_list("Diffusion in four steps", d_steps, "steps", active=1)))
    ep.add("Step three: repeat until the canvas is full. Diffusion Gemma uses up to forty eight steps. Step four: "
           "commit the finished canvas to the KV cache, and start on the next canvas.",
           Still(lambda: V.slide_list("Diffusion in four steps", d_steps, "steps", active=3)))
    ep.add(f"Here is a real run of the project's masked diffusion decoder: {D_LEN} slots, {D_STEPS} passes. In "
           f"each pass, the model predicts every masked slot, and the bars show how sure it is. The gold bars are "
           f"the {D_PER_PASS} surest, and those get filled. In this toy model a slot becomes surer when a "
           "neighbour is already filled, and it slightly prefers earlier slots, so the canvas happens to fill "
           "from the left. A filled slot is never un-filled.",
           Anim(anim_diffusion, fps=15))
    ep.add(f"Here is the same run as the guide draws it. Each row is the canvas after one pass. Grey means "
           f"masked, dark means filled in that pass, and light means filled earlier.", FigureView(f_diff))
    ep.add(f"In step one, every slot is masked, so no slot has a filled neighbour. The model keeps its "
           f"{D_PER_PASS} surest guesses.", FigureView(f_diff, spot=(0.0, 0.135, 1.0, 0.228)))
    ep.add(f"In step two, the slots next to those filled ones have become the surest, so the next {D_PER_PASS} "
           "are filled right beside them. And the earlier tokens stay exactly as they were.",
           FigureView(f_diff, spot=(0.0, 0.243, 1.0, 0.336)))
    ep.add(f"By step {D_STEPS}, the whole canvas is full. That is {D_LEN} tokens in {D_STEPS} passes, "
           f"{D_PER_PASS} tokens per forward pass, where left to right would need {D_LEN}.",
           FigureView(f_diff, spot=(0.0, 0.888, 1.0, 0.972)))
    ep.add("Real systems go much further. Google reports fifteen to twenty tokens per forward pass, and over one "
           "thousand one hundred tokens per second for a single user on one H100.",
           Still(lambda: V.slide_statement("**15-20 tokens per forward pass**, over **1,100 tokens per second**",
                                           "as reported by Google, for a single user on one H100")))
    ep.add(f"And the tests. Diffusion fills the whole canvas in few passes: {BIG_LEN} tokens in {BIG_PASSES} "
           "passes. Each step keeps the surest tokens and never un-fills one. And the decoder checks that the "
           "number of steps makes sense.",
           Still(lambda: V.slide_callout("test", "Proved by the tests", [
               f"`test_diffusion_fills_the_whole_canvas_in_few_passes`: {BIG_LEN} tokens in {BIG_PASSES} passes.",
               "`test_each_step_keeps_the_surest_tokens_and_never_unfills`",
               "`test_diffusion_validates_steps`"], size=25)))
    ep.add("Notice where these three ideas sit. Engram changes the entrance, by looking up whole phrases. "
           "Multi-token prediction and diffusion change the exit. Both write more than one token per expensive "
           "pass, which is exactly what a memory-bound decoder needs.",
           Still(lambda: V.slide_table(["idea", "where", "what it saves"], [
               ["Engram", "the entrance (lookup)", "early layers stop rebuilding familiar phrases"],
               ["Multi-token prediction", "the exit (output)", f"passes: {E1:.2f} tokens per pass at 85 % with 1 draft"],
               ["Diffusion", "the exit (output)", f"passes: {D_LEN} tokens in {D_STEPS} passes here"]],
               widths=[1.6, 1.6, 3.2], size=26)))

    # ---- recap
    ep.add(f"Let us recap. Engram hashes the last two and three tokens to rows of big tables, reads one row per "
           f"table, and adds it to the stream through a gate: memory becomes conditional. Multi-token prediction "
           f"drafts ahead and verifies in one pass, writing one plus p plus p squared tokens per pass, with "
           f"identical output. And diffusion fills a whole block over a few passes, surest tokens first.",
           Still(lambda: V.slide_callout("recap", "Recap", [
               "**Engram:** hash the last 2 and 3 tokens to table rows, read one row per table, gate and add. "
               f"Ten tokens: {E_READS} reads, {E_ROWS} distinct rows.",
               f"**MTP:** draft, verify in one pass, accept, correct. Tokens per pass = 1 + p + p² + …; "
               f"{G_NEW} tokens in {G_PASSES} passes, identical output.",
               f"**Diffusion:** fill a masked canvas, surest first: {D_LEN} tokens in {D_STEPS} passes."], size=25)),
           section="Recap")
    ep.add("Next time, we put every swap of this course side by side, and see which ones today's frontier models "
           "actually use. See you there.",
           Still(lambda: V.card_section("Next: Episode 14", "The frontier, swap by swap",
                                        "Who uses what, and which budget each lab chose to spend less on"),
                 full=True))
    return ep
