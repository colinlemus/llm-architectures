"""Chapters 12-14 (residual stream; Engram, MTP, diffusion; the frontier) and appendices A-C."""
from __future__ import annotations

import ast
import os
import re

import matplotlib.patches as mp
import numpy as np

from llm_arch import budgets, frontier
from llm_arch.diffusion import masked_diffusion_decode
from llm_arch.engram import EngramMemory, ngram_hash
from llm_arch.mtp import expected_tokens_per_pass, greedy_decode, speculative_decode
from llm_arch.norms import rms_norm
from llm_arch.residuals import (attention_residual_input, block_attention_residual_input, is_doubly_stochastic,
                                plain_residual_stream, propagate_through_junctions, sinkhorn_knopp)

from .draw import COL, INK, MUTED, arrow, box, cbox, grid, ican, label, plot_axes, plus, split, tint
from .layout import Doc, escape_markup

GB = 1e9
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# =========================================================================== chapter 12
def residual_stream(doc: Doc):
    doc.chapter("12", "Rewiring the residual stream: mHC and attention residuals",
                "Video 1:36:40-1:41:30 · src/llm_arch/residuals.py · tests/test_11_residuals.py",
                tags=("residual stream", "hyper-connections", "Sinkhorn-Knopp", "mHC", "attention residuals"))
    doc.para("Three parts of GPT-2's design survived untouched until 2025-2026: the **residual stream** that "
             "carries each token's vector up the stack, the **lookup** at the entrance, and the **output** that "
             "writes one token per pass. This chapter rewires the first; Chapter 13 covers the other two.")
    doc.section("12.1  The problem: every edit is added at weight exactly 1")
    doc.para("Each layer reads the stream and adds its edit: x ← x + f(x). Nothing ever scales an edit up or down. "
             "After many layers the stream is the sum of all edits, so it keeps growing, and any single layer's "
             "contribution becomes a thin sliver that no later layer can turn back up.")
    g = np.random.default_rng(4)
    edits = [g.normal(size=32) for _ in range(64)]
    edits = [e / np.linalg.norm(e) for e in edits]
    states = plain_residual_stream(np.zeros(32), [lambda x, e=e: e for e in edits])
    norms = np.array([np.linalg.norm(s_) for s_ in states])

    def fig_plain(fig, rect):
        r1, r2 = split(rect, 2, gap=0.08)
        ax = plot_axes(fig, r1, "size of the stream", xlabel="layer", ylabel="length")
        ax.plot(norms, color=COL["resid"], lw=2, label="stream")
        ax.plot(np.sqrt(np.arange(65)), color=COL["grey"], ls="--", lw=1, label="√layer")
        ax.legend(fontsize=7, frameon=False)
        ax2 = plot_axes(fig, r2, "one edit's share of the stream", xlabel="layer", ylabel="1 / length")
        ax2.plot(range(1, 65), 1 / norms[1:], color=COL["warn"], lw=2)
    doc.figure(fig_plain, 2.0, "64 layers each adding an edit of length 1 (computed with `plain_residual_stream`). "
               f"The stream ends {norms[-1]:.1f}× longer than any edit, so a late edit moves it by only "
               f"~{100 / norms[-1]:.0f} %.")
    doc.callout("test", None, "`test_plain_stream_keeps_growing_so_each_edit_becomes_a_sliver`.")
    doc.para("Kimi's paper† points out that the plain stream is itself a crude kind of linear attention running "
             "*across layers*: every layer's output is summed with weight 1. That suggests two fixes: give the "
             "stream more room (hyper-connections), or let layers choose what to read (attention residuals).")

    doc.section("12.2  Hyper-connections: four lanes instead of one")
    doc.steps([
        "**Copy** each token's vector into n = 4 lanes (the stream becomes a 4 × d matrix H).",
        "**Read:** a learned mix of the lanes, pre · H, becomes the layer's input.",
        "**Write:** the layer's edit is added back into each lane by a different amount, post_i · edit.",
        "**Trade:** between layers a 4 × 4 junction J mixes the lanes: H ← J·H.",
    ])
    doc.equation(r"H_{l+1} = J_l\,H_l + \mathrm{post}_l\,f_l(\mathrm{pre}_l\cdot H_l)^{\top}")

    def fig_hc(fig, rect):
        ax, H = ican(fig, rect)
        lanes = [H - 0.4 - i * 0.38 for i in range(4)]
        for i, y in enumerate(lanes):
            ax.plot([0.3, 9.7], [y, y], color=tint(COL["resid"], 0.2 + 0.15 * i), lw=3, solid_capstyle="round")
            label(ax, 0.1, y, f"lane {i + 1}", fs=6.5, ha="right")
        mid = np.mean(lanes)
        cbox(ax, 2.0, mid, 0.9, 1.45, "pre\nread\nmix", "attn", fs=7)
        cbox(ax, 4.0, 0.35, 1.6, 0.45, "layer f (attention or MLP)", "mlp", fs=6.8)
        arrow(ax, (2.0, mid - 0.75), (3.2, 0.35), lw=1)
        cbox(ax, 6.0, mid, 0.9, 1.45, "post\nwrite\nback", "out", fs=7)
        arrow(ax, (4.8, 0.35), (6.0, mid - 0.75), lw=1)
        cbox(ax, 8.2, mid, 1.1, 1.45, "junction J\n4 × 4\nlanes trade", "kv", fs=7, strong=True)
    doc.figure(fig_hc, 2.15, "One hyper-connection layer. Plain residuals are the special case n = 1, pre = post = J = 1.")
    doc.callout("test", None, "`test_hyper_connection_layer_reads_mixes_and_writes`: with post = [1, 0, 0.5, 0], "
                "lane 2 receives none of the edit and lane 3 half of it.")
    doc.para("The danger is the junction. If J amplifies even a little, say a factor of 1.1, then after 60 layers "
             "the signal is 1.1⁶⁰ ≈ 300× bigger. In DeepSeek's 27 B test the signal grew about **3000×** and "
             "training became unstable†.")

    doc.section("12.3  mHC: only allow junctions that cannot amplify (DeepSeek V4†)")
    doc.para("Manifold-constrained hyper-connections require every junction to be **doubly stochastic**: no negative "
             "entries, every row sums to 1 and every column sums to 1. Such a matrix can only shuffle and average "
             "lanes, so it can never make the total bigger (its largest stretch factor, the spectral norm, is 1). "
             "Any learned matrix is turned into one by **Sinkhorn-Knopp**:")
    doc.steps([
        "**Exponentiate** every entry, so all are positive.",
        "**Divide each row** by its sum (rows now add to 1, columns don't).",
        "**Divide each column** by its sum (columns add to 1, rows drift slightly).",
        "**Repeat** steps 2-3; both converge to 1 together.",
    ])
    raw = np.round(np.random.default_rng(7).normal(size=(4, 4)) * 1.2, 1)
    m0 = np.exp(raw - raw.max())
    m1 = m0 / m0.sum(1, keepdims=True)
    m2 = m1 / m1.sum(0, keepdims=True)
    J = sinkhorn_knopp(raw)

    def fig_sk(fig, rect):
        ax, H = ican(fig, rect)
        c = 0.36
        top = H - 0.4
        panels = [(raw, "learned (raw)", "RdBu_r", -3, 3), (m0, "① exp", "Greens", 0, m0.max()),
                  (m1, "② rows ÷ sum", "Greens", 0, 1), (m2, "③ columns ÷ sum", "Greens", 0, 1),
                  (J, "④ repeat → J", "Greens", 0, 1)]
        for i, (M, t, cm, lo, hi) in enumerate(panels):
            x0 = 0.25 + i * 2.0
            grid(ax, M, x0, top, c, cmap=cm, vmin=lo, vmax=hi, fmt=".2f" if i else ".1f", fs=5.4, title=t, tfs=7)
            if i:
                rs, cs = M.sum(1), M.sum(0)
                for r_ in range(4):
                    label(ax, x0 + 4 * c + 0.05, top - (r_ + 0.5) * c, f"{rs[r_]:.2f}", fs=5.3, ha="left",
                          color=COL["out"] if abs(rs[r_] - 1) < 0.01 else COL["warn"])
                for c_ in range(4):
                    label(ax, x0 + (c_ + 0.5) * c, top - 4 * c - 0.13, f"{cs[c_]:.2f}", fs=5.3,
                          color=COL["out"] if abs(cs[c_] - 1) < 0.01 else COL["warn"])
        label(ax, 5.0, top - 4 * c - 0.42, "small numbers: row sums (right) and column sums (below); green = 1.00", fs=6.6,
              italic=True)
    doc.figure(fig_sk, 1.6, "Sinkhorn-Knopp on a real 4 × 4 junction (`sinkhorn_knopp` repeats steps 2-3 until the "
               "sums settle). "
               f"Result is doubly stochastic: {is_doubly_stochastic(J)}; spectral norm {np.linalg.norm(J, 2):.3f}.")
    gg = np.random.default_rng(0)
    n, depth = 4, 64
    raws = [np.log(np.eye(n) + np.abs(gg.normal(0, 0.05, (n, n)))) for _ in range(depth)]
    H0 = gg.normal(size=(n, 16))
    free = propagate_through_junctions(H0, [np.exp(r) for r in raws])
    mhc = propagate_through_junctions(H0, [sinkhorn_knopp(r) for r in raws])

    def fig_explode(fig, rect):
        ax = plot_axes(fig, rect, "signal size passing through 64 junctions", xlabel="layer",
                       ylabel="size ÷ start (log)")
        ax.plot(np.array(free) / free[0], color=COL["warn"], lw=2, label="unconstrained junctions (≈ identity + small noise)")
        ax.plot(np.array(mhc) / mhc[0], color=COL["out"], lw=2, label="mHC: same junctions after Sinkhorn")
        ax.set_yscale("log")
        ax.legend(fontsize=7, frameon=False)
    doc.figure(fig_explode, 2.1, f"Each unconstrained junction is only slightly above the identity, yet after 64 "
               f"layers the signal is {free[-1] / free[0]:,.0f}× bigger. The mHC version never grows "
               f"(ends at {mhc[-1] / mhc[0]:.2f}×).")
    doc.para("DeepSeek V4 uses mHC with 4 lanes; it costs about **7 % more training time**†.")
    doc.callout("test", None, ["`test_sinkhorn_makes_a_doubly_stochastic_junction`",
                               "`test_doubly_stochastic_junctions_never_amplify`",
                               "`test_unconstrained_junctions_explode_but_mhc_stays_stable`: > 1000× vs never above 1×.",
                               "`test_junction_must_be_square`"])

    doc.section("12.4  Attention residuals: each layer chooses what to read (Kimi K3†)")
    doc.para("Instead of summing every earlier output with weight 1, let each layer **attend over the earlier "
             "layers**. Layer l has one learned query; the earlier layers' outputs (normalised) are the keys and "
             "the raw outputs are the values. The softmax shares add up to 1, so the input never blows up, and an "
             "early layer's edit can come back at full strength deep in the stack.")
    doc.equation(r"\mathrm{input}_l = \sum_{i<l} w_i\,v_i,\qquad w = \mathrm{softmax}_i\left(q_l\cdot\mathrm{RMSNorm}(v_i)\right)")
    ga = np.random.default_rng(9)
    prev = ga.normal(size=(12, 16))
    q_pick = 5 * rms_norm(prev[1])
    _, w_pick = attention_residual_input(prev, q_pick)
    _, w_rand = attention_residual_input(prev, ga.normal(size=16))
    _, w_blk, nb = block_attention_residual_input(prev, ga.normal(size=16), block_size=4)

    def fig_attres(fig, rect):
        r1, r2, r3 = split(rect, 3, gap=0.06, weights=[1, 1, 0.7])
        names = ["emb"] + [str(i) for i in range(1, 12)]
        ax = plot_axes(fig, r1, "plain residual: everyone weight 1", xlabel="earlier output")
        ax.bar(names, np.ones(12), color=COL["grey"])
        ax.set_ylim(0, 1.1)
        ax.tick_params(axis="x", labelsize=5.5)
        ax = plot_axes(fig, r2, "layer 12 reaches back to layer 1", xlabel="earlier output")
        ax.bar(names, w_pick, color=[COL["attn"] if i == 1 else tint(COL["attn"], 0.6) for i in range(12)])
        ax.set_ylim(0, 1.1)
        ax.tick_params(axis="x", labelsize=5.5)
        ax = plot_axes(fig, r3, f"block version: {nb} blocks", xlabel="block of 4 outputs")
        ax.bar([f"B{i + 1}" for i in range(nb)], w_blk, color=COL["kv"])
        ax.set_ylim(0, 1.1)
    doc.figure(fig_attres, 2.05, f"Weights from `attention_residual_input`: a query aligned with layer 1's output "
               f"puts {w_pick[1]:.0%} of the input on it. Kimi K3 reportedly† sums outputs in blocks and attends over "
               "blocks to keep the cost small.")
    doc.para("Kimi K3's reported result†: it matched a baseline trained with **1.25× the compute**, for under "
             "**2 % slower** inference.")
    doc.callout("test", None, ["`test_attention_residual_weights_are_shares_that_sum_to_one`",
                               "`test_a_layer_can_reach_back_and_pick_an_early_layer`",
                               "`test_attention_residual_input_stays_bounded_unlike_the_plain_sum`",
                               "`test_block_attention_residuals_attend_over_fewer_items`"])
    _ = w_rand


# =========================================================================== chapter 13
MASK = 99


def _oracle(target):
    def predict(canvas):
        L, V = len(target), 100
        probs = np.full((L, V), 1e-3)
        for i in range(L):
            filled = sum(1 for j in (i - 1, i + 1) if 0 <= j < L and canvas[j] != MASK)
            probs[i, target[i]] = 0.3 + 0.3 * filled - 0.001 * i
        return probs
    return predict


def lookup_and_output(doc: Doc):
    doc.chapter("13", "New lookup and new output: Engram, MTP, diffusion",
                "Video 1:41:30-1:47:20 · engram.py · mtp.py · diffusion.py · tests/test_12_engram_mtp_diffusion.py",
                tags=("Engram", "n-gram hash", "conditional memory", "multi-token prediction", "speculative decoding",
                      "diffusion"))
    doc.section("13.1  Engram: a giant phrase book at the entrance (DeepSeek)")
    doc.para("GPT-2 looks up **one token at a time**. A familiar phrase like \"Diana, Princess of Wales\" has to be "
             "assembled by the first ~6 layers from separate pieces, every time it appears. **Engram** adds huge "
             "tables indexed by the **last 2, 3 or 4 tokens**: the phrase is hashed to a row number, the row is "
             "read, and it is added (through a gate) into the residual stream at a couple of layers.")
    doc.steps([
        "**Take the n-gram** ending at the current token: the last 2 tokens, and the last 3.",
        "**Hash it** to a row number in a fixed-size table (the same phrase always lands on the same row).",
        "**Read** one row per table: a vector of d numbers.",
        "**Gate and add:** g = sigmoid(similarity of the hidden state and the memory); stream ← stream + g · memory.",
    ])
    words = ["Diana", ",", "Princess", "of", "Wales", "met", "the", "Princess", "of", "Wales"]
    ids = [17, 3, 41, 9, 58, 22, 5, 41, 9, 58]
    mem = EngramMemory(table_size=4096, d_model=16, orders=(2, 3), seed=0)
    _, reads, touched = mem.lookup(ids)

    def fig_engram(fig, rect):
        ax, H = ican(fig, rect)
        cw = 0.92
        for i, wd in enumerate(words):
            x = 0.55 + i * cw
            hit = i in (4, 9)
            box(ax, x, H - 0.3, cw - 0.08, 0.36, wd, fc=tint(COL["embed"], 0.4 if hit else 0.85),
                ec=COL["embed"], fs=6.8, bold=hit)
            r2 = ngram_hash(ids[i - 1:i + 1], 4096, seed=2) if i >= 1 else None
            r3 = ngram_hash(ids[i - 2:i + 1], 4096, seed=3) if i >= 2 else None
            label(ax, x, H - 0.72, f"{r2}" if r2 is not None else "-", fs=6.2,
                  color=COL["out"] if hit else INK, bold=hit)
            label(ax, x, H - 1.0, f"{r3}" if r3 is not None else "-", fs=6.2,
                  color=COL["out"] if hit else INK, bold=hit)
        label(ax, 0.02, H - 0.72, "2-gram row", fs=6.2, ha="right")
        label(ax, 0.02, H - 1.0, "3-gram row", fs=6.2, ha="right")
        ax.add_patch(mp.FancyBboxPatch((4.08, H - 1.15), 0.84, 0.95, boxstyle="round,pad=0.02", fc="none",
                                       ec=COL["out"], lw=1.3))
        ax.add_patch(mp.FancyBboxPatch((8.68, H - 1.15), 0.84, 0.95, boxstyle="round,pad=0.02", fc="none",
                                       ec=COL["out"], lw=1.3))
        label(ax, 5.0, H - 1.45, "\"of Wales\" and \"Princess of Wales\" hash to the same rows both times they appear",
              fs=6.8, italic=True)
        cbox(ax, 2.3, 0.35, 2.6, 0.42, "table row (16 numbers)", "weights", fs=6.8)
        arrow(ax, (3.6, 0.35), (4.6, 0.35))
        cbox(ax, 5.6, 0.35, 1.8, 0.42, "× gate g", "attn", fs=6.8)
        arrow(ax, (6.5, 0.35), (7.3, 0.35))
        plus(ax, 7.5, 0.35, r=0.17)
        cbox(ax, 8.85, 0.35, 2.2, 0.42, "residual stream", "resid", fs=6.8)
    doc.figure(fig_engram, 2.0, f"Real hash rows from `ngram_hash` (tables of 4,096 rows). The 10 tokens trigger "
               f"{int(reads.sum())} reads but only {len(touched)} distinct rows: repeated phrases reuse rows.")
    doc.bullets([
        "**Memory becomes conditional**, the way MoE made compute conditional: only rows for phrases that actually "
        "appear are read (one row per table per token), so the tables can live in ordinary host RAM, not GPU memory.",
        "**No layer is skipped**: Engram adds to the stream, it never replaces it. Early layers are simply freed from "
        "rebuilding familiar phrases.",
        "A 27 B model with Engram beat an MoE with the same parameters and compute†. DeepSeek V4.1 Flash carries "
        "**196 B parameters** of Engram tables†.",
    ])
    doc.callout("test", None, ["`test_hash_is_deterministic_and_in_range`",
                               "`test_same_phrase_reads_the_same_row_anywhere_in_the_text`",
                               "`test_reads_are_sparse_one_row_per_order_per_token`",
                               "`test_engram_adds_to_the_stream_and_never_replaces_it`"])

    doc.section("13.2  Multi-token prediction: draft ahead, verify in one pass")
    doc.para("Recall Chapter 0: decoding one token is **memory-bound**. Each pass spends its time reading every "
             "weight from memory, and the arithmetic units are mostly idle. Checking 3 or 4 tokens in the same pass "
             "therefore costs almost nothing extra. Multi-token prediction (MTP) exploits this:")
    doc.steps([
        "**Draft.** Small extra layers guess the next few tokens cheaply (DeepSeek V3: 1 extra layer; StepFun "
        "Step 5 preview: 3†).",
        "**Verify.** The main model runs **one** pass over context + drafts. Because attention is causal, that single "
        "pass gives its own prediction after every prefix.",
        "**Accept** drafts while they match the main model's predictions.",
        "**Correct** at the first mismatch with the main model's own token (or, if all matched, add a bonus token).",
    ])

    def target(ctx):
        return (ctx[-1] * 7 + 3) % 50

    def noisy(ctx):
        return target(ctx) if len(ctx) % 4 else 0
    ref, ref_p = greedy_decode(target, [1], 24)
    out, p = speculative_decode(target, noisy, [1], 24, n_drafts=3)

    def fig_mtp(fig, rect):
        ax, H = ican(fig, rect)
        label(ax, 0.1, H - 0.2, f"normal decoding: {ref_p} passes for 24 tokens", fs=7.4, ha="left", bold=True,
              color=INK)
        for i in range(24):
            ax.add_patch(mp.Rectangle((0.15 + i * 0.4, H - 0.65), 0.36, 0.3, fc=tint(COL["grey"], 0.4), ec="white"))
        label(ax, 0.1, H - 1.0, f"with 3 drafts per pass: {p} passes, identical output", fs=7.4, ha="left",
              bold=True, color=INK)
        x, outl = 0.15, [1]
        palette = [COL["attn"], COL["out"]]
        k = 0
        while len(outl) - 1 < 24:
            drafts, ctx = [], list(outl)
            for _ in range(3):
                d = noisy(ctx)
                drafts.append(d)
                ctx.append(d)
            targets = [target(outl + drafts[:i]) for i in range(4)]
            acc = []
            for d, t in zip(drafts, targets):
                if d != t:
                    acc.append((t, "fix"))
                    break
                acc.append((d, "ok"))
            else:
                acc.append((targets[-1], "bonus"))
            acc = acc[: 24 - (len(outl) - 1)]
            c = palette[k % 2]
            for tok, kind in acc:
                ax.add_patch(mp.Rectangle((x, H - 1.45), 0.36, 0.3, fc=tint(c, 0.35 if kind == "ok" else 0.7),
                                          ec="white", hatch="///" if kind == "fix" else None))
                x += 0.4
            outl.extend(t for t, _ in acc)
            k += 1
        label(ax, 0.1, H - 1.75, "each colour run = one pass of the main model · hatched = main model's correction at the "
              "first wrong draft · drafts here are wrong at every 4th position", fs=6.4, ha="left")
    doc.figure(fig_mtp, 1.55, "Real run of `speculative_decode` with a draft that is wrong every 4th position. "
               "Drafts change how many passes it takes, never what gets written.")
    acc = np.linspace(0, 1, 101)

    def fig_tpp(fig, rect):
        ax = plot_axes(fig, rect, "tokens written per main-model pass", xlabel="chance each draft is right",
                       ylabel="tokens / pass")
        for nd, c in ((1, COL["attn"]), (2, COL["kv"]), (3, COL["warn"])):
            ax.plot(acc, [expected_tokens_per_pass(a, nd) for a in acc], color=c, lw=2, label=f"{nd} draft(s)")
        ax.axvspan(0.85, 0.9, color=COL["gold"], alpha=0.25)
        ax.text(0.6, 1.95, "DeepSeek V3:\n85-90 % → ~1.8×", fontsize=7)
        ax.legend(fontsize=7, frameon=False)
    doc.figure(fig_tpp, 2.0, "Expected tokens per pass = 1 + p + p² + … (each draft only counts if all earlier ones "
               f"were right). One draft at 85 % gives {expected_tokens_per_pass(0.85, 1):.2f}.")
    doc.callout("test", None, ["`test_verify_accepts_correct_prefix_then_corrects`",
                               "`test_speculative_decoding_output_is_identical_to_greedy`",
                               "`test_perfect_three_drafts_write_four_tokens_per_pass`: 40 tokens in 10 passes.",
                               "`test_useless_drafts_cost_no_extra_passes`, `test_mtp_module_shapes`",
                               "`test_deepseek_v3_acceptance_gives_about_1_8x_tokens_per_pass`"])

    doc.section("13.3  Diffusion: fill a whole block of text at once")
    doc.para("Every model so far writes left to right. **Diffusion** text models (Google's Gemini Diffusion / "
             "Diffusion Gemma†) start from a canvas of **256 [MASK] placeholders** and refine it:")
    doc.steps([
        "**Predict** a token for every masked position at once (one forward pass).",
        "**Keep** the predictions the model is most sure about; leave the rest masked.",
        "**Repeat** (Diffusion Gemma uses up to 48 steps†) until the canvas is full.",
        "**Commit** the finished canvas to the KV cache and start the next canvas.",
    ])
    tgt = np.arange(32) % 90
    _, hist, steps = masked_diffusion_decode(_oracle(tgt), 32, 8, MASK)

    def fig_diff(fig, rect):
        ax, H = ican(fig, rect)
        c = 0.27
        prev = None
        for s_, cv in enumerate(hist):
            y = H - 0.25 - s_ * 0.3
            label(ax, 0.55, y - c / 2, "start" if s_ == 0 else f"step {s_}", fs=6.3, ha="right")
            for j in range(32):
                new = prev is not None and prev[j] == MASK and cv[j] != MASK
                fc = "#eceef2" if cv[j] == MASK else (COL["attn"] if new else tint(COL["attn"], 0.6))
                ax.add_patch(mp.Rectangle((0.7 + j * c, y - c + 0.02), c - 0.03, c - 0.03, fc=fc, ec="none"))
            prev = cv
    doc.figure(fig_diff, 1.95, f"`masked_diffusion_decode` on a 32-token canvas in {steps} steps: 4 new tokens "
               "(dark) per pass, chosen where the model is most confident. A filled token is never un-filled.")
    doc.para("Google reports **15-20 tokens per forward pass** and over **1,100 tokens per second** for a single "
             "user on one H100†.")
    doc.callout("test", None, ["`test_diffusion_fills_the_whole_canvas_in_few_passes`: 256 tokens in 16 passes.",
                               "`test_each_step_keeps_the_surest_tokens_and_never_unfills`",
                               "`test_diffusion_validates_steps`"])


# =========================================================================== chapter 14
SWAP_BUDGET = {
    "rope": "basics", "nope_layers": "basics", "rmsnorm": "basics", "swiglu": "basics",
    "gqa": "kv", "mqa_shared_kv": "kv", "mla": "kv", "sliding_window": "kv", "learned_sink": "fix",
    "gated_attention": "fix", "linear_hybrid": "kv", "dsa": "flops", "block_sparse": "flops",
    "compressed_sparse": "kv", "moe": "experts", "shared_expert": "experts", "aux_free_bias": "experts",
    "zero_experts": "experts", "mhc": "stream", "attention_residuals": "stream", "engram": "stream",
    "mtp": "output", "diffusion": "output",
}
GROUP_COL = {"basics": "#8c96a8", "kv": COL["kv"], "fix": COL["norm"], "flops": COL["attn"],
             "experts": COL["mlp"], "stream": COL["resid"], "output": COL["out"]}
GROUP_NAME = {"basics": "basics (Ch 3)", "kv": "smaller KV cache (Ch 5-8)", "fix": "attention fixes (Ch 7)",
              "flops": "fewer attention reads (Ch 9)", "experts": "experts (Ch 10-11)",
              "stream": "stream & lookup (Ch 12-13)", "output": "output (Ch 13)"}


def frontier_chapter(doc: Doc):
    doc.chapter("14", "The frontier, swap by swap", "Video 1:47:20-end · src/llm_arch/frontier.py · "
                "tests/test_13_frontier.py", tags=("swap matrix", "DeepSeek V4", "Kimi K3", "Gemma 4", "configs"))
    doc.para("The big lesson of the video: **every one of today's open models is still GPT-2's block** with some of "
             "this guide's swaps switched on. Each lab chooses which budget to spend less on.")
    doc.section("14.1  Who uses what")
    models = list(frontier.MODELS)
    swaps = frontier.SWAPS

    def fig_matrix(fig, rect):
        ax, H = ican(fig, rect)
        x0, cw, rh = 2.15, 0.338, 0.3
        top = H - 1.45
        for j, s_ in enumerate(swaps):
            ax.text(x0 + (j + 0.5) * cw, top + 0.08, s_.replace("_", " "), rotation=55, fontsize=6.6, ha="left",
                    va="bottom", rotation_mode="anchor", color=GROUP_COL[SWAP_BUDGET[s_]])
        for i, m in enumerate(models):
            y = top - (i + 1) * rh
            if i % 2 == 0:
                ax.add_patch(mp.Rectangle((0.05, y), x0 + len(swaps) * cw - 0.05, rh, fc="#f5f6f9", ec="none"))
            label(ax, x0 - 0.08, y + rh / 2, m, fs=6.8, ha="right", color=INK)
            for j, s_ in enumerate(swaps):
                if s_ in frontier.MODELS[m]["swaps"]:
                    ax.add_patch(mp.Circle((x0 + (j + 0.5) * cw, y + rh / 2), 0.1,
                                           fc=GROUP_COL[SWAP_BUDGET[s_]], ec="none"))
        y = top - len(models) * rh - 0.3
        for gi, (gk, nm) in enumerate(GROUP_NAME.items()):
            xx = 0.3 + (gi % 4) * 2.45
            yy = y - (gi // 4) * 0.3
            ax.add_patch(mp.Circle((xx, yy), 0.08, fc=GROUP_COL[gk], ec="none"))
            label(ax, xx + 0.15, yy, nm, fs=6.8, ha="left")
    doc.figure(fig_matrix, 4.75, "The swap matrix, drawn from `frontier.MODELS`: every row is a claim reported in the "
               "video†, not something this project measured. Colour = which "
               "part of the budget the swap targets. rope / rmsnorm / swiglu are marked as the near-universal "
               "post-GPT-2 basics; moe for every model the video groups under \"nearly all use experts\".")
    doc.callout("test", None, ["`test_every_swap_name_is_known`, `test_swap_matrix_has_a_row_per_model`",
                               "`test_active_parameters_never_exceed_total`"])
    doc.section("14.2  Highlights")
    doc.para("Every model fact below is a reported claim† from the video; the arithmetic on it (GB, shares) is "
             "computed by the code.")
    llama = budgets.kv_cache_bytes_per_token(32, 8, 128) * budgets.LONG_CONTEXT / GB
    flash = frontier.MODELS["DeepSeek V4 Flash"]["kv_bytes_per_token"] * budgets.LONG_CONTEXT / GB
    doc.bullets([
        "**DeepSeek V4 Pro** stacks nearly every swap: 4 residual lanes (mHC), compressed sparse attention beside a "
        "window, one shared KV head, 6 of 384 experts per token. **1.6 T total, 49 B per token.**†",
        f"**DeepSeek V4 Flash** stores about 3,500 bytes of KV cache per token†, so a full 131,072-token conversation "
        f"needs {flash:.2f} GB, against {llama:.1f} GB for Llama 3.1 8B. The catch: its 284 B parameters need more "
        "than one GPU just to sit in memory. Sam's next step is a bigger server, not a bigger cache.",
        "**MiniMax** left linear attention after M1's hybrid, went back to full attention in M2, and made it "
        "block-sparse in M3†.",
        f"**Kimi K3** is the biggest: 2.8 T parameters, 896 experts with 16 picked, 104 B active†, about 1 weight in "
        f"{1 / frontier.active_fraction('Kimi K3'):.0f} per token.",
        "**Gemma 4** is the dense one: every token pays for all 31 B weights†.",
    ])

    def fig_kv(fig, rect):
        r1, r2 = split(rect, 2, gap=0.1)
        ax = plot_axes(fig, r1, "KV cache for one 131k-token conversation", ylabel="GB")
        ax.bar(["Llama 3.1 8B\n(GQA)", "DeepSeek V4 Flash"], [llama, flash], color=[COL["warn"], COL["out"]])
        for i, v in enumerate((llama, flash)):
            ax.text(i, v + 0.3, f"{v:.2f} GB", ha="center", fontsize=7.5)
        ax2 = plot_axes(fig, r2, "share of weights used per token", ylabel="%")
        names = ["Gemma 4", "Mixtral 8x7B", "DeepSeek V3", "DeepSeek V4 Pro", "Kimi K3"]
        vals = [100 * frontier.active_fraction(n_) for n_ in names]
        ax2.bar([n_.replace(" ", "\n", 1) for n_ in names], vals,
                color=[COL["weights"]] + [COL["mlp"]] * 4)
        for i, v in enumerate(vals):
            ax2.text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=7)
        ax2.tick_params(axis="x", labelsize=6)
    doc.figure(fig_kv, 2.2, "Left: the KV budget, per conversation. Right: the compute budget, as active ÷ total.")
    doc.callout("test", None, ["`test_deepseek_v4_flash_kv_cache_is_under_half_a_gigabyte_vs_17_for_llama`",
                               "`test_kimi_k3_uses_about_one_weight_in_27_per_token`", "`test_gemma_4_is_the_dense_one`"])
    doc.section("14.3  Reading a model's config file")
    doc.para("Open a model's config.json and most swaps are named directly. Field names differ between model "
             "families, so read the names below as typical examples; each maps to a chapter and a budget:")
    doc.table(["config field (typical name)", "chapter", "budget it controls"], [
        ["num_key_value_heads", "5 MHA / GQA / MQA", "KV cache"],
        ["kv_lora_rank (512)", "6 MLA", "KV cache"],
        ["sliding_window", "7 windows", "KV cache + attention FLOPs"],
        ["a per-layer list of layer types (name varies)", "8 linear + hybrids", "KV cache"],
        ["index_topk (2048)", "9 DSA", "attention FLOPs"],
        ["n_routed_experts (896), num_experts_per_tok", "10-11 MoE", "compute vs weight memory"],
        ["num_nextn_predict_layers", "13 MTP", "passes per reply"],
    ], widths=[2.8, 1.8, 2.2])
    doc.section("14.4  Where it is converging")
    doc.bullets([
        "**Experts nearly everywhere**: fine-grained, with a shared expert and bias balancing.",
        "**A compressed or partial KV cache**: latents (MLA), one shared head, windows, or linear layers.",
        "**A mix of attention types** across layers rather than one kind repeated.",
        "**The last GPT-2 leftovers** (stream, lookup, output) are now being rewired too.",
    ])
    doc.table(["budget", "what grows it", "swaps that cut it"], [
        ["weight memory", "total parameters", "(MoE makes it worse; Engram moves some to host RAM)"],
        ["compute per token", "active parameters + 4·L·H·hd·t attention", "MoE, zero experts, DSA, block sparse, "
         "linear layers, windows"],
        ["KV cache", "2·L·H_kv·hd·bytes per token", "GQA/MQA, MLA, windows, linear hybrids, V4 compression"],
        ["passes per reply", "one token per pass", "MTP, diffusion"],
    ], widths=[1.3, 2.4, 3.1], bold_first=True)


# =========================================================================== appendices
def collect_tests():
    """(file, test name, docstring or "", parametrized?) for every top-level test function in the numbered test
    files of tests/. The video pipeline's tests check the course build, not any claim in this guide, so they are
    left out of Appendix A."""
    tdir = os.path.join(ROOT, "tests")
    out = []
    for fn in sorted(os.listdir(tdir)):
        if not re.match(r"test_\d+_\w+\.py$", fn) or "video" in fn:
            continue
        with open(os.path.join(tdir, fn), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                doc_ = ast.get_docstring(node)
                params = any(isinstance(d, ast.Call) and getattr(d.func, "attr", "") == "parametrize"
                             for d in node.decorator_list)
                desc = re.sub(r"\s+", " ", doc_).strip() if doc_ else ""
                out.append((fn, node.name, desc, params))
    return out


def appendix_tests(doc: Doc):
    tests = collect_tests()
    doc.chapter("A", "Every test, in plain words", "Generated from tests/ with Python's ast module",
                tags=("pytest", f"{len(tests)} test functions"))
    doc.para(f"The guide's mechanisms are backed by {len(tests)} test functions (some run several cases, marked "
             "*×n*). Most names are already sentences; where a test has a docstring it is printed under the name. "
             "Run them all with `python -m pytest`, or one file with `python -m pytest tests/test_06_mla.py -v`. "
             "The video pipeline has its own tests, which are not listed here.")
    doc.para("Where a test uses a real model's published numbers (marked † in the chapters), it checks the "
             "arithmetic on those numbers, not the numbers themselves.")
    by_file: dict[str, list] = {}
    for fn, nm, desc, params in tests:
        by_file.setdefault(fn, []).append((nm, desc, params))
    for fn, rows in by_file.items():
        doc.keep(1.3)
        doc.subsection(f"{fn}  ({len(rows)})")
        items = []
        for nm, desc, params in rows:
            tail = "  *×n*" if params else ""
            items.append(f"`{nm}`{tail}" + (f"\n{desc}" if desc else ""))
        for it in items:
            head, _, body = it.partition("\n")
            doc.bullets([head], size=8.2)
            if body:
                # Docstrings are code-ish text ("k=dt*B"): escape *, $ and ` so they print exactly as written.
                doc.para(escape_markup(body), size=8.2, color=MUTED, indent=0.2, after=0.04)


GLOSSARY = [
    ("Active parameters", "Weights actually used for one token; decides compute per token (Ch 10)."),
    ("Attention sink", "A token (usually the first) that soaks up attention a head doesn't need (Ch 7)."),
    ("Aux loss", "Extra training penalty that pushes experts toward even load (Ch 11)."),
    ("BF16", "16-bit number format; 2 bytes per number."),
    ("Block sparse", "Read whole contiguous blocks of past tokens, chosen by score (Ch 9)."),
    ("Causal mask", "Rule that a token may only read itself and earlier tokens."),
    ("Decode", "Writing the reply one token per pass; memory-bound (Ch 0)."),
    ("Delta rule", "Memory update that erases what a key held before writing the new value (Ch 8)."),
    ("Doubly stochastic", "Non-negative matrix whose rows and columns each sum to 1 (Ch 12)."),
    ("DSA", "DeepSeek Sparse Attention: indexer picks top-k past tokens to read (Ch 9)."),
    ("Embedding", "Table that turns a token id into a vector (Ch 1)."),
    ("Engram", "Hashed n-gram tables added into the stream (Ch 13)."),
    ("FlashAttention", "Exact attention computed tile by tile, never storing the T × T matrix (Ch 4)."),
    ("FLOP", "One multiply or add; a matrix multiply costs 2 per weight per token."),
    ("Gated attention", "Each head's output multiplied by a sigmoid gate, so a head can be silent (Ch 7)."),
    ("GQA", "Grouped-query attention: groups of query heads share K/V (Ch 5)."),
    ("Head", "One independent attention computation inside a layer."),
    ("Hybrid", "Model mixing linear-attention layers with a few full-attention layers (Ch 8)."),
    ("KV cache", "Stored keys and values of all past tokens, per layer (Ch 1-2)."),
    ("Latent", "Small compressed vector from which keys and values are rebuilt (Ch 6)."),
    ("Linear attention", "Attention without softmax, carried as a fixed-size memory S (Ch 8)."),
    ("Mamba-2", "State space model; a gated linear attention with per-token step size (Ch 8)."),
    ("mHC", "Hyper-connections with doubly stochastic junctions (Ch 12)."),
    ("MLA", "Multi-head latent attention: cache a latent, rebuild K/V per head (Ch 6)."),
    ("MoE", "Mixture of experts: router sends each token to k of N expert MLPs (Ch 10)."),
    ("MQA", "Multi-query attention: all heads share one K/V head (Ch 5)."),
    ("MTP", "Multi-token prediction: draft tokens, verify in one pass (Ch 13)."),
    ("NoPE", "No positional encoding in some layers (Ch 3)."),
    ("Online softmax", "Softmax computed in pieces with a running max and rescaling (Ch 4)."),
    ("Prefill", "Processing the whole prompt in one pass; compute-bound (Ch 0)."),
    ("QK-Norm", "Normalising queries and keys before the dot product (Ch 3)."),
    ("Residual stream", "The running vector each layer reads and adds its edit to (Ch 1, 12)."),
    ("RMSNorm", "LayerNorm without mean subtraction or bias (Ch 3)."),
    ("RoPE", "Rotary position embedding: rotate q and k by position-dependent angles (Ch 3)."),
    ("Router", "Small matrix scoring experts for each token (Ch 10)."),
    ("Shared expert", "Expert every token visits, holding common knowledge (Ch 11)."),
    ("Sinkhorn-Knopp", "Alternating row/column normalisation that makes a matrix doubly stochastic (Ch 12)."),
    ("Sliding window", "Each token reads only the last w tokens (Ch 7)."),
    ("Softmax", "Turns scores into positive shares adding to 1 (Ch 0)."),
    ("SwiGLU", "Gated MLP: SiLU(x·W_gate) ⊙ (x·W_up), then W_down (Ch 3)."),
    ("Top-k", "Keep the k largest scores."),
    ("Total parameters", "All weights in the model; decides weight memory (Ch 2, 10)."),
    ("Zero expert", "Expert with no weights that returns the token unchanged (Ch 11)."),
]


def appendix_glossary(doc: Doc):
    doc.chapter("B", "Glossary", "Every term in one place", tags=("terms",))
    doc.table(["term", "meaning"], [[a, b] for a, b in GLOSSARY], widths=[1.6, 5.2], size=8.4, bold_first=True)


def appendix_formulas(doc: Doc):
    doc.chapter("C", "Formula cheat sheet", "The equations of the guide, in order",
                tags=("formulas",))
    items = [
        # hd = head dimension, the symbol the notation table and every chapter use.
        ("Attention (Ch 1)", r"\mathrm{Attn}(Q,K,V) = \mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{hd}} + M\right)V"),
        # weights (2 per active parameter) plus attention over t past tokens, so not "weights FLOPs" only
        ("FLOPs per token (Ch 2)", r"\mathrm{FLOPs} \approx 2N_{active} + 4\,L\,H\,hd\,t"),
        ("KV cache per token (Ch 2)", r"\mathrm{bytes} = 2 \cdot L \cdot H_{kv} \cdot hd \cdot \mathrm{bytes\ per\ number}"),
        ("RoPE angle (Ch 3)", r"\theta_i = \mathrm{base}^{-2i/hd},\qquad \mathrm{angle} = m\,\theta_i"),
        ("RMSNorm (Ch 3)", r"\mathrm{RMSNorm}(x) = \frac{x}{\sqrt{\mathrm{mean}(x^2) + \epsilon}}\odot g"),
        ("SwiGLU (Ch 3)", r"\mathrm{MLP}(x) = \left(\mathrm{SiLU}(xW_{gate}) \odot xW_{up}\right)W_{down}"),
        ("Online softmax (Ch 4)", r"m' = \max(m, \max_j s_j),\quad \ell' = \ell\,e^{m-m'} + \sum_j e^{s_j-m'}"),
        ("GQA mapping (Ch 5)", r"\mathrm{kv\ head}(h) = \lfloor h \,/\, (H / H_{kv}) \rfloor"),
        ("MLA absorption (Ch 6)", r"q_h\cdot(c_sW_{uk}[h])^{\top} = (q_hW_{uk}[h]^{\top})\cdot c_s"),
        ("Learned sink (Ch 7)", r"[w_1..w_t, w_{sink}] = \mathrm{softmax}([s_1..s_t, s_{sink}])"),
        ("Linear attention (Ch 8)", r"S_t = S_{t-1} + k_tv_t^{\top},\qquad o_t = q_tS_t"),
        ("Gated DeltaNet (Ch 8)", r"S_t = a_t(I - \beta_tk_tk_t^{\top})S_{t-1} + \beta_tk_tv_t^{\top}"),
        ("Mamba-2 (Ch 8)", r"h_t = e^{\Delta t_tA}h_{t-1} + \Delta t_tB_tx_t^{\top},\quad y_t = C_th_t"),
        ("DSA indexer (Ch 9)", r"I_{t,s} = \sum_h w_{t,h}\,\mathrm{ReLU}(q_{t,h}\cdot k_s)"),
        ("MoE (Ch 10)", r"\mathrm{out}(x) = \sum_{j \in \mathrm{top}k} g_j(x)\,E_j(x)"),
        ("Switch aux loss (Ch 11)", r"\mathcal{L}_{aux} = N\sum_i f_iP_i"),
        ("Bias balancing (Ch 11)", r"b_i \leftarrow b_i + \gamma\,\mathrm{sign}(\bar{\ell} - \ell_i)"),
        ("Hyper-connections (Ch 12)", r"H_{l+1} = J_lH_l + \mathrm{post}_l\,f_l(\mathrm{pre}_l\cdot H_l)^{\top}"),
        ("MTP tokens per pass (Ch 13)", r"E[\mathrm{tokens}] = 1 + p + p^2 + \cdots + p^n"),
    ]
    for t, eq in items:
        doc.keep(0.75)
        doc.subsection(t)
        doc.equation(eq, size=12)
    _ = (MUTED,)
