"""Chapters 10-11: Mixture of Experts, then fine-grained / shared / balanced / zero experts."""
from __future__ import annotations

import matplotlib.patches as mp
import numpy as np

from llm_arch import frontier
from llm_arch.moe import (expert_combinations, expert_load, make_swiglu_expert, mixtral_8x7b_param_counts,
                          moe_layer, sigmoid_bias_router, softmax_topk_router, switch_aux_loss, update_balance_bias)

from .draw import COL, INK, arrow, box, cbox, heat, heat_axes, ican, label, plot_axes, plus, split, tint
from .layout import Doc

E_COLORS = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "#937860", "#da8bc3", "#8c8c8c"]


# =========================================================================== chapter 10
def moe(doc: Doc):
    doc.chapter("10", "Mixture of Experts", "Video 1:22:06-1:29:25 · src/llm_arch/moe.py · tests/test_10_moe.py",
                tags=("router", "top-k", "total vs active", "Mixtral", "Llama 4", "Kimi K3"))
    doc.para("Chapters 4-9 attacked attention. This chapter goes after the other big part of the block, the MLP, "
             "which holds about 70 % of the weights and therefore most of the compute per token (Chapter 2). The "
             "idea: replace the single MLP with **many expert MLPs** and a **router** that sends each token to only "
             "**k** of them.")

    def fig_moe(fig, rect):
        ax, H = ican(fig, rect)
        cy = H / 2
        cbox(ax, 0.65, cy, 0.95, 0.55, "token x", "resid", fs=7.5)
        cbox(ax, 2.3, cy, 1.5, 0.75, "router\nlogits = x·W_r\ntop-2 of 8", "attn", fs=6.8)
        arrow(ax, (1.13, cy), (1.55, cy))
        chosen = (2, 5)
        for e in range(8):
            y = H - 0.3 - e * (H - 0.6) / 7
            on = e in chosen
            box(ax, 5.0, y, 1.4, 0.3, f"expert {e + 1}", fc=tint(COL["mlp"], 0.45 if on else 0.9),
                ec=COL["mlp"] if on else "#c7ccd5", fs=6.5, bold=on, color=INK if on else "#9aa1ad")
            if on:
                arrow(ax, (3.05, cy), (4.3, y), lw=1.1, color=COL["mlp"])
                arrow(ax, (5.7, y), (7.35, cy), lw=1.1, color=COL["mlp"], text=f"× w{e + 1}", fs=6.5)
        plus(ax, 7.55, cy, r=0.2, sym="Σ")
        cbox(ax, 9.0, cy, 1.3, 0.55, "output", "out", fs=7.5)
        arrow(ax, (7.75, cy), (8.35, cy))
        label(ax, 5.0, 0.05, "the other 6 experts never see this token: no compute spent on them", fs=6.8, italic=True)
    doc.figure(fig_moe, 2.4, "A Mixtral-style MoE layer: the router sends each token to 2 of 8 experts and adds their "
               "outputs, weighted by the router's confidence.")

    doc.section("10.1  The router, step by step")
    g = np.random.default_rng(5)
    d, n = 8, 8
    experts = [make_swiglu_expert(d, 16, seed=s) for s in range(n)]
    x = g.normal(size=(1, d))
    Wr = g.normal(size=(d, n))
    idx, w, probs = softmax_topk_router(x, Wr, k=2)
    logits = (x @ Wr)[0]
    out, stats = moe_layer(x, experts, idx, w)
    manual = sum(w[0, j] * experts[idx[0, j]](x)[0] for j in range(2))
    doc.steps([
        "**Score every expert.** The router is one small matrix: logits = x·W_r, one number per expert.",
        "**Pick the top k.** Mixtral keeps the 2 largest logits†.",
        "**Weight them.** Softmax over just those 2 logits gives two weights that add to 1.",
        "**Run only the chosen experts** on the token and add their outputs, multiplied by the weights.",
    ])
    doc.equation(r"\mathrm{out}(x) = \sum_{j\in\mathrm{top}\text{-}k} \mathrm{softmax}(\mathrm{top}\text{-}k\;\mathrm{logits})_j"
                 r"\;\cdot\;\mathrm{expert}_j(x)".replace(r"\text{-}", "-"))

    def fig_router(fig, rect):
        r1, r2 = split(rect, 2, gap=0.08, weights=[1.3, 1])
        ax = plot_axes(fig, r1, "① router logits for one token", xlabel="expert")
        cols = [COL["mlp"] if e in idx[0] else COL["grey"] for e in range(n)]
        ax.bar(range(1, n + 1), logits, color=cols)
        ax.axhline(0, color="#888", lw=0.6)
        for e in range(n):
            ax.text(e + 1, logits[e] + (0.15 if logits[e] >= 0 else -0.15), f"{logits[e]:.1f}", ha="center",
                    va="bottom" if logits[e] >= 0 else "top", fontsize=6.5)
        ax.set_xticks(range(1, n + 1))
        ax2 = plot_axes(fig, r2, "②-③ softmax over the top 2")
        names = [f"expert {e + 1}" for e in idx[0]]
        ax2.bar(names, w[0], color=COL["mlp"])
        for i, v in enumerate(w[0]):
            ax2.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=7.5)
        ax2.set_ylim(0, 1.05)
    doc.figure(fig_router, 2.2, f"Real numbers from `softmax_topk_router`: experts {idx[0, 0] + 1} and "
               f"{idx[0, 1] + 1} win; their weights add to 1. Step ④ (`moe_layer`) then matches the hand-computed "
               f"weighted sum to {np.abs(out[0] - manual).max():.0e}.")
    doc.callout("test", None, [
        "`test_mixtral_router_picks_two_of_eight_and_weights_sum_to_one`",
        "`test_moe_output_is_the_weighted_sum_of_chosen_experts`",
        "`test_one_expert_with_k1_is_just_a_dense_mlp`: a 1-expert MoE is the ordinary MLP.",
        "`test_expert_index_out_of_range_is_rejected`",
    ])
    T = 24
    xs = g.normal(size=(T, d))
    idx_s, w_s, _ = softmax_topk_router(xs, Wr, k=2)
    pick = np.zeros((T, n))
    for t in range(T):
        pick[t, idx_s[t]] = w_s[t]
    load = expert_load(idx_s, n)

    def fig_seq(fig, rect):
        r1, r2 = split(rect, 2, gap=0.07, weights=[1.6, 1])
        a = heat_axes(fig, r1, left=0.45, bottom=0.4)
        heat(a, pick.T, "router weights: experts (rows) × tokens (columns)", cmap="Reds", vmin=0, vmax=1,
             xlabel="token", ylabel="expert", tfs=7.5)
        a.set_yticks(range(n), [str(e + 1) for e in range(n)], fontsize=6)
        ax = plot_axes(fig, r2, "load: tokens per expert", xlabel="expert")
        ax.bar(range(1, n + 1), load, color=E_COLORS)
        ax.axhline(load.mean(), color=INK, ls="--", lw=0.8)
        ax.set_xticks(range(1, n + 1))
    doc.figure(fig_seq, 2.2, "Routing 24 tokens. Every column has exactly 2 coloured cells. Some experts get more "
               "tokens than others; Chapter 11 is about keeping that load even.")

    doc.section("10.2  Total vs active parameters")
    mix = mixtral_8x7b_param_counts()
    doc.para("MoE splits Chapter 2's first two budgets apart:")
    doc.bullets([
        "**Total parameters** decide **weight memory**: every expert must sit in memory, because any token might "
        "pick it.",
        "**Active parameters** decide **compute per token**: only the chosen experts (plus attention and the "
        "embeddings) do any math.",
    ])

    def fig_tot(fig, rect):
        ax = plot_axes(fig, rect, "Mixtral 8×7B (Sam's dimensions: 32 layers, d = 4,096, 8 experts, top-2)",
                       xlabel="billions of parameters", left=1.1)
        other = mix["total"] - 32 * mix["per_expert"] * 8
        ax.barh(["active\n(compute)", "total\n(memory)"], [other / 1e9, other / 1e9], color=COL["attn"], height=0.55,
                label="attention, embeddings, router")
        ax.barh(["active\n(compute)", "total\n(memory)"], [32 * mix["per_expert"] * 2 / 1e9, 32 * mix["per_expert"] * 8 / 1e9],
                left=[other / 1e9] * 2, color=COL["mlp"], height=0.55, label="experts")
        for i, v in enumerate((mix["active"], mix["total"])):
            ax.text(v / 1e9 + 0.5, i, f"{v / 1e9:.1f} B", va="center", fontsize=8, fontweight="bold")
        ax.set_xlim(0, 55)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    doc.figure(fig_tot, 1.8, f"With its published configuration†, Mixtral holds {mix['total'] / 1e9:.1f} B weights in "
               f"memory but each token computes with only {mix['active'] / 1e9:.1f} B, about the cost of a 13 B dense "
               "model.")
    doc.callout("test", None, "`test_mixtral_total_vs_active_parameters`: 46.7 B total, 12.9 B active, counted "
                "matrix by matrix.")
    doc.table(["model†", "total", "active per token", "note"], [
        ["Mixtral 8×7B", "46.7 B", "12.9 B", "8 experts, top-2"],
        ["Llama 4 Maverick", "400 B", "17 B", "Meta's first MoE; Llama 3 stayed dense on purpose for training stability"],
        ["Kimi K3", "2.8 T (≈ 5.6 TB in BF16)", "104 B", "896 experts, 16 picked"],
    ], widths=[1.5, 1.6, 1.2, 2.7])
    doc.section("10.3  Do experts specialise by topic?")
    doc.para("It is tempting to imagine a \"heart doctor\" expert and an \"eye doctor\" expert. Mixtral's team "
             "looked and found no clean topic split†: routing follows the *shape* of the text (syntax, code "
             "indentation, punctuation) more than its subject.")
    doc.callout("warn", "The catch", "Memory. All experts must be resident, so a big MoE needs several GPUs just to "
                "hold its weights, even though each token touches only a few of them. MoE trades budget 1 for budget 2.")


# =========================================================================== chapter 11
def better_experts(doc: Doc):
    doc.chapter("11", "Better experts: fine-grained, shared, balanced, zero",
                "Video 1:29:25-1:36:40 · src/llm_arch/moe.py · tests/test_10_moe.py",
                tags=("DeepSeekMoE", "shared expert", "routing collapse", "aux loss", "bias balancing", "zero experts"))
    doc.section("11.1  Fine-grained experts (DeepSeekMoE, 2024)")
    doc.para("With only 8 big experts, each one has to cover a mix of unrelated knowledge (*knowledge hybridity*). "
             "DeepSeekMoE cuts every expert into m smaller ones and picks m times as many. The compute per token "
             "stays the same, but the number of possible combinations explodes, so experts can specialise.")
    c1, c2 = expert_combinations(8, 2), expert_combinations(64, 16)

    def fig_fine(fig, rect):
        ax, H = ican(fig, rect)
        label(ax, 2.3, H - 0.2, "8 experts, pick 2", fs=7.6, bold=True, color=INK)
        for e in range(8):
            on = e in (1, 6)
            ax.add_patch(mp.Rectangle((0.3 + e * 0.52, H - 1.35), 0.46, 0.9,
                                      fc=tint(COL["mlp"], 0.3 if on else 0.88), ec="white"))
        label(ax, 2.3, H - 1.65, f"{c1} possible combinations", fs=7.2, bold=True, color=COL["mlp"])
        label(ax, 7.4, H - 0.2, "64 quarter-size experts, pick 16", fs=7.6, bold=True, color=INK)
        rng = np.random.default_rng(1)
        on = set(rng.choice(64, 16, replace=False))
        for e in range(64):
            r_, c_ = divmod(e, 16)
            ax.add_patch(mp.Rectangle((5.25 + c_ * 0.26, H - 0.65 - r_ * 0.24), 0.23, 0.21,
                                      fc=tint(COL["mlp"], 0.3 if e in on else 0.88), ec="white"))
        label(ax, 7.4, H - 1.65, f"{c2:.2e} possible combinations".replace("e+14", " × 10¹⁴"), fs=7.2, bold=True,
              color=COL["mlp"])
        label(ax, 5.0, 0.15, "same shaded area = same compute per token", fs=7, italic=True)
    doc.figure(fig_fine, 2.05, "Same compute, vastly more ways to combine knowledge.")
    doc.callout("test", None, "`test_fine_grained_experts_give_vastly_more_combinations`: 28 vs 4.9 × 10¹⁴.")

    def fig_count(fig, rect):
        ax = plot_axes(fig, rect, "experts per MoE layer", ylabel="experts")
        names = ["Mixtral", "DeepSeek V3", "Kimi K2", "Qwen 3.5", "Kimi K3"]
        vals = [8, 256, 384, 512, 896]
        ax.bar(names, vals, color=COL["mlp"])
        for i, v in enumerate(vals):
            ax.text(i, v + 15, str(v), ha="center", fontsize=7.5)
    doc.figure(fig_count, 1.9, "Experts per layer, as reported in the video†.")

    doc.section("11.2  The shared expert: a front desk every token visits")
    doc.para("Some knowledge, such as grammar, is needed by every token. With routed experts only, it would be "
             "re-learned inside many experts. A **shared expert** that every token always visits holds it once, and "
             "the routed experts are free to specialise. DeepSeek V3: 256 routed experts + 1 shared, 8 picked per "
             "token, giving **671 B total / 37 B active**†. A 16 B DeepSeekMoE matched Llama 2 7B with about 40 % of "
             "the compute†.")

    def fig_shared(fig, rect):
        ax, H = ican(fig, rect)
        cy = H / 2
        cbox(ax, 0.6, cy, 0.9, 0.5, "token", "resid", fs=7.5)
        cbox(ax, 3.2, cy + 0.55, 2.6, 0.45, "shared expert (always)", "out", fs=7.2, strong=True)
        cbox(ax, 3.2, cy - 0.45, 2.6, 0.5, "router: sigmoid + bias\n→ top-8 of 256", "attn", fs=6.8)
        for j in range(8):
            ax.add_patch(mp.Rectangle((5.25 + j * 0.3, cy - 0.6), 0.26, 0.3, fc=tint(COL["mlp"], 0.35), ec="white"))
        label(ax, 6.45, cy - 0.95, "8 small routed experts", fs=6.6)
        arrow(ax, (1.05, cy + 0.1), (1.9, cy + 0.55))
        arrow(ax, (1.05, cy - 0.1), (1.9, cy - 0.45))
        arrow(ax, (4.5, cy - 0.45), (5.2, cy - 0.45))
        plus(ax, 8.4, cy, r=0.2, sym="Σ")
        arrow(ax, (4.5, cy + 0.55), (8.25, cy + 0.12), rad=-0.1)
        arrow(ax, (7.65, cy - 0.45), (8.25, cy - 0.1))
        cbox(ax, 9.4, cy, 0.9, 0.5, "output", "out", fs=7.5)
        arrow(ax, (8.6, cy), (8.95, cy))
    doc.figure(fig_shared, 1.75, "DeepSeek V3's MoE layer as reported†: one shared expert for everything common, eight "
               "routed experts for everything specific.")
    doc.callout("test", None, "`test_shared_expert_sees_every_token`: every token gets exactly 2 routed + 1 shared "
                "expert call, and removing the shared expert subtracts exactly its output.")

    doc.section("11.3  Load balancing: avoiding routing collapse")
    doc.para("**Routing collapse** is a rich-get-richer loop. Early in training a few experts happen to be slightly "
             "better, so the router sends them more tokens, so they train more and get better still. Soon a "
             "handful do all the work while the rest, and the GPUs that hold them, sit idle.")
    doc.subsection("The classic fix: an auxiliary loss (Switch Transformer)")
    doc.para("Add a penalty to the training loss that is smallest when load is even. With f_i the share of picks "
             "sent to expert i and P_i its average router probability:")
    doc.equation(r"\mathcal{L}_{aux} = N\sum_{i=1}^{N} f_i\,P_i\qquad(=1\;\mathrm{when\;balanced},\;\;=N\;\mathrm{when\;one\;expert\;takes\;all})")
    N = 8
    bal_idx = np.arange(64).reshape(32, 2) % N
    bal = switch_aux_loss(np.full((32, N), 1 / N), bal_idx, N)
    col_probs = np.zeros((32, N))
    col_probs[:, 0] = 1.0
    col = switch_aux_loss(col_probs, np.zeros((32, 1), dtype=int), N)
    doc.para(f"Computed by `switch_aux_loss`: perfectly balanced routing gives **{bal:.2f}**; everything sent to one "
             f"expert gives **{col:.2f}** (= N). The downside: this extra loss pulls the model away from its real job, "
             "predicting the next token well.")
    doc.callout("test", None, "`test_aux_loss_is_one_when_balanced_and_large_when_collapsed`.")
    doc.subsection("DeepSeek V3's fix: an auxiliary-loss-free bias")
    doc.para("Give every expert a bias that is added to its score **only when choosing** the top-k. After each "
             "batch, nudge the bias of overloaded experts down and of idle experts up by a small fixed step. The bias "
             "changes *who* is picked, never *how much* the chosen outputs count, because the mixing weights still "
             "come from the raw scores.")
    doc.steps([
        "**Score:** s_i = sigmoid(x·W_r)_i for every expert.",
        "**Choose** the top-k by s_i + b_i (the bias only affects this choice).",
        "**Weight** the chosen experts by s_i / Σ s_chosen (no bias here).",
        "**Nudge:** after the batch, b_i ← b_i + γ·sign(mean load − load_i).",
    ])
    gb = np.random.default_rng(11)
    d = 8
    W = np.vstack([0.5 * gb.normal(size=(d, N)), np.zeros((1, N))])
    W[-1, :2] = 2.0

    def load_with(bias, n_tokens=256):
        xx = np.hstack([gb.normal(size=(n_tokens, d)), np.ones((n_tokens, 1))])
        ii, _, _ = sigmoid_bias_router(xx, W, 2, bias=bias)
        return expert_load(ii, N)

    bias = np.zeros(N)
    before = load_with(bias, 4096)
    hist = []
    for step in range(400):
        gamma = 0.01 if step < 300 else 0.002
        ld = load_with(bias)
        hist.append(ld.max() / ld.mean())
        bias = update_balance_bias(bias, ld, gamma=gamma)
    after = load_with(bias, 4096)

    def fig_bal(fig, rect):
        r1, r2, r3 = split(rect, 3, gap=0.06)
        for r, ld, t in ((r1, before, "load before (bias = 0)"), (r2, after, "load after 400 nudges")):
            ax = plot_axes(fig, r, t, xlabel="expert")
            ax.bar(range(1, N + 1), ld / ld.sum() * N, color=E_COLORS)
            ax.axhline(1, color=INK, ls="--", lw=0.8)
            ax.set_ylim(0, 3.2)
            ax.set_xticks(range(1, N + 1))
        ax = plot_axes(fig, r3, "imbalance (max / mean load)", xlabel="update step")
        ax.plot(hist, color=COL["attn"], lw=1)
        ax.axhline(1, color=INK, ls="--", lw=0.8)
    doc.figure(fig_bal, 2.15, "The same simulation as the test: a router that strongly favours experts 1 and 2. "
               f"Imbalance drops from {before.max() / before.mean():.2f}× to {after.max() / after.mean():.2f}× "
               "(dashed line = perfectly even).")
    doc.para("DeepSeek reports better models *and* better balance with this method†. It is now used by DeepSeek, "
             "Kimi, GLM, MiniMax and StepFun†.")
    doc.callout("test", None, ["`test_bias_changes_who_is_picked_but_never_how_much_they_count`",
                               "`test_aux_loss_free_balancing_evens_out_a_lopsided_router`"])

    doc.section("11.4  Zero experts (Meituan LongCat)")
    doc.para("A comma does not need the same math as a hard technical word. LongCat 2.5 adds **128 zero experts** "
             "beside 768 real ones†. A zero expert has no weights and hands the token back unchanged, so it costs no "
             "compute and no memory. The router learns to send easy tokens there, so easy tokens spend less. "
             "LongCat Flash (560 B) activates between 18.6 B and 31.3 B per token, about 27 B on average†.")
    gz = np.random.default_rng(2)
    xz = gz.normal(size=(6, 8))
    ex = [make_swiglu_expert(8, 16, seed=s) for s in range(4)]
    idx_z = np.array([[0, 1], [0, 4], [4, 5], [2, 3], [5, 4], [1, 5]])
    w_z = np.full((6, 2), 0.5)
    _, st = moe_layer(xz, ex, idx_z, w_z, n_zero_experts=2)
    words = ["The", ",", "the", "eigenvalue", ".", "of"]

    def fig_zero(fig, rect):
        ax = plot_axes(fig, rect, "real expert calls per token (top-2, 4 real + 2 zero experts)", ylabel="expert calls")
        ax.bar(words, st["real_expert_calls"], color=[COL["mlp"] if c == 2 else (COL["compute"] if c == 1 else COL["grey"])
                                                     for c in st["real_expert_calls"]])
        for i, c in enumerate(st["real_expert_calls"]):
            ax.text(i, c + 0.06, f"{c}" + ("  (both picks were zero experts)" if c == 0 else ""), ha="center",
                    fontsize=6.8)
        ax.set_ylim(0, 2.5)
    doc.figure(fig_zero, 1.9, "Computed with `moe_layer(..., n_zero_experts=2)` and a hand-made routing: tokens "
               "routed to zero experts skip that share of the math.")
    doc.callout("test", None, "`test_zero_experts_return_the_token_and_cost_no_math`.")

    doc.section("11.5  The trend")
    pts = [(nm, i["total_b"], i["active_b"]) for nm, i in frontier.MODELS.items()
           if "total_b" in i and "active_b" in i and i["total_b"] > 1]
    pts = [p_ for p_ in pts if p_[0] != "GPT-2 (2019)"]

    def fig_trend(fig, rect):
        ax = plot_axes(fig, rect, "total vs active parameters (models with both numbers in the video)",
                       xlabel="total parameters (B, log scale)", ylabel="active per token (B, log)")
        offs = {"GPT-2 (2019)": (5, -2), "Llama 3.1 8B": (5, 4), "Gemma 4": (-10, 8), "Mixtral 8x7B": (5, -9),
                "DeepSeek V3": (-20, 7), "DeepSeek V4 Pro": (-30, -12), "Kimi K3": (-20, 7)}
        for nm, tot, act in pts:
            dense = tot == act
            ax.scatter(tot, act, color=COL["weights"] if dense else COL["mlp"], s=30, zorder=3)
            ax.annotate(nm, (tot, act), xytext=offs.get(nm, (4, 3)), textcoords="offset points", fontsize=6.5)
        xs = np.logspace(0.5, 3.6, 50)
        ax.plot(xs, xs, color=COL["grey"], ls="--", lw=0.8)
        ax.plot(xs, xs / 27, color=COL["grey"], ls=":", lw=0.8)
        ax.text(150, 400, "dense: active = total", fontsize=6.5, color=COL["grey"])
        ax.text(400, 8, "1 weight in 27", fontsize=6.5, color=COL["grey"])
        ax.set_xscale("log")
        ax.set_yscale("log")
    doc.figure(fig_trend, 2.5, "Reported sizes†: total parameters went from 47 B to 2.8 T while active parameters grew only from "
               "~13 B to 104 B. Many models now use about 1 weight in 20-30 per token.")
    _ = (box, label, heat)
