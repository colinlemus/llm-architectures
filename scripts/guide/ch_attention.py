"""Chapters 3-7: better parts, attention costs + FlashAttention, KV sharing, MLA, windows + sinks."""
from __future__ import annotations

import matplotlib.patches as mp
import numpy as np

from llm_arch import budgets
from llm_arch.attention import chunked_mask, flash_attention, grouped_query_attention, sliding_window_mask
from llm_arch.common import causal_mask, gelu, scaled_dot_product_attention, sigmoid, silu, softmax
from llm_arch.mla import (gqa_values_per_token_per_layer, init_mla, mla_attention_absorbed, mla_attention_naive,
                          mla_cache, mla_values_per_token_per_layer)
from llm_arch.mlp import gelu_mlp_params, swiglu_mlp_params
from llm_arch.norms import layer_norm, qk_norm, rms_norm
from llm_arch.positions import apply_rope, llama3_scale_inv_freq, rope_inv_freq
from llm_arch.sinks import attention_with_learned_sink, gated_attention, streaming_llm_mask

from .draw import (COL, INK, MUTED, arrow, box, cbox, grid, heat, heat_axes, ican, label, plot_axes, plus, split,
                   tint)
from .layout import Doc
from .recipes import gemma_style_kv_bytes

GB = 1e9
CFG = budgets.LLAMA_3_1_8B
SAM_WEIGHT_BYTES = budgets.weight_memory_bytes(budgets.dense_param_breakdown(CFG)["total"])   # 16.06 GB in BF16


def sam_mla_bytes_per_token() -> float:
    """KV cache per token if Sam's 32-layer model used DeepSeek-style MLA: 32 layers x (512 + 64) values x 2 bytes."""
    return CFG.n_layers * mla_values_per_token_per_layer(512, 64) * budgets.BF16


def _mask_panel(fig, rect, m, title, color="Blues"):
    a = heat_axes(fig, rect, left=0.12, bottom=0.12, top=0.42)
    a.imshow(np.where(m, 1.0, 0.0), cmap=color, vmin=0, vmax=1.4)
    a.set_title(title, fontsize=7.2, fontweight="bold", color=INK)
    a.set_xticks([])
    a.set_yticks([])
    for s in a.spines.values():
        s.set_color("#8b93a1")
    return a


# =========================================================================== chapter 3
def better_parts(doc: Doc):
    doc.chapter("3", "Better parts: positions, norms, MLP", "Video 21:36-32:02 · positions.py · norms.py · mlp.py",
                tags=("RoPE", "Llama 3.1 scaling", "NoPE", "RMSNorm", "QK-Norm", "SwiGLU", "no biases"))
    doc.para("Between GPT-2 (2019) and Llama 3 (2024†) almost every lab made the same four small swaps. None of them "
             "changes the block's shape; each one is simply a better version of an existing part.")
    doc.table(["part", "GPT-2 (2019)", "Llama-style (2023 onward)", "why"], [
        ["positions", "learned table, added once at the entrance", "RoPE inside every layer (NoPE in some)",
         "works past the training length, encodes *relative* distance"],
        ["norm", "LayerNorm", "RMSNorm (+ QK-Norm)", "cheaper; QK-Norm keeps training stable"],
        ["MLP", "GELU, 2 matrices", "SwiGLU, 3 matrices", "each token gates its own features"],
        ["biases", "everywhere", "none", "fewer numbers, no quality loss"],
    ], widths=[0.9, 1.7, 2.0, 2.2])

    # ---------------------------------------------------------------- order blind
    doc.section("3.1  The problem: attention cannot see word order")
    doc.para("Look at the attention recipe again: scores are dot products between rows, and the output is a "
             "weighted mix of rows. Nothing in it says *where* a row sits. Shuffle the tokens and every output is "
             "simply shuffled the same way. Without help, \"dog bites man\" and \"man bites dog\" produce exactly "
             "the same three vectors.")
    g = np.random.default_rng(4)
    emb = {w: g.normal(size=8) for w in ("dog", "bites", "man")}
    Wq, Wk, Wv = (g.normal(size=(8, 8)) * 0.5 for _ in range(3))

    def run(words, rope):
        x = np.stack([emb[w] for w in words])
        q, k, v = x @ Wq, x @ Wk, x @ Wv
        if rope:
            pos = np.arange(len(words))
            q, k = apply_rope(q, pos), apply_rope(k, pos)
        return scaled_dot_product_attention(q, k, v)[0]   # no mask: the pure order question

    a, b = ["dog", "bites", "man"], ["man", "bites", "dog"]

    def fig_order(fig, rect):
        ax, H = ican(fig, rect)
        top = H - 0.42
        c = 0.2
        vm = 2.0
        panels = [("no positions:\n\"dog bites man\"", a, False), ("no positions:\n\"man bites dog\"", b, False),
                  ("with RoPE:\n\"dog bites man\"", a, True), ("with RoPE:\n\"man bites dog\"", b, True)]
        for i, (t, words, rope) in enumerate(panels):
            x0 = 0.75 + i * 2.4 + (0.35 if i >= 2 else 0)
            out = run(words, rope)
            grid(ax, out, x0, top, c, vmax=vm, rows=words, lfs=6.5, title=t, tfs=6.8)
        ax.plot([5.3, 5.3], [0.15, H - 0.1], color="#ccd", lw=1, ls="--")
        label(ax, 2.75, 0.3, "same word → identical row, whatever its position", fs=7, italic=True)
        label(ax, 7.9, 0.3, "same word → different rows: order now matters", fs=7, italic=True)
    doc.figure(fig_order, 1.8, "Attention outputs (no causal mask) for the same three words in two orders. "
               "Without positions, \"dog\" gets the identical output row in both sentences. With RoPE it does not.")
    doc.callout("test", None, ["`test_attention_without_positions_is_order_blind`: permuting the input permutes the "
                               "output, row for row.", "`test_rope_breaks_order_blindness`."])

    doc.section("3.2  GPT-2's answer: a learned table of positions")
    doc.para("GPT-2 learns one extra vector per position and adds it to the token's vector at the entrance "
             "(Chapter 1, Step 1). It works, but it has a hard wall: the table has 1,024 rows, so there is no "
             "vector for position 1,025. The model simply cannot read longer text. It also encodes *absolute* "
             "position, while language mostly cares about *relative* position: \"the word two before me\".")
    doc.callout("test", None, "`test_learned_table_cannot_go_past_its_last_row`: asking for one more position than "
                "the table has raises an error.")

    # ---------------------------------------------------------------- rope
    doc.section("3.3  RoPE: rotate queries and keys by their position")
    doc.para("**Rotary position embedding** (RoPE) leaves the token's vector alone and instead *rotates* each "
             "query and key, inside every attention layer, by an angle that grows with position. Step by step:")
    doc.steps([
        "**Pair up the numbers.** A head's query (or key) has hd numbers. Treat them as hd/2 pairs: in the "
        "\"rotate-half\" layout used here, number i is paired with number i + hd/2. Each pair is a little 2-D arrow.",
        "**Give each pair a speed.** Pair i turns at θᵢ = base^(−2i/hd) radians per position (base 10,000 in the "
        "original RoPE). Pair 0 turns about one radian per token; the last pairs turn extremely slowly.",
        "**Rotate.** At position m, rotate pair i by angle m·θᵢ. A rotation never changes an arrow's length, only "
        "its direction.",
        "**Score as usual.** Query at position m, key at position n. Rotating q by mθ and k by nθ is the same as "
        "rotating only k by (n − m)θ, so the score depends on the content *and on the distance m − n*, never on "
        "where in the document the pair sits.",
    ])
    doc.equation(r"x'_i = x_i\cos m\theta_i - x_{i+hd/2}\sin m\theta_i,\qquad "
                 r"x'_{i+hd/2} = x_i\sin m\theta_i + x_{i+hd/2}\cos m\theta_i")
    doc.equation(r"(R_m q)\cdot(R_n k) = q\cdot(R_{n-m}\,k)\quad\Rightarrow\quad \mathrm{score\;depends\;on\;} n-m")
    inv = rope_inv_freq(16)

    def fig_clock(fig, rect):
        r1, r2, r3 = split(rect, 3, gap=0.05, weights=[1, 1, 1.25])
        for r, pair, step, t in ((r1, 0, 1, "pair 0: positions 0-5"), (r2, 6, 200, "pair 6: positions 0-1,000")):
            ax = plot_axes(fig, r, t, pad=True)
            ax.set_aspect("equal")
            ax.set_xlim(-1.25, 1.25)
            ax.set_ylim(-1.25, 1.25)
            ax.add_patch(mp.Circle((0, 0), 1, fill=False, ec="#ccd", lw=0.8))
            cmap = __import__("matplotlib").colormaps["viridis"]
            for pos in range(0, 6 * step, step):
                ang = pos * inv[pair]
                c = cmap(pos / (6 * step))
                ax.annotate("", (np.cos(ang), np.sin(ang)), (0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4))
                ax.text(1.13 * np.cos(ang), 1.13 * np.sin(ang), str(pos), fontsize=6, color=c, ha="center",
                        va="center")
            ax.set_xticks([])
            ax.set_yticks([])
        ax = plot_axes(fig, r3, "speed of each pair (hd = 16)", xlabel="pair i", ylabel="radians per position")
        ax.bar(range(8), inv, color=[COL["attn"] if i == 0 else (COL["compute"] if i == 6 else COL["grey"])
                                    for i in range(8)])
        ax.set_yscale("log")
    doc.figure(fig_clock, 2.35, "The same arrow at different positions. Pair 0 (the \"second hand\") turns about "
               f"a radian per token, so it tells neighbours apart. Pair 6 (the \"hour hand\") turns "
               f"{inv[6]:.3f} radians per token, so it needs {inv[0] / inv[6]:,.0f} tokens to turn as far, and it "
               "tells far-apart tokens apart.")
    gq = np.random.default_rng(2)
    qv, kv = gq.normal(size=16), gq.normal(size=16)
    n = 12
    Sc = np.array([[apply_rope(qv[None], [m])[0] @ apply_rope(kv[None], [j])[0] for j in range(n)] for m in range(n)])

    def fig_toeplitz(fig, rect):
        r1, r2 = split(rect, 2, gap=0.08, weights=[1, 1.3])
        a = heat_axes(fig, r1, left=0.45, bottom=0.42)
        heat(a, Sc, "score(q at m, k at n), same q and k", cmap="viridis",
             xlabel="key position n", ylabel="query position m", tfs=7.5)
        ax = plot_axes(fig, r2, "score vs distance n − m", xlabel="n − m", ylabel="score")
        for m in (0, 3, 7):
            ns = np.arange(n)
            ax.plot(ns - m, Sc[m], "o-", ms=3, lw=1, label=f"query at m = {m}")
        ax.legend(fontsize=6.5, frameon=False)
    doc.figure(fig_toeplitz, 2.4, "Left: the same query and key content placed at every pair of positions. Every "
               "diagonal has one colour, because only the distance matters. Right: three different query positions "
               "plotted against distance land exactly on top of each other.")
    doc.callout("test", None, ["`test_rope_is_a_rotation_so_lengths_are_preserved`",
                               "`test_rope_scores_depend_only_on_relative_distance`",
                               "`test_rope_first_pair_spins_fastest` and `test_rope_requires_even_head_dim`"])

    doc.subsection("Stretching the context: Llama 3.1's RoPE scaling")
    doc.para("A model trained on 8,192-token texts has never seen the slow pairs turn further than they do in "
             "8,192 positions. Llama 3.1† reaches 131,072 tokens by **slowing only the slow hands by 8×**, so long "
             "distances map back into angles the model has seen, while the fast hands (local detail) stay untouched, "
             "with a smooth blend in between. A short round of training on long text finishes the job.")
    base_inv = rope_inv_freq(128, base=500_000.0)
    scaled = llama3_scale_inv_freq(base_inv)

    def fig_scale(fig, rect):
        ax = plot_axes(fig, rect, "Wavelength of each RoPE pair (tokens per full turn), hd = 128, base 500,000",
                       xlabel="pair i (fast → slow)", ylabel="wavelength (tokens)")
        ax.plot(2 * np.pi / base_inv, color=COL["grey"], lw=2, label="original")
        ax.plot(2 * np.pi / scaled, color=COL["attn"], lw=2, label="Llama 3.1 scaled (factor 8)")
        ax.axhline(8192 / 4, color=COL["out"], ls=":", lw=1)
        ax.axhline(8192, color=COL["warn"], ls=":", lw=1)
        ax.text(1, 8192 / 4 * 1.25, "2,048: shorter → untouched", fontsize=6.5, color=COL["out"])
        ax.text(1, 8192 * 1.25, "8,192: longer → slowed 8×", fontsize=6.5, color=COL["warn"])
        ax.set_yscale("log")
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    doc.figure(fig_scale, 2.3, "Only pairs whose wavelength exceeds the original 8,192-token training length are "
               "slowed fully; short wavelengths are untouched; the middle band blends. (Llama 3 uses base 500,000†.)")
    doc.callout("test", None, "`test_llama31_scaling_slows_only_the_slow_hands`.")

    doc.subsection("NoPE: sometimes, no positions at all")
    doc.para("Because RoPE lives inside each layer, a layer can simply skip it and match purely by content. Order "
             "still leaks in through the causal mask (a token can tell how many tokens it can see). Llama 4, "
             "Mistral Large 4 and Kimi K3 skip RoPE in every 4th layer†, which helps those layers retrieve facts from "
             "anywhere in a long text. Qwen tried it and kept RoPE everywhere†.")

    # ---------------------------------------------------------------- norms
    doc.section("3.4  LayerNorm → RMSNorm")
    doc.para("Before every attention and every MLP (**pre-norm**), each token's vector is rescaled so the layer "
             "reads numbers in a steady range. Take x = [2, 4, 6, 8]:")
    xv = np.array([2.0, 4.0, 6.0, 8.0])
    ln, rn = layer_norm(xv), rms_norm(xv)
    doc.steps([
        f"**LayerNorm** (GPT-2): subtract the mean (5), divide by the standard deviation ({xv.std():.3f}), then "
        f"scale by γ and shift by β. Result: [{', '.join(f'{v:.2f}' for v in ln)}]: centred on zero.",
        f"**RMSNorm** (Llama onward): skip the centring. Divide by the root-mean-square, "
        f"√((4+16+36+64)/4) = {np.sqrt(np.mean(xv ** 2)):.3f}, then scale by γ. Result: "
        f"[{', '.join(f'{v:.2f}' for v in rn)}]: same direction, unit size.",
    ])

    def fig_norm(fig, rect):
        rs = split(rect, 3, gap=0.05)
        for r, vals, t, c in ((rs[0], xv, "x", COL["grey"]), (rs[1], ln, "LayerNorm(x)", COL["norm"]),
                              (rs[2], rn, "RMSNorm(x)", COL["resid"])):
            ax = plot_axes(fig, r, t)
            ax.bar(range(4), vals, color=c)
            ax.axhline(0, color="#888", lw=0.6)
            for i, v in enumerate(vals):
                ax.text(i, v + (0.1 if v >= 0 else -0.1), f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top",
                        fontsize=6.5)
            ax.set_ylim(min(-2, vals.min() - 0.6), max(vals.max() * 1.25, 2))
    doc.figure(fig_norm, 1.9, "LayerNorm re-centres and rescales; RMSNorm only rescales, keeping the vector's "
               "direction. It is cheaper (no mean) and trains just as well.")
    doc.callout("test", None, ["`test_layernorm_centres_and_scales`, `test_rmsnorm_only_rescales`",
                               "`test_rmsnorm_ignores_overall_volume`: RMSNorm(10·x) = RMSNorm(x)."])

    doc.section("3.5  QK-Norm: stop one loud key from winning every match")
    doc.para("Scores are dot products, so a key whose numbers have grown large wins every query's softmax "
             "regardless of content. During training this makes losses spike and wobble. **QK-Norm** applies "
             "RMSNorm to every query and every key (per head) right before scoring. Each then has length √hd, "
             "so no score can exceed √hd after the usual 1/√hd scaling: no key can shout.")
    gk = np.random.default_rng(9)
    qs, ks = gk.normal(size=(8, 8)), gk.normal(size=(6, 8))
    ks[3] *= 12
    w_plain = softmax(qs @ ks.T / np.sqrt(8))
    qn, kn = qk_norm(qs, ks)
    w_norm = softmax(qn @ kn.T / np.sqrt(8))

    def fig_qk(fig, rect):
        r1, r2 = split(rect, 2, gap=0.08)
        for r, w, t in ((r1, w_plain, "plain: key 3 is 12× louder"), (r2, w_norm, "with QK-Norm")):
            a = heat_axes(fig, r, left=0.5, bottom=0.4)
            heat(a, w, t, cmap="Purples", vmin=0, vmax=1, fmt=".2f", fs=5.5, xlabel="key", ylabel="query", tfs=7.5)
    doc.figure(fig_qk, 2.5, "Attention weights of 8 queries over 6 keys. Left: the loud key 3 takes most of "
               "nearly every row. Right: after QK-Norm the weights depend on direction (content) again.")
    doc.callout("test", None, ["`test_qk_norm_stops_a_loud_key_from_winning_every_match`",
                               "`test_qk_norm_bounds_every_logit`: |score| ≤ √hd."])

    # ---------------------------------------------------------------- swiglu
    doc.section("3.6  GELU MLP → SwiGLU")
    doc.para("GPT-2's MLP bends every hidden number with the same fixed curve. **SwiGLU** adds a third matrix, a "
             "**gate**, computed from the token itself. The gate passes through SiLU (a smooth switch, x·sigmoid(x)) "
             "and multiplies the up-projection element by element. Each token therefore sets its own dimmer for "
             "every hidden feature.")
    doc.equation(r"\mathrm{GPT\!-\!2:}\;\; \mathrm{GELU}(xW_{up})\,W_{down}\qquad\qquad "
                 r"\mathrm{SwiGLU:}\;\; \left(\mathrm{SiLU}(xW_{gate})\odot xW_{up}\right)W_{down}")
    gs = np.random.default_rng(3)
    xg = gs.normal(size=6)
    Wg_, Wu_ = gs.normal(size=(6, 8)), gs.normal(size=(6, 8))
    gate, up = silu(xg @ Wg_), xg @ Wu_

    def fig_swiglu(fig, rect):
        r1, r2 = split(rect, 2, gap=0.06, weights=[1.4, 1])
        ax, H = ican(fig, r1, width_units=6.2)
        top = H - 0.35
        c = 0.34
        grid(ax, (xg @ Wg_)[None], 0.2, top, c, fmt=".1f", fs=5.8, title="x·W_gate", tfs=6.8)
        grid(ax, gate[None], 0.2, top - 0.85, c, fmt=".1f", fs=5.8, title="SiLU(·): the dimmers", tfs=6.8,
             cmap="Greens", vmin=-0.3, vmax=max(gate.max(), 1))
        grid(ax, up[None], 3.35, top - 0.85, c, fmt=".1f", fs=5.8, title="x·W_up: the features", tfs=6.8)
        label(ax, 3.12, top - 0.85 - c / 2, "⊙", fs=12, color=INK)
        grid(ax, (gate * up)[None], 1.7, top - 1.85, c, fmt=".1f", fs=5.8, title="gated features → · W_down", tfs=6.8)
        arrow(ax, (0.4 + 4 * c, top - c - 0.05), (0.4 + 4 * c, top - 0.85 + 0.25), lw=0.8)
        arrow(ax, (1.6, top - 0.85 - c - 0.05), (2.4, top - 1.85 + 0.25), lw=0.8)
        arrow(ax, (4.4, top - 0.85 - c - 0.05), (3.6, top - 1.85 + 0.25), lw=0.8)
        label(ax, 3.1, 0.12, "where the dimmer is ≈ 0, that feature is switched off for this token", fs=6.5,
              italic=True)
        ax2 = plot_axes(fig, r2, "SiLU vs GELU", xlabel="input")
        z = np.linspace(-5, 3, 200)
        ax2.plot(z, silu(z), color=COL["out"], lw=2, label="SiLU = x·σ(x)")
        ax2.plot(z, gelu(z), color=COL["mlp"], lw=1.2, ls="--", label="GELU")
        ax2.legend(fontsize=6.5, frameon=False)
    doc.figure(fig_swiglu, 2.55, "SwiGLU for one token with real numbers (hidden width 8). The gate row is computed "
               "from the token, so a different token switches different features off.")
    d = 4096
    doc.para(f"Three matrices instead of two would cost 50 % more weights, so SwiGLU shrinks the hidden width from 4d "
             f"to **8d/3**: GELU uses 2·d·4d = 8d² weights, SwiGLU uses 3·d·(8d/3) = 8d². For d = 4,096 that is "
             f"{gelu_mlp_params(d, 4 * d, bias=False):,} weights either way. (Llama 3.1 8B actually chooses a wider "
             f"hidden size of 14,336 = 3.5 d, spending more weights on its MLP.)")
    doc.callout("test", None, ["`test_swiglu_with_8d_over_3_hidden_has_the_same_params_as_gelu_with_4d`",
                               "`test_swiglu_gate_can_switch_a_feature_off`, `test_swiglu_rejects_mismatched_shapes`"])
    doc.section("3.7  Dropping the biases")
    doc.para("GPT-2 adds a learned bias vector after nearly every matrix. Modern models drop them all: fewer numbers "
             "to store and train, and no measurable loss in quality. For GPT-2 small that is "
             f"{gelu_mlp_params(768, 3072) - gelu_mlp_params(768, 3072, bias=False):,} weights in each MLP alone.")
    doc.callout("test", None, "`test_dropping_biases_saves_parameters`.")
    doc.callout("recap", None, [
        "RoPE rotates queries and keys inside every layer; scores then depend on relative distance. Llama 3.1 "
        "slows the slow pairs 8× to reach 131k tokens†. NoPE layers skip positions entirely.",
        "RMSNorm rescales without centring. QK-Norm normalises queries and keys so no key can dominate.",
        "SwiGLU lets each token gate its own features, at 8d/3 width for equal parameters. Biases are gone.",
    ])


# =========================================================================== chapter 4
def attention_costs(doc: Doc):
    doc.chapter("4", "Attention's two costs, and FlashAttention", "Video 32:02-40:57 · attention.py::flash_attention",
                tags=("KV cache", "attention FLOPs", "prefill", "tiling", "online softmax"))
    doc.para("Chapter 2 found two costs that grow with context. Both belong to attention:")
    doc.bullets([
        "**Memory: the KV cache.** Every past token's keys and values, for every layer, kept all conversation long "
        "(128 KiB per token for Sam).",
        "**Compute: attention FLOPs.** A token at position t compares against t keys: 4·L·H·hd·t FLOPs. Twice the "
        "context, twice the work per token. During **prefill** of a T-token prompt, attention scores all T × T pairs.",
    ])
    T = budgets.LONG_CONTEXT
    doc.para(f"Here is how big that T × T matrix gets. For one head in one layer at T = 131,072 there are "
             f"{T * T:,} scores; stored in BF16 that is **{T * T * 2 / GB:.0f} GB**, more than the whole model, for a "
             "single head of a single layer. Simply writing it to GPU memory and reading it back would be the slowest "
             "part of the whole computation.")
    doc.section("4.1  The family tree of attention fixes")
    doc.para("Everything from here to Chapter 9 attacks one or both costs. It helps to see the whole family first:")

    def fig_family(fig, rect):
        ax, H = ican(fig, rect)
        cbox(ax, 5, H - 0.45, 3.0, 0.55, "softmax attention", "attn", fs=8.5, strong=True)
        kids = [("store less per token", "MQA · GQA (Ch 5)\nMLA (Ch 6)", COL["kv"], "KV cache"),
                ("read fewer tokens", "sliding window\nchunks (Ch 7)", COL["kv"], "KV + compute"),
                ("fixed-size memory", "linear attn · DeltaNet\nKDA · Mamba (Ch 8)", COL["kv"], "KV + compute"),
                ("keep all, read the best", "DSA · block sparse\ncompressed (Ch 9)", COL["compute"], "compute (+KV)")]
        for i, (t, sub, c, budget) in enumerate(kids):
            x = 1.25 + i * 2.5
            box(ax, x, H - 1.75, 2.25, 0.5, t, fc=tint(c, 0.75), ec=c, fs=7.5, bold=True)
            label(ax, x, H - 2.4, sub, fs=7, color=INK)
            label(ax, x, H - 2.95, f"cuts: {budget}", fs=6.5, color=c, bold=True)
            arrow(ax, (5, H - 0.75), (x, H - 1.48), lw=1)
        box(ax, 5, 0.35, 5.5, 0.45, "FlashAttention (this chapter): same math, computed faster, no model change",
            fc="#fff", ec=COL["warn"], fs=7.5, bold=True, ls="--")
    doc.figure(fig_family, 2.75, "Four strategies change the model; FlashAttention changes only how the same "
               "attention is computed.")

    doc.section("4.2  FlashAttention: never build the whole matrix")
    doc.para("A GPU has a large but relatively slow main memory (80 GB on Sam's card) and a tiny, very fast "
             "on-chip memory next to the arithmetic units. FlashAttention keeps everything on-chip by processing "
             "attention **tile by tile**: a block of queries against a block of keys at a time. The problem is "
             "softmax: it needs the *whole* row (the maximum and the total) before any weight is known. The trick that "
             "solves it is the **online softmax**.")
    doc.subsection("The online softmax, step by step")
    doc.para("For each query row keep three running values: m (largest score so far), ℓ (sum of exp(score − m)), "
             "and acc (sum of exp(score − m)·v). When a new tile arrives:")
    doc.steps([
        "Compute the tile's scores and its largest score; the new maximum is m' = max(m, tile max).",
        "If the maximum went up, old sums were computed with the wrong reference, so **rescale** them by exp(m − m').",
        "Add the tile's own contributions: ℓ += Σ exp(s − m'), acc += Σ exp(s − m')·v.",
        "After the last tile, output = acc / ℓ. This is exactly softmax(s)·V: nothing was approximated.",
    ])
    doc.equation(r"m' = \max(m, \max_j s_j),\quad \ell' = \ell\,e^{m-m'} + \sum_j e^{s_j-m'},\quad "
                 r"acc' = acc\,e^{m-m'} + \sum_j e^{s_j-m'}v_j")
    s = np.array([1.0, 3.0, 0.5, 2.0, 4.5, 1.5, 0.0, 2.5])
    v = np.array([2.0, -1.0, 0.5, 3.0, 1.0, -2.0, 0.0, 1.5])
    rows = []
    m, l, acc = -np.inf, 0.0, 0.0
    for t, sl in enumerate((slice(0, 4), slice(4, 8))):
        st, vt = s[sl], v[sl]
        m_new = max(m, st.max())
        corr = np.exp(m - m_new) if np.isfinite(m) else 0.0
        l = l * corr + np.exp(st - m_new).sum()
        acc = acc * corr + (np.exp(st - m_new) * vt).sum()
        rows.append([f"after tile {t + 1} (keys {sl.start + 1}-{sl.stop})", f"{m_new:.2f}",
                     "-" if t == 0 else f"{corr:.4f}", f"{l:.4f}", f"{acc:.4f}", f"{acc / l:.4f}"])
        m = m_new
    exact = softmax(s) @ v
    doc.para("A worked example: one query, 8 keys with scores s and values v, processed as two tiles of 4.")
    doc.code(f"s = {s.tolist()}\nv = {v.tolist()}", title="one query row")
    doc.table(["step", "m", "rescale e^(m−m')", "ℓ", "acc", "acc / ℓ"], rows + [
        ["full softmax(s)·v, computed at once", "", "", "", "", f"**{exact:.4f}**"]],
        widths=[2.6, 0.6, 1.2, 0.8, 0.8, 0.8], align=["left"] + ["right"] * 5)
    doc.para("Tile 2 raised the maximum from 3.0 to 4.5, so the old sums were multiplied by e^(3.0−4.5) ≈ 0.22 "
             "before the new keys were added. The final number matches the full softmax exactly.")
    T2, B = 96, 16
    gq = np.random.default_rng(0)
    q, k, vv = gq.normal(size=(T2, 8)), gq.normal(size=(T2, 8)), gq.normal(size=(T2, 8))
    out, stats = flash_attention(q, k, vv, causal=True, block_q=B, block_k=B)
    ref, _ = scaled_dot_product_attention(q, k, vv, causal_mask(T2))
    err = np.abs(out - ref).max()

    def fig_tiles(fig, rect):
        r1, r2 = split(rect, 2, gap=0.06, weights=[1, 1.25])
        ax, H = ican(fig, r1, width_units=4.2)
        n = T2 // B
        c = 0.55
        x0, y0 = 0.6, H - 0.35
        for i in range(n):
            for j in range(n):
                if j > i:
                    fc, t = "#f1f2f5", ""
                elif j == i:
                    fc, t = tint(COL["compute"], 0.45), "◩"
                else:
                    fc, t = tint(COL["attn"], 0.55), ""
                ax.add_patch(mp.Rectangle((x0 + j * c, y0 - (i + 1) * c), c, c, fc=fc, ec="white", lw=1.2))
                if t:
                    label(ax, x0 + (j + 0.5) * c, y0 - (i + 0.5) * c, "mask", fs=5, color=INK)
        label(ax, x0 + n * c / 2, y0 + 0.15, "key tiles →", fs=7)
        label(ax, x0 - 0.25, y0 - n * c / 2, "query tiles ↓", fs=7, rotation=90)
        label(ax, x0 + n * c / 2, 0.25, f"{stats['tiles_computed']} tiles computed · {stats['tiles_skipped']} skipped",
              fs=7, bold=True)
        ax2, H2 = ican(fig, r2, width_units=5.3)
        lines = [("matrix never stored", f"largest piece held: {stats['max_tile_elements']} scores"),
                 ("", f"full matrix would be: {stats['full_matrix_elements']:,} scores"),
                 ("future tiles", "skipped entirely under the causal mask"),
                 ("diagonal tiles", "computed with the mask applied inside"),
                 ("result", f"max |flash − softmax| = {err:.1e}")]
        y = H2 - 0.45
        for a, b in lines:
            label(ax2, 0.2, y, a, fs=7.3, ha="left", bold=True, color=INK)
            label(ax2, 2.15, y, b, fs=7.3, ha="left", color=INK)
            y -= 0.42
    doc.figure(fig_tiles, 2.6, f"FlashAttention on {T2} tokens in {B}×{B} tiles (run by `flash_attention`). Purple: "
               "full tiles; orange: diagonal tiles that need the causal mask; grey: future tiles never computed.")
    doc.callout("test", None, [
        "`test_flash_attention_equals_softmax_attention`: identical to 1e-12 for odd sizes and block shapes.",
        "`test_flash_attention_never_holds_the_full_score_matrix`: the largest thing held is one tile.",
        "`test_flash_attention_is_stable_with_huge_scores`: the running max keeps exp() from overflowing.",
        "`test_non_causal_flash_attention`: also exact without the mask.",
    ])
    doc.callout("why", None, "FlashAttention changes *how* attention is computed, not *what* it computes, so Sam can "
                "switch it on today with the same weights. It saves time, but the KV cache and the 4·L·H·hd·t FLOPs "
                "per token remain. Everything in Chapters 5-9 changes the model itself and needs a model trained "
                "that way.")


# =========================================================================== chapter 5
def kv_sharing(doc: Doc):
    doc.chapter("5", "Sharing keys and values: MHA, MQA, GQA", "Video 40:57-47:00 · attention.py::grouped_query_attention",
                tags=("multi-head", "multi-query", "grouped-query", "KV cache ÷ group size"))
    doc.para("Sam's model has 32 query heads of 128 numbers. The question this chapter asks: **how many key/value "
             "heads does each token have to store?**")

    def fig_heads(fig, rect):
        rs = split(rect, 3, gap=0.03)
        for r, n_kv, t in zip(rs, (8, 2, 1), ("MHA: 8 query heads, 8 KV heads", "GQA: 8 query heads, 2 KV heads",
                                              "MQA: 8 query heads, 1 KV head")):
            ax, H = ican(fig, r, width_units=3.4)
            label(ax, 1.7, H - 0.2, t, fs=7, bold=True, color=INK)
            group = 8 // n_kv
            for h in range(8):
                x = 0.3 + h * 0.4
                box(ax, x, H - 0.75, 0.32, 0.32, f"q{h + 1}", fc=tint(COL["attn"], 0.6), ec=COL["attn"], fs=5.5)
                kx = 0.3 + (h // group) * 0.4 * group + 0.2 * (group - 1)
                arrow(ax, (x, H - 0.92), (kx, H - 1.68), lw=0.7, color="#8b93a1", head=5)
            for j in range(n_kv):
                kx = 0.3 + j * 0.4 * group + 0.2 * (group - 1)
                w = 0.32 if group == 1 else 0.4 * group - 0.08
                box(ax, kx, H - 1.85, w, 0.32, "K,V" if group > 1 else "kv", fc=tint(COL["kv"], 0.55), ec=COL["kv"],
                    fs=5.5, bold=True)
            label(ax, 1.7, H - 2.35, f"cache per token per layer: {2 * n_kv} vectors", fs=6.5, color=COL["kv"], bold=True)
    doc.figure(fig_heads, 1.75, "Each query head (purple) reads one key/value head (green). Only the green boxes "
               "are cached.")
    doc.bullets([
        "**MHA** (multi-head attention; GPT-2, Llama 2 7B†): every query head has its own K and V.",
        "**MQA** (multi-query attention): all query heads share a single K and V. Smallest cache, but it costs "
        "some quality.",
        "**GQA** (grouped-query attention; Llama 2 70B and every Llama 3†): groups of query heads share. Llama 3 uses "
        "8 KV heads for 32 query heads†, so groups of 4.",
    ])
    doc.section("5.1  Step by step: grouped-query attention")
    doc.steps([
        "Project queries into **H** heads as before, but keys and values into only **H_kv** heads.",
        "Group size = H / H_kv. Query head h reads key/value head ⌊h / group⌋.",
        "Run ordinary attention per query head. Only the H_kv key and value heads go into the cache.",
    ])
    doc.code("""q = split_heads(x @ W_q, n_heads)        # (32, T, 128)
k = split_heads(x @ W_k, n_kv_heads)     # ( 8, T, 128)   <- cached
v = split_heads(x @ W_v, n_kv_heads)     # ( 8, T, 128)   <- cached
group = n_heads // n_kv_heads            # 4
k_rep = np.repeat(k, group, axis=0)      # head h reads kv head h // group
v_rep = np.repeat(v, group, axis=0)
out, _ = scaled_dot_product_attention(q, k_rep, v_rep, mask)""", title="src/llm_arch/attention.py")
    doc.para("Notice what did *not* change: every query head still scores every past token, so the **attention "
             "compute is unchanged**. Only the **cache shrinks**, by the factor H / H_kv.")
    g = np.random.default_rng(1)
    x = g.normal(size=(6, 16))
    Wq, Wk, Wv, Wo = (g.normal(size=(16, 16)) * 0.3 for _ in range(4))
    Wk2, Wv2 = g.normal(size=(16, 8)) * 0.3, g.normal(size=(16, 8)) * 0.3
    o_gqa, cache = grouped_query_attention(x, Wq, Wk2, Wv2, Wo, n_heads=4, n_kv_heads=2)
    Wk_dup = np.concatenate([Wk2[:, :4], Wk2[:, :4], Wk2[:, 4:], Wk2[:, 4:]], axis=1)
    Wv_dup = np.concatenate([Wv2[:, :4], Wv2[:, :4], Wv2[:, 4:], Wv2[:, 4:]], axis=1)
    o_mha, _ = grouped_query_attention(x, Wq, Wk_dup, Wv_dup, Wo, n_heads=4, n_kv_heads=4)
    doc.callout("test", None, [
        f"`test_gqa_equals_mha_with_duplicated_kv_heads`: GQA is MHA where heads in a group happen to share "
        f"identical K/V weights (max difference here: {np.abs(o_gqa - o_mha).max():.1e}).",
        "`test_kv_cache_shrinks_by_heads_over_kv_heads`, `test_heads_must_be_a_multiple_of_kv_heads`.",
    ])
    doc.section("5.2  What it buys Sam")
    rows = []
    for name, kvh in (("MHA", 32), ("GQA (Llama 3.1 8B)", 8), ("MQA", 1)):
        bpt = budgets.kv_cache_bytes_per_token(32, kvh, 128)
        rows.append([name, str(kvh), f"{bpt / 1024:.0f} KiB", f"{bpt * budgets.LONG_CONTEXT / GB:.1f} GB",
                     str(budgets.conversations_that_fit(SAM_WEIGHT_BYTES, bpt))])
    doc.table(["layout", "KV heads", "cache per token", "per 131k chat", "chats on 80 GB"], rows,
              widths=[1.8, 1.0, 1.4, 1.4, 1.3], align=["left", "right", "right", "right", "right"])

    def fig_bar(fig, rect):
        ax = plot_axes(fig, rect, "KV cache of one 131k-token conversation", ylabel="GB")
        names = ["MHA\n32 KV heads", "GQA\n8 KV heads", "MQA\n1 KV head"]
        vals = [budgets.kv_cache_bytes_per_token(32, h, 128) * budgets.LONG_CONTEXT / GB for h in (32, 8, 1)]
        ax.bar(names, vals, color=[COL["warn"], COL["kv"], COL["out"]])
        ax.axhline(64, color=INK, ls="--", lw=1)
        ax.text(2.45, 65.5, "64 GB free beside the weights", fontsize=6.5, ha="right")
        for i, v in enumerate(vals):
            ax.text(i, v + 1, f"{v:.1f} GB", ha="center", fontsize=7)
    doc.figure(fig_bar, 2.2, "With MHA a single long conversation doesn't fit next to the weights. GQA fits 3, MQA 29.")
    doc.callout("test", None, "`test_sams_gpu_fits_0_then_3_then_29_conversations`: the video's numbers, from first "
                "principles.")
    doc.callout("warn", "The trade-off", "Fewer KV heads means less room to store distinct information per token. "
                "MQA's single shared head measurably hurts quality, which is why GQA's middle ground won. The next "
                "chapter asks whether we can keep every head's own K and V *and* store less.")


# =========================================================================== chapter 6
def mla_chapter(doc: Doc):
    doc.chapter("6", "Compressing keys and values: MLA", "Video 47:00-52:11 · src/llm_arch/mla.py · tests/test_06_mla.py",
                tags=("latent cache", "absorption trick", "decoupled RoPE", "DeepSeek V2/V3", "Kimi", "GLM 5"))
    doc.para("**DeepSeek's question:** what if every head keeps its *own* keys and values, but we **store them "
             "compressed**? Multi-head Latent Attention (MLA, DeepSeek V2, 2024†) stores one small **latent** vector "
             "per token and rebuilds each head's keys and values from it on demand.")

    def fig_mla(fig, rect):
        ax, H = ican(fig, rect)
        y0 = H - 0.6
        cbox(ax, 0.6, H / 2, 0.85, 0.55, "token x\n(d)", "resid", fs=7)
        cbox(ax, 2.55, y0 - 0.2, 1.9, 0.55, "c = x·W_dkv\nlatent (512)", "kv", fs=7, strong=True)
        cbox(ax, 2.55, 0.85, 1.9, 0.55, "k_rope = RoPE(x·W_kr)\n(64, shared)", "kv", fs=6.3, strong=True)
        label(ax, 2.55, y0 + 0.35, "CACHED", fs=6.5, color=COL["kv"], bold=True)
        label(ax, 2.55, 0.35, "CACHED", fs=6.5, color=COL["kv"], bold=True)
        arrow(ax, (1.05, H / 2 + 0.1), (1.78, y0 - 0.2), lw=1)
        arrow(ax, (1.05, H / 2 - 0.1), (1.78, 0.85), lw=1)
        for i, (t, yy) in enumerate((("K_h = c·W_uk[h]", y0 + 0.15), ("V_h = c·W_uv[h]", y0 - 0.55))):
            cbox(ax, 5.15, yy, 2.0, 0.45, t, "attn", fs=6.8)
            arrow(ax, (3.5, y0 - 0.2), (4.15, yy), lw=0.9)
        cbox(ax, 5.15, 1.35, 2.0, 0.45, "q_h = x·W_q[h]", "attn", fs=6.8)
        cbox(ax, 5.15, 0.75, 2.0, 0.45, "q_rope = RoPE(x·W_qr[h])", "attn", fs=6.3)
        cbox(ax, 8.55, H / 2, 2.75, 0.85, "score = q_h·K_h + q_rope·k_rope\n→ softmax → mix V_h", "out", fs=6.6)
        for yy in (y0 + 0.15, 1.35, 0.75):
            arrow(ax, (6.15, yy), (7.18, H / 2 + (0.15 if yy > H / 2 else -0.15)), lw=0.9)
        arrow(ax, (3.5, 0.85), (7.18, H / 2 - 0.3), lw=0.9, rad=0.15)
        arrow(ax, (5.15, y0 - 0.78), (7.18, H / 2 + 0.05), lw=0.9)
        label(ax, 5.15, H - 0.12, "rebuilt per head, never stored", fs=6.5, italic=True)
    doc.figure(fig_mla, 2.6, "MLA. Only the two green boxes are stored per token: a 512-number latent with all of "
               "the content, and a 64-number position key shared by every head.")
    doc.section("6.1  Step by step")
    doc.steps([
        "**Compress.** Each token's vector is projected down to a latent c (512 numbers in DeepSeek V3†). This is "
        "what goes in the cache.",
        "**Expand per head.** When attention runs, head h rebuilds its key K_h = c·W_uk[h] and value V_h = c·W_uv[h]. "
        "Every head gets its own keys and values, unlike MQA.",
        "**Carry position separately.** A small rotated key k_rope (64 numbers, shared by all heads) is also cached "
        "(why: Section 6.3).",
        "**Score** = content part + position part, then softmax and mix the values as usual.",
    ])
    doc.section("6.2  The absorption trick: never rebuild the keys")
    doc.para("Rebuilding every past token's keys at every step would cost a lot of compute. But matrix products "
             "can be regrouped. The score of query q_h against token s is:")
    doc.equation(r"q_h\cdot K_{h,s} = q_h\,(c_s W_{uk}[h])^{\top} = (q_h\,W_{uk}[h]^{\top})\cdot c_s")
    doc.para("So fold W_uk into the **query** once (turning it into a 512-number latent query) and score it directly "
             "against the cached latents. The values work the same way: mix the latents with the attention weights "
             "first, then apply W_uv once at the end. The keys and values are never materialised.")
    w = init_mla()
    xs = np.random.default_rng(0).normal(size=(10, 32))
    diff = np.abs(mla_attention_naive(xs, w) - mla_attention_absorbed(xs, w)).max()

    def fig_absorb(fig, rect):
        ax, H = ican(fig, rect)
        y1, y2 = H - 0.55, H - 1.7
        label(ax, 0.1, y1 + 0.45, "naive: rebuild K for all T past tokens, every step", fs=7.3, ha="left", bold=True)
        items1 = [("q_h", 0.6, 0.3, COL["attn"]), ("·", None, None, None), ("(c · W_uk)ᵀ", 2.0, 1.3, COL["kv"]),
                  ("→", None, None, None), ("T scores", 1.0, 0.3, COL["out"])]
        label(ax, 0.1, y2 + 0.45, "absorbed: fold W_uk into the query once", fs=7.3, ha="left", bold=True)
        items2 = [("(q_h · W_ukᵀ)", 1.2, 0.3, COL["attn"]), ("·", None, None, None), ("cᵀ (cached)", 1.6, 1.0, COL["kv"]),
                  ("→", None, None, None), ("same T scores", 1.2, 0.3, COL["out"])]
        for items, y in ((items1, y1), (items2, y2)):
            x = 0.3
            for t, wdt, h, c in items:
                if c is None:
                    label(ax, x + 0.15, y - 0.1, t, fs=11, color=INK)
                    x += 0.4
                    continue
                box(ax, x + wdt / 2, y - 0.1, wdt, h if h < 1 else 0.6, t, fc=tint(c, 0.7), ec=c, fs=7, bold=True)
                x += wdt + 0.15
        label(ax, 7.6, y1 - 0.1, "cost per step: T × (512 × 128) to rebuild K", fs=6.8, ha="left")
        label(ax, 7.6, y2 - 0.1, f"cost per step: one 128 × 512 matmul\nmax difference: {diff:.0e}", fs=6.8, ha="left")
    doc.figure(fig_absorb, 2.0, "Two ways to compute the same scores. Grouping the multiplication differently "
               "removes the per-token rebuild.")
    doc.callout("test", None, ["`test_absorbed_mla_equals_rebuilding_every_key_and_value`: both paths agree to 1e-10.",
                               "`test_cache_holds_only_the_latent_and_one_shared_rope_key`."])
    doc.section("6.3  The wrinkle: RoPE breaks the trick")
    doc.para("RoPE rotates each key by a matrix R_s that depends on the key's position s. It sits *between* the "
             "query and W_uk:")
    doc.equation(r"q_h\cdot(R_s\,K_{h,s}) = q_h\,R_s\,W_{uk}[h]^{\top}\,c_s^{\top}")
    doc.para("R_s is different for every past token, so q·R_s·W_ukᵀ can no longer be folded into *one* fixed "
             "matrix. **Decoupled RoPE** keeps content and position apart: the latent carries content with no "
             "rotation (so absorption works), and a separate small key k_rope (64 numbers, shared by all heads) "
             "carries the rotation. Each head adds a small rotated query part to match it.")
    doc.callout("test", None, "`test_rope_on_the_rebuilt_keys_breaks_absorption`: rotating the rebuilt keys makes "
                "the folded version disagree with the true scores.")
    doc.section("6.4  The numbers")
    v3 = mla_values_per_token_per_layer(512, 64)
    llama = gqa_values_per_token_per_layer(8, 128)
    doc.para(f"MLA stores 512 + 64 = **{v3} numbers** per token per layer, against 2 × 8 × 128 = **{llama}** for "
             "Llama 3.1 8B's GQA. DeepSeek V3 has 61 layers† and still stores less per token than Sam's 32-layer model.")

    def fig_numbers(fig, rect):
        r1, r2 = split(rect, 2, gap=0.08)
        ax = plot_axes(fig, r1, "numbers stored per token per layer")
        ax.bar(["Llama 3.1 8B\nGQA (8 heads)", "DeepSeek V3\nMLA"], [llama, v3], color=[COL["kv"], COL["out"]])
        for i, v in enumerate((llama, v3)):
            ax.text(i, v + 30, str(v), ha="center", fontsize=7.5)
        ax2 = plot_axes(fig, r2, "KV cache per token, whole model", ylabel="KiB")
        vals = [32 * llama * 2 / 1024, 61 * v3 * 2 / 1024]
        ax2.bar(["Llama 3.1 8B\n32 layers", "DeepSeek V3\n61 layers"], vals, color=[COL["kv"], COL["out"]])
        for i, v in enumerate(vals):
            ax2.text(i, v + 2, f"{v:.0f} KiB", ha="center", fontsize=7.5)
    doc.figure(fig_numbers, 2.2, "A model with almost twice the layers stores about half as much per token.")
    sam_mla = sam_mla_bytes_per_token()
    n_mla = budgets.conversations_that_fit(SAM_WEIGHT_BYTES, sam_mla)
    doc.bullets([
        f"On Sam's GPU an MLA version of his model would need {sam_mla / 1024:.0f} KiB per token and fit **{n_mla}** "
        "long conversations instead of 3 (`test_mla_on_sams_model_fits_13_conversations`).",
        "Unlike MQA it doesn't cost quality: DeepSeek reports MLA even beat plain MHA†.",
        "The 512-number latent now also appears in Kimi K2/K3, GLM 5 and Mistral Large 4†.",
    ])
    doc.callout("test", None, "`test_deepseek_v3_mla_stores_less_than_llama_gqa`, `test_rope_dim_must_be_even`.")
    _ = mla_cache


# =========================================================================== chapter 7
def windows_and_sinks(doc: Doc):
    doc.chapter("7", "Sliding windows, chunks and attention sinks", "Video 52:11-1:01:12 · attention.py · sinks.py",
                tags=("sliding window", "chunked", "interleaving", "attention sink", "StreamingLLM", "learned sink",
                      "gated attention"))
    doc.para("Chapters 5 and 6 store less per token. This chapter's idea is blunter: **read only what's nearby**, so "
             "old tokens can be thrown out of the cache.")
    doc.section("7.1  Masks decide who may read whom")
    t = 16

    def fig_masks(fig, rect):
        rs = split(rect, 4, gap=0.02)
        for r, m, title in zip(rs, (causal_mask(t), sliding_window_mask(t, 4), chunked_mask(t, 4),
                                    streaming_llm_mask(t, 4, 2)),
                               ("causal (GPT-2)\nreads everything before", "sliding window w = 4\n(Mistral, Gemma, GPT-OSS)",
                                "chunked, chunk = 4\n(Llama 4)", "StreamingLLM\n2 sinks + window 4")):
            _mask_panel(fig, r, m, title)
    doc.figure(fig_masks, 2.2, "Each row is a reading token, each column a token it may read (blue). 16 tokens, "
               "drawn by the project's mask functions.")
    doc.bullets([
        "**Sliding window**: each token reads only the last w tokens. The cache stops growing at w tokens per layer, "
        "and so does the attention compute. Mistral 7B (2023) used w = 4,096†.",
        "**Chunked**: tokens read back only to the start of their own chunk. Llama 4 uses 8,192-token chunks†.",
    ])
    doc.callout("test", None, ["`test_sliding_window_reads_at_most_window_tokens`",
                               "`test_window_longer_than_text_is_just_causal`",
                               "`test_chunked_attention_reads_back_only_to_chunk_start`"])
    doc.section("7.2  Why it still works: interleave a few full layers")
    doc.para("A window hides distant tokens, but stacking layers lets information hop: a token can read a token w "
             "back, which itself read w further back, so after L windowed layers information can have travelled up "
             "to L × w positions. Still, exact retrieval from far away needs a layer that can see everything, so "
             "modern models **interleave** windowed layers with a few full-attention layers:")

    def fig_patterns(fig, rect):
        ax, H = ican(fig, rect)
        rows = [("Gemma 3/4", ["W"] * 5 + ["F"], "5 sliding (w = 1,024) : 1 global"),
                ("GPT-OSS", ["W", "F"], "1 : 1, window of just 128"),
                ("Llama 4", ["C", "C", "C", "F"], "3 chunked (8,192, RoPE) : 1 full (NoPE)"),
                ("Mistral 7B", ["W"], "every layer windowed (w = 4,096)")]
        colors = {"W": COL["kv"], "F": COL["attn"], "C": COL["compute"]}
        for i, (name, pat, desc) in enumerate(rows):
            y = H - 0.35 - i * 0.5
            label(ax, 0.1, y, name, fs=7.3, ha="left", bold=True, color=INK)
            for j in range(12):
                p = pat[j % len(pat)]
                ax.add_patch(mp.Rectangle((1.6 + j * 0.32, y - 0.15), 0.28, 0.3, fc=tint(colors[p], 0.3), ec="white"))
                label(ax, 1.6 + j * 0.32 + 0.14, y, p, fs=5.5, color="white", bold=True)
            label(ax, 5.6, y, desc, fs=7, ha="left", color=INK)
        label(ax, 0.1, 0.15, "W = sliding window   C = chunked   F = full attention   (first 12 layers shown)", fs=6.5,
              ha="left")
    doc.figure(fig_patterns, 2.35, "Layer recipes as reported in the video†. Gemma 3's report†: perplexity barely "
               "moves even at a 7:1 ratio, while the cache of the windowed layers stops growing.")

    def fig_cache(fig, rect):
        ax = plot_axes(fig, rect, "KV cache of one conversation, Sam's model with different recipes",
                       xlabel="context (thousand tokens)", ylabel="GB")
        ctx = np.linspace(0, budgets.LONG_CONTEXT, 300)
        per_layer = budgets.kv_cache_bytes_per_token(1, 8, 128)
        full = 32 * per_layer * ctx
        gemma = gemma_style_kv_bytes(ctx, per_layer)   # 27 windowed + 5 global layers, as in docs/diagrams
        oss = 16 * per_layer * np.minimum(ctx, 128) + 16 * per_layer * ctx
        ax.plot(ctx / 1e3, full / GB, color=COL["warn"], lw=2, label="all 32 layers full")
        ax.plot(ctx / 1e3, oss / GB, color=COL["compute"], lw=2, label="1:1 window 128 (GPT-OSS style)")
        ax.plot(ctx / 1e3, gemma / GB, color=COL["kv"], lw=2, label="5:1 window 1,024 (Gemma style)")
        ax.legend(fontsize=7, frameon=False)
    doc.figure(fig_cache, 2.2, "Windowed layers cap their cache; only the full layers keep growing. (Illustration: "
               "Sam's 32-layer GQA model with each recipe applied.)")
    doc.callout("warn", None, "Windows are not free. Mistral Large 4 used windows of 512 in 3 of 4 layers, did worse "
                "on long agentic tasks such as SWE-bench, and turned those layers back into full attention†. GLM saw "
                "long-context retrieval collapse with windows†.")

    # ---------------------------------------------------------------- sinks
    doc.section("7.3  The trap: attention sinks")
    doc.para("Softmax always hands out exactly 1 unit of attention (Chapter 0). So what does a head do when "
             "there is *nothing useful* to read? Trained models learn to dump the spare attention on the **first "
             "token**, which acts as a harmless parking spot: an **attention sink**. StreamingLLM found Llama 2 "
             "doing this in almost every layer and head†. Now slide a window past the first token: the parking spot "
             "is evicted, the spare attention is forced onto real tokens, and the outputs go haywire.")
    T = 10
    sc = np.full((T, T), 0.0)
    sc[:, 0] = 4.0                       # the learned sink: token 0 always scores high
    g = np.random.default_rng(3)
    sc += g.normal(scale=0.3, size=(T, T))
    W_full = softmax(np.where(causal_mask(T), sc, -np.inf))
    W_win = softmax(np.where(sliding_window_mask(T, 4), sc, -np.inf))
    W_str = softmax(np.where(streaming_llm_mask(T, 4, 1), sc, -np.inf))

    def fig_sinks(fig, rect):
        rs = split(rect, 3, gap=0.06)
        for r, Wm, msk, t in ((rs[0], W_full, causal_mask(T), "full causal: spare attention\nparked on token 0"),
                              (rs[1], W_win, sliding_window_mask(T, 4), "window 4: sink evicted,\nforced onto real tokens"),
                              (rs[2], W_str, streaming_llm_mask(T, 4, 1), "StreamingLLM: keep token 0\n+ window 4")):
            a = heat_axes(fig, r, left=0.3, bottom=0.3, top=0.42)
            heat(a, Wm, t, cmap="Purples", vmin=0, vmax=1, mask=msk, tfs=7.2)
            a.set_xticks([0, 9])
            a.set_yticks([0, 9])
    doc.figure(fig_sinks, 2.5, "A head with nothing to read (all real scores ≈ 0, token 0 learned to score +4). "
               "Middle: rows whose window has slid past token 0 must spread their attention over tokens they don't "
               "need. Right: keeping the first token restores the parking spot.")
    doc.section("7.4  Three fixes")
    doc.subsection("Fix 1: StreamingLLM (2023), never evict the first tokens")
    doc.para("Keep the first 4 tokens in the cache forever, beside the sliding window. No retraining needed.")
    doc.callout("test", None, ["`test_streaming_llm_keeps_the_first_tokens_forever`",
                               "`test_streaming_llm_without_sinks_is_a_sliding_window`"])
    doc.subsection("Fix 2: a learned sink, an empty chair (GPT-OSS, MiMo V2.6 Pro†)")
    doc.para("Give softmax one extra slot that belongs to no token: a learned sink logit. Spare attention can flow "
             "there and contributes nothing. The real tokens' weights may now add up to *less* than 1, so a head can "
             "genuinely say \"nothing here\".")
    doc.equation(r"[w_1,\dots,w_t,\;w_{sink}] = \mathrm{softmax}([s_1,\dots,s_t,\;s_{sink}]),\qquad "
                 r"\mathrm{out} = \sum_j w_j v_j\quad(w_{sink}\;\mathrm{is\;dropped})")
    gq = np.random.default_rng(5)
    q, k, v = gq.normal(size=(6, 8)) * 0.3, gq.normal(size=(6, 8)) * 0.3, gq.normal(size=(6, 8))
    sinks = np.linspace(-4, 6, 41)
    shares = [attention_with_learned_sink(q, k, v, causal_mask(6), s)[2].mean() for s in sinks]
    outn = [np.linalg.norm(attention_with_learned_sink(q, k, v, causal_mask(6), s)[0], axis=1).mean() for s in sinks]

    def fig_learned(fig, rect):
        r1, r2 = split(rect, 2, gap=0.09)
        ax = plot_axes(fig, r1, "share of attention taken by the sink", xlabel="sink logit")
        ax.plot(sinks, shares, color=COL["attn"], lw=2)
        ax2 = plot_axes(fig, r2, "size of the head's output", xlabel="sink logit")
        ax2.plot(sinks, outn, color=COL["out"], lw=2)
    doc.figure(fig_learned, 2.0, "As the sink logit rises it soaks up attention and the head's output fades to "
               "silence: a head can now abstain.")
    doc.callout("test", None, ["`test_learned_sink_soaks_up_leftover_attention`",
                               "`test_a_very_low_sink_is_ordinary_attention`", "`test_a_head_can_say_nothing_with_a_high_sink`"])
    doc.subsection("Fix 3: gated attention (Qwen; NeurIPS 2025 best paper†)")
    doc.para("Multiply each head's output by a sigmoid gate computed from the token itself. A head with nothing to "
             "say turns its own volume down to zero, so it never needs a sink. In Qwen's paper the first token's "
             "share of attention fell from **46.7 % to 4.8 %**†. Shipped in Qwen 3.5 and Kimi K3†.")
    doc.equation(r"\mathrm{out}_h = \mathrm{Attention}_h(x)\;\odot\;\sigma(x\,W_{gate,h})")
    ho = np.ones((2, 1, 4))
    xg = np.array([[1.0, -1.0]])
    Wg = np.zeros((2, 8))
    Wg[0, :4] = 8.0
    Wg[0, 4:] = -8.0
    gated, gate = gated_attention(ho, xg, Wg)
    doc.para(f"Example from the code: with a gate weight of ±8 the same token keeps head 1 at "
             f"{gate[0, 0, 0]:.4f} of its volume and silences head 2 to {gate[1, 0, 0]:.6f}.")
    doc.callout("test", None, ["`test_gated_attention_can_silence_or_pass_a_head`",
                               "`test_gated_attention_validates_gate_shape`",
                               "`test_softmax_must_spend_all_of_its_attention`: the root cause."])
    _ = (sigmoid, plus, grid, box, arrow, cbox, MUTED, label)
