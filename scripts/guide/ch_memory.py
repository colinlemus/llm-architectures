"""Chapters 8-9: fixed-size memory (linear attention family, hybrids) and sparse attention."""
from __future__ import annotations

import matplotlib.patches as mp
import numpy as np

from llm_arch import budgets
from llm_arch.common import causal_mask, scaled_dot_product_attention, softmax
from llm_arch.hybrid import hybrid_layer_pattern, hybrid_memory_bytes
from llm_arch.linear_attention import (gated_deltanet_recurrent, gated_linear_attention_recurrent,
                                       kimi_delta_attention_recurrent, linear_attention_parallel,
                                       linear_attention_recurrent, mamba2_scan, state_bytes)
from llm_arch.sparse_attention import (block_select_mask, compress_kv, lightning_indexer, sparse_attention,
                                       topk_select_mask)

from .draw import COL, INK, MUTED, arrow, box, cbox, grid, heat, heat_axes, ican, label, plot_axes, plus, split, tint
from .layout import Doc

GB = 1e9


def unit(v):
    return v / np.linalg.norm(v)


# =========================================================================== chapter 8
def linear_family(doc: Doc):
    doc.chapter("8", "Fixed-size memory: linear attention, DeltaNet, Mamba, hybrids",
                "Video 1:01:12-1:12:59 · linear_attention.py · hybrid.py · tests/test_08_linear_attention.py",
                tags=("linear attention", "gating", "delta rule", "Gated DeltaNet", "Kimi Delta", "Mamba-2", "hybrids"))
    doc.para("Every method so far still keeps a cache that grows with the text, or throws old tokens away. This "
             "chapter replaces the growing cache with **one memory matrix of fixed size**, updated as each token "
             "arrives. The whole family differs only in *how* that matrix is updated.")

    # ---------------------------------------------------------------- linear attention
    doc.section("8.1  Drop the softmax and the order of multiplication can change")
    doc.para("Softmax attention computes softmax(QKᵀ)·V. The softmax sits between Q·Kᵀ and V, so the T × T score "
             "matrix must be formed first. Remove the softmax (use plain dot products as weights) and matrix "
             "multiplication can be regrouped:")
    doc.equation(r"(QK^{\top})\,V \;=\; Q\,(K^{\top}V)\qquad\Rightarrow\qquad "
                 r"o_t = \sum_{s\leq t}(q_t\cdot k_s)\,v_s = q_t\,S_t,\quad S_t = \sum_{s\leq t}k_s\,v_s^{\top}")

    def fig_regroup(fig, rect):
        ax, H = ican(fig, rect)
        cy = H / 2
        label(ax, 2.4, H - 0.2, "softmax attention: (Q·Kᵀ)·V", fs=7.6, bold=True, color=INK)
        box(ax, 0.6, cy, 0.5, 1.6, "Q\nT×d", fc=tint(COL["attn"], 0.6), ec=COL["attn"], fs=6.5)
        label(ax, 1.0, cy, "·", fs=14, color=INK)
        box(ax, 2.0, cy, 1.6, 1.6, "Q·Kᵀ\nT × T\n(grows with T²)", fc=tint(COL["warn"], 0.6), ec=COL["warn"], fs=6.8,
            bold=True)
        box(ax, 3.75, cy, 0.5, 1.6, "V\nT×d", fc=tint(COL["out"], 0.6), ec=COL["out"], fs=6.5)
        label(ax, 3.15, cy, "·", fs=14, color=INK)
        ax.plot([5.0, 5.0], [0.2, H - 0.1], color="#ccd", ls="--")
        label(ax, 7.5, H - 0.2, "linear attention: Q·(Kᵀ·V)", fs=7.6, bold=True, color=INK)
        box(ax, 5.95, cy, 0.5, 1.6, "Q\nT×d", fc=tint(COL["attn"], 0.6), ec=COL["attn"], fs=6.5)
        box(ax, 7.3, cy, 0.95, 0.95, "S = KᵀV\nd × d\n(fixed!)", fc=tint(COL["kv"], 0.55), ec=COL["kv"], fs=6.8,
            bold=True)
        label(ax, 6.55, cy, "·", fs=14, color=INK)
        label(ax, 8.95, cy + 0.25, "never grows,", fs=7, italic=True)
        label(ax, 8.95, cy - 0.05, "however long", fs=7, italic=True)
        label(ax, 8.95, cy - 0.35, "the text gets", fs=7, italic=True)
    doc.figure(fig_regroup, 1.95, "The same product, grouped two ways. Without softmax the d × d summary S can be "
               "formed first, and its size does not depend on the text length.")
    doc.para("Two forms of the same computation follow, and both are used:")
    doc.bullets([
        "**Parallel form (training):** form the T × T matrix of plain dot products, zero out the future, multiply by V. "
        "Fast on GPUs when the whole text is known.",
        "**Recurrent form (serving):** keep S and, for each new token, add its outer product k·vᵀ, then read "
        "o = q·S. Memory: one d_k × d_v matrix per head, forever.",
    ])
    g = np.random.default_rng(6)
    q, k, v = g.normal(size=(4, 4)), g.normal(size=(4, 4)), g.normal(size=(4, 4))
    states = [linear_attention_recurrent(q[:t], k[:t], v[:t])[1] for t in range(1, 5)]
    par = linear_attention_parallel(q, k, v)
    rec = linear_attention_recurrent(q, k, v)[0]

    def fig_states(fig, rect):
        ax, H = ican(fig, rect)
        top = H - 0.4
        c = 0.3
        vm = np.abs(states[-1]).max()
        for t in range(4):
            x0 = 0.45 + t * 2.45
            grid(ax, np.outer(k[t], v[t]), x0, top, c, title=f"+ k{t + 1}·v{t + 1}ᵀ", tfs=6.8, vmax=vm)
            grid(ax, states[t], x0, top - 1.75, c, vmax=vm, title=f"S after token {t + 1}", tfs=6.8, outline=COL["kv"])
            arrow(ax, (x0 + 2 * c, top - 4 * c - 0.05), (x0 + 2 * c, top - 1.75 + 0.3), lw=0.8)
            if t:
                arrow(ax, (x0 - 2.45 + 4 * c + 0.05, top - 1.75 - 2 * c), (x0 - 0.05, top - 1.75 - 2 * c), lw=0.8,
                      color=COL["kv"])
        label(ax, 5.0, 0.18, "the memory is always 4 × 4: it is updated, never extended", fs=7, italic=True)
    doc.figure(fig_states, 2.75, "The recurrent form with real numbers: each token adds one outer product to the "
               "same 4 × 4 memory. Reading is one product, o = q·S.")
    doc.callout("test", None, [
        f"`test_parallel_and_recurrent_linear_attention_are_identical` (here: max difference "
        f"{np.abs(par - rec).max():.0e}).",
        "`test_state_size_does_not_grow_with_text_length`: 5, 50 or 500 tokens, S stays 6 × 5.",
    ])

    # ---------------------------------------------------------------- blur
    doc.section("8.2  The catch: one summary gets muddy")
    doc.para("Plain linear attention only ever **adds**. Store value v₁ under a key, later store v₂ under the same "
             "key, and reading that key returns v₁ + v₂: a blur of both. Page 1 of the book is still in there, but "
             "mixed with everything written since. The rest of the chapter is about managing that one summary "
             "better: **fade** old content (gates), **overwrite** instead of adding (the delta rule), or both.")
    kk = unit(np.array([1.0, 0.5, -0.3, 0.2]))
    v1, v2 = np.array([1.0, -0.5, 0.8]), np.array([-0.6, 1.0, 0.3])
    _, S_lin = linear_attention_recurrent(np.zeros((2, 4)), np.stack([kk, kk]), np.stack([v1, v2]))
    _, S_del = gated_deltanet_recurrent(np.zeros((2, 4)), np.stack([kk, kk]), np.stack([v1, v2]), np.ones(2), np.ones(2))

    def fig_blur(fig, rect):
        r1, r2 = split(rect, 2, gap=0.08)
        for r, vals, t, c in ((r1, kk @ S_lin, "plain linear attention reads back v₁ + v₂", COL["warn"]),
                              (r2, kk @ S_del, "delta rule (β = 1) reads back v₂", COL["out"])):
            ax = plot_axes(fig, r, t)
            xs = np.arange(3)
            ax.bar(xs - 0.27, v1, 0.25, color=COL["grey"], label="v₁ (written first)")
            ax.bar(xs, v2, 0.25, color=COL["attn"], label="v₂ (written second)")
            ax.bar(xs + 0.27, vals, 0.25, color=c, label="what k reads back")
            ax.axhline(0, color="#888", lw=0.6)
            ax.set_xticks(xs, ["dim 1", "dim 2", "dim 3"], fontsize=7)
            ax.legend(fontsize=6, frameon=False, loc="lower left")
    doc.figure(fig_blur, 2.2, "Write two values under the same key, then read the key. Adding blurs; the delta "
               "rule replaces.")
    doc.callout("test", None, ["`test_plain_linear_attention_cannot_overwrite_only_add`",
                               "`test_delta_rule_overwrites_the_old_value`"])

    # ---------------------------------------------------------------- gates
    doc.section("8.3  Fix 1: fade old memory with a gate (Gated linear attention, Mamba-2)")
    doc.para("Multiply the memory by a number a_t between 0 and 1 before each write. Old content fades "
             "geometrically, so recent tokens dominate the summary. The gate can be computed from the token: a "
             "full stop might choose a small a (start fresh), a word mid-sentence a value near 1 (keep going).")
    doc.equation(r"S_t = a_t\,S_{t-1} + k_t\,v_t^{\top}")

    def fig_fade(fig, rect):
        ax = plot_axes(fig, rect, "how much of token 1's write survives", xlabel="tokens later", ylabel="fraction left")
        n = np.arange(0, 60)
        for a, c in ((1.0, COL["grey"]), (0.98, COL["kv"]), (0.9, COL["attn"]), (0.6, COL["warn"])):
            ax.plot(n, a ** n, color=c, lw=2, label=f"a = {a}")
        ax.legend(fontsize=7, frameon=False)
    doc.figure(fig_fade, 2.0, "With a = 1 nothing fades (plain linear attention); with a = 0.6 a write is almost "
               "gone after 10 tokens.")
    doc.callout("test", None, "`test_gate_alpha_zero_forgets_everything_before`: a = 0 wipes the memory.")

    # ---------------------------------------------------------------- delta
    doc.section("8.4  Fix 2: overwrite with the delta rule (Gated DeltaNet)")
    doc.para("The **delta rule** treats S like a key-value store. Before writing v under key k, it reads what is "
             "currently stored under k (that is kᵀS) and erases a fraction β of it. Then it writes β of the new "
             "value. Combined with the fade gate this is **Gated DeltaNet** (used in Qwen3-Next and Qwen 3.5†):")
    doc.equation(r"S_t = a_t\,(I - \beta_t\,k_tk_t^{\top})\,S_{t-1} + \beta_t\,k_t\,v_t^{\top}")

    def fig_delta(fig, rect):
        ax, H = ican(fig, rect)
        cy = H / 2
        steps = [("memory S", "kv", "fixed size"), ("1. FADE", "grey", "S ← a·S"), ("2. ERASE", "warn",
                 "S ← S − β k (kᵀS)\nremove what k held"), ("3. WRITE", "out", "S ← S + β k vᵀ"),
                 ("4. READ", "attn", "o = q·S")]
        for i, (t, key, sub) in enumerate(steps):
            x = 0.9 + i * 2.05
            c = COL[key]
            box(ax, x, cy + 0.2, 1.65, 0.5, t, fc=tint(c, 0.65), ec=c, fs=7.6, bold=True)
            label(ax, x, cy - 0.45, sub, fs=6.8, color=INK)
            if i:
                arrow(ax, (x - 2.05 + 0.85, cy + 0.2), (x - 0.85, cy + 0.2), lw=1.1)
    doc.figure(fig_delta, 1.5, "One Gated DeltaNet step. β ∈ [0, 1] is the write strength; keys are normalised to "
               "length 1 so kᵀS reads exactly what k stored.")
    doc.para("Because the erase step only touches what is stored *along k*, memories stored under different "
             "(orthogonal) keys are left alone. The memory behaves like a whiteboard where each key has its own "
             "patch: you wipe and rewrite one patch without smudging the others.")
    doc.callout("test", None, ["`test_delta_rule_keeps_other_orthogonal_memories`",
                               "`test_delta_rule_overwrites_the_old_value`"])

    # ---------------------------------------------------------------- KDA
    doc.section("8.5  Fix 3: a separate fade for every row (Kimi Delta Attention)")
    doc.para("Gated DeltaNet fades the whole memory by one number. **Kimi Delta Attention** (used in Kimi Linear and Kimi K3†) "
             "uses a vector of fades, one per row (per key channel), so a useful row can stay sharp while a stale "
             "one fades fast:")
    doc.equation(r"S_t = (I - \beta_t\,k_tk_t^{\top})\,\mathrm{diag}(a_t)\,S_{t-1} + \beta_t\,k_t\,v_t^{\top}")
    dk = 4
    eye = np.eye(dk)
    T = 14
    kseq = np.zeros((T, dk))
    kseq[:dk] = eye
    vseq = np.zeros((T, 3))
    vseq[:dk] = 1.0
    beta = np.zeros(T)
    beta[:dk] = 1.0
    rates = np.array([1.0, 0.95, 0.8, 0.5])
    alpha = np.tile(rates, (T, 1))
    alpha[:dk] = 1.0
    norms = np.array([np.linalg.norm(kimi_delta_attention_recurrent(np.zeros((t, dk)), kseq[:t], vseq[:t],
                                                                    alpha[:t], beta[:t])[1], axis=1)
                      for t in range(1, T + 1)])

    def fig_kda(fig, rect):
        r1, r2 = split(rect, 2, gap=0.07, weights=[1.2, 1])
        a = heat_axes(fig, r1, left=0.55, bottom=0.42)
        heat(a, norms.T, "size of each memory row over time", cmap="Greens", vmin=0,
             xlabel="token", ylabel="row (key channel)", tfs=7.5)
        a.set_yticks(range(4), [f"row {i} (a={r})" for i, r in enumerate(rates)], fontsize=6)
        ax = plot_axes(fig, r2, "rows fade at their own speed", xlabel="token")
        for i, c in enumerate((COL["grey"], COL["kv"], COL["attn"], COL["warn"])):
            ax.plot(range(1, T + 1), norms[:, i], color=c, lw=2, label=f"row {i}: a = {rates[i]}")
        ax.legend(fontsize=6.5, frameon=False)
    doc.figure(fig_kda, 2.3, "Kimi Delta Attention run by the project's code: 4 rows written at tokens 1-4, then "
               "only faded. Each row keeps its own forgetting speed.")
    doc.callout("test", None, ["`test_kimi_delta_with_equal_channel_decay_is_gated_deltanet`: same fade on every "
                               "row reproduces Gated DeltaNet exactly.", "`test_kimi_delta_fades_each_row_at_its_own_speed`"])

    # ---------------------------------------------------------------- mamba
    doc.section("8.6  Mamba-2 is the same machine")
    doc.para("Mamba-2 comes from a different tradition, **state space models**, but its update is a gated linear "
             "attention in disguise. Each token chooses its own step size Δt:")
    doc.equation(r"h_t = e^{\Delta t_t A}\,h_{t-1} + \Delta t_t\,B_t\,x_t^{\top},\qquad y_t = C_t\,h_t\qquad (A<0)")
    doc.table(["Mamba-2 name", "role", "linear-attention name"], [
        ["C_t", "how the state is read", "query q_t"],
        ["Δt_t · B_t", "where the input is written", "key k_t"],
        ["x_t", "what is written", "value v_t"],
        ["exp(Δt_t · A)", "how much old state survives", "fade gate a_t"],
    ], widths=[1.6, 2.6, 2.0])
    gm = np.random.default_rng(8)
    x, B, Cm = gm.normal(size=(10, 3)), gm.normal(size=(10, 4)), gm.normal(size=(10, 4))
    dt = gm.uniform(0.05, 1.5, size=10)
    y, _ = mamba2_scan(x, B, Cm, dt, -1.0)
    y2, _ = gated_linear_attention_recurrent(Cm, dt[:, None] * B, x, np.exp(dt * -1.0))
    doc.para(f"Running both on the same random inputs gives the same outputs (max difference {np.abs(y - y2).max():.0e}). "
             "The interesting part is **selectivity**: a big Δt makes exp(Δt·A) small (forget the past) and the "
             "write large (take this input seriously); a tiny Δt keeps the state and ignores the input.")
    doc.callout("test", None, ["`test_mamba2_is_gated_linear_attention`",
                               "`test_mamba_selectivity_big_step_forgets_small_step_ignores`",
                               "`test_mamba_needs_a_decaying_state`: A must be negative."])
    doc.table(["method", "update rule", "idea", "used by†"], [
        ["linear attention", "S += k vᵀ", "only adds, gets muddy", "-"],
        ["gated linear / Mamba-2", "S = a S + k vᵀ", "fade old memory", "Nemotron 3 Ultra"],
        ["Gated DeltaNet", "S = a (I − βkkᵀ) S + β k vᵀ", "overwrite, and fade", "Qwen3-Next, Qwen 3.5"],
        ["Kimi Delta Attention", "S = (I − βkkᵀ) diag(a) S + β k vᵀ", "per-row fade", "Kimi Linear, Kimi K3"],
    ], widths=[1.6, 2.4, 1.5, 1.6])

    # ---------------------------------------------------------------- hybrids
    doc.section("8.7  Hybrids: mostly linear, a few full-attention layers")
    doc.para("Pure linear attention blurs details; pure full attention pays an ever-growing cache. Teams found that "
             "a mix beats both: most layers use a fixed-size memory, and every few layers a full-attention layer "
             "can look anything up exactly.")

    def fig_hybrid(fig, rect):
        ax, H = ican(fig, rect)
        rows = [("Kimi Linear / K3", 3, "3 KDA : 1 MLA"), ("Qwen3-Next / 3.5", 3, "3 Gated DeltaNet : 1 full"),
                ("Nemotron 3 Ultra", 4, "48 Mamba-2 + 12 attention (4:1)"), ("MiniMax M1", 7, "7 linear : 1 full"),
                ("MiniMax M2", 0, "back to full attention in all 62 layers")]
        for i, (name, ratio, desc) in enumerate(rows):
            y = H - 0.35 - i * 0.45
            label(ax, 0.1, y, name, fs=7.2, ha="left", bold=True, color=INK)
            pat = hybrid_layer_pattern(16, ratio) if ratio else ["full"] * 16
            for j, p in enumerate(pat):
                c = COL["kv"] if p == "linear" else COL["attn"]
                ax.add_patch(mp.Rectangle((1.75 + j * 0.24, y - 0.13), 0.21, 0.26, fc=tint(c, 0.25), ec="white"))
            label(ax, 5.75, y, desc, fs=7, ha="left", color=INK)
        label(ax, 0.1, 0.12, "green = fixed-size (linear) layer   purple = full-attention layer   (first 16 layers)",
              fs=6.5, ha="left")
    doc.figure(fig_hybrid, 2.55, "Hybrid recipes as reported in the video†.")
    per_full = budgets.kv_cache_bytes_per_token(1, 8, 128)
    lin_state = state_bytes(128, 128, n_heads=32)
    ctx = np.linspace(1, 1_000_000, 300)

    def fig_mem(fig, rect):
        ax = plot_axes(fig, rect, "Memory per conversation for a 32-layer model", xlabel="context (thousand tokens)",
                       ylabel="GB")
        for ratio, name, c in ((0, "all full attention", COL["warn"]), (3, "3 linear : 1 full", COL["attn"]),
                               (7, "7 linear : 1 full", COL["kv"])):
            pat = hybrid_layer_pattern(32, ratio) if ratio else ["full"] * 32
            mem = [hybrid_memory_bytes(pat, int(t), per_full, lin_state) / GB for t in ctx]
            ax.plot(ctx / 1e3, mem, color=c, lw=2, label=name)
        ax.legend(fontsize=7, frameon=False)
    doc.figure(fig_mem, 2.2, "Linear layers cost the same at any length (here 32 heads × 128 × 128 numbers = "
               f"{lin_state / 2 ** 20:.0f} MiB per layer); only the full layers grow. 3:1 cuts long-context memory by "
               "about 75 %. (Illustration with Sam's per-layer cache size.)")
    doc.bullets([
        "Kimi Linear / Kimi K3: up to **75 % less KV cache** and up to **6× faster decoding** at long context†.",
        "**Plot twist:** MiniMax M1 used 7:1, but MiniMax M2 went back to full attention in all 62 layers, citing "
        "weaker multi-hop reasoning, numerical precision sensitivity and immature tooling†.",
    ])
    doc.callout("test", None, ["`test_hybrid_patterns_from_the_video`",
                               "`test_three_to_one_hybrid_cuts_long_context_memory_by_about_75_percent`",
                               "`test_linear_layers_cost_the_same_at_any_length`"])


# =========================================================================== chapter 9
def sparse(doc: Doc):
    doc.chapter("9", "Sparse attention: DSA, block sparse, DeepSeek V4",
                "Video 1:12:59-1:22:06 · sparse_attention.py · tests/test_09_sparse_attention.py",
                tags=("lightning indexer", "top-k", "block sparse", "compressed sparse", "sliding window"))
    doc.para("Linear attention summarises everything into a blurry memory. Sparse attention takes the opposite "
             "bet: **keep every token in the cache, but read only the few that matter** for each new token.")
    doc.section("9.1  DSA: DeepSeek Sparse Attention (V3.2, late 2025†)")
    doc.para("The hard part is choosing *which* tokens to read without reading them all. DSA adds a tiny "
             "scorer, the **lightning indexer**: a few heads, cheap 8-bit math and a ReLU. It skims every past token "
             "and gives each a relevance score; the real attention then reads only the **top-k** (2,048).")
    doc.equation(r"I_{t,s} = \sum_{h} w_{t,h}\;\mathrm{ReLU}\left(q^{idx}_{t,h}\cdot k^{idx}_{s}\right)")
    doc.steps([
        "**Skim.** The indexer scores the new token against every past token (cheap: small heads, low precision).",
        "**Select.** Keep the k highest-scoring past tokens.",
        "**Attend.** Run ordinary softmax attention over only those k tokens' keys and values.",
    ])
    T = 16
    g = np.random.default_rng(12)
    qi, ki = g.normal(size=(T, 2, 4)), g.normal(size=(T, 4))
    hw = np.abs(g.normal(size=(T, 2)))
    I = lightning_indexer(qi, ki, hw)
    sel = topk_select_mask(I, 4)
    q, k, v = g.normal(size=(T, 8)), g.normal(size=(T, 8)), g.normal(size=(T, 8))
    _, Wsp = sparse_attention(q, k, v, sel)

    def fig_dsa(fig, rect):
        rs = split(rect, 3, gap=0.05)
        a = heat_axes(fig, rs[0], left=0.3, bottom=0.3, top=0.4)
        heat(a, np.where(np.isfinite(I), I, np.nan), "① indexer scores\n(ReLU: never negative)", cmap="Oranges",
             mask=causal_mask(T), tfs=7, ticks=False)
        a = heat_axes(fig, rs[1], left=0.3, bottom=0.3, top=0.4)
        heat(a, sel.astype(float), "② keep top-4 per row", cmap="Blues", vmin=0, vmax=1.3, tfs=7, ticks=False)
        a = heat_axes(fig, rs[2], left=0.3, bottom=0.3, top=0.4)
        heat(a, Wsp, "③ attention over the chosen\n(each row reads ≤ 4 tokens)", cmap="Purples", vmin=0, vmax=1,
             mask=sel, tfs=7, ticks=False)
    doc.figure(fig_dsa, 2.45, "DSA on 16 tokens, computed by `lightning_indexer`, `topk_select_mask` and "
               "`sparse_attention`. Rows are reading tokens; columns are past tokens.")

    def fig_reads(fig, rect):
        ax = plot_axes(fig, rect, "past tokens read by the main attention, per new token",
                       xlabel="context (thousand tokens)", ylabel="tokens read (thousands)")
        t = np.linspace(0, budgets.LONG_CONTEXT, 300)
        ax.plot(t / 1e3, t / 1e3, color=COL["warn"], lw=2, label="full attention: all of them")
        ax.plot(t / 1e3, np.minimum(t, 2048) / 1e3, color=COL["attn"], lw=2, label="DSA: at most 2,048")
        ax.legend(fontsize=7, frameon=False)
    doc.figure(fig_reads, 2.0, "The expensive attention stops growing at k tokens. The indexer still touches every "
               "token, but it is tiny, so the cost per token stays nearly flat as context grows.")
    doc.para("Adopted by GLM 5 (top-2,048; 128k context at half the GPU cost), Kimi K3.1, Mistral Large 4 and "
             "LongCat 2.5†.")
    doc.callout("test", None, [
        "`test_indexer_scores_are_causal_and_use_relu`, `test_topk_reads_at_most_k_keys_per_query`",
        "`test_topk_larger_than_text_is_full_attention`: with k ≥ T it is exactly full attention.",
        "`test_a_good_indexer_makes_topk_nearly_exact`: when attention is peaked, the top-k loses almost nothing, far "
        "less than picking k tokens at random.",
    ])
    doc.section("9.2  Block sparse: MiniMax Sparse Attention (M3)")
    doc.para("DSA's picks are scattered single rows, and GPUs fetch scattered memory slowly; they are fast at reading "
             "long contiguous runs. MiniMax M3 therefore scores **blocks of 128 neighbouring tokens** (using each "
             "block's average key) and reads whole blocks. M3 reports decoding **15× faster than M2 at a million "
             "tokens**†.")
    T2 = 32
    g2 = np.random.default_rng(3)
    q2, k2 = g2.normal(size=(T2, 8)), g2.normal(size=(T2, 8))
    scat = topk_select_mask(np.where(causal_mask(T2), q2 @ k2.T, -np.inf), 8)
    blk = block_select_mask(q2, k2, 4, 2)

    def fig_block(fig, rect):
        ax, H = ican(fig, rect)
        c = 0.27
        for row, (m, name) in enumerate(((scat, "DSA-style top-8: scattered single tokens"),
                                         (blk, "block sparse, 2 blocks of 4: contiguous runs"))):
            y = H - 0.55 - row * 0.85
            label(ax, 0.1, y + 0.3, name, fs=7.2, ha="left", bold=True, color=INK)
            for j in range(T2):
                fc = COL["attn"] if m[T2 - 1, j] else "#eceef2"
                ax.add_patch(mp.Rectangle((0.3 + j * c, y - c), c, c, fc=fc, ec="white", lw=0.8))
                if row == 1 and j % 4 == 0:
                    ax.plot([0.3 + j * c, 0.3 + j * c], [y - c - 0.05, y + 0.02], color=INK, lw=0.7)
        label(ax, 0.3 + T2 * c / 2, 0.12, "the last token's reads over 32 past tokens (purple = read)", fs=6.8,
              italic=True)
    doc.figure(fig_block, 1.95, "Same budget of 8 reads, very different memory access patterns.")
    doc.callout("warn", None, "Neither DSA nor block sparse shrinks the **cache**: every key is kept, because any of "
                "them could be picked next. They cut the reading (compute and memory traffic), not the storage.")
    doc.callout("test", None, ["`test_block_sparse_selects_whole_contiguous_blocks`",
                               "`test_block_sparse_with_every_block_is_full_attention`"])

    doc.section("9.3  DeepSeek V4 (April 2026†): shrink the cache and the reading")
    doc.para("As reported†, DeepSeek V4 combines nearly every idea so far:")
    doc.bullets([
        "All heads share **one** key/value head (like MQA, Chapter 5), four times wider than a normal head.",
        "**Compressed sparse attention** (half the layers): every 4 tokens are squeezed into 1 learned summary "
        "entry, and an indexer reads the best 1,024 entries.",
        "**Heavily compressed attention** (the other half): every 128 tokens become 1 entry, and all entries are read.",
        "A **sliding window** of the last 128 exact tokens keeps nearby text sharp.",
        "Reported result at 1M tokens: **27 %** of V3.2's compute per token and **10 %** of its KV cache†.",
    ])
    doc.steps([
        "**Compress.** Each complete group of r tokens becomes one entry: a learned weighted average of its keys "
        "(and of its values). A group can only be used once all its tokens are in the past.",
        "**Select.** Score the summaries against the query and keep the top-k (compressed sparse), or keep them all "
        "(heavily compressed).",
        "**Add the window.** Append the last w exact tokens.",
        "**One softmax** over summaries + window together.",
    ])
    T3, r, kk, w = 40, 4, 3, 8
    g3 = np.random.default_rng(21)
    k3, v3 = g3.normal(size=(T3, 8)), g3.normal(size=(T3, 8))
    q3 = k3[9] + k3[25] + 0.3 * g3.normal(size=8)
    ck, cv, ends = compress_kv(k3, v3, r)
    t = T3 - 1
    usable = np.where(ends <= t)[0]
    chosen = usable[np.argsort(-(ck[usable] @ q3), kind="stable")[:kk]]

    def fig_v4(fig, rect):
        ax, H = ican(fig, rect)
        c = 0.235
        y = H - 0.65
        label(ax, 0.1, H - 0.2, f"one query at position {t} · groups of r = {r} · top-{kk} summaries · window w = {w}",
              fs=7.2, ha="left", bold=True, color=INK)
        for j in range(T3):
            in_win = j > t - w
            g_id = j // r
            if in_win:
                fc = COL["out"]
            elif g_id in chosen:
                fc = COL["attn"]
            else:
                fc = "#eceef2"
            ax.add_patch(mp.Rectangle((0.3 + j * c, y - c), c, c, fc=fc, ec="white", lw=0.6))
        for gi in range(T3 // r):
            x0 = 0.3 + gi * r * c
            ax.plot([x0, x0 + r * c - 0.03], [y - c - 0.12] * 2, color=COL["attn"] if gi in chosen else "#b6bdc9", lw=2)
        label(ax, 0.3, y - c - 0.35, "each bar = one compressed summary entry (4 tokens → 1)", fs=6.6, ha="left")
        box(ax, 1.6, H - 1.55, 2.6, 0.35, "purple: tokens inside chosen summaries", fc=tint(COL["attn"], 0.7),
            ec=COL["attn"], fs=6.3)
        box(ax, 4.6, H - 1.55, 2.6, 0.35, "green: exact sliding window", fc=tint(COL["out"], 0.7), ec=COL["out"], fs=6.3)
        box(ax, 7.75, H - 1.55, 3.0, 0.35, f"reads: {kk} summaries + {w} tokens = {kk + w} entries", fc="#fff",
            ec=COL["grey"], fs=6.3, bold=True)
    doc.figure(fig_v4, 1.3, "A V4-style read (compressed summaries + window) computed with `compress_kv`. The query reads 11 entries "
               "instead of 40 tokens, and the cache stores 10 summaries + the window instead of 40 tokens.")
    doc.callout("test", None, [
        "`test_compression_turns_ratio_tokens_into_one_entry`, `test_compressed_entry_with_uniform_mix_is_the_mean`",
        "`test_v4_style_read_is_bounded_by_topk_plus_window`",
        "`test_compressed_summaries_never_peek_at_the_future`",
        "`test_compressed_sparse_reduces_to_full_attention_at_ratio_one`, `test_needs_something_to_read`",
    ])
    _ = (softmax, scaled_dot_product_attention, grid, plus, cbox, arrow, MUTED)
