"""Draw every diagram in docs/diagrams from the project's own (tested) code.

Run:  python scripts/make_diagrams.py
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))   # for guide.recipes, shared with the PDF guide
OUT = os.path.join(ROOT, "docs", "diagrams")

from llm_arch import budgets, frontier, mtp  # noqa: E402
from llm_arch.attention import chunked_mask, flash_attention, sliding_window_mask  # noqa: E402
from llm_arch.common import causal_mask, gelu, scaled_dot_product_attention, silu, softmax  # noqa: E402
from llm_arch.diffusion import masked_diffusion_decode  # noqa: E402
from llm_arch.hybrid import hybrid_layer_pattern, hybrid_memory_bytes  # noqa: E402
from llm_arch.linear_attention import gated_deltanet_recurrent, linear_attention_recurrent  # noqa: E402
from llm_arch.moe import expert_load, sigmoid_bias_router, update_balance_bias  # noqa: E402
from llm_arch.norms import qk_norm, rms_norm  # noqa: E402
from llm_arch.positions import apply_rope, rope_inv_freq  # noqa: E402
from llm_arch.residuals import attention_residual_input, propagate_through_junctions, sinkhorn_knopp  # noqa: E402
from llm_arch.sinks import attention_with_learned_sink, streaming_llm_mask  # noqa: E402
from llm_arch.sparse_attention import block_select_mask, topk_select_mask  # noqa: E402

from guide.recipes import gemma_style_kv_bytes  # noqa: E402

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
GB = 1e9


def save(fig, name):
    path = os.path.join(OUT, name)
    if fig.get_layout_engine() is None:   # figures made with layout="constrained" already lay themselves out
        fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {os.path.relpath(path, ROOT)}")


def fig_budgets():
    p = budgets.dense_param_breakdown(budgets.LLAMA_3_1_8B)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    parts = ["mlp", "attention", "embedding", "lm_head", "norms"]
    vals = [p[k] / 1e9 for k in parts]
    a.barh(parts, vals, color=["#4C72B0", "#DD8452", "#55A868", "#55A868", "#999"])
    for i, v in enumerate(vals):
        a.text(v, i, f" {v:.2f}B ({v * 1e9 / p['total']:.0%})", va="center")
    a.set_title("Budget 1 - where Llama 3.1 8B's 8.03B weights live")
    a.set_xlabel("billions of parameters")
    ctx = np.linspace(0, budgets.LONG_CONTEXT, 100)
    per_tok = budgets.kv_cache_bytes_per_token(32, 8, 128)
    b.plot(ctx / 1000, ctx * per_tok / GB, label="KV cache (one conversation)")
    b.axhline(p["total"] * 2 / GB, color="gray", ls="--", label="weights (BF16)")
    b.set_xlabel("context length (thousand tokens)")
    b.set_ylabel("GB")
    b.set_title("Budget 3 - the KV cache grows with every token")
    b.legend()
    save(fig, "01_budgets.png")


def fig_masks():
    t = 16
    g = np.random.default_rng(0)
    q, k = g.normal(size=(t, 8)), g.normal(size=(t, 8))
    scores = np.where(causal_mask(t), q @ k.T, -np.inf)
    panels = [
        ("Causal\n(GPT-2)", causal_mask(t)),
        ("Sliding window, w=4\n(Mistral, Gemma, GPT-OSS†)", sliding_window_mask(t, 4)),
        ("Chunked, chunk=4\n(Llama 4†)", chunked_mask(t, 4)),
        ("StreamingLLM\n2 sinks + window 4", streaming_llm_mask(t, 4, 2)),
        ("DSA\ntop-4 by indexer score", topk_select_mask(scores, 4)),
        ("Block sparse, 2 blocks of 4\n(MiniMax M3†)", block_select_mask(q, k, 4, 2)),
    ]
    # Constrained layout keeps the two-line panel titles clear of the row above and of the suptitle.
    fig, axes = plt.subplots(2, 3, figsize=(10, 7.4), layout="constrained")
    for i, (ax, (title, m)) in enumerate(zip(axes.ravel(), panels)):
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1.3)
        ax.set_title(title, fontsize=9)
        if i >= 3:
            ax.set_xlabel("key (token read)")
        if i % 3 == 0:
            ax.set_ylabel("query (token reading)")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Who reads whom: every attention mask in the video (dark = read)\n"
                 "† model names are reported in the video, not verified here", fontsize=10)
    save(fig, "02_masks.png")


def fig_rope():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    inv = rope_inv_freq(16)
    for pair, color in [(0, "#C44E52"), (5, "#4C72B0")]:
        for pos in range(8):
            ang = pos * inv[pair]
            a.annotate("", xy=(np.cos(ang), np.sin(ang)), xytext=(0, 0),
                       arrowprops=dict(arrowstyle="->", color=color, alpha=0.3 + 0.09 * pos))
        a.plot([], [], color=color, label=f"pair {pair}: {inv[pair]:.3f} rad/token")
    a.set_xlim(-1.2, 1.2)
    a.set_ylim(-1.2, 1.2)
    a.set_aspect("equal")
    a.legend(loc="lower left")
    a.set_title("RoPE turns each pair like a clock hand\n(positions 0-7: fast 'second hand' vs slow 'hour hand')")
    g = np.random.default_rng(1)
    qv, kv = g.normal(size=(1, 64)), g.normal(size=(1, 64))
    offsets = np.arange(0, 60)
    for start, style in [(0, "-"), (500, "--"), (5000, ":")]:
        s = [float((apply_rope(qv, [start + o]) @ apply_rope(kv, [start]).T)[0, 0]) for o in offsets]
        b.plot(offsets, s, style, label=f"key at position {start}")
    b.set_xlabel("distance between query and key")
    b.set_ylabel("q . k after RoPE")
    b.set_title("Same distance -> same score, wherever you are\n(the curves lie on top of each other)")
    b.legend()
    save(fig, "03_rope.png")


def fig_norms_mlp():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    g = np.random.default_rng(2)
    q, k = g.normal(size=(32, 16)), g.normal(size=(32, 16))
    q = q * np.sign(q @ k[0])[:, None]
    loud = np.logspace(0, 3, 30)
    plain, normed = [], []
    for f in loud:
        kk = k.copy()
        kk[0] *= f
        plain.append(scaled_dot_product_attention(q, kk, kk)[1][:, 0].mean())
        qn, kn = qk_norm(q, kk)
        normed.append(scaled_dot_product_attention(qn, kn, kn)[1][:, 0].mean())
    a.semilogx(loud, plain, label="no QK-norm")
    a.semilogx(loud, normed, label="with QK-norm")
    a.set_xlabel("how much louder key 0 is than the others")
    a.set_ylabel("avg attention on key 0")
    a.set_title("QK-Norm: one loud key can't win every match")
    a.legend()
    x = np.linspace(-5, 5, 200)
    b.plot(x, gelu(x), label="GELU (GPT-2: same curve for every token)")
    b.plot(x, silu(x), label="SiLU (the switch inside SwiGLU)")
    b.plot(x, x, color="gray", lw=0.5)
    b.set_title("MLP bends: SwiGLU multiplies SiLU(gate) x up")
    b.legend()
    save(fig, "04_norms_mlp.png")


def fig_flash():
    t, blk = 128, 16
    g = np.random.default_rng(3)
    q = g.normal(size=(t, 8))
    _, stats = flash_attention(q, q, q, block_q=blk, block_k=blk)
    n = t // blk
    grid = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            grid[i, j] = 0 if j > i else (1 if j < i else 0.6)
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.imshow(grid, cmap="Greens", vmin=0, vmax=1.2)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, "skip" if j > i else ("diag" if j == i else "tile"), ha="center", va="center", fontsize=7)
    ax.set_title(f"FlashAttention on {t} tokens, tiles of {blk}x{blk}\n"
                 f"computed {stats['tiles_computed']} tiles, skipped {stats['tiles_skipped']};"
                 f" largest block held: {stats['max_tile_elements']} of {stats['full_matrix_elements']} scores")
    ax.set_xlabel("key blocks")
    ax.set_ylabel("query blocks")
    save(fig, "05_flash_attention.png")


def fig_kv_sharing():
    weights = budgets.dense_param_breakdown(budgets.LLAMA_3_1_8B)["total"] * 2
    rows = [("MHA\n32 KV heads", budgets.kv_cache_bytes_per_token(32, 32, 128)),
            ("GQA\n8 KV heads", budgets.kv_cache_bytes_per_token(32, 8, 128)),
            ("MQA\n1 KV head", budgets.kv_cache_bytes_per_token(32, 1, 128)),
            ("MLA\nlatent 512 + rope 64", 32 * (512 + 64) * 2)]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    names = [r[0] for r in rows]
    vals = [r[1] / 1024 for r in rows]
    ax.bar(names, vals, color=["#C44E52", "#DD8452", "#55A868", "#4C72B0"])
    for i, (_, b) in enumerate(rows):
        fits = budgets.conversations_that_fit(weights, b)
        ax.text(i, b / 1024, f"{b / 1024:.0f} KiB/token\n{fits} chats of 131k fit", ha="center", va="bottom")
    ax.set_ylabel("KV cache per token (KiB)")
    ax.set_ylim(0, max(vals) * 1.3)
    ax.set_title("Same attention, less stored: Sam's 8B model on one 80 GB GPU")
    save(fig, "06_kv_sharing.png")


def fig_sinks():
    g = np.random.default_rng(4)
    t = 10
    q, k, v = g.normal(size=(t, 8)) * 0.01, g.normal(size=(t, 8)), g.normal(size=(t, 4))
    _, w = scaled_dot_product_attention(q, k, v, causal_mask(t))
    _, ws, sink = attention_with_learned_sink(q, k, v, causal_mask(t), sink_logit=3.0)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(t)
    ax.bar(x - 0.2, w[-1], 0.4, label="plain softmax (must sum to 1)")
    ax.bar(x + 0.2, ws[-1], 0.4, label=f"with learned sink (sink took {sink[-1]:.0%})")
    ax.set_xlabel("key position")
    ax.set_ylabel("attention weight")
    ax.set_title("A query with nothing to read: plain softmax still spends 100%; a sink lets it spend ~nothing")
    ax.legend()
    save(fig, "07_sinks.png")


def fig_memory_vs_context():
    ctx = np.linspace(1, 1_000_000, 200)
    per_layer_gqa = 2 * 8 * 128 * 2
    L = 32
    curves = {
        "full GQA every layer (Llama 3.1 8B)": L * per_layer_gqa * ctx,
        "MLA (latent 512 + rope 64)": L * (512 + 64) * 2 * ctx,
        # 32 layers at 5 sliding : 1 global, the same recipe the PDF guide draws (guide/recipes.py)
        "sliding 1024 : global = 5 : 1 (Gemma style)": gemma_style_kv_bytes(ctx, per_layer_gqa, n_layers=L),
        "hybrid 3 linear : 1 full": [hybrid_memory_bytes(hybrid_layer_pattern(L, 3), c, per_layer_gqa, 32 * 128 * 128 * 2)
                                     for c in ctx],
        "pure linear attention (fixed state)": np.full_like(ctx, L * 32 * 128 * 128 * 2),
        "DeepSeek V4 Flash (~3,500 B/token, reported in the video†)": 3500 * ctx,
    }
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for name, ys in curves.items():
        ax.plot(ctx / 1000, np.asarray(ys) / GB, label=name)
    ax.set_xlabel("context length (thousand tokens)")
    ax.set_ylabel("memory per conversation (GB)")
    ax.set_title("Attention memory vs context: every swap bends the line down")
    ax.legend(fontsize=7)
    save(fig, "08_memory_vs_context.png")


def fig_delta_rule():
    g = np.random.default_rng(5)
    key = g.normal(size=8)
    key /= np.linalg.norm(key)
    n = 12
    values = g.normal(size=(n, 4))
    ks = np.tile(key, (n, 1))
    err_lin, err_delta = [], []
    for t in range(1, n + 1):
        _, S1 = linear_attention_recurrent(np.zeros((t, 8)), ks[:t], values[:t])
        _, S2 = gated_deltanet_recurrent(np.zeros((t, 8)), ks[:t], values[:t], np.ones(t), np.ones(t))
        err_lin.append(np.linalg.norm(key @ S1 - values[t - 1]))
        err_delta.append(np.linalg.norm(key @ S2 - values[t - 1]))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(range(1, n + 1), err_lin, "o-", label="linear attention (only adds)")
    ax.plot(range(1, n + 1), err_delta, "s-", label="delta rule (overwrites)")
    ax.set_xlabel("times the same key was rewritten with a new value")
    ax.set_ylabel("error recalling the LATEST value")
    ax.set_title("Why Gated DeltaNet / Kimi Delta Attention use the delta rule")
    ax.legend()
    save(fig, "09_delta_rule.png")


def fig_moe():
    g = np.random.default_rng(6)
    n, k, d = 8, 2, 8
    W = np.vstack([0.5 * g.normal(size=(d, n)), np.zeros((1, n))])
    W[-1, :2] = 2.0

    def load(bias, T=256):
        x = np.hstack([g.normal(size=(T, d)), np.ones((T, 1))])
        return expert_load(sigmoid_bias_router(x, W, k, bias=bias)[0], n)

    bias = np.zeros(n)
    start = load(bias, 4096)
    hist = []
    for step in range(400):
        lo = load(bias)
        hist.append(lo.max() / lo.mean())
        bias = update_balance_bias(bias, lo, 0.01 if step < 300 else 0.002)
    end = load(bias, 4096)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 3.6))
    a.bar(np.arange(n) - 0.2, start, 0.4, label="before")
    a.bar(np.arange(n) + 0.2, end, 0.4, label="after bias balancing")
    a.set_xlabel("expert")
    a.set_ylabel("tokens routed")
    a.set_title("Routing collapse, fixed by a bias nudge")
    a.legend()
    b.plot(hist)
    b.axhline(1, color="gray", ls="--")
    b.set_xlabel("training step")
    b.set_ylabel("busiest expert / average")
    b.set_title("Aux-loss-free balancing (DeepSeek V3† style)")
    names = ["Mixtral", "DeepSeek V3", "Kimi K2", "Qwen 3.5", "Kimi K3"]
    experts = [8, 256, 384, 512, 896]
    c.bar(names, experts, color="#4C72B0")
    for i, e in enumerate(experts):
        c.text(i, e, str(e), ha="center", va="bottom")
    c.set_title("Experts per layer keep growing (reported†)")
    c.tick_params(axis="x", rotation=30)
    save(fig, "10_moe.png")


def fig_mhc():
    g = np.random.default_rng(7)
    n, depth = 4, 64
    raws = [np.log(np.eye(n) + np.abs(g.normal(0, 0.05, (n, n)))) for _ in range(depth)]
    H0 = g.normal(size=(n, 16))
    free = propagate_through_junctions(H0, [np.exp(r) for r in raws])
    mhc = propagate_through_junctions(H0, [sinkhorn_knopp(r) for r in raws])
    edits = [x / np.linalg.norm(x) for x in g.normal(size=(depth, 16))]
    plain = np.linalg.norm(np.cumsum(edits, axis=0), axis=1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    a.semilogy(np.array(free) / free[0], label="hyper-connections, free junctions")
    a.semilogy(np.array(mhc) / mhc[0], label="mHC (doubly stochastic junctions)")
    a.set_xlabel("layer")
    a.set_ylabel("signal size / starting size")
    a.set_title("mHC: junctions may shuffle and average, never amplify")
    a.legend()
    prev = g.normal(size=(12, 16))
    weights = np.zeros((12, 12))
    for layer in range(1, 12):
        query = 0.35 * rms_norm(prev[g.integers(0, layer)]) + 0.15 * g.normal(size=16)
        _, w = attention_residual_input(prev[:layer], query)
        weights[layer, :layer] = w
    im = b.imshow(weights, cmap="viridis")
    b.set_xlabel("earlier layer output")
    b.set_ylabel("layer reading its input")
    b.set_title("Attention residuals (Kimi K3†): each layer picks\nits mix of earlier layers (rows sum to 1)")
    fig.colorbar(im, ax=b)
    a.plot(plain, label="plain stream size (sum of unit edits)", color="gray")
    a.legend(fontsize=7)
    save(fig, "11_residuals.png")


def fig_mtp_diffusion():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    p = np.linspace(0, 1, 50)
    for nd in (1, 2, 3):
        a.plot(p, [mtp.expected_tokens_per_pass(x, nd) for x in p], label=f"{nd} draft(s)")
    a.axvspan(0.85, 0.90, color="orange", alpha=0.2, label="DeepSeek V3 acceptance (reported†)")
    a.set_xlabel("chance each draft is accepted")
    a.set_ylabel("tokens written per main-model pass")
    a.set_title("Multi-token prediction")
    a.legend()
    target = np.arange(64) % 90
    mask = 99

    def predict(canvas):
        probs = np.full((64, 100), 1e-3)
        for i in range(64):
            filled = sum(1 for j in (i - 1, i + 1) if 0 <= j < 64 and canvas[j] != mask)
            probs[i, target[i]] = 0.3 + 0.3 * filled + 0.05 * np.sin(i)
        return probs

    _, hist, _ = masked_diffusion_decode(predict, 64, 8, mask)
    img = np.array([(h != mask).astype(float) for h in hist])
    b.imshow(img, cmap="Purples", aspect="auto")
    b.set_xlabel("position on the canvas")
    b.set_ylabel("denoising step")
    b.set_title("Diffusion decoding: 64 tokens in 8 passes\n(fills everywhere at once, most confident first)")
    save(fig, "12_mtp_diffusion.png")


def fig_frontier():
    models = list(frontier.MODELS)
    swaps = frontier.SWAPS
    m = np.array([[1 if s in frontier.MODELS[name]["swaps"] else 0 for s in swaps] for name in models])
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(m, cmap="Greens", vmin=0, vmax=1.4, aspect="auto")
    ax.set_xticks(range(len(swaps)), swaps, rotation=60, ha="right")
    ax.set_yticks(range(len(models)), models)
    ax.set_title("Every model is GPT-2's block with some parts swapped (as reported in the video†)")
    save(fig, "13_frontier.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for fn in (fig_budgets, fig_masks, fig_rope, fig_norms_mlp, fig_flash, fig_kv_sharing, fig_sinks,
               fig_memory_vs_context, fig_delta_rule, fig_moe, fig_mhc, fig_mtp_diffusion, fig_frontier):
        fn()
    print("all diagrams written")
