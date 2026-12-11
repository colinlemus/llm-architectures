# 01 · The GPT block and its three budgets

> Video 01:31–21:36 · PDF chapters 1–2 · Code: `src/llm_arch/gpt2.py`, `src/llm_arch/budgets.py` · Tests: `tests/test_01_budgets.py`, `tests/test_02_gpt2.py`

> † marks a reported claim: a fact about a specific model as reported in the video or by its developers. The tests check the arithmetic on such numbers, not the numbers themselves.

## The one idea of the whole video
Almost every model released since 2019 is **still GPT-2's block**: attention, then an MLP, stacked.
Each lab swaps one or two parts to spend less of one of **three budgets**:

| Budget | What it is | Formula | Llama 3.1 8B (from its published config†) |
|---|---|---|---|
| **Weight memory** | bytes to hold the parameters | params × bytes/param | 8.03 B × 2 = **16 GB** |
| **Compute per token** | math done to write one token | ≈ 2 × active params (+ attention) | ≈ 16 GFLOPs |
| **KV cache** | bytes kept per past token so later tokens can attend to it | 2 × layers × kv_heads × head_dim × bytes | **128 KiB/token → 17 GB per 131k-token chat** |

Every later chapter is “which part did they swap, and which budget did it shrink?”

## The block, step by step
```mermaid
flowchart TB
    T["token ids"] --> E["token embedding + learned position embedding"]
    E --> R0(("residual stream"))
    R0 --> LN1["LayerNorm"] --> ATT["causal multi-head attention<br/>(tokens talk to each other)"] --> ADD1(("+"))
    R0 --> ADD1
    ADD1 --> LN2["LayerNorm"] --> MLP["MLP: up → GELU → down<br/>(each token thinks alone)"] --> ADD2(("+"))
    ADD1 --> ADD2
    ADD2 -->|"× N layers"| LNF["final LayerNorm"] --> HEAD["@ embedding.T → logits → next token"]
```

* **Attention** – each token makes a query (*what am I looking for?*), a key (*what do I contain?*) and a value (*what do I hand over?*). Score = q·k/√d, softmax turns scores into shares, output = shares × values. The **causal mask** stops a token from reading the future. GPT-2 splits this into 12 heads of 64 numbers so each head can track a different relation.
* **MLP** – widen to 4d, bend with GELU, shrink back. In Llama 3.1 8B the MLPs hold **~70 %** of all weights.
* **Residual stream** – every half-block *adds an edit* instead of rewriting. ([11 · stream, lookup, output](11_stream_lookup_output.md) and PDF chapter 12 rewire this.)

## Why a KV cache
To write token *t+1* the model needs keys and values of every earlier token. Recomputing them each step is wasteful, so they are stored: the **KV cache**. It grows by one row per token, per layer, per KV head. At 131,072 tokens it is bigger than the model itself:

![budgets](diagrams/01_budgets.png)

## What the tests prove
* `test_llama_3_1_8b_has_about_8_billion_parameters` – counting every matrix gives exactly 8,030,261,248.
* `test_mlp_holds_about_70_percent_of_the_weights` – the video's 70 % claim.
* `test_kv_cache_is_128_kib_per_token_and_17_gb_per_long_conversation` – the 17 GB that Sam's chatbot has to pay.
* `test_real_gpt2_small_parameter_count` – the closed form reproduces GPT-2 small's 124,439,808.
* `test_causal_mask_future_tokens_cannot_change_the_past` – change token 5, logits 1–4 stay identical.
* `test_kv_cache_decoding_gives_identical_logits` – one-token-at-a-time with a cache == full forward pass, to 1e-10.
