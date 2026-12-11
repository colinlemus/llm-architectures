# 03 · Attention's two costs and FlashAttention

> Video 32:02–40:57 · PDF chapter 4 · Code: `attention.py::flash_attention`, `budgets.py` · Tests: `test_05_attention.py`, `test_01_budgets.py`

Attention has **two** costs that grow with context:

1. **KV cache (memory):** every past token's K and V, kept for the whole conversation.
2. **Attention FLOPs (compute):** a token at position *t* scores against *t* keys, so `4 · layers · heads · head_dim · t` FLOPs. Twice the context, twice the work per token (`test_attention_flops_grow_linearly_with_context`).

The rest of the attention chapters form a family. Each one attacks one or both costs:

```mermaid
flowchart TB
    A["Softmax attention"] --> S1["store less per token<br/>MQA · GQA · MLA"]
    A --> S2["read fewer tokens<br/>sliding window · chunks"]
    A --> S3["fixed-size memory<br/>linear attention · Gated DeltaNet · KDA · Mamba"]
    A --> S4["keep all, read the best few<br/>DSA · block sparse · compressed sparse"]
    F["FlashAttention: same math, faster<br/>(no model change needed)"] -. "runs under" .-> A
```

## FlashAttention: same answer, never the full matrix
When a user pastes a 131k-token codebase, **prefill** must score 131k × 131k pairs. Writing that matrix to GPU memory and reading it back is the slow part. FlashAttention computes attention **tile by tile**, keeping three running numbers per query row:

```
m   = largest score so far
l   = Σ exp(score − m)
acc = Σ exp(score − m) · v
for each new tile:  m' = max(m, tile max)
                    l   = l·exp(m − m') + Σ exp(tile − m')
                    acc = acc·exp(m − m') + exp(tile − m')·V_tile
output = acc / l
```
When a new tile raises the max, old sums are rescaled, so the result is **exactly** softmax attention. Tiles entirely in the future are skipped.

![flash](diagrams/05_flash_attention.png)

## What the tests prove
* `test_flash_attention_equals_softmax_attention` – identical to 1e-12 for odd sizes and block shapes.
* `test_flash_attention_never_holds_the_full_score_matrix` – the largest thing held is one 32×32 tile, and future tiles are skipped.
* `test_flash_attention_is_stable_with_huge_scores` – the running max keeps exp() from overflowing.

FlashAttention changes *how* attention is computed, not *what* it computes, so Sam can switch it on today. Everything in the later chapters changes the model itself and needs a model trained that way.
