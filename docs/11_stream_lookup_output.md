# 11 · Rewiring the last untouched parts: mHC, attention residuals, Engram, MTP, diffusion

> Video 1:36:40–1:47:20 · PDF chapters 12–13 · Code: `residuals.py`, `engram.py`, `mtp.py`, `diffusion.py` · Tests: `test_11_residuals.py`, `test_12_engram_mtp_diffusion.py`

> † marks a reported claim: a fact about a specific model as reported in the video or by its developers. The tests check the mechanisms on small examples, not these claims.

Three parts were unchanged since GPT-2: the **residual stream**, the **lookup** at the entrance, and the **output** writing one token per pass.

```mermaid
flowchart TB
    subgraph STREAM["residual stream"]
      s1["mHC: 4 lanes, doubly stochastic mixing (DeepSeek V4†)"]
      s2["Attention residuals: each layer attends over earlier layers (Kimi K3†)"]
    end
    subgraph LOOKUP["lookup"]
      l1["Engram: hashed 2/3/4-gram phrase book (DeepSeek†)"]
    end
    subgraph OUTPUT["output"]
      o1["Multi-token prediction: draft ahead, verify in one pass"]
      o2["Diffusion: fill a whole block of text at once"]
    end
```

## Residual stream
**Problem:** every edit is added at weight exactly 1, so the stream keeps growing and any one layer's edit becomes a thin sliver that nothing later can turn back up (`test_plain_stream_keeps_growing_so_each_edit_becomes_a_sliver`). Kimi's paper† shows the plain stream is itself a kind of linear attention, running across layers.

**mHC (manifold-constrained hyper-connections, DeepSeek V4†).** Copy each token's numbers into **4 lanes**. Before a layer, a learned mix reads the lanes into one input. After it, a second mix writes the edit back by a different amount per lane. Between layers, a 4×4 **junction** lets lanes trade.
* Unconstrained junctions amplify a little, and over dozens of layers that compounds. In the project's own small run, junctions only slightly above the identity blow the signal up more than 1000× in 64 layers, while mHC junctions never grow it (`test_unconstrained_junctions_explode_but_mhc_stays_stable`, mechanics only). In DeepSeek's 27 B test the signal grew ~3000× and training went unstable†.
* mHC's rule: the junction must be **doubly stochastic**, meaning non-negative with every row and column summing to 1. It's made with Sinkhorn-Knopp. Such a matrix can only shuffle and average, never amplify (spectral norm ≤ 1; `test_doubly_stochastic_junctions_never_amplify`). Reported cost: ~7 % more training time†.

**Attention residuals (Kimi K3†).** Each layer has one learned query. The earlier layers' outputs are the keys and values, and a softmax gives shares that add to 1. So layer 6 can take mostly what layer 1 wrote (`test_a_layer_can_reach_back_and_pick_an_early_layer`). K3 sums layers in blocks and attends over blocks to stay cheap†. It matched a baseline trained with 1.25× the compute, with under 2 % slower inference†.

![residuals](diagrams/11_residuals.png)

## Lookup: Engram
GPT-2 looks up one token at a time, so "Diana, Princess of Wales" gets assembled over ~6 layers. **Engram** adds huge tables indexed by a **hash of the last 2, 3 or 4 tokens**. A familiar phrase becomes one cheap lookup, added (gated) into the residual stream at a couple of layers. No layer is skipped; early layers are just freed for other work.
* Same phrase → same row, anywhere in the text (`test_same_phrase_reads_the_same_row_anywhere_in_the_text`).
* Only rows for phrases that appear are read, so memory is *conditional* the way MoE makes compute conditional (`test_reads_are_sparse_one_row_per_order_per_token`). The tables can live in ordinary host RAM. DeepSeek V4.1 Flash carries 196 B parameters of them†.
* A 27 B model with Engram beat an MoE with the same parameters and compute†.

## Output: multi-token prediction
Decoding is memory-bound: each pass mostly waits on reading weights, so checking extra tokens in the same pass is nearly free. Extra small layers **draft** the next tokens, and the main model **verifies** them all in one pass, keeping the correct prefix plus its own next token.
```mermaid
sequenceDiagram
    participant D as MTP draft layers
    participant M as main model (one pass)
    D->>M: drafts "memory", "."
    M->>M: check both in parallel
    M-->>D: accept "memory", "." + write next token
    Note over M: 3 tokens for the price of 1 pass
```
* Output is identical to normal greedy decoding (`test_speculative_decoding_output_is_identical_to_greedy`). Perfect 3-draft guessing gives 4 tokens per pass (`test_perfect_three_drafts_write_four_tokens_per_pass`).
* DeepSeek V3 has 1 extra layer, accepted 85–90 % of the time†. At that acceptance rate the arithmetic gives ~1.8× tokens per pass (`test_deepseek_v3_acceptance_gives_about_1_8x_tokens_per_pass` checks the arithmetic, not the rate). StepFun Step 5 preview has 3†.

## Output: diffusion
Every model so far writes left to right. **Diffusion** (Google's Diffusion Gemma†) starts from a canvas of 256 `[MASK]` placeholders. Each step predicts all of them, keeps the most confident, and re-masks the rest, for up to 48 steps†. The finished canvas goes into the KV cache and the next canvas starts. The project's toy decoder fills a 256-token canvas in 16 passes (`test_diffusion_fills_the_whole_canvas_in_few_passes`, mechanics only). Google reports 15–20 tokens per forward pass, over 1,100 tokens/s for one user on an H100†.

![mtp and diffusion](diagrams/12_mtp_diffusion.png)
