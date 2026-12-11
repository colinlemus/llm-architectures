# 05 · Compressing keys and values: MLA and decoupled RoPE

> Video 47:00–52:11 · PDF chapter 6 · Code: `mla.py` · Tests: `test_06_mla.py`

> † marks a reported claim: a fact about a specific model as reported in the video or by its developers. The tests check the mechanism and the arithmetic, not the claim.

**DeepSeek's question†:** what if every head keeps its *own* keys and values, but we **store them compressed**?

```mermaid
flowchart LR
    X["token x"] --> D["W_dkv (down)"] --> C["latent c<br/>(512 numbers, CACHED)"]
    X --> KR["W_kr + RoPE"] --> KRope["k_rope<br/>(64 numbers, shared, CACHED)"]
    C --> UK["W_uk[h] (up)"] --> K["content key, head h"]
    C --> UV["W_uv[h] (up)"] --> V["value, head h"]
    X --> Q["W_q[h]"] --> QN["q content"]
    X --> QR["W_qr[h] + RoPE"] --> QRope["q rope"]
    QN --> S["score = q·k + q_rope·k_rope"]
    K --> S
    QRope --> S
    KRope --> S
```

## The absorption trick (why it's cheap)
```
q_h · K_h  =  q_h · (c · W_uk[h])  =  (q_h · W_ukᵀ[h]) · c
```
Fold `W_uk` into the query **once** and score directly against the cached latent, without rebuilding keys. Likewise mix latents with the attention weights first and apply `W_uv` once. `test_absorbed_mla_equals_rebuilding_every_key_and_value` shows both paths agree to 1e-10.

## The wrinkle: RoPE
RoPE multiplies keys by a rotation **R_n that depends on position**. It sits between the query and `W_uk`, so the matrix you would fold into the query is different for every cached position n. Folding it per position means rebuilding per-position keys, which is exactly the cost absorption was meant to avoid. The test `test_rope_on_the_rebuilt_keys_breaks_absorption` shows the simple case: once the rebuilt keys are rotated, the one-matrix shortcut above no longer gives the right scores.
**Fix (decoupled RoPE):** keep content and position apart. The latent carries content with no rotation, and a small separate key `k_rope` (64 numbers, shared by all heads) carries position.

## Numbers
* Cache per token per layer = `latent + rope` = 512 + 64 = **576 values** (DeepSeek V3†), vs 2×8×128 = 2048 for Llama 3.1 8B's GQA.
* DeepSeek V3 has 61 layers† and still stores less per token than Sam's 32-layer 8B model.
* On Sam's GPU, MLA (32 layers × 576 values × 2 bytes = 36 KiB per token) fits **13** chats (`test_mla_on_sams_model_fits_13_conversations`).
* Unlike MQA, it doesn't cost quality. DeepSeek reports MLA even beat plain MHA†.
* The 512 latent now also appears in Kimi K2/K3, GLM 5 and Mistral Large 4†.
