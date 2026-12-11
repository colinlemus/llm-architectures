# 12 · The frontier, swap by swap

> Video 1:47:20–end · PDF chapter 14 · Code: `frontier.py` · Tests: `test_13_frontier.py`

> † marks a reported claim: a fact about a specific model as reported in the video or by its developers. Everything on this page about real models is of that kind; the tests check the arithmetic on these numbers, not the numbers themselves.

**Key point:** every one of today's open models is **still GPT-2's block**, with some of the swaps from this course switched on. Each lab picks which budget to spend less on.

```mermaid
flowchart LR
    G["GPT-2 block (2019)"] --> W1["wave 1: share K/V<br/>MQA · GQA"]
    W1 --> W2["wave 2: experts<br/>MoE · fine-grained · shared"]
    W2 --> W3["wave 3: latents<br/>MLA"]
    W3 --> W4["wave 4: linear hybrids + sparse attention<br/>GDN · KDA · Mamba · DSA · block sparse"]
    W4 --> W5["wave 5: stream + lookup + output<br/>mHC · attention residuals · Engram · MTP · diffusion"]
```

## Highlights from the video
* **DeepSeek V4 Pro** stacks nearly every swap: 4 residual lanes (mHC), compressed sparse attention beside a window, one shared KV head, 6 of 384 experts per token. **1.6 T total, 49 B per token.**†
* **DeepSeek V4 Flash**: ~3,500 bytes of KV cache per token†, so a full 131,072-token conversation needs < 0.5 GB vs ~17 GB for Llama 3.1 8B (`test_deepseek_v4_flash_kv_cache_is_under_half_a_gigabyte_vs_17_for_llama` checks this arithmetic). The catch: 284 B parameters† need more than one GPU just to sit in memory. Sam's next step is a bigger server, not a bigger cache.
* **MiniMax** walked away from linear attention after M1's hybrid, went back to full attention in M2, and M3 makes it block-sparse (blocks of 128)†.
* **Kimi K3** is the biggest: 2.8 T parameters, 896 experts, 16 picked, 104 B active†, about 1 weight in 27 (`test_kimi_k3_uses_about_one_weight_in_27_per_token` checks the division).
* **Gemma 4** is the dense one: every token pays for all 31 B weights† (`test_gemma_4_is_the_dense_one`).
* **Converging:** experts nearly everywhere, a compressed or partial KV cache, and a mix of attention types.

## Config fields, decoded
Field names differ between model families; read these as typical examples, not exact keys every model uses.

| config field (typical name) | chapter | budget it controls |
|---|---|---|
| `num_key_value_heads` | 04 MHA/GQA/MQA | KV cache |
| `kv_lora_rank` (512) | 05 MLA | KV cache |
| `sliding_window` | 06 windows | KV cache + attention FLOPs |
| a per-layer list of layer types (name varies) | 07 linear + hybrids | KV cache |
| `index_topk` (2048) | 08 DSA | attention FLOPs |
| `n_routed_experts` (896), `num_experts_per_tok` | 09–10 MoE | compute vs weight memory |
| `num_nextn_predict_layers` | 11 MTP | passes per reply |

## Which swaps each model uses (as reported in the video†)
Copied from `src/llm_arch/frontier.py`. `rope`/`rmsnorm`/`swiglu` are marked as the near-universal post-GPT-2 basics, and `moe` is marked for every model the video groups under "nearly all of them use experts". Every row is a reported claim†; confirm details against each model card.

| model† | rope | nope_layers | rmsnorm | swiglu | gqa | mqa_shared_kv | mla | sliding_window | learned_sink | gated_attention | linear_hybrid | dsa | block_sparse | compressed_sparse | moe | shared_expert | aux_free_bias | zero_experts | mhc | attention_residuals | engram | mtp | diffusion |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GPT-2 (2019) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Llama 3.1 8B | x |  | x | x | x |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Mixtral 8x7B | x |  | x | x | x |  |  |  |  |  |  |  |  |  | x |  |  |  |  |  |  |  |  |
| DeepSeek V3 | x |  | x | x |  |  | x |  |  |  |  |  |  |  | x | x | x |  |  |  |  | x |  |
| DeepSeek V4 Pro | x |  | x | x |  | x |  | x |  |  |  |  |  | x | x |  | x |  | x |  |  |  |  |
| DeepSeek V4 Flash | x |  | x | x |  | x |  | x |  |  |  |  |  | x | x |  | x |  | x |  |  |  |  |
| DeepSeek V4.1 Flash |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | x |  |  |
| Kimi K3 | x | x | x | x |  |  | x |  |  | x | x |  |  |  | x |  | x |  |  | x |  |  |  |
| MiniMax M3 | x |  | x | x |  |  |  |  |  |  |  |  | x |  | x |  | x |  |  |  |  |  |  |
| Qwen 3.5 | x |  | x | x |  |  |  |  |  | x | x |  |  |  | x |  |  |  |  |  |  |  |  |
| GLM 5 | x |  | x | x |  |  | x |  |  |  |  | x |  |  | x |  | x |  |  |  |  |  |  |
| Mistral Large 4 | x | x | x | x |  |  | x |  |  |  |  | x |  |  | x |  |  |  |  |  |  |  |  |
| Gemma 4 | x |  | x | x |  |  |  | x |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GPT-OSS | x |  | x | x |  |  |  | x | x |  |  |  |  |  | x |  |  |  |  |  |  |  |  |
| LongCat 2.5 | x |  | x | x |  |  |  |  |  |  |  | x |  |  | x |  |  | x |  |  |  |  |  |
| StepFun Step 5 | x |  | x | x |  |  |  |  |  |  |  |  |  |  | x |  | x |  |  |  |  | x |  |

![frontier](diagrams/13_frontier.png)
![memory](diagrams/08_memory_vs_context.png)
