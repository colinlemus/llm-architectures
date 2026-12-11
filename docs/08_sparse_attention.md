# 08 · Sparse attention: DSA, block sparse, DeepSeek V4

> Video 1:12:59–1:22:06 · PDF chapter 9 · Code: `sparse_attention.py` · Tests: `test_09_sparse_attention.py`

> † marks a reported claim: a fact about a specific model as reported in the video or by its developers. The tests check the mechanics of each method on small examples, not these claims.

Keep **every** token in the cache, but **read** only the few that matter.

## DSA: DeepSeek Sparse Attention (V3.2, late 2025†)
```mermaid
flowchart LR
    Q["new token"] --> IDX["Lightning Indexer<br/>few heads, 8-bit, ReLU<br/>skims EVERY past token"]
    IDX --> TOP["keep top-k (2048)"]
    TOP --> ATT["real attention over<br/>only those k tokens"]
```
`I[t,s] = Σ_h w[t,h] · ReLU(q_idx[t,h] · k_idx[s])`. The indexer still touches every token, but it is tiny. The expensive attention reads only *k* of them, so cost per token stays nearly flat as context grows. Adopted by GLM 5 (top-2048, 128k at half the GPU cost), Kimi K3.1, Mistral Large 4 and LongCat 2.5†.
* `test_topk_reads_at_most_k_keys_per_query`
* `test_topk_larger_than_text_is_full_attention` – with *k* ≥ T it is exactly full attention.
* `test_a_good_indexer_makes_topk_nearly_exact` – peaked attention loses almost nothing, far less than random picks.

## Block sparse: MiniMax Sparse Attention (M3)
DSA's picks are scattered single lines, and GPUs fetch scattered memory slowly. MiniMax scores **blocks of 128** neighbouring tokens and reads whole blocks (the selection itself is checked, on a small example, by `test_block_sparse_selects_whole_contiguous_blocks`). M3 reports decoding 15× faster than M2 at a million tokens†. **But the cache does not shrink**: every key is kept because any could be picked next.

## DeepSeek V4 (April 2026†): shrink the cache AND the reading
As reported in the video†:
* All heads share **one** key/value head (like MQA), four times wider than a normal head.
* **Compressed sparse attention** (half the layers): every 4 tokens → 1 learned summary entry, and the indexer reads the best 1,024 entries.
* **Heavily compressed attention** (other half): every 128 tokens → 1 entry, and all entries are read.
* A **sliding window** of the last 128 exact tokens keeps nearby text sharp.
* At 1M tokens: 27 % of V3.2's compute per token and 10 % of its KV cache†.

The two kinds of layer alternate; each runs its own softmax over its own summaries plus the window:

```mermaid
flowchart LR
    subgraph CSA["compressed sparse layer"]
      T1["past tokens"] --> C4["groups of 4 → 1 summary"] --> TK["top-k summaries"]
      T1 --> W1["last 128 tokens, exact"]
      TK --> SM1["softmax"]
      W1 --> SM1
    end
    subgraph HCA["heavily compressed layer"]
      T2["past tokens"] --> C128["groups of 128 → 1 summary"] --> ALL["all summaries"]
      T2 --> W2["last 128 tokens, exact"]
      ALL --> SM2["softmax"]
      W2 --> SM2
    end
```
Tests (mechanics only, on small examples, not V4's reported numbers): `test_compression_turns_ratio_tokens_into_one_entry`, `test_v4_style_read_is_bounded_by_topk_plus_window`, `test_compressed_summaries_never_peek_at_the_future`, `test_compressed_sparse_reduces_to_full_attention_at_ratio_one`.

![masks](diagrams/02_masks.png)
