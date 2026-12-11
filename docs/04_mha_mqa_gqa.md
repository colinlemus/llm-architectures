# 04 · Sharing keys and values: MHA, MQA, GQA

> Video 40:57–47:00 · PDF chapter 5 · Code: `attention.py::grouped_query_attention` · Tests: `test_05_attention.py`

> † marks a reported claim: a fact about a specific model as reported in the video or by its developers. The tests check the arithmetic, not the claim.

Sam's model has 32 query heads of 128 numbers. The question is how many **key/value heads** each token stores.

```mermaid
flowchart LR
    subgraph MHA["MHA: 32 KV heads"]
      q1["q1"] --> kv1["kv1"]
      q2["q2"] --> kv2["kv2"]
      q3["q3"] --> kv3["kv3"]
      q4["q4"] --> kv4["kv4"]
    end
    subgraph GQA["GQA: 8 KV heads"]
      g1["q1"] --> gk1["kv1"]
      g2["q2"] --> gk1
      g3["q3"] --> gk2["kv2"]
      g4["q4"] --> gk2
    end
    subgraph MQA["MQA: 1 KV head"]
      m1["q1"] --> mk["kv"]
      m2["q2"] --> mk
      m3["q3"] --> mk
      m4["q4"] --> mk
    end
```

* **MHA** (GPT-2, Llama 2 7B†): every head has its own K and V.
* **MQA**: all heads read one shared K/V. Smallest cache, costs some quality.
* **GQA** (Llama 2 70B, every Llama 3†): groups of query heads share. Llama 3 uses 8†.

The **attention compute does not change**: every query still reads every token. Only the **cache shrinks** by `n_heads / n_kv_heads`.

GQA is literally MHA where groups of heads happen to have identical K/V weights (`test_gqa_equals_mha_with_duplicated_kv_heads`).

## Sam's GPU (80 GB, 16 GB of weights, 131k-token chats)
| layout | bytes/token | chats that fit |
|---|---|---|
| MHA, 32 KV heads | 512 KiB | **0** |
| GQA, 8 KV heads | 128 KiB | **3** |
| MQA, 1 KV head | 16 KiB | **29** |
| MLA (next chapter) | 36 KiB | **13** |

![kv sharing](diagrams/06_kv_sharing.png)

The test `test_sams_gpu_fits_0_then_3_then_29_conversations` reproduces the video's numbers from first principles.
