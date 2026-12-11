# 06 · Sliding windows and attention sinks

> Video 52:11–1:01:12 · PDF chapter 7 · Code: `attention.py` (masks), `sinks.py` · Tests: `test_05_attention.py`, `test_07_sinks.py`

> † marks a reported claim: a fact about a specific model as reported in the video or by its developers. The tests check the masks and sinks themselves, not these claims.

## Read only what's nearby
A **sliding window** lets each token read only the last *w* tokens, so the cache **stops growing** and so does the attention compute.
* Mistral 7B (2023): window 4096†.
* Gemma 3/4: 5 sliding layers (window 1024) per global layer†. Gemma 3's report: perplexity barely moves even at 7:1†.
* GPT-OSS: alternates 1:1 with a window of just 128†.
* Llama 4 uses **chunks**: 3 of every 4 layers read only inside their own 8192-token block (with RoPE), and every 4th reads everything (with no positions)†.
* Warning: Mistral Large 4 used windows of 512 in 3 of 4 layers and did worse on long agentic tasks like SWE-bench, so it turned those layers back into full attention†. GLM saw long-context retrieval collapse with windows†.

![masks](diagrams/02_masks.png)

## The trap: attention sinks
Softmax weights **always sum to 1** (`test_softmax_must_spend_all_of_its_attention`), so a head with nothing to read must still put its attention somewhere. Trained models dump it on the **first token**: an *attention sink*. StreamingLLM found Llama 2 doing it in almost every layer and head†. Slide a window past the first token and the dump site disappears, and outputs blow up.

```mermaid
flowchart TB
    P["head has nothing useful to read"] --> F1["StreamingLLM (2023)<br/>never evict the first 4 tokens<br/>no retraining"]
    P --> F2["Learned sink (GPT-OSS, MiMo V2.6 Pro†)<br/>extra softmax slot that belongs to no token<br/>(an empty chair)"]
    P --> F3["Gated attention (Qwen, NeurIPS 2025 best paper†)<br/>sigmoid gate per head output<br/>head can turn itself down to silence"]
```

* **StreamingLLM** – `streaming_llm_mask`: window + the first *n* tokens forever.
* **Learned sink** – softmax over `[scores…, sink_logit]`, then drop the sink column. Real weights may now sum to less than 1 (`test_learned_sink_soaks_up_leftover_attention`, `test_a_head_can_say_nothing_with_a_high_sink`).
* **Gated attention** – `output_h ⊙ sigmoid(x · W_gate)`. The first token's share of attention fell from 46.7 % to 4.8 % in Qwen's paper†. Shipped in Qwen 3.5 and Kimi K3†.

![sinks](diagrams/07_sinks.png)
