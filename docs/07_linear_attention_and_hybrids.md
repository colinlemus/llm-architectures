# 07 · Linear attention, Gated DeltaNet, Kimi Delta Attention, Mamba, hybrids

> Video 1:01:12–1:12:59 · PDF chapter 8 · Code: `linear_attention.py`, `hybrid.py` · Tests: `test_08_linear_attention.py`

> † marks a reported claim: a fact about a specific model as reported in the video or by its developers. The tests check the update rules and the memory arithmetic, not these claims.

## Drop the softmax, and attention becomes a fixed-size memory
```
o_t = Σ_{s≤t} (q_t·k_s) v_s  =  q_t · S_t,      S_t = Σ_{s≤t} k_s v_sᵀ   (a d_k × d_v matrix)
```
`S` never grows. Each new token just adds its outer product `k vᵀ`. Train with the parallel (T×T) form, serve with the recurrent form, and the outputs are identical (`test_parallel_and_recurrent_linear_attention_are_identical`, `test_state_size_does_not_grow_with_text_length`).

The catch: page 1 is still in there, but **blurred** rather than gone. The variants differ in how they manage that one summary:

| method | update rule | idea | used by† |
|---|---|---|---|
| Linear attention | `S += k vᵀ` | only adds, so it gets muddy | – |
| Gated linear / **Mamba-2** | `S = a_t S + k vᵀ` | fade old memory | Nemotron 3 Ultra |
| **Gated DeltaNet** | `S = a_t (I − β k kᵀ) S + β k vᵀ` | **overwrite** what key k held, and fade | Qwen3-Next, Qwen 3.5 |
| **Kimi Delta Attention** | `S = (I − β k kᵀ) diag(a_t) S + β k vᵀ` | a separate fade **per row** | Kimi Linear, Kimi K3 |

```mermaid
flowchart LR
    S0["memory S (fixed size)"] -->|"fade: a_t (scalar or per-row)"| S1["faded S"]
    S1 -->|"erase: S − β k (kᵀS)"| S2["old value under k removed"]
    S2 -->|"write: + β k vᵀ"| S3["new S"]
    S3 -->|"read: o = q · S"| O["output"]
```

* Delta rule: write v1, then v2, under the same key. Linear attention returns v1 + v2, while the delta rule returns v2 (`test_plain_linear_attention_cannot_overwrite_only_add`, `test_delta_rule_overwrites_the_old_value`).
* KDA with an equal fade on every row *is* Gated DeltaNet (`test_kimi_delta_with_equal_channel_decay_is_gated_deltanet`). With per-row fades, a useful row stays sharp while a stale one fades (`test_kimi_delta_fades_each_row_at_its_own_speed`).
* **Mamba-2** (a selective state space model) is the same machine: `q = C`, `k = Δt·B`, `v = x`, fade `= exp(Δt·A)` (`test_mamba2_is_gated_linear_attention`). Each token picks its own Δt: big Δt means forget the past and write strongly, tiny Δt means keep the state and ignore the input.

![delta rule](diagrams/09_delta_rule.png)

## Hybrids: mostly linear, a few full layers
Pure linear blurs details. Pure full attention pays a growing cache. Teams found the mix beats both:
* Kimi Linear / Kimi K3: **3 KDA : 1 MLA**, giving up to 75 % less KV cache and up to 6× faster decoding at long context†. (The mechanism behind the memory figure, that a 3:1 hybrid cuts long-context memory by about 75 %, is checked by `test_three_to_one_hybrid_cuts_long_context_memory_by_about_75_percent`.)
* Nemotron 3 Ultra: 48 Mamba-2 + 12 attention (4:1)†.
* MiniMax M1: 7 linear : 1 full†. **Plot twist:** MiniMax M2 went back to full attention in all 62 layers, citing weaker multi-hop reasoning, numerical precision sensitivity, and immature tooling†.

![memory vs context](diagrams/08_memory_vs_context.png)
