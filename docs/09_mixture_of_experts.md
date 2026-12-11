# 09 · Mixture of Experts: router, top-k, total vs active

> Video 1:22:06–1:29:25 · Code: `moe.py` · Tests: `test_10_moe.py`

Replace the single MLP with **many expert MLPs** and a **router** that sends each token to only *k* of them.

```mermaid
flowchart LR
    X["token"] --> R["router: logits = x · W_r"]
    R --> TK["top-k (Mixtral: 2 of 8)"]
    TK --> E3["expert 3"]
    TK --> E6["expert 6"]
    E3 -->|"× w3"| SUM(("Σ"))
    E6 -->|"× w6"| SUM
    X -.->|"other 6 experts never see this token"| Z["idle"]
    SUM --> OUT["output"]
```
`out = Σ_{j ∈ top-k} softmax(top-k logits)_j · expert_j(x)` (`test_moe_output_is_the_weighted_sum_of_chosen_experts`). One expert with k=1 is just the dense MLP (`test_one_expert_with_k1_is_just_a_dense_mlp`).

## Total vs active parameters
* **Total** = every expert must sit in memory (budget 1).
* **Active** = only the chosen experts compute (budget 2).
* Mixtral 8×7B, built on Sam's dimensions (32 layers, d = 4096): **46.7 B total, 12.9 B active** (`test_mixtral_total_vs_active_parameters`).
* Llama 4 Maverick: 400 B total, 17 B active. Meta's first MoE (Llama 3 stayed dense on purpose for training stability).
* Kimi K3: 2.8 T total (~5.6 TB in BF16) but 104 B active.

**Do experts specialise by topic?** Not really. Mixtral's team found no clean "heart doctor / eye doctor" split. Routing follows the *shape* of the text (syntax, code indentation) more than its topic.

The catch: memory. A big MoE needs several GPUs just to hold its weights.
