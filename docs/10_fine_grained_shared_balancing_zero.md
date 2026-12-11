# 10 · Fine-grained experts, shared experts, load balancing, zero experts

> Video 1:29:25–1:36:40 · PDF chapter 11 · Code: `moe.py` · Tests: `test_10_moe.py`

> † marks a reported claim: a fact about a specific model as reported in the video or by its developers. The tests check the mechanisms, not these claims.

## Fine-grained experts (DeepSeekMoE, 2024)
With 8 big experts, each one must cover a mix of unrelated knowledge (*knowledge hybridity*). Cut every expert into *m* smaller ones and pick *m*× more: the compute is the same, but there are vastly more combinations.
* 2 of 8 → **28** combinations. 16 of 64 quarter-size experts → **4.9 × 10¹⁴** (`test_fine_grained_experts_give_vastly_more_combinations`).
* Experts per layer: Mixtral 8 → DeepSeek V3 256 → Kimi K2 384 → Qwen 3.5 512 → Kimi K3 896†.

## Shared expert (the "front desk")
Knowledge every token needs, like grammar, would otherwise be re-learned inside many experts. A **shared expert** that every token always visits holds it once (`test_shared_expert_sees_every_token`). DeepSeek V3: 256 routed + 1 shared, 8 picked, giving 671 B total / 37 B active†. A 16 B DeepSeekMoE matched Llama 2 7B with ~40 % of the compute†.

```mermaid
flowchart LR
    X["token"] --> SH["shared expert (always)"]
    X --> R["router: sigmoid scores + bias → top-8 of 256"]
    R --> E["8 small routed experts"]
    SH --> SUM(("Σ"))
    E --> SUM
```

## Load balancing
**Routing collapse:** a few experts get a little better early, so they get more tokens, so they get better still. Soon a handful do all the work while the rest (and their GPUs) sit idle.
* **Auxiliary loss** (classic): penalise uneven load, `N · Σ f_i · P_i` (= 1 when balanced, N when collapsed; `test_aux_loss_is_one_when_balanced_and_large_when_collapsed`). But it pulls the model away from predicting the next token well.
* **Aux-loss-free bias (DeepSeek V3†):** each expert gets a bias added **only when choosing** the top-k. Overloaded → nudge down, idle → nudge up. The bias changes *who* is picked, never *how much* they count (`test_bias_changes_who_is_picked_but_never_how_much_they_count`, `test_aux_loss_free_balancing_evens_out_a_lopsided_router`). DeepSeek reports better models *and* better balance†. Now used by DeepSeek, Kimi, GLM, MiniMax and StepFun†.

![moe](diagrams/10_moe.png)

## Zero experts (Meituan LongCat)
A comma doesn't need the same math as a hard technical word. LongCat 2.5 adds **128 zero experts** beside 768 real ones†. They have no weights and hand the token back unchanged, so they cost no compute and no memory. Easy tokens spend less (`test_zero_experts_return_the_token_and_cost_no_math`). LongCat Flash (560 B) activates between 18.6 B and 31.3 B per token, about 27 B on average†.

**Trend (reported sizes†):** total parameters went from 47 B (Mixtral) to 2.8 T while active grew only from ~13 B (Mixtral) to 104 B. Many models now use about 1 weight in 20–30 per token.
