# 02 · Better parts: RoPE, NoPE, QK-Norm, RMSNorm, SwiGLU, no biases

> Video 21:36–32:02 · PDF chapter 3 · Code: `positions.py`, `norms.py`, `mlp.py` · Tests: `test_03_positions.py`, `test_04_norms_mlp.py`

> † marks a reported claim: a fact about a specific model as reported in the video or by its developers. The tests check the mechanism, not the claim.

Between GPT-2 and Llama 3† almost every lab made the same four small swaps.

```mermaid
flowchart LR
    subgraph GPT2["GPT-2 (2019)"]
      a1["learned position table<br/>added once at the entrance"]
      a2["LayerNorm"]
      a3["GELU MLP (2 matrices)"]
      a4["biases everywhere"]
    end
    subgraph NEW["Llama-style (2023+)"]
      b1["RoPE inside every layer<br/>(+ NoPE in some layers)"]
      b2["RMSNorm (+ QK-Norm)"]
      b3["SwiGLU MLP (3 matrices)"]
      b4["no biases"]
    end
    a1 --> b1
    a2 --> b2
    a3 --> b3
    a4 --> b4
```

## Positions: learned → RoPE → NoPE
**The problem.** Attention without positions is order-blind: shuffle the words and the outputs are just shuffled (`test_attention_without_positions_is_order_blind`). GPT-2 adds a learned vector per position, but there are only 1024 rows. Position 1025 doesn't exist.

**RoPE** rotates each pair of query/key numbers by angle *position × frequency*:

```
[x1', x2'] = [x1·cos θ − x2·sin θ,  x1·sin θ + x2·cos θ],   θ = pos · base^(−2i/d)
```
* A rotation keeps lengths, so it only changes *direction* (`test_rope_is_a_rotation_so_lengths_are_preserved`).
* Rotating q by m and k by n gives a score that depends only on **m − n**, so it encodes relative position (`test_rope_scores_depend_only_on_relative_distance`).
* Fast pairs are the “second hand” (tell neighbours apart), slow pairs are the “hour hand” (tell far tokens apart).
* **Llama 3.1 scaling** slows only the slow hands by 8×† so 131,072 tokens stay in a range it was trained on, then trains briefly on long text (`test_llama31_scaling_slows_only_the_slow_hands`).

![rope](diagrams/03_rope.png)

**NoPE** – because RoPE lives inside each layer, a layer can simply leave it off and match by content alone; the causal mask still leaks order. Llama 4, Mistral Large 4 and Kimi K3 skip RoPE every 4th layer†. Qwen tried it and kept RoPE†.

## Norms: LayerNorm → RMSNorm, plus QK-Norm
* **LayerNorm**: `(x − mean)/std · γ + β`.
* **RMSNorm**: `x / rms(x) · γ`. No centring, cheaper, works as well (`test_rmsnorm_only_rescales`).
* Both sit *before* attention and before the MLP (**pre-norm**).
* **QK-Norm** RMS-normalises every query and key before scoring. Without it one “loud” key wins every match and training wobbles. With it, |score| ≤ √d (`test_qk_norm_stops_a_loud_key_from_winning_every_match`, `test_qk_norm_bounds_every_logit`).

## MLP: GELU → SwiGLU, and no biases
```
GPT-2 :  down( GELU(up · x) )
SwiGLU:  down( SiLU(gate · x) ⊙ (up · x) )
```
The gate is computed **from the token itself**, so every token gets its own dimmer per feature (`test_swiglu_gate_can_switch_a_feature_off`). Three matrices instead of two, so the hidden width drops from 4d to 8d/3 and the parameter count stays equal (`test_swiglu_with_8d_over_3_hidden_has_the_same_params_as_gelu_with_4d`). Biases are dropped: fewer numbers, no loss.

![norms and mlp](diagrams/04_norms_mlp.png)
