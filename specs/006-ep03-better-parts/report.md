# Report: Episode 3, "Better parts: positions, norms, MLP"

**Status**: Implemented (the agent's own checks passed; this is not approval)
**Module**: `video/episodes/ep03_better_parts.py`
**Output**: `video/out/episode_03.mp4` (32 MB) and `video/out/episode_03.srt`

## Numbers

| Item | Value |
|---|---|
| Duration | 942.9 s (15.7 min); target 12 to 16 min |
| Audio vs video | 942.891 s vs 942.900 s (0.009 s apart) |
| Streams | h264 video, AAC audio, mov_text subtitles (eng) |
| Chapters | 9: Introduction, 3.1 to 3.7, Recap |
| Beats | 71 |
| Narrated words | 2,159 (range 1,800 to 2,300) |
| Figures shown | 7 of 7 (Figures 3.1 to 3.7, all via FigureView, 20 views in total) |
| Animated beats | 6, from 5 animation functions |
| Tests | `python -m pytest tests/test_16_video_episodes.py`: 4 passed |

Chapter start times: 3.1 at 1:32, 3.2 at 2:50, 3.3 at 3:44, 3.4 at 8:48, 3.5 at 10:44, 3.6 at 12:09,
3.7 at 14:15, Recap at 14:47.

## Animations

1. `anim_order` (plain), 1:50: "dog bites man" becomes "man bites dog". Each word's output row travels with it
   and arrives unchanged.
2. `anim_order` (RoPE), 2:04: the same swap with RoPE. The dog row changes when it moves.
3. `anim_rope_hands`, 5:44: two clock hands (pair 0 fast, pair 2 slow, head size 16) as the position counts 0 to 20.
4. `anim_rope_pair`, 5:57: a query at m and a key at m + 2 slide together. The angle (−1.09 rad, pair 1) and the
   score (9.43) stay constant; a flat score line is drawn as m runs from 0 to 10.
5. `anim_norm`, 9:42: LayerNorm (centre, then scale; direction turns 65.9°) next to RMSNorm (scale only; 0.0°).
6. `anim_swiglu`, 12:49: the up row, then the gate row through SiLU, the cell-by-cell product (features 6 and 8
   switched "off"), then W_down narrows 8 to 6.

Every animated beat was rendered at 151 evenly spaced progress values with no errors. I also extracted five
mid-animation frames from the final mp4 (`video/build/ep03/frames_check/`) and viewed them.

## Pronunciation entries (`Episode.speech`)

| Written | Spoken | Why |
|---|---|---|
| NoPE | no P E | The spec suggested "no pe"; spelling out P E keeps the voice from saying "nope" |
| SiLU | sigh-loo | The usual pronunciation |
| Qwen | kwen | The usual pronunciation |
| GPT-2 | G P T two | Avoids "G P T minus two" |
| MLP / MLPs | M L P / M L Ps | Same as episode 2 |
| LLM | L L M | Series title in the welcome line |
| 8B | eight B | "Llama 3.1 8B" |
| K3 | K three | "Kimi K3" |
| Llama 3.1 | Llama three point one | Version number, not a decimal |
| FlashAttention | flash attention | Same as episode 2 |

Everything else (QK-Norm, RMSNorm, LayerNorm, SwiGLU, GELU, RoPE, ×, ≈, →) is covered by the shared `SPEECH` table.

## Decisions made without a human

- **W_down is illustrative.** The guide does not give a down-projection matrix for its SwiGLU example. To show
  "8 → 6" I used an 8 × 6 matrix from `default_rng(33)`, standard normal divided by √8. The slide says so in italics. `Y_SWIGLU` is computed with
  `llm_arch.mlp.swiglu_mlp` and asserted equal to `GATED @ W_DOWN`.
- **Hands animation uses pairs 0 and 2, not 6.** At head size 16, pair 6 turns 0.001 rad per token and would not
  visibly move over 20 positions. Figure 3.2 still shows pair 6 as "the hour hand", and the narration uses its number.
- **Pair animation uses pair 1.** For this query, pair 0 is short and almost parallel to the key, so the constant
  angle was hard to see.
- **Absolute vs relative statement.** The slide reads "I am token 500 versus the word two before me" (the guide's
  idea, reworded to fit one line).
- **Test boxes are matched by order and checked.** The chapter has 8 "Proved by the tests" callouts, one per step
  (including Llama 3.1 scaling). The module asserts there are 8 and that each mentions the expected test name,
  so a later chapter edit cannot silently shift them.
- **Narration trimmed for length.** The second full render was 16.2 min (973 s), over the cap. I cut 83 words
  (mostly from the "last time" recap, the order-test setup and the final recap) to reach 15.7 min.
- **All numbers come from code.** Values such as 9.43, 65.9°, 0.41, 2.236, 5.477, 29/6/29, 6.3 tokens and 2.6
  million, 134,217,728 and 3,840 come from `llm_arch` functions with the chapter's seeds. None is typed by hand.

## Problems found and fixed during the build

- The test callouts were off by one from Part 3.3 onward: the Llama-scaling test had been skipped, so each later
  section showed the previous section's tests. I fixed the indices, gave the scaling test its own beat (beat 39)
  and added the assertion described above.
- The first full render crashed in `anim_swiglu` (`IndexError: index 8 is out of bounds`) at an in-between frame.
  The highlighted-cell index could reach 8 when `prod_t` was between 8.0 and 8.999. I clamped it. The episode tests
  only render p=0 and p=1, so they could not catch this.
- Spotlights on Figures 3.1, 3.4 and 3.6 cut through the figure title or neighbouring numbers. I re-cropped them.
- matplotlib mathtext has no `\underbrace`, so the bias equation uses `\mathrm{weights}` / `\mathrm{biases}`.

## Notes for the maintainer (shared code and guide; not edited)

- **Figure 3.6 caption vs data.** The guide's caption says the loud key "takes most of nearly every row". With
  the chapter's seed (rng 9), key 3 takes 1.00, 1.00 and 0.60 in rows 0, 1 and 4, and at most 0.04 in the other
  five rows. The narration describes what the numbers show: each row is all or nothing on key 3. Either the
  caption or the seed in `scripts/guide/ch_attention.py` should change.
- **Figure 3.7 arrow overlap.** In the guide's SwiGLU figure, the arrow from the up row lands on the
  "gated features → · W_down" label. It is visible in beats 62 and 63.
- **Long test names hit the callout border.** `test_swiglu_with_8d_over_3_hidden_has_the_same_params_as_gelu_with_4d`
  runs right up to the right edge of the box (beat 65). `V.slide_callout` does not wrap inside code spans.
- **Episode tests only check p=0 and p=1.** A sweep over intermediate progress values in
  `tests/test_16_video_episodes.py` would have caught the SwiGLU crash before the render.
- **Audio/video drift.** The over-length render had audio 0.126 s longer than video. The final render is
  0.009 s apart. The renderer rounds each beat to whole frames, so drift can build up on long episodes. It is
  worth watching in `video/tutor/episode.py`.

## Review notes

Timestamps a reviewer should watch:

1. **1:50 to 2:20**: the "dog bites man" swap animations. Check that the rows visibly travel with their words in
   the first one and change in the second.
2. **5:44 to 6:16**: the RoPE clock hands and the sliding query/key pair (hardest animations). Check that the
   constant 9.43 score line reads clearly.
3. **8:17 to 8:47**: NoPE ("no P E"), Kimi K3 ("K three") and Qwen ("kwen"). These are the least certain
   pronunciations.
4. **11:21 to 12:00**: the QK-Norm heat maps. Check that the key-3 column spotlight and the "all or nothing"
   wording fit the numbers (see the Figure 3.6 caption note above).
5. **12:26 to 13:10**: "SiLU" spoken as "sigh-loo", then the SwiGLU animation. The narration says "Finally, the
   down matrix…" slightly before the W_down row fills in.
