# Report: Episode 10 · Mixture of Experts

**Module**: `video/episodes/ep10_moe.py` · **Output**: `video/out/episode_10.mp4` + `episode_10.srt` · **Date**: 2026-12-10

## Result

| Item | Value |
|---|---|
| Duration | 702.4 s (11.7 min); target 9 to 14 min |
| Beats | 42 |
| Narration words | 1,667 (WORDS = 1350 to 2000) |
| Chapters | 5: Introduction, 10.1 The router step by step (2:40), 10.2 Total vs active parameters (6:53), 10.3 Do experts specialise by topic? (10:02), Recap (10:59) |
| Streams | h264 video 702.433 s, AAC audio 702.464 s (gap 0.031 s), mov_text subtitles (eng), chapters |
| Tests | `python -m pytest tests/test_16_video_episodes.py -q` with VIDEO_EPISODES=10: 4 passed (red first with the skeleton: 13 words, no figures) |

## Figures shown (all 4)

- **10.1** MoE layer: full view, then spotlights on router, expert column, weighted sum (4 beats).
- **10.2** Router numbers: spotlight panel ① logits, then panel ②-③ softmax over the top 2.
- **10.3** 24-token routing: spotlight heatmap, then load bar chart.
- **10.4** Total vs active: camera crops out the figure title (see decisions); full bars, then spotlight on the active bar.

## Animations (all 3 required)

1. **Router at work** (`anim_router`, spread over 3 beats in four stages): the 8 logits grow, the top 2 (experts 4 and 7) light up,
   exp() and the renormalised weights 0.639 / 0.361 fill to a sum of 1.000, then the two expert outputs (8 numbers each,
   from the real `make_swiglu_expert` experts) are scaled and summed column by column into the `moe_layer` output.
2. **Token traffic** (`anim_traffic`): 24 tokens send two dots each to their experts; counters and per-expert load squares
   grow; the end shows 48 picks, the even share 6 (black mark), and the busiest (expert 8: 8) vs idlest (expert 4: 3).
3. **Total vs active** (`anim_total_active`): two stacked bars build segment by segment (1.6 B shared + 8 × 5.6 B experts
   = 46.7 B ≈ 93.4 GB; 1.6 B + 2 × 5.6 B = 12.9 B ≈ 25.8 GFLOPs per token; about 28 % of the weights used).

## Where the numbers come from

- Router token, router matrix, 8 experts and 24 tokens are regenerated in the module with the chapter's exact recipe
  (`np.random.default_rng(5)`, same call order), then `softmax_topk_router`, `moe_layer`, `expert_load`.
  The module asserts `moe_layer` equals the hand-computed weighted sum (difference 0).
- Mixtral counts: `mixtral_8x7b_param_counts()` (total, active, per_expert); bytes via `budgets.weight_memory_bytes`;
  FLOPs = 2 × active (Episode 0's rule). The module asserts active = shared part + 2 expert columns.
- Steps list, equation, bullets, the model table and the warn callout are read from `record(CHAPTER)` blocks, not retyped.
- Llama 4 Maverick and Kimi K3 numbers are quoted from the chapter's table; "about 70 %" of weights in the MLP is quoted from
  the chapter text.

## Pronunciation entries (`Episode.speech`)

`Mixtral` → mix-trawl, `top-k` → top k, `GPU(s)` → G P U(s), `MLP(s)` → M L P(s), `K3` → K three, `Llama 4` → Llama four,
`Llama 3` → Llama three. MoE, SwiGLU, BF16, FLOPs, GFLOPs, ≈ come from the shared table.

## Decisions made without a human

- **Figure 10.4 title** reads "Mixtral 8×7B (Sam's dimensions: …)". A person's name could refer to the source video, so the
  camera (`TOT_CAM = (0, 0.13, 1, 1)`) leaves the title out on both 10.4 beats; the same facts (32 layers, d = 4,096,
  8 experts, top-2) are spoken and shown on the episode's own slides (FR-012, to be safe).
- **Figure 10.1 is a sketch** (experts 3 and 6 chosen) while Figure 10.2 holds the real numbers (experts 4 and 7). The
  narration says so explicitly ("In this sketch … real numbers come in a moment").
- **Equation**: the chapter's tex writes `top-k` inside maths, which mathtext draws as "top − k" (a minus). The slide shows
  it as "top k" (string replace in the module only; the guide is unchanged).
- **Analogy**: used "a firm with eight consultants" rather than doctors, because section 10.3 argues experts are *not*
  topic specialists ("heart doctor" appears only as the myth being debunked).
- **Bridge** (≈ 59 words, about 25 s): Episode 0 (softmax, 2 FLOPs per weight), Episode 2 (separate budgets),
  Episode 3 (SwiGLU = three matrices).
- **Router animation split**: one `anim_router` function driven across three beats (score+pick / softmax / combine) so
  each stage gets its own narration; each beat stops just before the next stage so its last frame is not a jump-ahead.
- **Full render ran as a one-shot background command** (the render-slot wait could exceed the 10-minute foreground limit).

## Issues for maintainers (shared code, not edited)

1. **Audio/video duration gap from the encode step** (`video/tutor/episode.py`, `render()` ffmpeg command). The renderer's
   inputs matched (frames.txt sums to 703.07 s, audio.wav is 703.06 s), but the concat demuxer + `-shortest` produced
   video 702.433 s and audio 702.549 s: a **0.116 s** gap, above SC-002's 0.1 s. Episode 0 got 0.014 s, apparently
   by AAC packet alignment luck, so other episodes may hit this too. Workaround here (own output only, no re-encode):
   the original was kept at `video/build/ep10/episode_10_orig.mp4`, and `video/out/episode_10.mp4` was stream-copy
   remuxed with `-map 0:v -map 0:a -map 0:s -map_metadata 0 -map_chapters 0 -c copy -t 702.433` → gap 0.031 s,
   chapters and the eng subtitle track intact. Suggested fix: trim the audio to the video frame count before muxing, or
   pass `-t <frames/FPS>` instead of relying on `-shortest`.
2. Pyright flags `Anim(..., dur=0.1)` because `dur` is annotated `str`-defaulted; Episode 0 does the same. Typing nit only.
3. The chapter's equation `top-k` renders as a minus sign in the PDF too (`ch_experts.moe`), worth fixing in the guide.

## Review notes (timestamps for a human reviewer)

- **03:41** Router animation, three beats (scores → top 2 → softmax weights → combine), the hardest mechanism; check the
  pace of the combine stage against narration.
- **05:44** Token traffic animation: 24 tokens, two dots each, load counters, final 8 vs 3 against the even share of 6.
- **07:56** Total vs active bars, plus the bytes and FLOPs beat that follows (93 GB, 26 GFLOPs).
- **01:34** First "Mixtral" (spoken as "mix-trawl"): confirm the pronunciation sounds right.
- **09:30 to 09:50** "Llama 4 Maverick" and "Kimi K3" (K three): confirm the names are read naturally.
