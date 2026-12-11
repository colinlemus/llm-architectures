# Report: Episode 02 · The three budgets

**Status**: Implemented (agent self-check; not maintainer approval, FR-011)
**Module**: `video/episodes/ep02_three_budgets.py`
**Outputs**: `video/out/episode_02.mp4` (26.4 MB), `video/out/episode_02.srt`

## Numbers

| item | value |
|---|---|
| duration | 827.97 s (13.8 min), inside the spec's 9 to 14 min |
| video / audio stream durations | 827.433 s / 827.435 s (difference 0.002 s) |
| beats | 56 |
| narration words | 1,825 (WORDS = 1350 to 2000) |
| "last time" bridge | beat 4, 64 words (about 25 s), recaps Episode 0 (2 bytes per number, 2 FLOPs per weight) and Episode 1 (KV cache) |
| chapters | 7: Introduction, 2.1, 2.2, 2.3, 2.4, 2.5, Recap |
| streams | h264 1920×1080 30 fps, AAC, mov_text subtitles (+ chapter data) |
| tests | `python -m pytest tests/test_16_video_episodes.py -q` with VIDEO_EPISODES=02: 4 passed |

## Figures shown (all 6, through `FigureView`)

| figure | beats | camera / spotlight |
|---|---|---|
| 2.1 three budgets | 4 | whole, then a spotlight on each card |
| 2.2 parameter bars | 2 | spotlight on MLP row, then norms row |
| 2.3 compute vs position | 2 | whole, then spotlight on the ≈31k crossing |
| 2.4 KV bytes per token | 2 | camera on the five factors, then camera + spotlight on the 128 KiB result |
| 2.5 KV cache vs weights | 2 | whole, then spotlight on the ≈122k crossing |
| 2.6 Sam's GPU | 5 | spotlight per row (GQA, MHA, MLA, MQA), then whole |

## Animations (all 4 required ones)

1. `anim_params`: embedding, attention, MLP, norms, output head stack into one bar with a running total in parameters and GB; the MLP is then outlined and its share (70.2 %) called out.
2. `anim_flops`: a token moves from position 0 to 131,072; the weight cost stays flat, the attention slice rises (line + stacked bar + live numbers), and the ≈31k crossing is marked.
3. `anim_race`: one chat's KV-cache line grows token by token toward the flat 16.1 GB weight line, with side-by-side "tanks"; the crossing at 122,532 tokens is labelled.
4. `anim_gpu`: Sam's 80 GB bar fills with weights, then 17.2 GB chats drop in one by one; chat 4 overflows the 80 GB limit (12.4 GB left), and the result is 3 conversations.

## Where the numbers come from

Every spoken or drawn number is computed in the module from `llm_arch.budgets`: `dense_param_breakdown` (using `['total']`, never summing the dict), `weight_memory_bytes`, `matmul_flops_per_token`, `attention_flops_per_token`, `kv_cache_bytes_per_token`, `kv_cache_bytes`, `conversations_that_fit`, plus the constants `LLAMA_3_1_8B`, `H100_BYTES` and `LONG_CONTEXT`. Model settings (4,096, 14,336, 32 / 8 heads) come from the config object. Two values come from the chapter text rather than a function: the MLA layout `32 × (512 + 64) × 2` bytes per token (written the same way in `ch_basics.three_budgets`), and the swap table in 2.5 (copied as text).

## Pronunciation entries (`Episode.speech`)

`KV → K V`, `GQA → G Q A`, `MQA → M Q A`, `MHA → M H A`, `MLA → M L A`, `MLP → M L P`, `GPU → G P U`, `MTP → M T P`, `DeltaNet → delta net`, `FlashAttention → flash attention`. Narration writes "gigabytes" in full, and "matmuls" was replaced with "matrix multiplies". The shared table already covers KiB, GFLOPs, FLOPs, BF16, SwiGLU, RoPE, RMSNorm.

## Decisions made without a human

- **Length**: the first full render was 14.5 min (1,941 words). The voice speaks about 134 words/min, slower than the 150 I assumed. I trimmed about 115 words of redundant phrasing, with no content removed, and re-rendered to 13.8 min.
- **Swap table (2.5)**: the guide's 11-row table is split into two slides (episodes 3 to 7 and 8 to 13) so text stays at 23 pt. Each row group gets a highlighted beat. The guide's "chapter" column is labelled "episode", since chapter N is episode N in this course.
- **Test callouts**: test names are shown on slides; narration paraphrases them. The guide's "the video's 70 % claim" is narrated neutrally as "the MLP holds about 70 percent of the weights" (FR-012).
- **Exact parameter count**: 8,030,261,248 is shown on screen but spoken as "8.03 billion" ("digit for digit" in narration) to avoid a long spoken number.
- **Title subtitle**: my own ("Memory, compute and cache: what every architecture swap is trying to cut"). The chapter's "Video 01:31-21:36 …" subtitle is not used anywhere (FR-012). `grep -i "video|youtube|huang|01:31|21:36"` on the module finds nothing.
- **Running example**: "Sam" comes from the guide (`Sam's model`, `Sam's GPU`), so it is kept.

## Scratch files (in `video/build/ep02/`)

`probe_figs.py` (renders the chapter figures to `figs/` and prints the numbers), `stats.py` (word, sentence and acronym checks), `anim_frames.py` (mid-progress animation tiles in `anim_check/`), `frames_check/` (ffmpeg grabs from the final MP4). None of these are needed by the pipeline.

## Notes for maintainers (shared code; nothing edited)

- `.specify/scripts/bash/check-prerequisites.sh` (speckit-implement step 1) was not run: this agent may only run python, ffmpeg, ffprobe and a few read-only commands. The feature folder was known from the task.
- `python -c "..."` with a multi-line program was refused by the agent's command permissions, so T003 used a scratch script in `video/build/ep02/` instead.
- `V.slide_equation` passes text straight to mathtext. Numbers with thousands separators need `{,}`, or mathtext adds a space after each comma. The module has a `_tex_n()` helper for this; a shared helper could help other episodes.
- Kokoro speaks at about 134 words/min, not 150. Episodes that size their WORDS range for 150 wpm will run about 10 % long.

## Review notes (timestamps a human should watch)

- **00:39**: the "last time" bridge: check that it is 20 to 40 s and that the episode references are right.
- **03:53**: `anim_params`: the bar stacks while the narration names each part. Check that labels appear in step with the voice; the MLP label arrives slightly after "the MLP" is spoken.
- **06:05**: `anim_flops`: rising attention slice and the ≈31k crossing label.
- **08:27**: `anim_race`: the KV line crosses the weight line, and the "crossing: 122,532 tokens" label appears.
- **09:49 to 10:20**: `anim_gpu` packing, then the Figure 2.6 "twist" (MHA row). Also listen for "M H A", "G Q A", "M Q A", "K V" pronunciations here and at 11:11.
