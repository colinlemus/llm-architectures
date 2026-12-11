# Report: Episode 05 · Sharing keys and values: MHA, MQA, GQA

**Status**: Implemented (the agent's own checks passed; this is not a maintainer's approval)
**Module**: `video/episodes/ep05_kv_sharing.py`
**Output**: `video/out/episode_05.mp4`, `video/out/episode_05.srt`

## Numbers

| Item | Value |
|---|---|
| Duration | 619.9 s (10.3 min), inside the 8 to 12 min target |
| Video / audio stream duration | 619.300 s / 619.392 s (difference 0.092 s, under 0.1 s) |
| Beats | 33 |
| Narration words | 1,469 (WORDS = 1200 to 1750) |
| "Last time" bridge | 76 words, about 30 s, starts at 0:44 (names Episodes 1, 2 and 4) |
| Chapters (ffprobe) | Introduction 0:00 · 5.1 Step by step: grouped-query attention 3:58 · 5.2 What it buys Sam 6:26 · Recap 9:39 |
| Streams | h264 video, aac audio, mov_text subtitles (eng), chapter data |
| Tests | `python -m pytest tests/test_16_video_episodes.py -q` with VIDEO_EPISODES=05: 4 passed |

## Figures shown (all of the chapter's figures)

- **5.1** (three head layouts): shown in full, then a camera zoom on each panel in turn (MHA, MQA, GQA). The figure is very
  wide, so zooming on one panel reads much better than spotlighting it.
- **5.2** (KV cache of one 131k conversation): a spotlight on the dashed "free beside the weights" line and the top of the
  MHA bar, then a spotlight on the GQA and MQA bars with their x labels.

## Animations

1. `anim_heads_merge` (required): 32 query heads in a row. The KV heads slide together from 32 to 8 to 1, and a
   cache-per-token bar shrinks alongside (512, then 128, then 16 KiB, with the formula written underneath).
2. `anim_gpu_fill` (required): three 80 GB columns side by side, one per layout. The weights fill first, then
   full-length conversations stack up: MHA's first conversation overflows (0 fit), GQA fits 3 and MQA fits 29.
3. `anim_repeat` (extra): the chapter's `np.repeat` line on the 8-query-head, 2-KV-head example from Figure 5.1. Each
   KV head is copied into its group's four slots, and every query head then reads the copy directly beneath it.

## Where the numbers come from

All numbers come from `llm_arch.budgets` (`LLAMA_3_1_8B`, `dense_param_breakdown`, `weight_memory_bytes`,
`kv_cache_bytes_per_token`, `kv_cache_bytes`, `conversations_that_fit`, `H100_BYTES`, `LONG_CONTEXT`) and
`llm_arch.attention.grouped_query_attention`. Weights 16.06 GB, free space 63.9 GB, per token 512/128/16 KiB,
per conversation 68.7/17.2/2.1 GB, conversations that fit 0/3/29, about 12 GB left over for GQA. The GQA-equals-MHA
check reruns the chapter's own seeded example. Its maximum difference is **exactly 0.0** on this machine, so the
narration says "exactly zero" and the slide says "exactly 0". The only numbers quoted from the chapter text are
the toy figure's "16 / 4 / 2 vectors" and the model lineage (GPT-2, Llama 2 7B, Llama 2 70B, Llama 3).

## Pronunciation (`Episode.speech`)

`MHA` → "M H A", `MQA` → "M Q A", `GQA` → "G Q A", `MLA` → "M L A", `KV` → "K V", `GPU` → "G P U".
"KiB" is already in the shared table ("kibibytes"). Gigabytes are written out in the narration.

## Decisions made without a human

- **Narration and source wording.** Nothing in the narration or on screen names the source video, its author or its
  timestamps (FR-012). The chapter's callout says "the video's numbers"; the slide says "the headline numbers, from
  first principles" instead. The title-card subtitle is new: "How many key and value heads does each token have to
  store?"
- **Order of the opening.** In the figure, the order is MHA, then MQA (the extreme), then GQA (the compromise). Teaching
  the two extremes first makes the middle ground easier to explain.
- **Extra animation.** I added a third animation (`anim_repeat`) because "query head h reads KV head h // group" is
  the step most likely to confuse viewers. The episode still stays inside its WORDS range.
- **Trade-off wording.** I removed a draft line, "most of the savings, with little of the loss", because the guide does
  not claim it. The trade-off beat keeps to the guide's claims plus the spec's "less to read, but each head can see less".

## For maintainers (shared code)

- No bugs found in shared code, and no shared files were edited.
- Pyright reports `Import "guide" could not be resolved` for every episode module, because `scripts/` is only added to
  `sys.path` at runtime. This is cosmetic.
- `contact_sheet.py` shows only the final frame of each animation. I checked mid-animation frames separately, using
  `Anim(fn).frame(p)` and ffmpeg frame grabs. A `--mid` option on the contact sheet would make this part of the
  standard check.

## Known minor issues

- `anim_gpu_fill` runs on a fixed timeline. While the narration says "With MHA, the very first one overflows", the GQA
  and MQA columns are already partly filled (about 2 and 19 conversations). It reads fine, but a reviewer may want
  tighter sync.
- During the morph phases of `anim_heads_merge`, boxes slide over each other for about one second. The outlines are
  thinned during the morph to keep this tidy.

## Review notes (timestamps to watch)

1. **0:44**: the "last time" bridge (Episodes 1, 2, 4), to check its length and tone.
2. **1:51**: the first "M H A" / "K V" spellings and "Llama 2 7B", to check pronunciation.
3. **3:30 to 3:58**: the heads-merging animation (32 → 8 → 1 KV heads, cache bar 512 → 128 → 16 KiB).
4. **5:21**: the `np.repeat` animation (copies sliding into place).
5. **8:17 to 8:45**: the GPU-fill animation (0 / 3 / 29 conversations), to check its sync with the narration.
