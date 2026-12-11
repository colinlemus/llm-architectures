# Report: Episode 08 · Fixed-size memory: linear attention, DeltaNet, Mamba, hybrids

**Status**: Implemented (the agent's own checks passed; this is not a maintainer's approval)
**Module**: `video/episodes/ep08_linear_family.py`
**Output**: `video/out/episode_08.mp4`, `video/out/episode_08.srt`

## Numbers

| Item | Value |
|---|---|
| Duration | 924.5 s (15.4 min), inside the 12 to 16 min target |
| Video / audio stream duration | 923.900 s / 923.947 s (difference 0.047 s, under 0.1 s) |
| Beats | 56 |
| Narration words | 2,281 (WORDS = 1800 to 2300) |
| "Last time" bridge | 74 words, about 31 s, starts at 0:45 (names Episodes 0, 2 and 7) |
| Chapters (ffprobe) | Introduction 0:00 · 8.1 1:17 · 8.2 4:51 · 8.3 6:29 · 8.4 8:12 · 8.5 9:44 · 8.6 10:56 · 8.7 12:23 · Recap 14:40 (7 sections + Introduction + Recap) |
| Streams | h264 video, aac audio, mov_text subtitles, chapter data |
| Tests | `python -m pytest tests/test_16_video_episodes.py -q` with VIDEO_EPISODES=08: 4 passed |
| Render | `python video/make_episode.py 08`: 56 beats, 9 chapters, about 462 s wall time |

## Figures shown (all 8 of the chapter's figures)

- **8.1** (two ways to compute linear attention): two spotlights, left panel (quadratic order) then right panel (memory order).
- **8.2** (memory writes with real numbers): top half spotlighted before the writes animation, bottom half before the read animation.
- **8.3** (add vs delta rule): camera on the left panel, then the right panel, after the add-vs-replace animation.
- **8.4** (gate decay curves): full figure, then a spotlight on the gate = 0.6 curve, then one on the gate = 0.98 curve about 60 tokens out.
- **8.5** (Gated DeltaNet step): three cameras, one per stage (fade, erase, write and read). The full figure's labels are too small to read at 1080p, so it is never shown whole.
- **8.6** (Kimi Delta Attention per-row fade): camera on the row heat map, then on the per-row curves.
- **8.7** (hybrid layer patterns): three spotlights: Kimi and Qwen rows; Nemotron and MiniMax M1; MiniMax M2 (back to full attention).
- **8.8** (memory vs context length): spotlight on the 1M-token end, where the totals are read off.

## Animations

1. **Memory writes** (required, 8.1): four tokens; each key column times value row fills an outer product row by row, then is added into the 4 by 4 memory S, which stays 16 numbers.
2. **Query read** (extra, 8.1): token 4's query reads S one output column at a time, with the products written out. The output matches the parallel form to 9e-16.
3. **Add vs replace** (required, 8.2): the same key written twice. Plain addition shows v1 + v2 mixed; the delta rule (beta = 1) erases v1 and writes v2 exactly.
4. **Fading** (required, 8.3): one write of 1.0 at token 0, then only the gate; gate = 1 stays at 1.00, gate = 0.6 falls to 0.006 after 10 tokens.
5. **Hybrid cache** (required, 8.7): 32 per-layer bars from 0 to 1M tokens. All-full layers reach 131.1 GB; the 3:1 hybrid reaches 32.8 GB (75% less), with linear layers flat at 1 MiB.

Every animation was checked at p = 0, 0.3, 0.55, 0.7 and 1 as stills, and again in the rendered MP4 with ffmpeg frame grabs at 232 s, 263 s, 329 s, 434 s and 831 s (`video/build/ep08/mid/grab_*.png`).

## Where the numbers come from

All numbers are computed when the module is imported; none are typed in by hand.

- `llm_arch.linear_attention`: `linear_attention_parallel` / `linear_attention_recurrent` (seeded 4-token example and the 9e-16 agreement), `gated_linear_attention_recurrent` (fade curves), `gated_deltanet_recurrent` (erase and replace reads), `kimi_delta_attention_recurrent` (per-row fades; row 3 keeps 6%), `mamba2_scan` (exactly equal to the gated form on seeded inputs), `state_bytes` (state size does not change at 5, 50 or 500 tokens).
- `llm_arch.hybrid`: `hybrid_layer_pattern`, `hybrid_memory_bytes` (0, 3 and 7 linear layers per full layer at 1M tokens: 131.07 / 32.79 / 16.41 GB).
- `llm_arch.budgets`: `LLAMA_3_1_8B`, `kv_cache_bytes_per_token` (128 KiB), `kv_cache_bytes` at `LONG_CONTEXT` (about 17 GB, Sam from Episode 2).
- The equations and the two tables come from the chapter record (`record(CHAPTER).of_kind("equation")` and `of_kind("table")`).

## Pronunciation (`Episode.speech`)

DeltaNet → "delta net", GLA → "G L A", KDA → "K D A", Mamba-2 → "Mamba two", MLA → "M L A", KV → "K V", MiB → "mebibytes", K3 → "K three", M1 / M2 → "M one" / "M two", Qwen3-Next → "Qwen three next", V4 → "V four", GPUs → "G P Us", DSA → "D S A", β → "beta", Δ → "delta", "times A" → "times ay", "A is negative" → "ay is negative" (the Mamba matrix A was otherwise read as the article "a").

## Decisions made without a human

- **Short title card.** The card uses "Fixed-size memory" as the title and puts the method list in the subtitle, because the full title wrapped into the subtitle. The episode title (header bar, metadata) is unchanged.
- **Source check (FR-012).** The chapter's test `test_hybrid_patterns_from_the_video` is not shown on screen because its name refers to the source video; the slide lists the other checks instead. Reported speed and memory gains are hedged ("According to the published claims", callout titled "In real models (as reported)"), with no source named. A grep of the narration found no "video", author name or timestamp.
- **Figure 8.5 is shown only in zoomed views** (see Figures). The narration follows the three cameras.
- **Sam numbers.** The bridge uses Sam's 128 KiB per token and about 17 GB per long conversation from Episode 2, so the hybrid section can compare against a familiar number.
- **Bridge content.** Episode 0 (dot products and softmax), Episode 2 (Sam's growing cache) and Episode 7 (sliding windows with a few full layers) are the three ideas this episode builds on.
- **Fifth animation.** The read step got its own animation (`anim_read`) because the query read is half of the required "memory writes + query read" item and was hard to follow on one slide.
- **Tiny numbers spoken in words.** 8.88e-16 is shown as "9e-16" and spoken as "nine times ten to the minus 16".

## For maintainers (shared code)

No shared files were edited. Notes only:

- Pyright reports "Import guide could not be resolved" in the module. This is cosmetic (the path is added at runtime) and the same as in other episodes.
- Contact sheets show only the final frame (p = 1) of each animation; mid-animation problems are only found by rendering composites by hand. A `--mid` option in `contact_sheet.py` would help.
- In guide Figure 8.3 the legend overlaps the bars a little; the cameras crop around it.
- Guide Figure 8.7 has a lot of empty space at the right of each row; spotlights handle it, but the figure could be tighter.

## Known minor issues

- Figure 8.8 is shown only as a spotlight on the right end; its left half (short contexts) is not discussed.
- The hybrid animation's green label "1 MiB each, at any length" sits just above the caption box; it does not overlap, but there is little space.
- Word count is 2,281, close to the 2,300 maximum; adding more narration needs cuts elsewhere.

## Review notes (timestamps to watch)

- **0:45**: the "last time" bridge; check the pacing and that Episodes 0, 2 and 7 are named clearly.
- **3:40 to 4:30**: the memory writes and query read animations (the hardest to follow; check the numbers keep up with the voice).
- **5:15**: add vs replace; check that the left and right panels are explained in the right order.
- **13:02**: "Qwen three next" and "Kimi Linear" pronunciation; also listen for "times ay" / "ay is negative" in the Mamba-2 section around 11:05.
- **13:41**: the hybrid cache animation and the "75% less memory" ending.
