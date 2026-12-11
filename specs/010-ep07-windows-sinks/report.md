# Report: Episode 07 · Sliding windows, chunks and attention sinks

**Status**: Implemented (the agent's own checks passed; this is not maintainer approval)

## Deliverables

- Module: `video/episodes/ep07_windows_sinks.py` (KEY "07", ORDER 7, CHAPTER `ch_attention.windows_and_sinks`, WORDS (1500, 2150))
- Video: `video/out/episode_07.mp4` (1920×1080, H.264, AAC, burned-in captions, `mov_text` subtitle track, 6 chapters)
- Captions: `video/out/episode_07.srt`

## Numbers

| item | value |
|---|---|
| Duration | 14:38 (878.2 s), inside the 10 to 15 minute target |
| Video / audio stream durations | 878.233 s / 878.233 s (difference < 0.001 s; see issue 2) |
| Beats | 52 |
| Narration words | 2,127 (range 1,500 to 2,150) |
| Chapters | Introduction, 7.1, 7.2, 7.3, 7.4, Recap |
| Tests | `python -m pytest tests/test_16_video_episodes.py -q` (VIDEO_EPISODES=07): 4 passed |

## Figures shown (all 5)

- **7.1** (masks): whole figure, then one spotlight for each of causal, sliding window and chunked; the StreamingLLM panel comes back in Fix 1.
- **7.2** (layer recipes): whole figure, then one spotlight per row (Gemma 3/4, GPT-OSS, Llama 4, Mistral 7B).
- **7.3** (cache curves): whole figure, then a spotlight on the right-hand ends of the curves (17.2, 8.6 and 3.3 GB).
- **7.4** (sink heatmaps): whole figure, a spotlight on full causal, a camera zoom on the evicted-window panel, and in Fix 1 a spotlight on StreamingLLM.
- **7.5** (learned sink): a spotlight on the share curve, then on the output-size curve.

## Animations (all 3 required)

1. **Window sweep** (`anim_window_sweep`, 7.1): a reading row moves down three 16×16 grids drawn from `causal_mask`, `sliding_window_mask(16, 4)` and `chunked_mask(16, 4)`. Under each grid, a live label shows which tokens are read and the cache size (taken from the mask row sums).
2. **Reach through layers** (`anim_reach`, 7.2): 24 tokens, window 4, a Gemma-style recipe of 5 windowed layers and 1 full layer. The set of tokens that can reach the last token is computed by multiplying the mask matrices together. The counts are 4, 7, 10, 13, 16, then all 24. If every layer were windowed, only 19 of the 24 would reach it.
3. **Sink soaking** (`anim_sink`, 7.4): the sink logit slides from −4 to +6. The bars show the last token's attention weights and the sink's share from `attention_with_learned_sink`, using the chapter's own q, k and v (seed 5). A second bar chart shows the head's 8-number output fading to about 0.

Two extra static slides are drawn in the module: a "parking spot" bar chart (softmax of one score of 4 among ten tokens gives 86% and 1.6%) and the episode's tables.

## Where the numbers come from

Every number that is spoken or drawn is either computed in the module or quoted from the chapter text.

- **Computed in the module:**
  - Masks come from `llm_arch.attention` and `llm_arch.common`.
  - Sink values come from `llm_arch.sinks`. The heads for Figures 7.4 and 7.5 and the gate example are rebuilt with the chapter's own seeds and inputs.
  - Cache sizes and conversations that fit come from `llm_arch.budgets`, using the same formulas as Figure 7.3. With every layer full, 3 conversations fit; with the GPT-OSS-style recipe, 7; with the Gemma-style recipe, 19.
- **Quoted from the chapter text:** model names, window and chunk sizes, the 7:1 perplexity claim, Mistral Large 4 and GLM, Qwen's 46.7% → 4.8%, and Qwen 3.5 and Kimi K3.

## Pronunciation entries (`Episode.speech`)

StreamingLLM → "streaming L L M"; GPT-OSS → "G P T O S S"; MiMo → "mee-mo"; Qwen → "chwen"; KV → "K V"; GQA → "G Q A"; MLA → "M L A"; GLM → "G L M"; SWE-bench → "swee bench"; NeurIPS → "nur-ips"; V2.6 → "V two point six"; GPT-2 → "G P T two"; K3 → "K three"; DeltaNet → "delta net".

## Decisions taken without a human

- **Title card text.** The card shows "Sliding windows, chunks and sinks". The full title is two lines at the card's 48 pt size, and the second line ran into the subtitle, which sits at a fixed position. The header bar and the episode label still use the full title.
- **Subtitle.** I wrote my own: "Read only what is nearby, and keep a safe place to park spare attention". I did not reuse the chapter's "Video 52:11…" subtitle (FR-012).
- **"Last time" bridge.** It is beat 6, about 72 words, and recaps:
  - Episode 0: softmax shares add up to 1.
  - Episode 2: Sam's 17 GB KV cache per conversation.
  - Episodes 5 and 6: GQA and MLA store less per token.
- **Hedges.** Where the guide hedges, the narration names the source instead of stating the claim flatly: "According to Gemma 3's report…", "The StreamingLLM paper reported…", "In Qwen's paper…". The cache chart is called "an illustration", as the guide does.
- **The reach animation is a toy.** It uses a window of 4, which keeps it readable; the narration presents it as a toy example. The general rule, "up to about L times w positions", is the chapter's own wording.
- **Sink animation labels.** The share and size labels describe the same last token that the bars show. The Figure 7.5 beat uses the figure's averages over six queries (27%, 70% and 99% at logits 0, 2 and 6; output size 1.21 → 0.01), and says so in the narration.

## Issues for maintainers (shared code, not edited)

1. **`V.card_episode` has room for a one-line title only.** The subtitle is drawn at a fixed y = 3.45 in, so any title that wraps runs into it. Suggested fix: place the subtitle below the y value that `s.rich` returns for the title, or shrink the title font to fit. I worked around it with `CARD_TITLE`.
2. **Audio could end slightly after the video.** The first full render had audio 0.103 s longer than video (878.336 s against 878.233 s), just outside the 0.1 s target (SC-002). The cause is the shared encode step: `-shortest` combined with AAC frame padding. Episode 0 happened to land at −0.014 s.
   - **What I did:** I fixed it only in my own output, with one extra command. It re-encodes just the audio, cut to the video's length (`-t 878.233`, AAC 160k). It copies the video and subtitle streams, keeps the chapters and metadata, and writes back to `video/out/episode_07.mp4`.
   - **Result:** audio and video now match to within 1 ms.
   - **Leftover file:** the intermediate copy is `video/build/ep07/episode_07_trim.mp4`.
   - **Suggested shared fix:** trim the WAV to the frame-aligned video length before muxing.
3. **No mid-beat or partial-row spotlight shapes.** Spotlights are only rectangles, so Figure 7.2's long empty band (between the rows and the legend) stays empty on screen. This is cosmetic only.

## Verification performed

- I rendered the stills, built 9 contact sheets and opened every one. I fixed four problems: the title overlapping the subtitle on the card, the "24 of 24" label cut off in the reach animation, the bullet text being too small, and a header wrapping badly in the conversations table. Then I re-rendered and re-checked.
- I rendered the animations at p = 0.4, 0.5 and 0.35 and checked those frames as images.
- After the full render I ran ffprobe. It shows 6 chapters, a subtitle stream (eng), and video and audio within 0.001 s after the fix.
- I grabbed four frames from the MP4 with ffmpeg (2:57 window sweep, 4:44 reach, 9:26 zoom on the evicted-window panel, 11:59 sink soaking) and viewed them. Content, captions (at most 2 lines) and spotlights are correct.
- Source check: the module never mentions "video", the source author, or timestamps.

## Review notes (timestamps for a human reviewer)

- **02:46** Window sweep animation: check that the reading row and the cache counts are easy to follow at speed.
- **04:31** Reach through layers animation: check the pacing of the layer-by-layer counts against the narration ("4, then 7, then 10").
- **09:24** Camera zoom on the evicted-window heatmap: check the narration ("21, 30, 26 and 22 percent") against what is on screen.
- **11:16** Pronunciation of "GPT-OSS" and "MiMo V2.6 Pro"; **11:48** sink-soaking animation.
- **12:43** Pronunciation of "Qwen" ("chwen") and "NeurIPS" ("nur-ips").
