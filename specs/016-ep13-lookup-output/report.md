# Report: Episode 13 · New lookup and new output: Engram, MTP, diffusion

**Status**: Implemented (the agent's own checks passed; this is not maintainer approval)
**Module**: `video/episodes/ep13_lookup_output.py`
**Output**: `video/out/episode_13.mp4`, `video/out/episode_13.srt`

## Numbers

| Item | Value |
|---|---|
| Duration | 14:45 (885.3 s); video 884.77 s, audio 884.82 s (difference 0.054 s) |
| Beats | 54 |
| Narration words | 2,123 (WORDS range 1500–2150) |
| Chapters | 5: Introduction, 13.1, 13.2, 13.3, Recap |
| Streams | h264 1920×1080, AAC, mov_text subtitles (+ chapter data track); sidecar `.srt` written |
| Figures shown | 13.1 (5 beats, 2 camera zooms + 3 spotlights), 13.2 (3 beats: 2 spotlights + 1 zoom), 13.3 (2 beats), 13.4 (4 beats) |
| Tests | `python -m pytest tests/test_16_video_episodes.py -q` with `VIDEO_EPISODES=13`: 4 passed |

## Animations (all three required ones, real code runs)

1. `anim_phrase_book`: phrase-book lookup. A sliding window over the chapter's 10 tokens; each 2-gram and 3-gram is
   hashed with `ngram_hash` (4,096-row tables, seeds 2 and 3 exactly as Figure 13.1) to a row that lights up on a
   table strip. Repeated rows flash gold ("same row again!"). Counters end at 17 reads / 14 distinct rows, checked
   against `EngramMemory.lookup`.
2. `anim_draft_verify`: draft and verify. A traced run of the real `speculative_decode` (every draft and target call
   recorded, then regrouped per pass and checked with `verify_drafts`). Drafts are ticked green until the first red
   cross, the main model's bonus or fix token appears, and the per-pass and running totals are tallied: 16 tokens in
   5 passes (4, 2, 4, 2, 4), identical to `greedy_decode`.
3. `anim_diffusion`: diffusion canvas. The real `masked_diffusion_decode` run of Figure 13.4 (32 slots, 8 passes, the
   chapter's `_oracle` predictor). Confidence bars come from calling the predictor on each history canvas; the 4 surest
   slots are outlined in gold and revealed each pass.

The phrase-book and draft-verify animations use a piecewise-linear time warp (`_warp`) so their stages line up with
the narration. I checked this with ffmpeg frame grabs at the narrated moments.

## Pronunciation entries (`Episode.speech`)

Engram → "en gram", MTP → "M T P", 2-gram / 3-gram / n-gram → "two gram" / "three gram" / "N gram",
DeepSeek → "Deep Seek", StepFun → "Step Fun", V3 → "V three", V4.1 → "V four point one", H100 → "H one hundred",
KV → "K V", GPT-2 → "G P T two". Other numbers are digits read by Kokoro (for example "row 1917" may be read the
way a year is read, "nineteen seventeen", which is acceptable).

## Decisions made without a human

- **Figure 13.2 never shows a wrong draft.** In the chapter's run, the draft is wrong when `len(ctx) % 4 == 0`. With 3
  drafts per pass, that position always falls on the main model's own bonus slot, so every one of the 6 passes accepts
  all 3 drafts and adds a bonus token. The figure legend still mentions "hatched = main model's correction", and no
  hatching appears (the hatch is also invisible at render size). The narration says this honestly (a computed
  `G_ALL_BONUS` flag picks the wording): the lighter square is the bonus token and every pass writes four. For the
  required "ticks green until the first red" animation I used a second real `speculative_decode` run with a draft that
  is wrong at every 6th position (16 tokens), so red crosses and fixes really happen.
- **Title card**: the full episode title wraps to two lines at 48 pt and overlapped the subtitle (the subtitle sits at
  a fixed y in `card_episode`). The card shows "New lookup and new output" with the rest in the subtitle. The header
  and chapter label still use the full title.
- **Bridge** (about 75 words) recaps Episode 12 (residual stream), Episode 10 (MoE made compute conditional) and
  Episode 0 (decode is memory-bound).
- The "where each idea sits" table before the recap is an extra summary beat. It uses only computed or quoted numbers.
- Source attribution (FR-012): no mention of the source video, its author or timestamps; claims are hedged ("as
  reported", "Google reports").
- The 4 test callouts list every test the chapter names. For diffusion, "256 tokens in 16 passes" is computed with
  `masked_diffusion_decode` too.

## Notes for maintainers (shared code, not edited)

1. `scripts/guide/ch_frontier.py` Figure 13.2: the draft never errs (see above). To match the figure's legend and
   caption, use a draft whose error period does not line up with `n_drafts + 1` (for example every 6th position), or
   reword the legend. Hatching on tinted squares with white edges is invisible at video size.
2. `video/tutor/visuals.py::card_episode`: the subtitle is drawn at a fixed y = 3.45 in, so any title that wraps to two
   lines overlaps it. It could place the subtitle below the value `s.rich` returns.
3. `video/tutor/episode.py::Anim`: `dur` is annotated `str` but seconds (float) are accepted and used (Pyright warns).
4. The episode imports the private `_oracle` and `MASK` from `guide.ch_frontier` (read-only) to reproduce Figure 13.4
   exactly. A rename there would break this episode.
5. At 14:45 the episode is close to the 15-minute upper bound. Narration is at 2,123 of 2,150 words, so any additions
   need cuts elsewhere.

## Review notes (timestamps for a human reviewer)

- **00:00–01:19**: intro and bridge: check how "Engram", "MTP" and "DeepSeek" sound.
- **03:17**: phrase-book animation (sliding window, hash rows lighting up, "same row again" at the second Wales).
- **07:51**: draft-and-verify animation (green ticks, red cross, fix and bonus tokens, running total).
- **08:55**: Figure 13.2 zoom, where the narration explains that the guide's run has only bonus tokens (the
  figure-versus-legend discrepancy).
- **12:06**: diffusion canvas animation (confidence bars, gold top-4, reveal per pass).
