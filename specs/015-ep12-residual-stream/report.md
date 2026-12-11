# Report: Episode 12 · Rewiring the residual stream

**Module**: `video/episodes/ep12_residual_stream.py` · **Output**: `video/out/episode_12.mp4` + `episode_12.srt`
**Status**: Implemented (agent self-check: tests, contact sheets, ffprobe). This is not maintainer approval.

## Numbers

| Item | Value |
|---|---|
| Duration | 823.1 s (13 min 43 s), inside the 9 to 14 minute target |
| Audio / video | 823.125 s / 823.100 s, a 0.025 s gap (see Issue 1) |
| Beats | 53 |
| Narration words | 1,971 (WORDS = 1350 to 2000) |
| Chapters | 6: Introduction, 12.1, 12.2, 12.3, 12.4, Recap |
| Subtitle stream | mov_text, language eng; sidecar `.srt` written |
| Tests | `python -m pytest tests/test_16_video_episodes.py -q` with VIDEO_EPISODES=12: 4 passed |

## Figures shown (all 5, 13 FigureView beats)

- **12.1** (plain stream): left panel, then right panel, each with a spotlight.
- **12.2** (one hyper-connection layer): pre, then layer and post, then junction J, each with a spotlight.
- **12.3** (Sinkhorn-Knopp panels): the camera zooms on two panels at a time, because the full-width strip is too small to read at video size. The last beat also spotlights J.
- **12.4** (64 junctions): the whole figure, then a spotlight on the green mHC line.
- **12.5** (attention residual weights): three beats, one spotlight per panel.

## Animations (3 required + 1 extra)

1. `anim_stream`, the **growing stream** (required). The stream's length after each of 64 unit edits, with the √layer guide line, the newest edit's share, and stream-versus-edit bars. Data: `plain_residual_stream`.
2. `anim_sinkhorn`, **Sinkhorn-Knopp** (required). The chapter's real 4 × 4 junction steps through raw → exp → rows → columns, for 5 rounds, then the 500-round J. Row and column sums turn green once they reach 1. The worst row miss is shown after each round. Data: `sinkhorn_knopp(RAW, k)`.
3. `anim_race`, the **amplification race** (required). On a log scale, 64 unconstrained junctions reach 5,063×, while the same junctions after Sinkhorn end at 0.53×. Data: `propagate_through_junctions`.
4. `anim_attres` (extra). As layer 12's query aligns with layer 1's normalised output, the softmax shares go from 1/12 each to about 100% on layer 1, and the sum stays 1.00. Data: `attention_residual_input`. The query stays at zero for the first 45% of the beat, so the picture matches the narration about equal shares.

Mid-animation frames were pulled from the final MP4 with ffmpeg and checked by eye. They are in `video/build/ep12/midframes/`.

## Where the numbers come from (FR-005)

All values are recomputed inside the module with the chapter's own seeds (4, 7, 0, 9) and `llm_arch.residuals`:

- Stream: 7.1× longer, a late edit moves it by about 14%.
- Sinkhorn: doubly stochastic True, spectral norm 1.000; worst row miss after rounds 1 and 3 is 0.30 and 0.015; the column sums after the first row step run from 0.65 to 1.62.
- Junctions: 5,063× versus 0.53×; average stretch per junction 1.16 (mean spectral norm).
- 1.1^60 ≈ 304.
- Attention residuals: 100% on layer 1; the block version has 3 blocks.
- Hyper-connection write step: lanes go from 1 to 2 / 1 / 1.5 / 1 with post = [1, 0, 0.5, 0]. The extra `hyper_connection_layer` call is from the same module.

These are quoted from the chapter text, with neutral hedges ("reported", "according to the published figures"):

- DeepSeek's 27 B test: about 3000×.
- mHC costs about 7% more training time.
- Kimi K3 matched a baseline with 1.25× the compute, for under 2% slower inference.
- Sinkhorn runs 500 rounds in the code.

## Pronunciation entries (`Episode.speech`)

| Pattern | Spoken as |
|---|---|
| `mHC` | M H C |
| `Sinkhorn-Knopp` | sink horn nop |
| `Sinkhorn` | sink horn |
| `Kimi` | kimmy |
| `K3` | K three |
| `V4` | V four |
| `DeepSeek` | Deep Seek |
| `GPT-2` | G P T two |
| `MLP` | M L P |
| standalone `d` | D |
| `pre` | pree |
| `1.000` | one point zero zero zero |

`RMSNorm` uses the shared table.

## Decisions made without a human

- **Title.** "Rewiring the residual stream". The subtitle is written fresh and does not reuse the chapter subtitle's "Video …" part (FR-012). A grep of the module for "video", the author's name, "YouTube" and timestamps finds nothing.
- **Bridge.** It recaps Episode 1 (the residual stream), Episode 0 (softmax shares add to 1) and Episode 3 (RMSNorm), in about 65 words.
- **Spoken numbers.** Formatted from computed values (for example `7.1`, `5,063`). Kokoro reads them correctly in the sample checked.
- **Word budget.** The first draft was 1,998 words, right at the 2,000 limit. I trimmed lower-value phrases to 1,971 to leave room.
- **Order of work.** The beats and the animations were written in one pass, because both live in one module. Tasks were still ticked in order, after the tests passed.

## Issues for maintainers (shared code; not edited)

1. **Audio runs past video after `make_episode.py`.** Both renders of this episode came out with audio 823.253 s against video 823.100 s, a 0.153 s gap, which is over the 0.1 s SC-002 limit. The video is 20 frames shorter than the WAV (823.76 s), and `-shortest` in `tutor/episode.py` then trims the AAC loosely. Only trailing silence is affected: speech ends at about 822.8 s.
   - **Workaround (inside my own output files):** a lossless remux, `ffmpeg -i episode_12.mp4 -map 0:v -map 0:a -map 0:s -map_metadata 0 -map_chapters 0 -c copy -t 823.1`, written via `video/build/ep12/episode_12_trim.mp4` back to `video/out/episode_12.mp4`. Result: a 0.025 s gap, with chapters, subtitles and title intact.
   - **Note:** if `make_episode.py 12` is re-run, this step must be repeated.
   - **Suggested shared fix:** pass `-t <video duration>`, or trim the WAV to `frames / FPS`. Episode 0 shows a 0.014 s gap, so the problem is intermittent.
2. **Figure 12.2 label overflow (guide figure).** The text "layer f (attention or MLP)" is wider than its red box, so the arrows run through the text. This is the chapter's own draw code (`scripts/guide/ch_frontier.py`, `fig_hc`) and is visible in the PDF too.
3. **Leftover scratch file.** `video/build/ep12/numbers.py` is an inert one-line leftover. My first scratch script had that name, shadowed the stdlib `numbers` module and broke numpy, so I rewrote it as a docstring; the shell allowed here has no `rm`/`mv`. The real scratch scripts are in `video/build/ep12/scratch/`. All of `video/build/ep12/` is safe to delete.

## Review notes (timestamps to watch)

- **02:11**: Growing-stream animation (the first animation; check pacing against the narration).
- **03:20**: "Kimi's paper…" (check the "kimmy" pronunciation, and "K three" in the section card narration around 10:28).
- **07:28**: First "Sinkhorn-Knopp" ("sink horn nop"). Then **08:00**, the Sinkhorn animation, the hardest one: 13 stages; check that the narrated misses (0.30, 0.015) appear while they are being said.
- **09:07**: "spectral norm comes out at 1.000" (decimal pronunciation). Then **09:15**, the amplification race.
- **11:36**: Attention-residual animation (equal shares, then the pile-up on layer 1).
