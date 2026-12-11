**Status**: done

# Full-course assembly report

Output: `video/out/LLM_Architectures_Full_Course.mp4` (+ `.srt`): **3.58 h (12,875.4 s), 16 episodes, 103 chapters,
3,260 captions**. Joined with `python video/make_series.py` (concat, stream copy, no re-encode) on 2026-12-11, after
the maintainer approved the review sample (episode 05, see `review.md`).

| episode | title | minutes | starts at | chapters | spec status |
|---|---|---|---|---|---|
| intro | Start Here | 9.9 | 0:00:00 | 7 | Implemented |
| 00 | Episode 0 · Foundations | 11.0 | 0:09:51 | 7 | reference (002) |
| 01 | Episode 1 · The GPT-2 block, step by step | 15.8 | 0:20:50 | 10 | Implemented |
| 02 | Episode 2 · The three budgets | 13.8 | 0:36:37 | 7 | Implemented |
| 03 | Episode 3 · Better parts: positions, norms, MLP | 15.7 | 0:50:25 | 9 | Implemented |
| 04 | Episode 4 · Attention's two costs, and FlashAttention | 13.1 | 1:06:08 | 4 | Implemented |
| 05 | Episode 5 · Sharing keys and values: MHA, MQA, GQA | 10.3 | 1:19:13 | 4 | Implemented |
| 06 | Episode 6 · Compressing keys and values: MLA | 12.0 | 1:29:33 | 6 | Implemented |
| 07 | Episode 7 · Sliding windows, chunks and attention sinks | 14.6 | 1:41:36 | 6 | Implemented |
| 08 | Episode 8 · Fixed-size memory: linear attention, DeltaNet, Mamba, hybrids | 15.4 | 1:56:14 | 9 | Implemented |
| 09 | Episode 9 · Sparse attention: DSA, block sparse, DeepSeek V4 | 13.8 | 2:11:38 | 5 | Implemented |
| 10 | Episode 10 · Mixture of Experts | 11.7 | 2:25:24 | 5 | Implemented |
| 11 | Episode 11 · Better experts: fine-grained, shared, balanced, zero | 14.5 | 2:37:06 | 7 | Implemented |
| 12 | Episode 12 · Rewiring the residual stream | 13.7 | 2:51:35 | 6 | Implemented |
| 13 | Episode 13 · New lookup and new output: Engram, MTP, diffusion | 14.8 | 3:05:19 | 5 | Implemented |
| 14 | Episode 14 · The frontier, swap by swap | 14.5 | 3:20:04 | 6 | Implemented |

## Checks
- T001: `make_episode.py --list`: 16/16 rendered. T002: specs 003 to 017 Implemented, 15 reports, none Blocked.
- T003: `python -m pytest -q` passes (all episodes imported together). T003a: `review.md` has the approved sample.
- T005: duration 12,875.4 s = sum of the 16 episodes (diff 0.00 s); chapters 103 = sum of episode chapters; every
  episode starts on its own chapter named after it; 3,260 caption cues = sum of the episode SRTs.
- T006: a frame 5 s into every episode shows that episode's title card, in order (no source-video timestamps).
- All 16 episodes share one encoding (H.264 High 1080p30, AAC 24 kHz mono, mov_text), so the join is lossless.

## Issues
- Fixed during assembly: `make_series.py` printed episode start times with the hour rounded instead of
  truncated (e.g. "1:36.6" for 0:36.6). Only the console printout was wrong; chapter offsets were always correct.
