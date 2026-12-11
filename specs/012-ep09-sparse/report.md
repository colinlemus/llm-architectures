# Report: Episode 09 · Sparse attention: DSA, block sparse, DeepSeek V4

**Module**: `video/episodes/ep09_sparse.py` · **Output**: `video/out/episode_09.mp4` (+ `.srt`) · **Date**: 2026-12-10

## Result

| Item | Value |
|---|---|
| Duration | 13:45 (825.1 s): inside the 9 to 14 minute target, near the top |
| Audio vs video | 824.58 s vs 824.50 s (difference 0.08 s, under 0.1 s) |
| Streams | H.264 1920×1080 at 30 fps, AAC, mov_text subtitles (eng), chapters |
| Beats | 51 |
| Narration words | 1,945 (WORDS = 1350 to 2000) |
| Chapters | Introduction 0:00 · 9.1 DSA 1:18 · 9.2 Block sparse 6:53 · 9.3 DeepSeek V4 9:07 · Recap 12:57 |
| Tests | `python -m pytest tests/test_16_video_episodes.py -q` (VIDEO_EPISODES=09): 4 passed |
| Render | `python video/make_episode.py 09`: exit 0, 373 s, render slot 2 |

## Figures shown (all 4)

- **9.1** (DSA on 16 tokens): the camera zooms onto each panel in turn (the full-width figure made the panels too small), then returns to the full figure with a spotlight on row 12 across all three panels.
- **9.2** (tokens read vs context): full view, followed by the cost animation.
- **9.3** (scattered vs block reads): spotlight on the top row, then the bottom row.
- **9.4** (DeepSeek V4-style read): full view, then a zoom on the right half with spotlights on the summary that overlaps the window, then on the tally box.

## Animations (4: the 3 required plus 1 extra)

1. `anim_indexer` (required): row 12 of Figure 9.1's data. Indexer scores grow bar by bar (token 4 scores 4.06, token 10 scores exactly 0), the top 4 (tokens 0, 1, 4, 5) light up, then the softmax weights (0.22, 0.35, 0.10, 0.33) grow beneath them.
2. `anim_cost` (required): context grows to `budgets.LONG_CONTEXT` (131,072) with a zooming-out axis. The lines match up to 2,048, then DSA goes flat; a counter shows the ratio (64× at full context).
3. `anim_gather` (required): Figure 9.3's two read masks fetched run by run. The scattered picks take 5 contiguous runs ("trips"); the blocks take 2. Both read 8 tokens.
4. `anim_v4` (extra): Figure 9.4 built up step by step: 40 tokens compress into 10 summaries, the summaries are scored, the top 3 (s3, s6, s9) light up, the 8-token window is added, then the tally (reads 11 entries, stores 18, versus 40).

## Numbers: where they come from

All computed in the module with the chapter's own seeds and sizes (`rng(12)`, `rng(3)`, `rng(21)`) through
`lightning_indexer`, `topk_select_mask`, `sparse_attention`, `block_select_mask`, `compress_kv` and
`compressed_sparse_attention` (the last gives cache entries = 18 and reads = 11). Run lengths, picks, zero
scores, the attention's favourite and so on are all derived, never typed. Quoted from the chapter text: k = 2,048,
blocks of 128, "15× faster than M2 at a million tokens", 1,024 entries, 128-token window and heavy ratio, 27 % and
10 %, and the GLM 5 / Kimi K3.1 / Mistral Large 4 / LongCat 2.5 adoption list. Reported results are hedged
("reports", "according to the published results", "as reported").

## Pronunciation entries (`Episode.speech`)

DSA → "D S A", MiniMax → "mini max", top-k → "top K", KV → "K V", MQA → "M Q A", MLP → "M L P",
V3.2 → "V three point two", V4 → "V four", M3/M2 → "M three"/"M two", GLM → "G L M", K3.1 → "K three point one",
ReLU → "ray loo", LongCat → "long cat", GPU(s) → "G P U(s)", DeepSeek → "Deep Seek".
Narration writes 2,048 and 1,024 out in words, matching Episode 0's style.

## Decisions made without a human

- **Card title**: "Sparse attention" on the title card, with "DSA, block sparse and DeepSeek V4: keep every token, read only the few that matter" as the subtitle. The full title would wrap into the subtitle line (the same issue Episode 7 recorded). The header bar still shows the full title.
- **Section titles** drop the chapter's parentheticals ("(V3.2, late 2025)", "(M3)", "(April 2026)") to keep the header bar short. The narration and section cards still say them.
- **Row 12, not row 15**, for the indexer animation: row 15's scores have near ties at two decimals (0.47, 0.47, 0.47), which would look arbitrary on screen. Row 12 has clear winners.
- **Bridge** (62 words) recaps episodes 0 and 2 (decode reads the whole KV cache), 5 (one shared KV head), and 7 and 8 (windows and fixed memory throw information away).
- **Overlap beat**: in Figure 9.4, the chosen summary s9 covers tokens 36 to 39, which are also in the window. The narration points this out so the count "3 + 8 = 11" isn't confusing. The beat is generated only if the computed `OVERLAP` is true.
- **"Trips to memory"** is presented as a picture ("picture each contiguous run as one trip"), not a hardware claim.
- **Comparison table** (full / DSA / block sparse / V4: what the cache stores, what each token reads, how it picks) added before the recap. It uses only chapter facts.

## Issues for maintainers (shared code, not edited)

- `scripts/guide/ch_memory.py` Figure 9.4: the tally text "reads: 3 summaries + 8 tokens = 11 entries" overruns its rounded box on the left and right. This is visible in the PDF figure and in the zoomed video beat. Cosmetic.
- `tutor.episode.Anim.__init__` type-hints `dur` as `str`, but floats are used (Episode 0 does this too); Pyright flags it.
- Animation progress is linear across the whole beat, so in `anim_v4` the visual reaches "② score" a few seconds before the narration finishes the "compress" sentence. Acceptable, but a per-beat sync hook would help.
- The duration is 13:45, close to the 14-minute ceiling. If the course needs margin, the comparison-table beat (about 35 words) and the "Two details" beat are the easiest cuts.

## Review notes (timestamps to watch)

1. **2:16**: "ReLU" spoken as "ray loo". Check it sounds natural.
2. **3:23**: the indexer animation (skim → select → attend), the hardest mechanism. Check the bars, the picks and the weights against the narration.
3. **5:33**: the cost-curve animation with its zooming axis. Check that the split at 2,048 is visible before the zoom-out.
4. **6:13**: "GLM 5", "Kimi K3.1", "LongCat 2.5" pronunciations.
5. **11:02**: the DeepSeek V4 animation and the following overlap beat (s9 vs the window). This is the subtlest count in the episode.
