# Report: Episode 04 · Attention's two costs, and FlashAttention

**Module**: `video/episodes/ep04_attention_costs.py` · **Output**: `video/out/episode_04.mp4` + `.srt`

## Numbers

| Item | Value |
|---|---|
| Duration | 13:05 (785.52 s container; video 784.967 s, audio 784.981 s: difference 0.014 s) |
| Render | `python video/make_episode.py 04`: exit 0, 521 s including a wait for a render slot; 2,782 distinct frames |
| ffprobe | h264 1920×1080, aac, mov_text subtitle stream; 4 chapters: Introduction 0:00, 4.1 3:26, 4.2 5:25, Recap 12:19 |
| Frame checks | ffmpeg grabs at 2:50 (quadratic), 6:28 (tile sweep), 10:00 (tile 1), 10:25 (rescale): all correct and in sync with the narration |
| Beats | 39 |
| Narration words | 1,855 (WORDS range 1350–2000) |
| Sections / chapters | Introduction, 4.1, 4.2, Recap |
| Figures shown | 4.1 (6 beats: root + 4 branch spotlights + FlashAttention box), 4.2 (4 beats: tile grid, then a camera on the stats column with 3 spotlights) |
| Custom animations | 5 `Anim` beats covering the 3 required animations (see below) |
| Tests | `python -m pytest tests/test_16_video_episodes.py -q` → 4 passed |

## Animations

1. **Quadratic growth** (`anim_quadratic`): T doubles from 4,096 to 131,072 (`LONG_CONTEXT >> k`). Each time, the previous
   square shrinks into the top-left quarter with a "4 ×" label, and a BF16 memory counter climbs against Sam's 80 GB bar,
   with a marker at the 16.1 GB model weights.
2. **Tile sweep** (`anim_tiles`): 96 tokens in 16 × 16 tiles, the same seed and call as the chapter. Tiles light up in
   `flash_attention`'s own loop order (query blocks outside, key blocks inside). The current tile's real masked scores show
   as a heatmap in the "on chip: fast SRAM" box, and the computed and skipped counters end at `flash_attention`'s stats
   (21 / 15). Module import raises if the sweep disagrees with those stats.
3. **Online softmax** (`make_online_anim`, three beats): the chapter's worked example (s and v parsed from the chapter's
   own code block) is played tile by tile: the max is found, then exp(s − m), ℓ and acc fill in; tile 2 raises m from 3 to
   4.5; the old row and sums are rescaled by exp(3 − 4.5) = 0.2231; tile 2's terms are added; and acc / ℓ = 0.7717 is shown
   next to the full softmax(s)·v. `build()` checks that the result equals `softmax(s) @ v`, `flash_attention` (d = 1) and
   the chapter table's bold final value.

## Where the numbers come from

- `budgets`: KV per token (128 KiB), full-context KV (17.2 GB), attention FLOPs per key (524,288) and at 131,072
  (68.7 GFLOPs), the ratio to weight matmuls (about 4.3 ×, `matmul_flops_per_token`), the T × T score count and its BF16
  bytes (34.4 GB), weight memory (16.1 GB), GPU size (80 GB).
- `flash_attention` + `scaled_dot_product_attention`: tiles computed/skipped (21/15), largest tile (256), full matrix
  (9,216), max error (4.4e-16, spoken as "4.4 times ten to the minus 16").
- Chapter blocks via `record(CHAPTER)`: the opening bullets, steps, equation (split into three lines), code listing,
  table (shown as is), and the test callout items.

## Pronunciation (`Episode.speech`)

FlashAttention / FlashAttention's → "flash attention", SRAM → "S RAM", HBM → "H B M", ℓ → "ell", KV → "K V",
MHA/MQA/GQA/MLA/DSA/KDA → spelled letters, DeltaNet → "Delta Net". The shared table already covers KiB, FLOPs, BF16, T × T.

## Decisions (no human available)

- **Bridge** names three earlier ideas: subtracting the max in softmax (Episode 0), query–key scoring and the KV cache
  (Episode 1), and Sam's two context-growing costs (Episode 2). About 73 words.
- **Branch → episode mapping** on Figure 4.1 follows the chapter's "(Ch N)" labels, with the chapter number used as the
  episode number (Ch 5 → Episode 5, …), which matches the spec folder names 008–012.
- **SRAM / HBM** names are used on screen and in narration (the spec's FR-008 lists them). The chapter itself only says
  "large but relatively slow main memory" and "tiny, very fast on-chip memory", so no SRAM size or bandwidth numbers are
  given.
- **Extra derived number**: the 68.7 GFLOPs at 131,072 and the "about 4 times the weight matmuls" comparison are not
  printed in the chapter. Both are computed from `budgets` and add a concrete worked example to the 4·L·H·hd·t formula
  (Constitution II).
- The **equation** is drawn as three stacked lines, split on the chapter's `\quad`, with a thin space added after
  `\max_j` for legibility. The maths is unchanged.

## Issues for maintainers (shared code / guide, not fixed here)

- **Figure 4.1** (`scripts/guide/ch_attention.py::fig_family`): the bottom label "FlashAttention (this chapter): same
  math, …" is wider than its dashed box and runs past both ends. The same overflow is in the PDF.
- **Figure 4.2** (`fig_tiles`): the "21 tiles computed · 15 skipped" label overlaps the bottom row of tiles.
- **`tutor/visuals.Slide.axes`**: axes share zorder 0 with figure-level patches drawn by `Slide.box`, so an axes placed on
  top of a box is hidden behind it. Worked around in the episode with `ax.set_zorder(5)`; a default higher zorder for
  `Slide.axes` (or a lower one for `Slide.box`) would avoid the trap.
- `tutor/core.split_sentences` only splits before a capital letter or digit, so a sentence starting with a lowercase
  symbol ("m is the largest…") is joined to the previous one in captions. This is harmless here, since captions are
  still split to 2 lines.

## Review notes

1. **2:35**: quadratic-growth animation. Check that the zoom-out per doubling reads as "four times the area" and that
   the memory counter and the 80 GB bar are legible.
2. **5:31**: GPU memory slide. Listen to "S RAM" and "H B M" (the `Episode.speech` spellings).
3. **6:12**: tile sweep. The current tile's heatmap, the skipped-tile message and the 21 / 15 counters.
4. **8:08 to 9:49**: online softmax steps. Listen to how the voice says "ell" (ℓ), "m prime" and "e to the power m minus
   m prime".
5. **9:49 to 11:05**: the three online-softmax animation beats (tile 1, the rescale by 0.2231, final 0.7717 = softmax).
   This is the hardest mechanism; check that the pacing lets the viewer follow each number.
