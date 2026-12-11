# Report: Episode 1, The GPT-2 block, step by step

**Module**: `video/episodes/ep01_gpt2_block.py`  
**Output**: `video/out/episode_01.mp4`  
**Status**: Implemented

## Final numbers

| Item | Value |
|---|---|
| Duration | 15:46.9 (video 946.900 s, audio 946.901 s; required 12 to 16 min, streams within 0.1 s) |
| Format | 1920×1080, 30 fps, H.264 + AAC, mov_text subtitle stream, 10 chapters (Introduction, 1.1 to 1.8, Recap) |
| Beats | 64 |
| Narration words | 2154 (allowed range 1800 to 2300) |
| Sections | 8 chapter sections + Recap (chapters in the MP4: Introduction + 8 + Recap = 10) |
| Figures shown | all 9 (Figures 1.1 to 1.9), every one through `FigureView`, most with several camera or spotlight beats |
| Animations | 5 animation functions over 8 `Anim` beats (see below) |
| Tests | `python -m pytest tests/test_16_video_episodes.py -q` passes (4 tests) |

### Animations

1. **Attention, step by step** (required), 4 beats on the chapter's 5-token example (Figures 1.3 and 1.4):
   - Scores fill cell by cell, with one worked entry: t5·t1 = 0.88, divided by √3, gives 0.51.
   - The causal mask sweeps the upper triangle ("x of 10 future entries hidden").
   - Each row is softmaxed into a bar chart.
   - Output rows are built as weighted sums of the V rows.
2. **Residual stream** (required): the last token's 8 numbers travel down a highway with stations at embed, Attn 1, MLP 1, Attn 2, MLP 2 and head. Each half-block's edit is shown as gold bars. The real TinyGPT2 states are computed and asserted against `M.forward`.
3. **KV cache** (required): TinyGPT2 generates 4 tokens. One panel recomputes without a cache (34 rows); the other appends one K/V row per step (4 rows). The final cache size is 320 numbers.
4. **Parameter counter** (required): counts up to 124,439,808, with a stacked bar showing the token embedding at 31% and the 12 layers at 68%.
5. **LayerNorm** (extra): the last token's raw stream goes to subtract mean, then divide by std, on real numbers.

### Pronunciation entries (`Episode.speech`)

| Written | Spoken |
|---|---|
| TinyGPT2 | tiny G P T two |
| GPT-2 | G P T two |
| Llama 3.1 8B | llama three point one, eight B |
| KV | K V |
| MLP / MLPs | M L P / M L Ps |
| LayerNorms | layer norms |
| ReLU | ray-loo |
| NumPy | num pie |
| t1 … t9 (token labels) | T 1 … T 9 |
| comma numbers (e.g. 124,439,808) | spelled out in words (via `spell`) |
| decimals (e.g. 0.51, 38.6) | "zero point five one", integer part spelled, digits read one by one |

The shared SPEECH table already covers LayerNorm, GELU, RMSNorm and RoPE.

## Decisions made without a human

- **Attention example data.** The attention animation uses the chapter's own 5-token example (width 4, one head of width 3) that Figures 1.3 and 1.4 draw. It does not use TinyGPT2's internal heads. That way every number in the animation matches the figures shown right after it. The data is read from the figure closures (`_free`), not copied.
- **Figure 1.3's V panel is hidden by the camera.** Because of a guide bug (below), that panel renders as one cell reading "50257". The camera `(0, 0, 0.775, 0.88)` shows only x, Q and K. The narration says "A third matrix gives the values". The attention animation recomputes V = x·W_v from the same closure's W_v and asserts `A @ V == O` against Figure 1.4's output.
- **Figure 1.2's "repeated word" caption.** The chapter says the two "the" rows are the same token. Their ids are 17 ("The") and 2 ("the"), so they are different tokens. The narration avoids the claim: "Each place gets its own position row, so even a repeated word gets a different sum."
- **"Last time" bridge.** This is a 59-word recap callout naming Episode 0. It covers the three ideas this episode needs: embedding lookup, dot products and matrix multiply, and softmax.
- **Length.** The first full render ran 16:48, above the 16-minute limit (SC-002). Two changes brought it down:
  - Section 1.8 now narrates rounded part counts (e.g. "about 38.6 million"). The table on screen and the counter animation keep every exact number, and the exact total is still spoken once.
  - About 90 words were trimmed from the intro and from Sections 1.1, 1.2, 1.3, 1.4 and 1.5.
- **Attention weights show 0, not −∞, once softmaxed.** A frame grab from the second render showed the A matrix in steps 3 and 4 still displaying "−∞" in masked cells. After softmax those cells are weights of exactly 0, so the animation now shows "0" for every softmaxed row and keeps "−∞" only for rows not yet softmaxed. The episode was re-rendered and the fix was checked in the final MP4.
- **Trailing 0.13 s trimmed from the final MP4.** The shared encoder (`tutor/episode.py`) muxes with `-shortest`, and the subtitle stream ends at the last caption (947.05 s), about 0.5 s before the narration WAV ends (947.55 s). Because of that cut, this episode's video stopped at 946.900 s and its audio at 947.029 s, 0.129 s apart, which is over the 0.1 s limit. The gap is the same on every re-render. Episodes 0 and 2 happened to land within 0.02 s. The fix was a stream-copy remux with ffmpeg: `-map 0:v -map 0:a -map 0:s -map_metadata 0 -map_chapters 0 -c copy -t 946.9`, written to `video/build/ep01/episode_01_trim.mp4` and copied back to `video/out/episode_01.mp4`. Nothing was re-encoded. Only trailing silence after "See you there" was removed, and all 10 chapters were kept. **Re-running `make_episode.py 01` brings the 0.129 s gap back** until the shared fix below is made.
- **Outro.** The outro card names Episode 2, "The three budgets".
- **"Chapters 4-9" → "Episodes 4 to 9".** The warning callout text in Section 1.7 was changed to match the course's episode numbering.

## Issues a maintainer should fix in shared code

1. **`scripts/guide/ch_basics.py::gpt_block`, Figure 1.3 shows the wrong V.** `fig_qkv` closes over `V`, but later in the same function `d, V, Lr, ctx = 768, 50257, 12, 1024` rebinds `V`. The recorder draws figures lazily, so the V panel renders the integer 50257 as a 1×1 matrix. The fix is to rename one of the two (for example `vocab` for the GPT-2 small constant). This affects the guide and every consumer of the figure.
2. **Same file, Figure 1.2 caption.** It says the two "the" rows are the same token, but the ids are 17 ("The") and 2 ("the"). Either lowercase the sentence or change the caption.
3. **Same file, Figure 1.7.** The "+ edit" labels overlap the "Norm" boxes (visible in beats 40 and 44). This is cosmetic.
4. **`tutor.episode` speech rules.** This episode's speech list uses callable replacements (`re.sub` with a function), to spell comma numbers and read decimals. That works today because `to_speech` passes rules straight to `re.sub`. If that helper changes, keep callables supported or move the number speller into the shared SPEECH table, where other episodes would benefit too.

5. **`video/tutor/episode.py` mux, `-shortest` can leave audio and video more than 0.1 s apart.** The subtitle stream ends at the last caption's end time, which is before the audio's trailing pad, and `-shortest` then cuts the streams at slightly different points. Possible fixes:
   - Pass `-t <total>` instead of `-shortest`.
   - Or extend the last SRT cue to the episode's total length.

   Then the episode's ffmpeg trim (above) is no longer needed.

## Review notes

Timestamps in the final `video/out/episode_01.mp4`:

1. **04:49 to 06:15: the four attention animations.** Check that the worked score (t5·t1 = 0.88, ÷√3 = 0.51) lands while it is spoken. The mask sweep starts at 05:14, softmax at 05:29 (masked cells should now read 0 once a row is softmaxed), and the value mixing at 05:45.
2. **09:53: residual-stream animation.** The gold edit bars and stream length should match the narrated 0.08 to 0.23 against 0.45.
3. **12:25: KV-cache animation.** The counters should read 34 rows (without a cache) vs 4 (with one), ending on "cache now … = 320".
4. **14:36 to 14:51: parameter counter, plus pronunciation of the long spelled-out total.** Listen to "one hundred and twenty four million, four hundred and thirty nine thousand, eight hundred and eight" and check the counter lands on 124,439,808 as it is said.
5. **01:45: first "llama three point one, eight B".** Check this pronunciation rule sounds natural. It recurs at 08:00 and 09:21.
