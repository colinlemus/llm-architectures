# Report: Episode 06 · Compressing keys and values: MLA

**Status**: Implemented (the agent's own checks passed; this is not maintainer approval)
**Module**: `video/episodes/ep06_mla.py`
**Outputs**: `video/out/episode_06.mp4`, `video/out/episode_06.srt`

## Results

| Item | Value |
|---|---|
| Duration | 12:02 (722.3 s); target 9 to 14 min |
| Audio vs video | 721.749 s vs 721.700 s (0.049 s apart, limit 0.1 s) |
| Beats | 41 |
| Narration words | 1,690 (WORDS = 1350 to 2000) |
| Chapters | 6: Introduction, 6.1, 6.2, 6.3, 6.4, Recap (4 sections + Introduction + Recap) |
| Streams | h264 video, aac audio, mov_text subtitles; sidecar `.srt` written |
| "Last time" bridge | 0:52 to 1:20 (about 28 s, about 70 words): GQA from Episode 5 (Sam's 128 KiB/token, 3 chats) and RoPE from Episode 3 |
| Tests | `python -m pytest tests/test_16_video_episodes.py -q` with VIDEO_EPISODES=06: 4 passed |

## Figures shown (all 3)

- **6.1** (MLA overview): full view, then spotlights on the latent, the rope key, the per-head K/V, and the score. It comes back in 6.3 with a spotlight on k_rope and q_rope for decoupled RoPE.
- **6.2** (two ways to compute the scores): the camera is zoomed on the left half (naive row, then absorbed row), then on the right-hand cost labels. The figure is about 4.7:1, so its text is too small at full width.
- **6.3** (cache bars): one spotlight on each panel.

## Animations (all 3 required, no extras)

1. `anim_compress` (6.1, starts 3:04): the token vector squeezes into the green latent (512) and the rope key (64) inside a dashed CACHED frame (512 + 64 = 576). Per-head K/V columns unfold (128 numbers each), then fade with the label "never stored".
2. `anim_regroup` (6.2, starts 5:42): q·(c·W_uk)ᵀ versus (q·W_ukᵀ)·c over 8 cached latents. Each side has a live multiply counter for one head: +65,664 per past token when rebuilding, versus 65,536 once plus 512 per token. The ratio, about 128×, is computed.
3. `anim_cache_bars` (6.4, starts 8:52): bars of numbers per token per layer (2,048 vs 576) turn into KiB per token for the whole model (128 vs 69). A third bar, Sam's 32-layer model with MLA (36 KiB), appears at the end. The change is timed to the sentence "Now multiply by the layers".

## Numbers and where they come from

Every number comes from `llm_arch.mla` / `llm_arch.budgets`; none are typed in by hand. The exceptions are values quoted from the chapter text: 512, 64, DeepSeek V3's 61 layers, and the head size 128 used in Figure 6.2's cost labels.

- `mla_values_per_token_per_layer(512, 64)` = 576; `gqa_values_per_token_per_layer(8, 128)` = 2,048
- `kv_cache_bytes_per_token(32, 8, 128)` = 128 KiB; DeepSeek V3: 61 × 576 × 2 B = 68.6 → "about 69 KiB"
- Sam's MLA model: 32 × 576 × 2 B = 36 KiB, `conversations_that_fit` → **13** (GQA → 3); 4.8 GB vs 17.2 GB per 131,072-token chat
- Toy model (`init_mla()`, the chapter's inputs): one score computed both ways = 0.0431 / 0.0431. The largest naive vs absorbed difference is 3.6e-15, narrated as "about ten to the minus fifteen". With RoPE on the rebuilt keys, the true score is −4.98 and the folded score is −4.33.

## Pronunciation entries (`Episode.speech`)

MLA → "M L A", GQA → "G Q A", MQA → "M Q A", MHA → "M H A", DeepSeek → "Deep Seek", V3/V2 → "V three/two",
K2/K3 → "K two/three", GLM → "G L M", W_uk → "the up-key matrix" (a safeguard only; narration says "up-key matrix" in words), Kimi → "Kee-mee", GPU → "G P U".
The narration writes matrix names in words ("up-key matrix", "R s") and never uses symbols.

## Decisions made without a human

- **Guide inconsistency (please fix in `scripts/guide/ch_attention.py`)**: the 6.4 bullet says an MLA version of Sam's model needs **18 KiB** per token. The code there is `kv_cache_bytes_per_token(32, 1, 1) / 4 * 576`, which is 32 × 576 × **1** byte, even though its own comment says "32 layers x 576 values x 2 bytes". `tests/test_06_mla.py::test_mla_on_sams_model_fits_13_conversations` uses 32 × 576 × BF16 = **36 KiB**, and that is the value that gives 13 conversations (18 KiB would give 26). The episode narrates and shows **36 KiB**, computed with the test's formula, so it agrees with the 13 chats. The guide bullet should say 36 KiB.
- I used the chapter's own small model to give the absorption trick a worked example with real numbers, as Constitution II asks. The RoPE counter-example follows `test_rope_on_the_rebuilt_keys_breaks_absorption`.
- The work counter in the regroup animation counts multiplies for one head on the key path only, using the 512 × 128 sizes from Figure 6.2. The narration says "about 128 times less for every past token" and makes no claim about the whole model.
- Quality claim is hedged: "does not seem to cost quality … DeepSeek reports … their published claim" (FR-012 / Constitution I).
- The title-card subtitle is my own ("Keep every head's own keys and values, but store them squeezed"). The source video and its timestamps are not mentioned anywhere (I grepped for "video", the author's name and timestamps).

## Issues for maintainers (shared code, not edited)

1. **`tutor/core.py::split_caption` can leave one word alone on a line.** It only balances lines when a sentence needs more than one card. A 43 to 47 character sentence becomes a single card whose second line holds one word ("…back on Sam's / GPU."). The first render had 9 such captions. I reworded those sentences in my module and checked every sentence with `split_caption` (0 left). A fix would be to balance two-line single cards too, for example by trying narrower widths when the last line has one word. Other episodes probably have the same problem.
2. The guide's 18 KiB vs 36 KiB mismatch, described above.
3. Pyright in the editor reports `Import "guide" could not be resolved` for episode modules. This is only a path setting; the tests and renders import fine.

## Review notes (timestamps for a human reviewer)

- **3:04**: compress-and-expand animation. Check that the squeeze, then the per-head unfold, reads clearly against the narration.
- **5:18**: toy-model check. Listen to how the voice reads "0.0431" twice.
- **5:42**: regroup animation with the work counters, the hardest mechanism in the episode.
- **7:22 to 8:05**: RoPE wrinkle. Listen to "R s" and "minus 4.98 / minus 4.33".
- **10:37**: "Kimi K2 and K3, GLM 5". Check the custom pronunciations "Kee-mee", "K two", "G L M".
