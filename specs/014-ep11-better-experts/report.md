# Episode 11 report: Better experts: fine-grained, shared, balanced, zero

**Module**: `video/episodes/ep11_better_experts.py`
**Output**: `video/out/episode_11.mp4` and `video/out/episode_11.srt`
**Status**: Implemented. The agent's own checks passed. This is not a human approval.

## Numbers

| Item | Value |
|---|---|
| Duration | 14.5 min (869.3 s container; video 868.700 s, audio 868.736 s, a difference of 0.036 s) |
| Beats | 54 |
| Words | about 2,001 (target 1,500 to 2,150) |
| Sections | 11.1 to 11.5, plus Introduction and Recap, giving 7 chapters in the mp4 |
| Figures shown | 11.1, 11.2, 11.3, 11.4, 11.5, 11.6 (all of the chapter's figures) |
| Animations | 3 |

Chapter times in the mp4: Introduction 0:00, 11.1 1:21, 11.2 4:11, 11.3 6:18, 11.4 10:15, 11.5 12:13, Recap 13:49.

## Animations

1. **Combinations ladder** (`anim_combos`, section 11.1). The experts are cut into finer pieces at the same compute (8 pick 2, then 16 pick 4, 32 pick 8, 64 pick 16). Each rung shows the shaded share of the grid and the number of possible teams, counting up to 28, then 1,820, then 10,518,300, then 488,526,937,079,580. All values come from `llm_arch.moe.expert_combinations`.
2. **Bias load balancing** (`anim_balance`, section 11.3). This re-runs the chapter's experiment exactly: rng 11, 400 steps, gamma 0.01 then 0.002. For steps 0 to 60 it shows each batch's load bars, the bias bars and the imbalance line. It then fast-forwards to step 400 and ends on the chapter's "after" batch. Imbalance falls from 2.88× to 1.05×.
3. **Zero experts** (`anim_zero`, section 11.4). It routes six tokens through 4 real and 2 zero experts using `moe_layer(..., n_zero_experts=2)`. A compute meter shows 6 of 12 expert calls, which is 50% of the expert math. For "the", both picks are zero experts, so its output minus its input is exactly 0.

All numbers in the slides and narration are computed from `llm_arch.moe` and `llm_arch.frontier`. `_check_against_chapter()` reads the chapter's figure data back from the draw functions and raises an error if figure 11.1, 11.4 or 11.5 disagrees with the episode. The only typed-in constant is Kimi K2's 384 experts, which appears only in the figure 11.2 code.

## Pronunciation entries (`Episode.speech`)

DeepSeekMoE → "deep seek M O E", DeepSeek → "deep seek", LongCat → "long cat", Meituan → "may twan", Qwen → "kwen", GLM → "G L M", MiniMax → "mini max", StepFun → "step fun", mHC → "M H C", MLPs/MLP → "M L Ps"/"M L P", GPUs → "G P Us", V3/V4/K2/K3 → "V three", "V four", "K two", "K three", 7B/8B → "7 B"/"8 B".
Integers below one million are spoken as words through `_say_int`, so 1820 is not read as a year and 4096 is read correctly. The shared SPEECH table already covers MoE, FLOPs, ≈ and →.

## Decisions made without a human

- **Combination ladder vs spec US2.** The spec's story says "choose 8 of 64 gives billions". The chapter, however, uses a same-compute ladder: 16 of 64 gives about 4.89 × 10^14, and 8 of 32 gives 10.5 million along the way. I followed the chapter, because the point is equal compute, and the narration says "climbs to about 489 trillion".
- **Card title.** `TITLE` is the full chapter title. The full title wrapped and overlapped the subtitle on the shared episode card, so the card shows "Better experts" with the four words in the subtitle.
- **Recap bridge.** The episode opens with a short "Last time" recap of Episode 10's router and total vs active parameters (with Mixtral's 46.7 B / 12.9 B) and of Episode 0's 2 FLOPs per weight. This follows the Episode 0 pacing.
- **Source references (FR-012).** Figure 11.6's title contains "video", so the camera crops it out (cam 0.085 from the top). Captions are never shown. Where the guide says "as given in the video", the narration says "as reported". The narration and slide text contain no author, title or timestamps (checked with grep).
- **Figure 11.1 label.** I avoided the word "quarter-size" (see below). The animation says "each 1/8 the size".

## For the maintainer (shared code and guide, not edited)

1. **Shared episode card** (`video/tutor/visuals.py`, `card_episode`): a long title that wraps onto two lines overlaps the subtitle. The layout should place the subtitle below the title's real height.
2. **Guide figure 11.1** (`scripts/guide/ch_experts.py`): it labels the right panel "64 quarter-size experts, pick 16". By the chapter's own m-rule, and by its equal shaded areas, they are one-eighth-size (m = 8).
3. **Guide figure 11.5**: the data labels "0 (both picks were zero experts)" overlap the bars inside the figure itself. This is visible in the episode at the 11.4 figure spotlight.
4. **Guide figure 11.6 title and figure 11.2 caption** mention "video". This conflicts with the no-source-credit rule for episodes. The episode works around it with a crop.

## Checks run

- `python -m pytest tests/test_16_video_episodes.py` (VIDEO_EPISODES=11): the first run was red as intended (T005); the final run passed with 4 tests.
- `python video/make_episode.py 11 --stills` and `python video/contact_sheet.py 11`: I opened all 9 sheets and re-checked beats 48 and 50 individually. I fixed overlaps in the zero-expert animation, spotlights on figures 11.2 and 11.6, `$f_i$` markup, and the counter rounding.
- `python video/make_episode.py 11`: wrote a 14.5 min file with 54 beats and 7 chapters.
- `ffprobe`: video 868.700 s, audio 868.736 s, a mov_text subtitle stream, and 7 chapters (Introduction, 11.1 to 11.5, Recap).
- `ffmpeg` frame grabs at 02:44, 09:13, 09:27 and 11:05 (`video/build/ep11/frames/`). All four were viewed and are clean: no clipped or overlapping text, and the numbers match.

## Review notes

- **02:35**: the combinations-ladder animation. Check the counter pacing against the narration, from 28 up to about 489 trillion.
- **09:08**: the bias-balancing animation, batch by batch. Check that the bars visibly even out as the narration describes.
- **09:25**: the fast-forward to step 400 ("Then we fast forward to the end of the run"). Check that the switch to the final batch at 1.05× reads clearly.
- **10:55**: the zero-expert routing animation and compute meter (6 of 12 calls; "the" passes through unchanged).
- **00:00 to 01:21**: the title card and recap bridge. Check the pronunciation of "DeepSeek", "Kimi K3", "Qwen" and "Meituan" ("may twan").
