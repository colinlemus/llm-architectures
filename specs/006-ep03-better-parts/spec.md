# Feature Specification: Episode 03 · Better parts: positions, norms, MLP

**Feature Branch**: `006-ep03-better-parts`

**Created**: 2026-12-10

**Status**: Implemented

**Input**: User description: "Turn guide chapter `ch_attention.better_parts` (Better parts: positions, norms, MLP) into an in-depth narrated tutorial episode (12 to 16 minutes) that matches the approved Episode 0 pilot, built independently of the other episodes so all can be built in parallel and joined into one video."

## Clarifications

### Session 2026-12-10

- Q: Should every animation listed in an episode's spec be required, rather than "at least two of them, ideally all"? → A: B: all listed animations are required (2 to 4 per episode, as listed); extra ones are allowed if they fit the length target
- Q: Should you review and approve each finished episode before it's joined into the full-course video? → A: B: agents self-check; the maintainer watches the first finished episode while the other agents keep building; the join waits for that sign-off
- Q: Should each episode assume the viewer has just watched the previous ones, or briefly re-explain what it builds on so it also works on its own? → A: B: short bridge: open with a 20–40 s recap of the 1–3 earlier ideas this episode needs, naming the episode they came from (Start Here is exempt)
- Q: How should episodes credit the original YouTube video by Zachary Huang that this course is built from? → A: C: no credits in the videos; attribution stays in the README and the PDF
- Q: If an episode's agent fails (tests won't pass, the render crashes, or it stops partway), what should happen? → A: B: retry once automatically (a fresh agent resumes from tasks.md); if it fails again, mark it Blocked with a report; the join waits for every episode

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Learn the chapter end to end from the narrated walk-through (Priority: P1)

A learner who has watched the earlier episodes plays this episode from start to finish and comes away able to explain every idea below in their own words, having seen every figure of the chapter explained step by step with real numbers.

**Why this priority**: This is the episode. Without it there is nothing to watch.

**Independent Test**: `python -m pytest tests/test_16_video_episodes.py -q` passes, and `python video/make_episode.py 03` produces `video/out/episode_03.mp4`.

**Acceptance Scenarios**:

1. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: The upgrade table: GPT-2 (2019) versus Llama-style (2023 onward) parts, and why.
2. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: Attention cannot see word order (same words, two orders, same outputs), so positions are needed.
3. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: GPT-2's learned position table, then RoPE: rotate each pair of query/key numbers by position, so the score depends only on the distance between tokens; Llama 3.1's RoPE scaling; NoPE.
4. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: LayerNorm to RMSNorm: rescale only, keep the direction, cheaper.
5. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: QK-Norm: stop one loud key from winning every match.
6. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: GELU MLP to SwiGLU: a gate computed from the token decides what passes. Dropping the biases.
7. **Given** a viewer who jumps straight to this episode (or to it in the joined video), **When** the episode opens, **Then** a "last time" bridge of 20 to 40 seconds (about 50 to 100 words) that recaps the 1 to 3 earlier ideas this episode needs and names the episode each came from before new material starts.

---

### User Story 2 - Build intuition from animations (Priority: P2)

The hardest mechanisms of the chapter unfold on screen as custom animations, so the learner sees the process happen rather than reading a static diagram.

**Why this priority**: Animations are what a video adds over the PDF; they make the hard steps click.

**Independent Test**: The stills and the rendered episode show each animation below, with numbers matching the project's code.

**Acceptance Scenarios**:

1. **Given** the relevant section, **When** it plays, **Then** the viewer sees: RoPE clock: two number pairs drawn as hands rotating at different speeds as the position counter increases; then a query and key moved together keep the same angle between them, so the same score.
2. **Given** the relevant section, **When** it plays, **Then** the viewer sees: Order blindness: shuffle the three words and watch the attention outputs shuffle identically (no positions), then add positions and watch them change.
3. **Given** the relevant section, **When** it plays, **Then** the viewer sees: LayerNorm versus RMSNorm on one vector: centre then scale, versus scale only (arrow keeps direction).
4. **Given** the relevant section, **When** it plays, **Then** the viewer sees: SwiGLU gate: the up row and the gate row computed from one token, multiplied cell by cell, then narrowed.

---

### User Story 3 - Navigate, read along, and continue (Priority: P3)

The learner can jump to any part using chapter markers, read burned-in captions that match the narration, and is told what comes next.

**Why this priority**: Navigation and captions matter for a multi-hour course, but only after the content exists.

**Independent Test**: ffprobe shows one chapter per section plus Introduction and Recap; the SRT matches the narration; the last beat names the next episode.

**Acceptance Scenarios**:

1. **Given** the rendered MP4, **When** opened in QuickTime or VLC, **Then** the chapter list shows Introduction, each section below, and Recap.
2. **Given** any moment of narration, **When** a sentence is spoken, **Then** its caption is on screen (burned in), at most 2 lines, never a single orphaned word.
3. **Given** the end of the episode, **When** the outro plays, **Then** it names: Episode 4 · Attention's two costs, and FlashAttention.

### Edge Cases

- Jargon and acronyms that the voice mispronounces: add them to `Episode.speech`; never edit the shared table.
- A figure whose labels are tiny at video size: use a camera zoom (`cam=`) on the region being discussed instead of the whole figure.
- Numbers that would need a hand calculation: compute them in the module from `src/llm_arch/`.
- Very long sentences: split them; one sentence should fit in two caption cards.
- Shared code missing a feature or having a bug: work around it inside the episode module and write it up in `report.md`; do not edit shared files.
- Chapter text, figure captions or subtitles that mention the source video (its title, author or timestamps): leave those words out of narration and slides (FR-012); the figures themselves are fine.
- The agent crashes, runs out of turns, or the render fails: the runner starts one fresh agent that resumes from `tasks.md` and `report.md` (FR-013); if that also fails, the spec is marked Blocked.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The episode MUST live in `video/episodes/ep03_better_parts.py` and define `KEY = "03"`, `ORDER = 3`, `CHAPTER = ch_attention.better_parts`, `WORDS = (1800, 2300)` and `build()`.
- **FR-002**: The episode MUST cover every section of the chapter, in order: "3.1  The problem: attention cannot see word order"; "3.2  GPT-2's answer: a learned table of positions"; "3.3  RoPE: rotate queries and keys by their position"; "3.4  LayerNorm → RMSNorm"; "3.5  QK-Norm: stop one loud key from winning every match"; "3.6  GELU MLP → SwiGLU"; "3.7  Dropping the biases".
- **FR-003**: The episode MUST show every chapter figure through `FigureView`: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7. Figures with several panels MUST get one beat per panel or step, with a spotlight or camera on the part being narrated.
- **FR-004**: The episode MUST include every custom animation listed in User Story 2. Extra animations are allowed if the episode stays inside its WORDS range.
- **FR-005**: Every spoken or drawn number MUST be computed from: `llm_arch.positions`, `llm_arch.norms`, `llm_arch.mlp` (as used by the chapter's figures), or quoted from the chapter text.
- **FR-006**: Narration MUST total 1800 to 2300 words (12 to 16 minutes), in beats of 2 to 5 spoken sentences, plain spoken English (Constitution III).
- **FR-007**: The episode MUST open with `V.card_episode` (title, subtitle, agenda), follow with the agenda beats, then a "last time" bridge of 20 to 40 seconds (about 50 to 100 words) that recaps the 1 to 3 earlier ideas this episode needs and names the episode each came from, give each section a `V.card_section` with `section=`, end with a recap callout (`section="Recap"`) and an outro card naming the next episode.
- **FR-008**: Pronunciation fixes MUST go in `Episode.speech`. Candidates: NoPE → 'no pe'; θ → 'theta'; LayerNorm/RMSNorm/QK-Norm/SwiGLU/GELU/RoPE already in the shared table.
- **FR-009**: The build MUST NOT modify any file outside the episode module, this spec folder, `video/build/ep03/` and `video/out/episode_03.*` (Constitution V).
- **FR-010**: The build MUST produce `video/out/episode_03.mp4` and `.srt` with `python video/make_episode.py 03` and write `report.md` in this folder.
- **FR-011**: `Status: Implemented` means the agent's own checks passed (tests, contact sheets, ffprobe); it is not approval. `report.md` MUST end with a "Review notes" list of 3 to 5 timestamps a human reviewer should watch (hardest animations, uncertain pronunciations). If this is the first episode to finish, it is the maintainer's review sample (Clarifications 2026-12-10).
- **FR-012**: The episode MUST NOT credit or name the source YouTube video or its author, in narration or on screen, and MUST NOT show the chapter subtitle's source-video timestamps (e.g. "Video 01:31-21:36"). Where the guide hedges ("the video claims", "as given in the video"), the narration hedges neutrally ("as reported", "according to the published claims"). Attribution lives in the README and the PDF.
- **FR-013**: Status moves Draft → Implemented (finished: tests pass, `episode_03.mp4` rendered) or Draft → Blocked. An agent that cannot finish MUST tick only the tasks it completed, set Status to `Blocked`, and write in `report.md` what failed (command, error, last completed task). A resumed agent MUST continue from the first unticked task, reusing existing work rather than starting over. The runner retries a failed episode once; a second failure stays Blocked for the maintainer.

### Key Entities

- **Beat**: one narration passage plus one visual; optional `section` starts a chapter marker.
- **Visual**: `Still` (slides and cards), `FigureView` (guide figure with camera and spotlight), `Anim` (custom animation).
- **Chapter inventory**: the guide content this episode must cover (below).

## Chapter inventory (from the guide's own code)

### Opening (before the first section)
- Table: part / GPT-2 (2019) / Llama-style (2023 onward) / why (4 rows)

### 3.1  The problem: attention cannot see word order
- **Figure 3.1**: Attention outputs (no causal mask) for the same three words in two orders. Without positions, "dog" gets the identical output row in both sentences. With RoPE it does not.
- Callout (test): Proved by the tests : `test_attention_without_positions_is_order_blind`: permuting the input permutes the output, row for row.

### 3.2  GPT-2's answer: a learned table of positions
- Callout (test): Proved by the tests : `test_learned_table_cannot_go_past_its_last_row`: asking for one more position than the table has raises an error.

### 3.3  RoPE: rotate queries and keys by their position
- Steps list (4 items): **Pair up the numbers.** A head's query (or key) has hd numbers. Treat them as hd/2 pairs: in the "rotate-hal…
- Equation: `x'_i = x_i\cos m\theta_i - x_{i+hd/2}\sin m\theta_i,\qquad x'_{i+hd/2} = x_i\sin m\theta_i + x_{i+hd/2}\cos m\theta_i`
- Equation: `(R_m q)\cdot(R_n k) = q\cdot(R_{n-m}\,k)\quad\Rightarrow\quad \mathrm{score\;depends\;on\;} n-m`
- **Figure 3.2**: The same arrow at different positions. Pair 0 (the "second hand") turns about a radian per token, so it tells neighbours apart. Pair 6 (the "hour hand") needs 200 tokens to turn as far, so it tells far-apart tokens apar…
- **Figure 3.3**: Left: the same query and key content placed at every pair of positions. Every diagonal has one colour, because only the distance matters. Right: three different query positions plotted against distance land exactly on t…
- Callout (test): Proved by the tests : `test_rope_is_a_rotation_so_lengths_are_preserved`
- Subsection: Stretching the context: Llama 3.1's RoPE scaling
- **Figure 3.4**: Only pairs whose wavelength exceeds the original 8,192-token training length are slowed fully; short wavelengths are untouched; the middle band blends. (Llama 3 uses base 500,000.)
- Callout (test): Proved by the tests : `test_llama31_scaling_slows_only_the_slow_hands`.
- Subsection: NoPE: sometimes, no positions at all

### 3.4  LayerNorm → RMSNorm
- Steps list (2 items): **LayerNorm** (GPT-2): subtract the mean (5), divide by the standard deviation (2.236), then scale by γ and s…
- **Figure 3.5**: LayerNorm re-centres and rescales; RMSNorm only rescales, keeping the vector's direction. It is cheaper (no mean) and trains just as well.
- Callout (test): Proved by the tests : `test_layernorm_centres_and_scales`, `test_rmsnorm_only_rescales`

### 3.5  QK-Norm: stop one loud key from winning every match
- **Figure 3.6**: Attention weights of 8 queries over 6 keys. Left: the loud key 3 takes most of nearly every row. Right: after QK-Norm the weights depend on direction (content) again.
- Callout (test): Proved by the tests : `test_qk_norm_stops_a_loud_key_from_winning_every_match`

### 3.6  GELU MLP → SwiGLU
- Equation: `\mathrm{GPT\!-\!2:}\;\; \mathrm{GELU}(xW_{up})\,W_{down}\qquad\qquad \mathrm{SwiGLU:}\;\; \left(\mathrm{SiLU}(xW_{gate})\odot xW_{up}\right…`
- **Figure 3.7**: SwiGLU for one token with real numbers (hidden width 8). The gate row is computed from the token, so a different token switches different features off.
- Callout (test): Proved by the tests : `test_swiglu_with_8d_over_3_hidden_has_the_same_params_as_gelu_with_4d`

### 3.7  Dropping the biases
- Callout (test): Proved by the tests : `test_dropping_biases_saves_parameters`.
- Callout (recap): Recap : RoPE rotates queries and keys inside every layer; scores then depend on relative distance. Llama 3.1 slows the slow pairs 8× to r…

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: `python -m pytest tests/test_16_video_episodes.py -q`, with `VIDEO_EPISODES=03` in the environment (the runner sets it), passes (metadata, length, every figure shown, every beat renders).
- **SC-002**: The rendered episode lasts 12 to 16 minutes; audio and video durations differ by under 0.1 s.
- **SC-003**: Contact-sheet review finds zero clipped or overlapping text, zero spotlights off target.
- **SC-004**: All 7 chapter figures and all 4 listed animations appear in the render.
- **SC-005**: Every acronym in the narration is either pronounced correctly by default or has an `Episode.speech` entry.

## Assumptions

- The pipeline in `video/tutor/` and the approved Episode 0 define format, voice (Kokoro `af_heart`, 1.0) and style.
- The guide chapter and `src/llm_arch/` are correct; the episode explains them and does not change them.
- Other episodes are being built at the same time by other agents; nothing here depends on them.
