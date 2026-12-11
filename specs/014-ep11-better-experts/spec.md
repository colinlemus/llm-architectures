# Feature Specification: Episode 11 · Better experts: fine-grained, shared, balanced, zero

**Feature Branch**: `014-ep11-better-experts`

**Created**: 2026-12-10

**Status**: Implemented

**Input**: User description: "Turn guide chapter `ch_experts.better_experts` (Better experts: fine-grained, shared, balanced, zero) into an in-depth narrated tutorial episode (10 to 15 minutes) that matches the approved Episode 0 pilot, built independently of the other episodes so all can be built in parallel and joined into one video."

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

**Independent Test**: `python -m pytest tests/test_16_video_episodes.py -q` passes, and `python video/make_episode.py 11` produces `video/out/episode_11.mp4`.

**Acceptance Scenarios**:

1. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: Fine-grained experts (DeepSeekMoE): same compute, many more ways to combine knowledge.
2. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: The shared expert: a front desk every token visits, so routed experts can specialise.
3. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: Load balancing: routing collapse, the classic auxiliary loss, and DeepSeek V3's loss-free bias.
4. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: Zero experts (LongCat): some tokens skip compute entirely.
5. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: The trend: total parameters from 47 B to 2.8 T while active parameters grew far less.
6. **Given** a viewer who jumps straight to this episode (or to it in the joined video), **When** the episode opens, **Then** a "last time" bridge of 20 to 40 seconds (about 50 to 100 words) that recaps the 1 to 3 earlier ideas this episode needs and names the episode each came from before new material starts.

---

### User Story 2 - Build intuition from animations (Priority: P2)

The hardest mechanisms of the chapter unfold on screen as custom animations, so the learner sees the process happen rather than reading a static diagram.

**Why this priority**: Animations are what a video adds over the PDF; they make the hard steps click.

**Independent Test**: The stills and the rendered episode show each animation below, with numbers matching the project's code.

**Acceptance Scenarios**:

1. **Given** the relevant section, **When** it plays, **Then** the viewer sees: Combinations explode: choose 2 of 8 gives 28 combinations; choose 8 of 64 gives billions; a counter spins up as the experts get finer.
2. **Given** the relevant section, **When** it plays, **Then** the viewer sees: Bias balancing: expert load bars start lopsided (router favours experts 1 and 2) and even out as the bias updates step by step (the chapter's simulation).
3. **Given** the relevant section, **When** it plays, **Then** the viewer sees: Zero experts: tokens routed to a zero expert pass straight through, and the compute meter drops.

---

### User Story 3 - Navigate, read along, and continue (Priority: P3)

The learner can jump to any part using chapter markers, read burned-in captions that match the narration, and is told what comes next.

**Why this priority**: Navigation and captions matter for a multi-hour course, but only after the content exists.

**Independent Test**: ffprobe shows one chapter per section plus Introduction and Recap; the SRT matches the narration; the last beat names the next episode.

**Acceptance Scenarios**:

1. **Given** the rendered MP4, **When** opened in QuickTime or VLC, **Then** the chapter list shows Introduction, each section below, and Recap.
2. **Given** any moment of narration, **When** a sentence is spoken, **Then** its caption is on screen (burned in), at most 2 lines, never a single orphaned word.
3. **Given** the end of the episode, **When** the outro plays, **Then** it names: Episode 12 · Rewiring the residual stream: mHC and attention residuals.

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

- **FR-001**: The episode MUST live in `video/episodes/ep11_better_experts.py` and define `KEY = "11"`, `ORDER = 11`, `CHAPTER = ch_experts.better_experts`, `WORDS = (1500, 2150)` and `build()`.
- **FR-002**: The episode MUST cover every section of the chapter, in order: "11.1  Fine-grained experts (DeepSeekMoE, 2024)"; "11.2  The shared expert: a front desk every token visits"; "11.3  Load balancing: avoiding routing collapse"; "11.4  Zero experts (Meituan LongCat)"; "11.5  The trend".
- **FR-003**: The episode MUST show every chapter figure through `FigureView`: 11.1, 11.2, 11.3, 11.4, 11.5, 11.6. Figures with several panels MUST get one beat per panel or step, with a spotlight or camera on the part being narrated.
- **FR-004**: The episode MUST include every custom animation listed in User Story 2. Extra animations are allowed if the episode stays inside its WORDS range.
- **FR-005**: Every spoken or drawn number MUST be computed from: `llm_arch.moe` (balancing simulation, `moe_layer(..., n_zero_experts=2)`); chapter's trend data, or quoted from the chapter text.
- **FR-006**: Narration MUST total 1500 to 2150 words (10 to 15 minutes), in beats of 2 to 5 spoken sentences, plain spoken English (Constitution III).
- **FR-007**: The episode MUST open with `V.card_episode` (title, subtitle, agenda), follow with the agenda beats, then a "last time" bridge of 20 to 40 seconds (about 50 to 100 words) that recaps the 1 to 3 earlier ideas this episode needs and names the episode each came from, give each section a `V.card_section` with `section=`, end with a recap callout (`section="Recap"`) and an outro card naming the next episode.
- **FR-008**: Pronunciation fixes MUST go in `Episode.speech`. Candidates: DeepSeekMoE → 'deep seek M O E'; LongCat → 'long cat'; Meituan → 'may twan'.
- **FR-009**: The build MUST NOT modify any file outside the episode module, this spec folder, `video/build/ep11/` and `video/out/episode_11.*` (Constitution V).
- **FR-010**: The build MUST produce `video/out/episode_11.mp4` and `.srt` with `python video/make_episode.py 11` and write `report.md` in this folder.
- **FR-011**: `Status: Implemented` means the agent's own checks passed (tests, contact sheets, ffprobe); it is not approval. `report.md` MUST end with a "Review notes" list of 3 to 5 timestamps a human reviewer should watch (hardest animations, uncertain pronunciations). If this is the first episode to finish, it is the maintainer's review sample (Clarifications 2026-12-10).
- **FR-012**: The episode MUST NOT credit or name the source YouTube video or its author, in narration or on screen, and MUST NOT show the chapter subtitle's source-video timestamps (e.g. "Video 01:31-21:36"). Where the guide hedges ("the video claims", "as given in the video"), the narration hedges neutrally ("as reported", "according to the published claims"). Attribution lives in the README and the PDF.
- **FR-013**: Status moves Draft → Implemented (finished: tests pass, `episode_11.mp4` rendered) or Draft → Blocked. An agent that cannot finish MUST tick only the tasks it completed, set Status to `Blocked`, and write in `report.md` what failed (command, error, last completed task). A resumed agent MUST continue from the first unticked task, reusing existing work rather than starting over. The runner retries a failed episode once; a second failure stays Blocked for the maintainer.

### Key Entities

- **Beat**: one narration passage plus one visual; optional `section` starts a chapter marker.
- **Visual**: `Still` (slides and cards), `FigureView` (guide figure with camera and spotlight), `Anim` (custom animation).
- **Chapter inventory**: the guide content this episode must cover (below).

## Chapter inventory (from the guide's own code)

### 11.1  Fine-grained experts (DeepSeekMoE, 2024)
- **Figure 11.1**: Same compute, vastly more ways to combine knowledge.
- Callout (test): Proved by the tests : `test_fine_grained_experts_give_vastly_more_combinations`: 28 vs 4.9 × 10¹⁴.
- **Figure 11.2**: Experts per layer, as given in the video.

### 11.2  The shared expert: a front desk every token visits
- **Figure 11.3**: DeepSeek V3's MoE layer: one shared expert for everything common, eight routed experts for everything specific.
- Callout (test): Proved by the tests : `test_shared_expert_sees_every_token`: every token gets exactly 2 routed + 1 shared expert call, and removing the shared expert s…

### 11.3  Load balancing: avoiding routing collapse
- Subsection: The classic fix: an auxiliary loss (Switch Transformer)
- Equation: `\mathcal{L}_{aux} = N\sum_{i=1}^{N} f_i\,P_i\qquad(=1\;\mathrm{when\;balanced},\;\;=N\;\mathrm{when\;one\;expert\;takes\;all})`
- Callout (test): Proved by the tests : `test_aux_loss_is_one_when_balanced_and_large_when_collapsed`.
- Subsection: DeepSeek V3's fix: an auxiliary-loss-free bias
- Steps list (4 items): **Score:** s_i = sigmoid(x·W_r)_i for every expert.
- **Figure 11.4**: The same simulation as the test: a router that strongly favours experts 1 and 2. Imbalance drops from 2.88× to 1.05× (dashed line = perfectly even).
- Callout (test): Proved by the tests : `test_bias_changes_who_is_picked_but_never_how_much_they_count`

### 11.4  Zero experts (Meituan LongCat)
- **Figure 11.5**: Computed with `moe_layer(..., n_zero_experts=2)` and a hand-made routing: tokens routed to zero experts skip that share of the math.
- Callout (test): Proved by the tests : `test_zero_experts_return_the_token_and_cost_no_math`.

### 11.5  The trend
- **Figure 11.6**: Total parameters went from 47 B to 2.8 T while active parameters grew only from ~13 B to 104 B. Many models now use about 1 weight in 20-30 per token.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: `python -m pytest tests/test_16_video_episodes.py -q`, with `VIDEO_EPISODES=11` in the environment (the runner sets it), passes (metadata, length, every figure shown, every beat renders).
- **SC-002**: The rendered episode lasts 10 to 15 minutes; audio and video durations differ by under 0.1 s.
- **SC-003**: Contact-sheet review finds zero clipped or overlapping text, zero spotlights off target.
- **SC-004**: All 6 chapter figures and all 3 listed animations appear in the render.
- **SC-005**: Every acronym in the narration is either pronounced correctly by default or has an `Episode.speech` entry.

## Assumptions

- The pipeline in `video/tutor/` and the approved Episode 0 define format, voice (Kokoro `af_heart`, 1.0) and style.
- The guide chapter and `src/llm_arch/` are correct; the episode explains them and does not change them.
- Other episodes are being built at the same time by other agents; nothing here depends on them.
