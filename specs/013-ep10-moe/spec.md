# Feature Specification: Episode 10 · Mixture of Experts

**Feature Branch**: `013-ep10-moe`

**Created**: 2026-12-10

**Status**: Implemented

**Input**: User description: "Turn guide chapter `ch_experts.moe` (Mixture of Experts) into an in-depth narrated tutorial episode (9 to 14 minutes) that matches the approved Episode 0 pilot, built independently of the other episodes so all can be built in parallel and joined into one video."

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

**Independent Test**: `python -m pytest tests/test_16_video_episodes.py -q` passes, and `python video/make_episode.py 10` produces `video/out/episode_10.mp4`.

**Acceptance Scenarios**:

1. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: A Mixtral-style MoE layer: a router sends each token to 2 of 8 experts and adds their outputs.
2. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: The router step by step with real numbers: scores, top-k, softmax over the winners, weighted sum.
3. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: Routing many tokens: every token picks exactly 2; some experts get more tokens than others.
4. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: Total versus active parameters: Mixtral holds 46.7 B weights but each token computes with 12.9 B.
5. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: The catch: experts don't specialise by topic the way people imagine.
6. **Given** a viewer who jumps straight to this episode (or to it in the joined video), **When** the episode opens, **Then** a "last time" bridge of 20 to 40 seconds (about 50 to 100 words) that recaps the 1 to 3 earlier ideas this episode needs and names the episode each came from before new material starts.

---

### User Story 2 - Build intuition from animations (Priority: P2)

The hardest mechanisms of the chapter unfold on screen as custom animations, so the learner sees the process happen rather than reading a static diagram.

**Why this priority**: Animations are what a video adds over the PDF; they make the hard steps click.

**Independent Test**: The stills and the rendered episode show each animation below, with numbers matching the project's code.

**Acceptance Scenarios**:

1. **Given** the relevant section, **When** it plays, **Then** the viewer sees: Router at work: one token's 8 expert scores appear, the top 2 light up, their weights renormalise to add to 1, and the two expert outputs combine.
2. **Given** the relevant section, **When** it plays, **Then** the viewer sees: Token traffic: 24 tokens flow into 8 experts, with load counters per expert (figure 10.3 data).
3. **Given** the relevant section, **When** it plays, **Then** the viewer sees: Total versus active: two bars, memory held versus compute used per token.

---

### User Story 3 - Navigate, read along, and continue (Priority: P3)

The learner can jump to any part using chapter markers, read burned-in captions that match the narration, and is told what comes next.

**Why this priority**: Navigation and captions matter for a multi-hour course, but only after the content exists.

**Independent Test**: ffprobe shows one chapter per section plus Introduction and Recap; the SRT matches the narration; the last beat names the next episode.

**Acceptance Scenarios**:

1. **Given** the rendered MP4, **When** opened in QuickTime or VLC, **Then** the chapter list shows Introduction, each section below, and Recap.
2. **Given** any moment of narration, **When** a sentence is spoken, **Then** its caption is on screen (burned in), at most 2 lines, never a single orphaned word.
3. **Given** the end of the episode, **When** the outro plays, **Then** it names: Episode 11 · Better experts: fine-grained, shared, balanced, zero.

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

- **FR-001**: The episode MUST live in `video/episodes/ep10_moe.py` and define `KEY = "10"`, `ORDER = 10`, `CHAPTER = ch_experts.moe`, `WORDS = (1350, 2000)` and `build()`.
- **FR-002**: The episode MUST cover every section of the chapter, in order: "10.1  The router, step by step"; "10.2  Total vs active parameters"; "10.3  Do experts specialise by topic?".
- **FR-003**: The episode MUST show every chapter figure through `FigureView`: 10.1, 10.2, 10.3, 10.4. Figures with several panels MUST get one beat per panel or step, with a spotlight or camera on the part being narrated.
- **FR-004**: The episode MUST include every custom animation listed in User Story 2. Extra animations are allowed if the episode stays inside its WORDS range.
- **FR-005**: Every spoken or drawn number MUST be computed from: `llm_arch.moe` (`softmax_topk_router`, `moe_layer`); chapter's model table, or quoted from the chapter text.
- **FR-006**: Narration MUST total 1350 to 2000 words (9 to 14 minutes), in beats of 2 to 5 spoken sentences, plain spoken English (Constitution III).
- **FR-007**: The episode MUST open with `V.card_episode` (title, subtitle, agenda), follow with the agenda beats, then a "last time" bridge of 20 to 40 seconds (about 50 to 100 words) that recaps the 1 to 3 earlier ideas this episode needs and names the episode each came from, give each section a `V.card_section` with `section=`, end with a recap callout (`section="Recap"`) and an outro card naming the next episode.
- **FR-008**: Pronunciation fixes MUST go in `Episode.speech`. Candidates: MoE already in shared table; Mixtral → 'mix-trawl'; top-k → 'top k'.
- **FR-009**: The build MUST NOT modify any file outside the episode module, this spec folder, `video/build/ep10/` and `video/out/episode_10.*` (Constitution V).
- **FR-010**: The build MUST produce `video/out/episode_10.mp4` and `.srt` with `python video/make_episode.py 10` and write `report.md` in this folder.
- **FR-011**: `Status: Implemented` means the agent's own checks passed (tests, contact sheets, ffprobe); it is not approval. `report.md` MUST end with a "Review notes" list of 3 to 5 timestamps a human reviewer should watch (hardest animations, uncertain pronunciations). If this is the first episode to finish, it is the maintainer's review sample (Clarifications 2026-12-10).
- **FR-012**: The episode MUST NOT credit or name the source YouTube video or its author, in narration or on screen, and MUST NOT show the chapter subtitle's source-video timestamps (e.g. "Video 01:31-21:36"). Where the guide hedges ("the video claims", "as given in the video"), the narration hedges neutrally ("as reported", "according to the published claims"). Attribution lives in the README and the PDF.
- **FR-013**: Status moves Draft → Implemented (finished: tests pass, `episode_10.mp4` rendered) or Draft → Blocked. An agent that cannot finish MUST tick only the tasks it completed, set Status to `Blocked`, and write in `report.md` what failed (command, error, last completed task). A resumed agent MUST continue from the first unticked task, reusing existing work rather than starting over. The runner retries a failed episode once; a second failure stays Blocked for the maintainer.

### Key Entities

- **Beat**: one narration passage plus one visual; optional `section` starts a chapter marker.
- **Visual**: `Still` (slides and cards), `FigureView` (guide figure with camera and spotlight), `Anim` (custom animation).
- **Chapter inventory**: the guide content this episode must cover (below).

## Chapter inventory (from the guide's own code)

### Opening (before the first section)
- **Figure 10.1**: A Mixtral-style MoE layer: the router sends each token to 2 of 8 experts and adds their outputs, weighted by the router's confidence.

### 10.1  The router, step by step
- Steps list (4 items): **Score every expert.** The router is one small matrix: logits = x·W_r, one number per expert.
- Equation: `\mathrm{out}(x) = \sum_{j\in\mathrm{top}-k} \mathrm{softmax}(\mathrm{top}-k\;\mathrm{logits})_j\;\cdot\;\mathrm{expert}_j(x)`
- **Figure 10.2**: Real numbers from `softmax_topk_router`: experts 4 and 7 win; their weights add to 1. Step ④ (`moe_layer`) then matches the hand-computed weighted sum to 0e+00.
- Callout (test): Proved by the tests : `test_mixtral_router_picks_two_of_eight_and_weights_sum_to_one`
- **Figure 10.3**: Routing 24 tokens. Every column has exactly 2 coloured cells. Some experts get more tokens than others; Chapter 11 is about keeping that load even.

### 10.2  Total vs active parameters
- Bullets list (2 items): **Total parameters** decide **weight memory**: every expert must sit in memory, because any token might pick …
- **Figure 10.4**: Mixtral holds 46.7 B weights in memory but each token computes with only 12.9 B, about the cost of a 13 B dense model.
- Callout (test): Proved by the tests : `test_mixtral_total_vs_active_parameters`: 46.7 B total, 12.9 B active, counted matrix by matrix.
- Table: model / total / active per token / note (3 rows)

### 10.3  Do experts specialise by topic?
- Callout (warn): The catch : Memory. All experts must be resident, so a big MoE needs several GPUs just to hold its weights, even though each token touches on…

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: `python -m pytest tests/test_16_video_episodes.py -q`, with `VIDEO_EPISODES=10` in the environment (the runner sets it), passes (metadata, length, every figure shown, every beat renders).
- **SC-002**: The rendered episode lasts 9 to 14 minutes; audio and video durations differ by under 0.1 s.
- **SC-003**: Contact-sheet review finds zero clipped or overlapping text, zero spotlights off target.
- **SC-004**: All 4 chapter figures and all 3 listed animations appear in the render.
- **SC-005**: Every acronym in the narration is either pronounced correctly by default or has an `Episode.speech` entry.

## Assumptions

- The pipeline in `video/tutor/` and the approved Episode 0 define format, voice (Kokoro `af_heart`, 1.0) and style.
- The guide chapter and `src/llm_arch/` are correct; the episode explains them and does not change them.
- Other episodes are being built at the same time by other agents; nothing here depends on them.
