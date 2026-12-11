# Feature Specification: Episode 01 · The GPT-2 block, step by step

**Feature Branch**: `004-ep01-gpt2-block`

**Created**: 2026-12-10

**Status**: Implemented

**Input**: User description: "Turn guide chapter `ch_basics.gpt_block` (The GPT-2 block, step by step) into an in-depth narrated tutorial episode (12 to 16 minutes) that matches the approved Episode 0 pilot, built independently of the other episodes so all can be built in parallel and joined into one video."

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

**Independent Test**: `python -m pytest tests/test_16_video_episodes.py -q` passes, and `python video/make_episode.py 01` produces `video/out/episode_01.mp4`.

**Acceptance Scenarios**:

1. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: The whole model at a glance: embeddings, a stack of identical blocks, the output head.
2. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: Step 1: token and position embeddings are added (the two 'the' rows: same token, different position).
3. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: Step 2: attention, the part where tokens talk: queries, keys, values, scores, the causal mask, division by the square root of the head size, softmax, weighted sum of values.
4. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: Step 3: many heads read the same sentence differently.
5. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: Step 4: the MLP widens, bends with GELU, narrows, one token at a time.
6. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: Step 5: the residual stream and LayerNorm: every half-block reads a normalised copy and adds an edit.
7. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: Step 6: from the last vector to next-token probabilities. Step 7: generating text and why the KV cache exists.
8. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: Counting all 124,439,808 parameters of GPT-2 small.
9. **Given** a viewer who jumps straight to this episode (or to it in the joined video), **When** the episode opens, **Then** a "last time" bridge of 20 to 40 seconds (about 50 to 100 words) that recaps the 1 to 3 earlier ideas this episode needs and names the episode each came from before new material starts.

---

### User Story 2 - Build intuition from animations (Priority: P2)

The hardest mechanisms of the chapter unfold on screen as custom animations, so the learner sees the process happen rather than reading a static diagram.

**Why this priority**: Animations are what a video adds over the PDF; they make the hard steps click.

**Independent Test**: The stills and the rendered episode show each animation below, with numbers matching the project's code.

**Acceptance Scenarios**:

1. **Given** the relevant section, **When** it plays, **Then** the viewer sees: Attention step by step on TinyGPT2's real numbers: the score matrix fills cell by cell, the causal mask greys out the future, each row is softmaxed, then the output row is built as a weighted sum of value rows.
2. **Given** the relevant section, **When** it plays, **Then** the viewer sees: The residual highway: one token's vector (bars) passing through the layers, each half-block adding a small edit.
3. **Given** the relevant section, **When** it plays, **Then** the viewer sees: Generation with a KV cache: each step computes one new query and appends one new row to K and V, while the old rows are reused (contrast with recomputing everything).
4. **Given** the relevant section, **When** it plays, **Then** the viewer sees: Parameter counter: the GPT-2 small parameter table stacks into a bar that ticks up to 124,439,808.

---

### User Story 3 - Navigate, read along, and continue (Priority: P3)

The learner can jump to any part using chapter markers, read burned-in captions that match the narration, and is told what comes next.

**Why this priority**: Navigation and captions matter for a multi-hour course, but only after the content exists.

**Independent Test**: ffprobe shows one chapter per section plus Introduction and Recap; the SRT matches the narration; the last beat names the next episode.

**Acceptance Scenarios**:

1. **Given** the rendered MP4, **When** opened in QuickTime or VLC, **Then** the chapter list shows Introduction, each section below, and Recap.
2. **Given** any moment of narration, **When** a sentence is spoken, **Then** its caption is on screen (burned in), at most 2 lines, never a single orphaned word.
3. **Given** the end of the episode, **When** the outro plays, **Then** it names: Episode 2 · The three budgets.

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

- **FR-001**: The episode MUST live in `video/episodes/ep01_gpt2_block.py` and define `KEY = "01"`, `ORDER = 1`, `CHAPTER = ch_basics.gpt_block`, `WORDS = (1800, 2300)` and `build()`.
- **FR-002**: The episode MUST cover every section of the chapter, in order: "1.1  Step 1: look up tokens, add positions"; "1.2  Step 2: attention, the part where tokens talk"; "1.3  Step 3: many heads look for different things"; "1.4  Step 4: the MLP, where each token thinks alone"; "1.5  Step 5: the residual stream and LayerNorm"; "1.6  Step 6: from the last vector to the next token"; "1.7  Step 7: writing text, and why the KV cache exists"; "1.8  Counting GPT-2 small's 124,439,808 parameters".
- **FR-003**: The episode MUST show every chapter figure through `FigureView`: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9. Figures with several panels MUST get one beat per panel or step, with a spotlight or camera on the part being narrated.
- **FR-004**: The episode MUST include every custom animation listed in User Story 2. Extra animations are allowed if the episode stays inside its WORDS range.
- **FR-005**: Every spoken or drawn number MUST be computed from: `llm_arch.gpt2` (TinyGPT2 and its config, the forward pass functions); the parameter table in the chapter (computed in `ch_basics.gpt_block`), or quoted from the chapter text.
- **FR-006**: Narration MUST total 1800 to 2300 words (12 to 16 minutes), in beats of 2 to 5 spoken sentences, plain spoken English (Constitution III).
- **FR-007**: The episode MUST open with `V.card_episode` (title, subtitle, agenda), follow with the agenda beats, then a "last time" bridge of 20 to 40 seconds (about 50 to 100 words) that recaps the 1 to 3 earlier ideas this episode needs and names the episode each came from, give each section a `V.card_section` with `section=`, end with a recap callout (`section="Recap"`) and an outro card naming the next episode.
- **FR-008**: Pronunciation fixes MUST go in `Episode.speech`. Candidates: TinyGPT2 → 'tiny G P T two'; W_up / W_down → say 'the up matrix' / 'the down matrix'.
- **FR-009**: The build MUST NOT modify any file outside the episode module, this spec folder, `video/build/ep01/` and `video/out/episode_01.*` (Constitution V).
- **FR-010**: The build MUST produce `video/out/episode_01.mp4` and `.srt` with `python video/make_episode.py 01` and write `report.md` in this folder.
- **FR-011**: `Status: Implemented` means the agent's own checks passed (tests, contact sheets, ffprobe); it is not approval. `report.md` MUST end with a "Review notes" list of 3 to 5 timestamps a human reviewer should watch (hardest animations, uncertain pronunciations). If this is the first episode to finish, it is the maintainer's review sample (Clarifications 2026-12-10).
- **FR-012**: The episode MUST NOT credit or name the source YouTube video or its author, in narration or on screen, and MUST NOT show the chapter subtitle's source-video timestamps (e.g. "Video 01:31-21:36"). Where the guide hedges ("the video claims", "as given in the video"), the narration hedges neutrally ("as reported", "according to the published claims"). Attribution lives in the README and the PDF.
- **FR-013**: Status moves Draft → Implemented (finished: tests pass, `episode_01.mp4` rendered) or Draft → Blocked. An agent that cannot finish MUST tick only the tasks it completed, set Status to `Blocked`, and write in `report.md` what failed (command, error, last completed task). A resumed agent MUST continue from the first unticked task, reusing existing work rather than starting over. The runner retries a failed episode once; a second failure stays Blocked for the maintainer.

### Key Entities

- **Beat**: one narration passage plus one visual; optional `section` starts a chapter marker.
- **Visual**: `Still` (slides and cards), `FigureView` (guide figure with camera and spotlight), `Anim` (custom animation).
- **Chapter inventory**: the guide content this episode must cover (below).

## Chapter inventory (from the guide's own code)

### Opening (before the first section)
- Code listing (6 lines)
- **Figure 1.1**: The whole model. The dashed block repeats. Blue arrows are the residual stream: each half-block adds an edit to a copy of its input.

### 1.1  Step 1: look up tokens, add positions
- **Figure 1.2**: Real numbers from TinyGPT2 (d = 8). Note the two "the" rows: same token row, different position row, so the sums differ.

### 1.2  Step 2: attention, the part where tokens talk
- Bullets list (3 items): a **query** q = x·W_q: *what am I looking for?*
- **Figure 1.3**: Step 2a: queries, keys and values. Each row belongs to one token.
- Steps list (4 items): **Score every pair.** S = Q·Kᵀ / √3. Entry (i, j) says how well token i's query matches token j's key. Dividi…
- **Figure 1.4**: Steps ①–④ with the real numbers. Row t5 of A shows how the last token splits its attention over all five tokens.
- Equation: `\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{hd}} + \mathrm{mask}\right)V`
- Callout (test): Proved by the tests : `test_causal_mask_future_tokens_cannot_change_the_past`: change token 5 and the outputs for tokens 1-4 do not move at all.

### 1.3  Step 3: many heads look for different things
- **Figure 1.5**: Two heads with different (random) weights read the same sentence differently. Rows: the reading token; columns: the token read; grey: the future. Training turns such differences into useful jobs, such as one head tracki…

### 1.4  Step 4: the MLP, where each token thinks alone
- Equation: `\mathrm{MLP}(x) = \mathrm{GELU}(x\,W_{up} + b_{up})\,W_{down} + b_{down}`
- **Figure 1.6**: The MLP widens, bends, and narrows. GELU lets positive signals through, blocks most negative ones, and is smooth near zero.

### 1.5  Step 5: the residual stream and LayerNorm
- Bullets list (2 items): **Training works at depth.** Gradients flow straight down the highway, so 100-layer models still learn.
- **Figure 1.7**: The residual stream: a highway of d numbers per token. Every half-block reads a normalised copy and adds its edit back.

### 1.6  Step 6: from the last vector to the next token
- **Figure 1.8**: The output head. Right: top-8 of the 20 probabilities from TinyGPT2 for the token after "The cat sat on the mat". It is untrained, so the choice is arbitrary but the mechanics are real.

### 1.7  Step 7: writing text, and why the KV cache exists
- **Figure 1.9**: The KV cache grows by one row per token (dark rows are new), in every layer and every key/value head. Nothing is recomputed; the new query reads all stored rows.
- Callout (test): Proved by the tests : `test_kv_cache_decoding_gives_identical_logits`: feeding tokens one at a time through `forward_step` with a cache gives exactly t…
- Callout (warn): The price : The cache must be kept for the whole conversation, for every layer. For long chats it becomes bigger than the model itself. That …

### 1.8  Counting GPT-2 small's 124,439,808 parameters
- Table: part / shape / parameters (11 rows)
- Callout (test): Proved by the tests : `test_real_gpt2_small_parameter_count`: the closed form V·d + 1024·d + L·(12d² + 13d) + 2d reproduces GPT-2 small's published 124…

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: `python -m pytest tests/test_16_video_episodes.py -q`, with `VIDEO_EPISODES=01` in the environment (the runner sets it), passes (metadata, length, every figure shown, every beat renders).
- **SC-002**: The rendered episode lasts 12 to 16 minutes; audio and video durations differ by under 0.1 s.
- **SC-003**: Contact-sheet review finds zero clipped or overlapping text, zero spotlights off target.
- **SC-004**: All 9 chapter figures and all 4 listed animations appear in the render.
- **SC-005**: Every acronym in the narration is either pronounced correctly by default or has an `Episode.speech` entry.

## Assumptions

- The pipeline in `video/tutor/` and the approved Episode 0 define format, voice (Kokoro `af_heart`, 1.0) and style.
- The guide chapter and `src/llm_arch/` are correct; the episode explains them and does not change them.
- Other episodes are being built at the same time by other agents; nothing here depends on them.
