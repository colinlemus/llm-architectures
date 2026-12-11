# Feature Specification: Episode 08 · Fixed-size memory: linear attention, DeltaNet, Mamba, hybrids

**Feature Branch**: `011-ep08-linear-family`

**Created**: 2026-12-10

**Status**: Implemented

**Input**: User description: "Turn guide chapter `ch_memory.linear_family` (Fixed-size memory: linear attention, DeltaNet, Mamba, hybrids) into an in-depth narrated tutorial episode (12 to 16 minutes) that matches the approved Episode 0 pilot, built independently of the other episodes so all can be built in parallel and joined into one video."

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

**Independent Test**: `python -m pytest tests/test_16_video_episodes.py -q` passes, and `python video/make_episode.py 08` produces `video/out/episode_08.mp4`.

**Acceptance Scenarios**:

1. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: Drop the softmax and the multiplication can be regrouped: (QKᵀ)V = Q(KᵀV), a fixed d by d summary.
2. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: The recurrent form: each token adds one outer product to the same memory matrix.
3. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: The catch: one summary gets muddy (writing twice under the same key blurs).
4. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: Fix 1: fade old memory with a gate (gated linear attention, Mamba-2). Fix 2: overwrite with the delta rule (Gated DeltaNet). Fix 3: a separate fade for every row (Kimi Delta Attention).
5. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: Mamba-2 is the same machine under different names.
6. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: Hybrids: mostly linear layers plus a few full-attention layers, and what that does to the cache.
7. **Given** a viewer who jumps straight to this episode (or to it in the joined video), **When** the episode opens, **Then** a "last time" bridge of 20 to 40 seconds (about 50 to 100 words) that recaps the 1 to 3 earlier ideas this episode needs and names the episode each came from before new material starts.

---

### User Story 2 - Build intuition from animations (Priority: P2)

The hardest mechanisms of the chapter unfold on screen as custom animations, so the learner sees the process happen rather than reading a static diagram.

**Why this priority**: Animations are what a video adds over the PDF; they make the hard steps click.

**Independent Test**: The stills and the rendered episode show each animation below, with numbers matching the project's code.

**Acceptance Scenarios**:

1. **Given** the relevant section, **When** it plays, **Then** the viewer sees: Memory writes: a 4 by 4 memory matrix accumulates one outer product per token with real numbers (as in figure 8.2), then a query reads from it.
2. **Given** the relevant section, **When** it plays, **Then** the viewer sees: Add versus replace: the same key written twice; plain addition blurs the value, the delta rule replaces it.
3. **Given** the relevant section, **When** it plays, **Then** the viewer sees: Fading: a written value decays step by step for gate values a = 1 and a = 0.6.
4. **Given** the relevant section, **When** it plays, **Then** the viewer sees: Hybrid cache: per-layer memory bars where linear layers stay flat and the few full layers grow with tokens.

---

### User Story 3 - Navigate, read along, and continue (Priority: P3)

The learner can jump to any part using chapter markers, read burned-in captions that match the narration, and is told what comes next.

**Why this priority**: Navigation and captions matter for a multi-hour course, but only after the content exists.

**Independent Test**: ffprobe shows one chapter per section plus Introduction and Recap; the SRT matches the narration; the last beat names the next episode.

**Acceptance Scenarios**:

1. **Given** the rendered MP4, **When** opened in QuickTime or VLC, **Then** the chapter list shows Introduction, each section below, and Recap.
2. **Given** any moment of narration, **When** a sentence is spoken, **Then** its caption is on screen (burned in), at most 2 lines, never a single orphaned word.
3. **Given** the end of the episode, **When** the outro plays, **Then** it names: Episode 9 · Sparse attention: DSA, block sparse, DeepSeek V4.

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

- **FR-001**: The episode MUST live in `video/episodes/ep08_linear_family.py` and define `KEY = "08"`, `ORDER = 8`, `CHAPTER = ch_memory.linear_family`, `WORDS = (1800, 2300)` and `build()`.
- **FR-002**: The episode MUST cover every section of the chapter, in order: "8.1  Drop the softmax and the order of multiplication can change"; "8.2  The catch: one summary gets muddy"; "8.3  Fix 1: fade old memory with a gate (Gated linear attention, Mamba-2)"; "8.4  Fix 2: overwrite with the delta rule (Gated DeltaNet)"; "8.5  Fix 3: a separate fade for every row (Kimi Delta Attention)"; "8.6  Mamba-2 is the same machine"; "8.7  Hybrids: mostly linear, a few full-attention layers".
- **FR-003**: The episode MUST show every chapter figure through `FigureView`: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 8.7, 8.8. Figures with several panels MUST get one beat per panel or step, with a spotlight or camera on the part being narrated.
- **FR-004**: The episode MUST include every custom animation listed in User Story 2. Extra animations are allowed if the episode stays inside its WORDS range.
- **FR-005**: Every spoken or drawn number MUST be computed from: `llm_arch.linear_attention`, `llm_arch.hybrid` (as used by the chapter figures), or quoted from the chapter text.
- **FR-006**: Narration MUST total 1800 to 2300 words (12 to 16 minutes), in beats of 2 to 5 spoken sentences, plain spoken English (Constitution III).
- **FR-007**: The episode MUST open with `V.card_episode` (title, subtitle, agenda), follow with the agenda beats, then a "last time" bridge of 20 to 40 seconds (about 50 to 100 words) that recaps the 1 to 3 earlier ideas this episode needs and names the episode each came from, give each section a `V.card_section` with `section=`, end with a recap callout (`section="Recap"`) and an outro card naming the next episode.
- **FR-008**: Pronunciation fixes MUST go in `Episode.speech`. Candidates: DeltaNet → 'delta net'; GLA → 'G L A'; KDA → 'K D A'; Mamba-2 → 'mamba two'; β → 'beta'; Δ → 'delta'.
- **FR-009**: The build MUST NOT modify any file outside the episode module, this spec folder, `video/build/ep08/` and `video/out/episode_08.*` (Constitution V).
- **FR-010**: The build MUST produce `video/out/episode_08.mp4` and `.srt` with `python video/make_episode.py 08` and write `report.md` in this folder.
- **FR-011**: `Status: Implemented` means the agent's own checks passed (tests, contact sheets, ffprobe); it is not approval. `report.md` MUST end with a "Review notes" list of 3 to 5 timestamps a human reviewer should watch (hardest animations, uncertain pronunciations). If this is the first episode to finish, it is the maintainer's review sample (Clarifications 2026-12-10).
- **FR-012**: The episode MUST NOT credit or name the source YouTube video or its author, in narration or on screen, and MUST NOT show the chapter subtitle's source-video timestamps (e.g. "Video 01:31-21:36"). Where the guide hedges ("the video claims", "as given in the video"), the narration hedges neutrally ("as reported", "according to the published claims"). Attribution lives in the README and the PDF.
- **FR-013**: Status moves Draft → Implemented (finished: tests pass, `episode_08.mp4` rendered) or Draft → Blocked. An agent that cannot finish MUST tick only the tasks it completed, set Status to `Blocked`, and write in `report.md` what failed (command, error, last completed task). A resumed agent MUST continue from the first unticked task, reusing existing work rather than starting over. The runner retries a failed episode once; a second failure stays Blocked for the maintainer.

### Key Entities

- **Beat**: one narration passage plus one visual; optional `section` starts a chapter marker.
- **Visual**: `Still` (slides and cards), `FigureView` (guide figure with camera and spotlight), `Anim` (custom animation).
- **Chapter inventory**: the guide content this episode must cover (below).

## Chapter inventory (from the guide's own code)

### 8.1  Drop the softmax and the order of multiplication can change
- Equation: `(QK^{\top})\,V \;=\; Q\,(K^{\top}V)\qquad\Rightarrow\qquad o_t = \sum_{s\leq t}(q_t\cdot k_s)\,v_s = q_t\,S_t,\quad S_t = \sum_{s\leq t}k_s…`
- **Figure 8.1**: The same product, grouped two ways. Without softmax the d × d summary S can be formed first, and its size does not depend on the text length.
- Bullets list (2 items): **Parallel form (training):** form the T × T matrix of plain dot products, zero out the future, multiply by V…
- **Figure 8.2**: The recurrent form with real numbers: each token adds one outer product to the same 4 × 4 memory. Reading is one product, o = q·S.
- Callout (test): Proved by the tests : `test_parallel_and_recurrent_linear_attention_are_identical` (here: max difference 9e-16).

### 8.2  The catch: one summary gets muddy
- **Figure 8.3**: Write two values under the same key, then read the key. Adding blurs; the delta rule replaces.
- Callout (test): Proved by the tests : `test_plain_linear_attention_cannot_overwrite_only_add`

### 8.3  Fix 1: fade old memory with a gate (Gated linear attention, Mamba-2)
- Equation: `S_t = a_t\,S_{t-1} + k_t\,v_t^{\top}`
- **Figure 8.4**: With a = 1 nothing fades (plain linear attention); with a = 0.6 a write is almost gone after 10 tokens.
- Callout (test): Proved by the tests : `test_gate_alpha_zero_forgets_everything_before`: a = 0 wipes the memory.

### 8.4  Fix 2: overwrite with the delta rule (Gated DeltaNet)
- Equation: `S_t = a_t\,(I - \beta_t\,k_tk_t^{\top})\,S_{t-1} + \beta_t\,k_t\,v_t^{\top}`
- **Figure 8.5**: One Gated DeltaNet step. β ∈ [0, 1] is the write strength; keys are normalised to length 1 so kᵀS reads exactly what k stored.
- Callout (test): Proved by the tests : `test_delta_rule_keeps_other_orthogonal_memories`

### 8.5  Fix 3: a separate fade for every row (Kimi Delta Attention)
- Equation: `S_t = (I - \beta_t\,k_tk_t^{\top})\,\mathrm{diag}(a_t)\,S_{t-1} + \beta_t\,k_t\,v_t^{\top}`
- **Figure 8.6**: Kimi Delta Attention run by the project's code: 4 rows written at tokens 1-4, then only faded. Each row keeps its own forgetting speed.
- Callout (test): Proved by the tests : `test_kimi_delta_with_equal_channel_decay_is_gated_deltanet`: same fade on every row reproduces Gated DeltaNet exactly.

### 8.6  Mamba-2 is the same machine
- Equation: `h_t = e^{\Delta t_t A}\,h_{t-1} + \Delta t_t\,B_t\,x_t^{\top},\qquad y_t = C_t\,h_t\qquad (A<0)`
- Table: Mamba-2 name / role / linear-attention name (4 rows)
- Callout (test): Proved by the tests : `test_mamba2_is_gated_linear_attention`
- Table: method / update rule / idea / used by (4 rows)

### 8.7  Hybrids: mostly linear, a few full-attention layers
- **Figure 8.7**: Hybrid recipes from the video.
- **Figure 8.8**: Linear layers cost the same at any length (here 32 heads × 128 × 128 numbers = 1 MiB per layer); only the full layers grow. 3:1 cuts long-context memory by about 75 %. (Illustration with Sam's per-layer cache size.)
- Bullets list (2 items): Kimi Linear / Kimi K3: up to **75 % less KV cache** and up to **6× faster decoding** at long context.
- Callout (test): Proved by the tests : `test_hybrid_patterns_from_the_video`

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: `python -m pytest tests/test_16_video_episodes.py -q`, with `VIDEO_EPISODES=08` in the environment (the runner sets it), passes (metadata, length, every figure shown, every beat renders).
- **SC-002**: The rendered episode lasts 12 to 16 minutes; audio and video durations differ by under 0.1 s.
- **SC-003**: Contact-sheet review finds zero clipped or overlapping text, zero spotlights off target.
- **SC-004**: All 8 chapter figures and all 4 listed animations appear in the render.
- **SC-005**: Every acronym in the narration is either pronounced correctly by default or has an `Episode.speech` entry.

## Assumptions

- The pipeline in `video/tutor/` and the approved Episode 0 define format, voice (Kokoro `af_heart`, 1.0) and style.
- The guide chapter and `src/llm_arch/` are correct; the episode explains them and does not change them.
- Other episodes are being built at the same time by other agents; nothing here depends on them.
