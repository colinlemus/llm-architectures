# Feature Specification: Episode intro · Start Here

**Feature Branch**: `003-ep-intro-start-here`

**Created**: 2026-12-10

**Status**: Implemented

**Input**: User description: "Turn guide chapter `ch_basics.start_here` (Start Here) into an in-depth narrated tutorial episode (6 to 10 minutes) that matches the approved Episode 0 pilot, built independently of the other episodes so all can be built in parallel and joined into one video."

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

**Independent Test**: `python -m pytest tests/test_16_video_episodes.py -q` passes, and `python video/make_episode.py intro` produces `video/out/episode_intro.mp4`.

**Acceptance Scenarios**:

1. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: The one idea of the whole course: almost every LLM since 2019 is still GPT-2's block, and each lab swaps one or two parts to spend less of one of three budgets (weight memory, compute per token, KV cache).
2. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: The two questions to ask of every method: which part did they swap, and which budget did it shrink?
3. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: The running example: Sam serves Llama 3.1 8B on one 80 GB GPU and wants 131,072-token conversations (16 GB of weights, about 17 GB of KV cache per long conversation).
4. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: The map (the GPT block with the part each episode swaps) and how every episode is built: problem, idea, step by step, numbers, proof by tests.
5. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: The notation used everywhere (d, L, H, hd, T, V and friends) and how to follow along in the code and tests.

---

### User Story 2 - Build intuition from animations (Priority: P2)

The hardest mechanisms of the chapter unfold on screen as custom animations, so the learner sees the process happen rather than reading a static diagram.

**Why this priority**: Animations are what a video adds over the PDF; they make the hard steps click.

**Independent Test**: The stills and the rendered episode show each animation below, with numbers matching the project's code.

**Acceptance Scenarios**:

1. **Given** the relevant section, **When** it plays, **Then** the viewer sees: Sam's GPU filling up: an 80 GB bar fills with the 16 GB of weights, then 17 GB conversation blocks drop in until it is full, with a live count (compute with `budgets.conversations_that_fit`).
2. **Given** the relevant section, **When** it plays, **Then** the viewer sees: The course roadmap: five arcs (Foundations 0-2, Better attention 3-7, Fixed and sparse memory 8-9, Experts 10-11, Frontier 12-14) appear one by one on a timeline, each tagged with the budget it attacks.

---

### User Story 3 - Navigate, read along, and continue (Priority: P3)

The learner can jump to any part using chapter markers, read burned-in captions that match the narration, and is told what comes next.

**Why this priority**: Navigation and captions matter for a multi-hour course, but only after the content exists.

**Independent Test**: ffprobe shows one chapter per section plus Introduction and Recap; the SRT matches the narration; the last beat names the next episode.

**Acceptance Scenarios**:

1. **Given** the rendered MP4, **When** opened in QuickTime or VLC, **Then** the chapter list shows Introduction, each section below, and Recap.
2. **Given** any moment of narration, **When** a sentence is spoken, **Then** its caption is on screen (burned in), at most 2 lines, never a single orphaned word.
3. **Given** the end of the episode, **When** the outro plays, **Then** it names: Episode 0 · Foundations.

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

- **FR-001**: The episode MUST live in `video/episodes/epintro_start_here.py` and define `KEY = "intro"`, `ORDER = -1`, `CHAPTER = ch_basics.start_here`, `WORDS = (900, 1450)` and `build()`. Its `Episode` uses `number=""`, so its label (file title, chapter names in the full course) is just "Start Here" and the title card shows no episode number.
- **FR-002**: The episode MUST cover every section of the chapter, in order: "How every chapter is built"; "The running example: Sam's chatbot"; "The map"; "Notation used everywhere"; "How to use this guide with the code".
- **FR-003**: The episode MUST show every chapter figure through `FigureView`: 1. Figures with several panels MUST get one beat per panel or step, with a spotlight or camera on the part being narrated.
- **FR-004**: The episode MUST include every custom animation listed in User Story 2. Extra animations are allowed if the episode stays inside its WORDS range.
- **FR-005**: Every spoken or drawn number MUST be computed from: `llm_arch.budgets`: `LLAMA_3_1_8B`, `dense_param_breakdown(...)['total']`, `weight_memory_bytes`, `kv_cache_bytes_per_token`, `kv_cache_bytes`, `LONG_CONTEXT`, `H100_BYTES`, `conversations_that_fit`, or quoted from the chapter text.
- **FR-006**: Narration MUST total 900 to 1450 words (6 to 10 minutes), in beats of 2 to 5 spoken sentences, plain spoken English (Constitution III).
- **FR-007**: The episode MUST open with `V.card_episode` (title, subtitle, agenda), follow with the agenda beats, give each section a `V.card_section` with `section=`, end with a recap callout (`section="Recap"`) and an outro card naming the next episode.
- **FR-008**: Pronunciation fixes MUST go in `Episode.speech`. Candidates: Llama 3.1 8B reads fine; check 'BF16', 'KiB' (shared table already handles them).
- **FR-009**: The build MUST NOT modify any file outside the episode module, this spec folder, `video/build/epintro/` and `video/out/episode_intro.*` (Constitution V).
- **FR-010**: The build MUST produce `video/out/episode_intro.mp4` and `.srt` with `python video/make_episode.py intro` and write `report.md` in this folder.
- **FR-011**: `Status: Implemented` means the agent's own checks passed (tests, contact sheets, ffprobe); it is not approval. `report.md` MUST end with a "Review notes" list of 3 to 5 timestamps a human reviewer should watch (hardest animations, uncertain pronunciations). If this is the first episode to finish, it is the maintainer's review sample (Clarifications 2026-12-10).
- **FR-012**: The episode MUST NOT credit or name the source YouTube video or its author, in narration or on screen, and MUST NOT show the chapter subtitle's source-video timestamps (e.g. "Video 01:31-21:36"). Where the guide hedges ("the video claims", "as given in the video"), the narration hedges neutrally ("as reported", "according to the published claims"). Attribution lives in the README and the PDF.
- **FR-013**: Status moves Draft → Implemented (finished: tests pass, `episode_intro.mp4` rendered) or Draft → Blocked. An agent that cannot finish MUST tick only the tasks it completed, set Status to `Blocked`, and write in `report.md` what failed (command, error, last completed task). A resumed agent MUST continue from the first unticked task, reusing existing work rather than starting over. The runner retries a failed episode once; a second failure stays Blocked for the maintainer.

### Key Entities

- **Beat**: one narration passage plus one visual; optional `section` starts a chapter marker.
- **Visual**: `Still` (slides and cards), `FigureView` (guide figure with camera and spotlight), `Anim` (custom animation).
- **Chapter inventory**: the guide content this episode must cover (below).

## Chapter inventory (from the guide's own code)

### Opening (before the first section)
- Callout (idea): The one idea of the whole guide : Almost every large language model released since 2019 is **still GPT-2's block**: attention, then an MLP, stacked dozens of times…

### How every chapter is built
- Steps list (5 items): **The problem.** What goes wrong, or what costs too much, with the part we have now.

### The running example: Sam's chatbot
- (prose only)

### The map
- **Figure 1**: The GPT block and where each chapter's swap plugs in. Coloured chips at the bottom are the three budgets.

### Notation used everywhere
- Table: symbol / meaning / Llama 3.1 8B (9 rows)

### How to use this guide with the code
- Code listing (5 lines)

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: `python -m pytest tests/test_16_video_episodes.py -q`, with `VIDEO_EPISODES=intro` in the environment (the runner sets it), passes (metadata, length, every figure shown, every beat renders).
- **SC-002**: The rendered episode lasts 6 to 10 minutes; audio and video durations differ by under 0.1 s.
- **SC-003**: Contact-sheet review finds zero clipped or overlapping text, zero spotlights off target.
- **SC-004**: All 1 chapter figures and all 2 listed animations appear in the render.
- **SC-005**: Every acronym in the narration is either pronounced correctly by default or has an `Episode.speech` entry.

## Assumptions

- The pipeline in `video/tutor/` and the approved Episode 0 define format, voice (Kokoro `af_heart`, 1.0) and style.
- The guide chapter and `src/llm_arch/` are correct; the episode explains them and does not change them.
- Other episodes are being built at the same time by other agents; nothing here depends on them.
