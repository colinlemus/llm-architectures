# Feature Specification: Episode 07 · Sliding windows, chunks and attention sinks

**Feature Branch**: `010-ep07-windows-sinks`

**Created**: 2026-12-10

**Status**: Implemented

**Input**: User description: "Turn guide chapter `ch_attention.windows_and_sinks` (Sliding windows, chunks and attention sinks) into an in-depth narrated tutorial episode (10 to 15 minutes) that matches the approved Episode 0 pilot, built independently of the other episodes so all can be built in parallel and joined into one video."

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

**Independent Test**: `python -m pytest tests/test_16_video_episodes.py -q` passes, and `python video/make_episode.py 07` produces `video/out/episode_07.mp4`.

**Acceptance Scenarios**:

1. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: Masks decide who may read whom: causal, sliding window, chunked.
2. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: Why windows still work: interleave a few full-attention layers (layer recipes; Gemma 3's ratio).
3. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: Windowed layers cap their cache; only the full layers keep growing.
4. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: The trap: attention sinks. Softmax must spend all its attention, so a head with nothing to read dumps it on token 0, and evicting token 0 breaks the model.
5. **Given** a learner at this point in the course, **When** the episode reaches this part, **Then** it teaches: Three fixes: StreamingLLM (never evict the first tokens), a learned sink (an empty chair), gated attention.
6. **Given** a viewer who jumps straight to this episode (or to it in the joined video), **When** the episode opens, **Then** a "last time" bridge of 20 to 40 seconds (about 50 to 100 words) that recaps the 1 to 3 earlier ideas this episode needs and names the episode each came from before new material starts.

---

### User Story 2 - Build intuition from animations (Priority: P2)

The hardest mechanisms of the chapter unfold on screen as custom animations, so the learner sees the process happen rather than reading a static diagram.

**Why this priority**: Animations are what a video adds over the PDF; they make the hard steps click.

**Independent Test**: The stills and the rendered episode show each animation below, with numbers matching the project's code.

**Acceptance Scenarios**:

1. **Given** the relevant section, **When** it plays, **Then** the viewer sees: Window sweep: a reading token moves down the sequence and its blue window of readable tokens slides with it, compared with the causal and chunked masks.
2. **Given** the relevant section, **When** it plays, **Then** the viewer sees: Reach through layers: how far information can travel after each layer when windowed layers are interleaved with occasional full layers.
3. **Given** the relevant section, **When** it plays, **Then** the viewer sees: Sink soaking: a sink logit slider rises, the sink's share grows, and the head's output fades toward silence.

---

### User Story 3 - Navigate, read along, and continue (Priority: P3)

The learner can jump to any part using chapter markers, read burned-in captions that match the narration, and is told what comes next.

**Why this priority**: Navigation and captions matter for a multi-hour course, but only after the content exists.

**Independent Test**: ffprobe shows one chapter per section plus Introduction and Recap; the SRT matches the narration; the last beat names the next episode.

**Acceptance Scenarios**:

1. **Given** the rendered MP4, **When** opened in QuickTime or VLC, **Then** the chapter list shows Introduction, each section below, and Recap.
2. **Given** any moment of narration, **When** a sentence is spoken, **Then** its caption is on screen (burned in), at most 2 lines, never a single orphaned word.
3. **Given** the end of the episode, **When** the outro plays, **Then** it names: Episode 8 · Fixed-size memory: linear attention, DeltaNet, Mamba, hybrids.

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

- **FR-001**: The episode MUST live in `video/episodes/ep07_windows_sinks.py` and define `KEY = "07"`, `ORDER = 7`, `CHAPTER = ch_attention.windows_and_sinks`, `WORDS = (1500, 2150)` and `build()`.
- **FR-002**: The episode MUST cover every section of the chapter, in order: "7.1  Masks decide who may read whom"; "7.2  Why it still works: interleave a few full layers"; "7.3  The trap: attention sinks"; "7.4  Three fixes".
- **FR-003**: The episode MUST show every chapter figure through `FigureView`: 7.1, 7.2, 7.3, 7.4, 7.5. Figures with several panels MUST get one beat per panel or step, with a spotlight or camera on the part being narrated.
- **FR-004**: The episode MUST include every custom animation listed in User Story 2. Extra animations are allowed if the episode stays inside its WORDS range.
- **FR-005**: Every spoken or drawn number MUST be computed from: `llm_arch.attention` (masks), `llm_arch.sinks`, chapter figures' data, or quoted from the chapter text.
- **FR-006**: Narration MUST total 1500 to 2150 words (10 to 15 minutes), in beats of 2 to 5 spoken sentences, plain spoken English (Constitution III).
- **FR-007**: The episode MUST open with `V.card_episode` (title, subtitle, agenda), follow with the agenda beats, then a "last time" bridge of 20 to 40 seconds (about 50 to 100 words) that recaps the 1 to 3 earlier ideas this episode needs and names the episode each came from, give each section a `V.card_section` with `section=`, end with a recap callout (`section="Recap"`) and an outro card naming the next episode.
- **FR-008**: Pronunciation fixes MUST go in `Episode.speech`. Candidates: StreamingLLM → 'streaming L L M'; GPT-OSS → 'G P T O S S'; MiMo → 'mee-mo'; Qwen → 'chwen'.
- **FR-009**: The build MUST NOT modify any file outside the episode module, this spec folder, `video/build/ep07/` and `video/out/episode_07.*` (Constitution V).
- **FR-010**: The build MUST produce `video/out/episode_07.mp4` and `.srt` with `python video/make_episode.py 07` and write `report.md` in this folder.
- **FR-011**: `Status: Implemented` means the agent's own checks passed (tests, contact sheets, ffprobe); it is not approval. `report.md` MUST end with a "Review notes" list of 3 to 5 timestamps a human reviewer should watch (hardest animations, uncertain pronunciations). If this is the first episode to finish, it is the maintainer's review sample (Clarifications 2026-12-10).
- **FR-012**: The episode MUST NOT credit or name the source YouTube video or its author, in narration or on screen, and MUST NOT show the chapter subtitle's source-video timestamps (e.g. "Video 01:31-21:36"). Where the guide hedges ("the video claims", "as given in the video"), the narration hedges neutrally ("as reported", "according to the published claims"). Attribution lives in the README and the PDF.
- **FR-013**: Status moves Draft → Implemented (finished: tests pass, `episode_07.mp4` rendered) or Draft → Blocked. An agent that cannot finish MUST tick only the tasks it completed, set Status to `Blocked`, and write in `report.md` what failed (command, error, last completed task). A resumed agent MUST continue from the first unticked task, reusing existing work rather than starting over. The runner retries a failed episode once; a second failure stays Blocked for the maintainer.

### Key Entities

- **Beat**: one narration passage plus one visual; optional `section` starts a chapter marker.
- **Visual**: `Still` (slides and cards), `FigureView` (guide figure with camera and spotlight), `Anim` (custom animation).
- **Chapter inventory**: the guide content this episode must cover (below).

## Chapter inventory (from the guide's own code)

### 7.1  Masks decide who may read whom
- **Figure 7.1**: Each row is a reading token, each column a token it may read (blue). 16 tokens, drawn by the project's mask functions.
- Bullets list (2 items): **Sliding window**: each token reads only the last w tokens. The cache stops growing at w tokens per layer, a…
- Callout (test): Proved by the tests : `test_sliding_window_reads_at_most_window_tokens`

### 7.2  Why it still works: interleave a few full layers
- **Figure 7.2**: Layer recipes from the video. Gemma 3's report: perplexity barely moves even at a 7:1 ratio, while the cache of the windowed layers stops growing.
- **Figure 7.3**: Windowed layers cap their cache; only the full layers keep growing. (Illustration: Sam's 32-layer GQA model with each recipe applied.)
- Callout (warn): Watch out : Windows are not free. Mistral Large 4 used windows of 512 in 3 of 4 layers, did worse on long agentic tasks such as SWE-bench, an…

### 7.3  The trap: attention sinks
- **Figure 7.4**: A head with nothing to read (all real scores ≈ 0, token 0 learned to score +4). Middle: rows whose window has slid past token 0 must spread their attention over tokens they don't need. Right: keeping the first token res…

### 7.4  Three fixes
- Subsection: Fix 1: StreamingLLM (2023), never evict the first tokens
- Callout (test): Proved by the tests : `test_streaming_llm_keeps_the_first_tokens_forever`
- Subsection: Fix 2: a learned sink, an empty chair (GPT-OSS, MiMo V2.6 Pro)
- Equation: `[w_1,\dots,w_t,\;w_{sink}] = \mathrm{softmax}([s_1,\dots,s_t,\;s_{sink}]),\qquad \mathrm{out} = \sum_j w_j v_j\quad(w_{sink}\;\mathrm{is\;d…`
- **Figure 7.5**: As the sink logit rises it soaks up attention and the head's output fades to silence: a head can now abstain.
- Callout (test): Proved by the tests : `test_learned_sink_soaks_up_leftover_attention`
- Subsection: Fix 3: gated attention (Qwen; NeurIPS 2025 best paper)
- Equation: `\mathrm{out}_h = \mathrm{Attention}_h(x)\;\odot\;\sigma(x\,W_{gate,h})`
- Callout (test): Proved by the tests : `test_gated_attention_can_silence_or_pass_a_head`

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: `python -m pytest tests/test_16_video_episodes.py -q`, with `VIDEO_EPISODES=07` in the environment (the runner sets it), passes (metadata, length, every figure shown, every beat renders).
- **SC-002**: The rendered episode lasts 10 to 15 minutes; audio and video durations differ by under 0.1 s.
- **SC-003**: Contact-sheet review finds zero clipped or overlapping text, zero spotlights off target.
- **SC-004**: All 5 chapter figures and all 3 listed animations appear in the render.
- **SC-005**: Every acronym in the narration is either pronounced correctly by default or has an `Episode.speech` entry.

## Assumptions

- The pipeline in `video/tutor/` and the approved Episode 0 define format, voice (Kokoro `af_heart`, 1.0) and style.
- The guide chapter and `src/llm_arch/` are correct; the episode explains them and does not change them.
- Other episodes are being built at the same time by other agents; nothing here depends on them.
