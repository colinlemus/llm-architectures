<!--
Sync Impact Report
Version: 0.0.0 → 1.0.0 (first ratified version)
Principles added: I–VIII (all new)
Templates checked: plan-template.md ✅ (Constitution Check reads this file), spec-template.md ✅, tasks-template.md ✅
Follow-up TODOs: none
-->
# LLM Architectures Video Course Constitution

This project turns `docs/LLM_Architectures_Guide.pdf` (built from `scripts/guide/`, every number computed by
`src/llm_arch/`, every claim tested in `tests/`) into a narrated video course: one episode per guide chapter,
joined at the end into one full-course video. Episode 0 (`video/episodes/ep00_foundations.py`,
`video/out/episode_00.mp4`) is the approved reference for look, voice, pacing and depth.

## Core Principles

### I. Faithful to the guide and the code (NON-NEGOTIABLE)
- Every episode teaches exactly one guide chapter (its `CHAPTER`) and shows **every figure** of that chapter
  at least once, through `FigureView` (enforced by `tests/test_16_video_episodes.py`).
- Every number that is spoken or drawn is computed from `src/llm_arch/` or comes from the chapter text
  itself. Never type a derived number by hand. Use the functions, and check dicts for `total` keys
  (Episode 0 once double counted `dense_param_breakdown` this way).
- No claims beyond the guide. If the guide hedges ("the video claims", "illustration"), the narration hedges too.

### II. Teach step by step
- An episode is a sequence of **beats**: one narration passage of 2 to 5 spoken sentences, plus one visual.
- Every abstract idea gets a concrete picture **and** a worked example with real numbers before it is generalised.
- Each part starts with a section card. The episode opens with a title card and agenda, and ends with a recap
  callout and an outro card naming the next episode.
- Use at least two custom animations (`Anim`) per episode, for the chapter's hardest mechanisms. Animations
  show a process unfolding (cells filling, bars morphing, vectors rotating), not a static slide.

### III. Narration is spoken English
- No markup, `$`, backticks or backslashes in narration (enforced by `check_speakable`).
- Write acronyms and numbers the way they should be heard when ambiguous. Pronunciation fixes go in the
  episode's own `Episode.speech` list (regex, spoken form); the shared `SPEECH` table is not edited.
- Plain, warm, direct teacher's voice: "we", short sentences, an everyday analogy where it helps.

### IV. Look before you render
- Before the full render, render stills (`--stills`), tile them (`video/contact_sheet.py`) and inspect every
  sheet as an image. Fix all clipped or overlapping text, spotlights that miss their target, camera crops
  that cut through labels, and empty or crowded slides.
- After the full render, verify with ffprobe: audio and video durations match, and chapters and
  subtitle streams are present.

### V. Isolation for parallel builds (NON-NEGOTIABLE)
- Episodes are built by independent agents at the same time. An agent may create or edit **only**:
  its episode module `video/episodes/ep<KEY>_<slug>.py`, its spec folder `specs/<NNN>-…/`, and generated
  files under `video/build/ep<KEY>/` and `video/out/episode_<KEY>.*`.
- Never edit shared code (`video/tutor/`, `video/*.py`, `scripts/`, `src/`, `tests/`, `.specify/`, other
  episodes). If shared code has a bug or lacks something, work around it inside the episode module and
  record the problem in the spec folder's `report.md`.
- Run tests with `VIDEO_EPISODES=<KEY>` so only your own episode is imported.

### VI. Test-first and green
- Create the episode module skeleton first and watch `tests/test_16_video_episodes.py` fail for it, then
  build until it passes. An episode is done only when its tests pass, its render succeeded, and its report is written.
- Python output uses `print()`, never logging libraries.

### VII. One series, one format
- Format: 1920×1080 at 30 fps, Kokoro voice `af_heart` at speed 1.0, burned-in captions, chapter markers, sidecar `.srt`.
  Do not change voice, speed, template or caption style per episode.
- Length: 8 to 16 minutes per episode (1,100 to 2,600 narration words) unless the episode sets its own `WORDS`
  range in its spec. Depth over brevity: it is a tutorial, not a trailer.

### VIII. Resource etiquette
- Full renders go through the shared render-slot lock (`make_episode.py` does this automatically, 4 slots).
  Don't start more than one full render at a time per agent, and never start servers or watchers.

## Workflow
`/speckit-specify` → `spec.md`, `/speckit-plan` → `plan.md`, `/speckit-tasks` → `tasks.md`, `/speckit-implement`.
Each episode feature also writes `report.md` (duration, beats, words, figures, animations, issues for maintainers).
The final feature (`018-full-course-assembly`) runs only after every episode feature is Implemented.

## Governance
This constitution overrides episode specs where they conflict. Amendments need the maintainer's approval
and a version bump (MAJOR: principle removed or redefined; MINOR: principle added; PATCH: wording).

**Version**: 1.0.0 | **Ratified**: 2026-12-10 | **Last Amended**: 2026-12-10
