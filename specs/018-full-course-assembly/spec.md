# Feature Specification: Full-course assembly

**Feature Branch**: `018-full-course-assembly`

**Created**: 2026-12-10

**Status**: Implemented

**Input**: User description: "Combine all the episodes at the end into one video."

## Clarifications

### Session 2026-12-10

- Q: Should you review and approve each finished episode before it's joined into the full-course video? → A: B: agents self-check; the maintainer watches the first finished episode while the other agents keep building; the join waits for that sign-off
- Q: If an episode's agent fails (tests won't pass, the render crashes, or it stops partway), what should happen? → A: B: retry once automatically (a fresh agent resumes from tasks.md); if it fails again, mark it Blocked with a report; the join waits for every episode

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Watch the whole course as one video (Priority: P1)
A learner opens one file and watches Start Here, Episode 0 and Episodes 1 to 14 in order, jumping
between episodes and sections with chapter markers.

**Independent Test**: `video/out/LLM_Architectures_Full_Course.mp4` exists, plays, and its chapter
list starts with "Episode Intro · Start Here".

**Acceptance Scenarios**:
1. **Given** all 16 episodes rendered, **When** `python video/make_series.py` runs, **Then** one MP4 is written,
   its duration is the sum of the episodes (±1 s), and its chapters are every episode's chapters,
   prefixed with the episode.
2. **Given** the combined MP4, **When** a caption is checked at a random time in any episode, **Then** the
   burned-in caption and the merged soft-subtitle cue say the same thing.

### User Story 2 - Quality gate before joining (Priority: P1)
Nothing is joined until every episode feature is Implemented, the whole test suite passes, and the maintainer
has signed off on the review sample (the first episode to finish).

**Acceptance Scenarios**:
1. **Given** a missing episode or one whose spec Status is `Blocked`, **When** assembly starts, **Then** it stops and names the episode with the failure from its `report.md`; there is no partial join of the course.
2. **Given** an episode encoded differently, **When** joining, **Then** `make_series.py` refuses it.
3. **Given** all episodes Implemented but no sign-off in `review.md`, **When** assembly starts, **Then** it stops
   and asks for the review of the sample episode.

### Edge Cases
- The review asks for changes that apply to every episode (e.g. pacing, a pronunciation): amend the constitution
  or specs, re-run the affected episode agents, and re-render them before the join.
- An episode re-rendered after the join: re-run `make_series.py` (it rebuilds from the episode files).
- Very long output (about 3 hours): joined by stream copy, no re-encode, so there is no quality loss.

## Requirements *(mandatory)*
- **FR-001**: Order is each module's ORDER: intro (−1), 00, 01 … 14.
- **FR-002**: Output `video/out/LLM_Architectures_Full_Course.mp4` + `.srt`; chapters `Episode N · <section>`.
- **FR-003**: The maintainer's sign-off MUST be recorded in `specs/018-full-course-assembly/review.md` as a line
  `Approved sample: episode <KEY> (<date>)`, plus any requested changes. The sample is the first episode whose agent
  finished (first `done … rendered` line in `video/build/agents_run.log`).
- **FR-004**: Write `specs/018-full-course-assembly/report.md` with a table: episode, minutes, start time, chapters, report status.

## Success Criteria *(mandatory)*
- **SC-001**: `python -m pytest -q` passes for the whole project (all episodes imported together).
- **SC-002**: Duration equals the sum of the episode durations ±1 s; chapters equal the sum of the episode chapter counts.
- **SC-003**: Frames sampled 5 s into every episode show the right episode title card.
