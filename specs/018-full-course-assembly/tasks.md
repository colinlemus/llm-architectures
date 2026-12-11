# Tasks: Full-course assembly

**Input**: `/specs/018-full-course-assembly/` | **Prerequisites**: every episode feature 003 to 017 Implemented

## Phase 1: Gate
- [x] T001 Confirm `python video/make_episode.py --list` shows all 16 episodes "rendered"
- [x] T002 Confirm every `specs/0{03..17}-*/spec.md` has `**Status**: Implemented` and a `report.md`; if any is `Blocked`, stop and list them with the failure from their `report.md`
- [x] T003 Run `python -m pytest -q` for the whole project; stop and report any failing episode
- [x] T003a Confirm `review.md` has `Approved sample: episode <KEY>`; if missing, stop and ask the maintainer to watch
  the first finished episode (see its `report.md` Review notes); if changes were requested, confirm they were applied

## Phase 2: User Story 1 - Join (Priority: P1) 🎯 MVP
- [x] T004 [US1] Run `python video/make_series.py`
- [x] T005 [US1] Verify the duration is the sum of the episode durations ±1 s and the chapter count is the sum of the episode chapter counts
- [x] T006 [US1] Extract a frame 5 s into every episode (using the offsets printed by make_series) and view them: each shows that episode's title card with a caption

## Phase 3: Report
- [x] T007 Write `report.md`: table of episode, minutes, start time, chapters; total runtime; issues
- [x] T008 Set spec.md Status to Implemented
