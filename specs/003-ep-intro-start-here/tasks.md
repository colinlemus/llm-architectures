# Tasks: Episode intro · Start Here

**Input**: Design documents from `/specs/003-ep-intro-start-here/`

**Prerequisites**: plan.md, spec.md (both present)

**Tests**: requested (Constitution VI): the generic episode tests in `tests/test_16_video_episodes.py`.

## Format: `[ID] [P?] [Story] Description`

## Phase 1: Setup

- [X] T001 Read `.specify/memory/constitution.md`, this folder's spec.md and plan.md, and the reference episode `video/episodes/ep00_foundations.py` end to end
- [X] T002 [P] Read the chapter source `scripts/guide/ch_basics.py` (function `start_here`) and the `src/llm_arch/` functions listed in spec FR-005
- [X] T003 [P] Render the chapter's figures alone to learn their layout: `python -c` with `tutor.visuals.figure_image(record(CHAPTER).figure_by_tag(tag))` saved under `video/build/epintro/figs/`; view them as images to plan `cam`/`spot` rectangles

## Phase 2: Foundational (test first)

- [X] T004 Create `video/episodes/epintro_start_here.py` with KEY/ORDER/CHAPTER/WORDS and a `build()` that returns only the title card and agenda beats
- [X] T005 Run `python -m pytest tests/test_16_video_episodes.py -q` and confirm it FAILS (length and missing figures): this is the red test

**Checkpoint**: skeleton imports, tests fail for the right reasons

## Phase 3: User Story 1 - Narrated walk-through (Priority: P1) 🎯 MVP

**Goal**: every part of the chapter taught step by step with every figure shown

**Independent Test**: `python -m pytest tests/test_16_video_episodes.py -q` passes

- [X] T006 [US1] Write the opening beats after the agenda: the opening content (no section card; cover every opening inventory item listed in spec.md)
- [X] T007 [US1] Write the beats for "How every chapter is built" (section card with `section=`; cover every inventory item listed for it in spec.md)
- [X] T008 [US1] Write the beats for "The running example: Sam's chatbot" (section card with `section=`; cover every inventory item listed for it in spec.md)
- [X] T009 [US1] Write the beats for "The map" (section card with `section=`; show figure(s) 1 with spotlight/camera beats; cover every inventory item listed for it in spec.md)
- [X] T010 [US1] Write the beats for "Notation used everywhere" (section card with `section=`; cover every inventory item listed for it in spec.md)
- [X] T011 [US1] Write the beats for "How to use this guide with the code" (section card with `section=`; cover every inventory item listed for it in spec.md)
- [X] T012 [US1] Write the recap callout (`section="Recap"`) and the outro card naming: Episode 0 · Foundations
- [X] T013 [US1] Run the episode tests until they pass; check the word count is inside WORDS

**Checkpoint**: US1 complete; the episode is watchable without animations

## Phase 4: User Story 2 - Animations (Priority: P2)

**Goal**: the chapter's hardest mechanisms unfold on screen

- [X] T014 [US2] Animation (required): Sam's GPU filling up: an 80 GB bar fills with the 16 GB of weights, then 17 GB conversation blocks drop in until it is full, with a live count (compute with `budgets.conversations_that_fit`). Write it as an `Anim` function with numbers from the code; replace or follow the matching static beat
- [X] T015 [US2] Animation (required): The course roadmap: five arcs (Foundations 0-2, Better attention 3-7, Fixed and sparse memory 8-9, Experts 10-11, Frontier 12-14) appear one by one on a timeline, each tagged with the budget it attacks. Write it as an `Anim` function with numbers from the code; replace or follow the matching static beat
- [X] T016 [US2] Re-run the episode tests (every beat renders at p=0 and p=1)

## Phase 5: User Story 3 - Navigation, captions, delivery (Priority: P3)

- [X] T017 [US3] `python video/make_episode.py intro --stills` then `python video/contact_sheet.py intro`; open EVERY sheet with the Read tool and fix clipped/overlapping text, off-target spotlights, bad crops
- [X] T018 [US3] Read the whole narration aloud in your head: add `Episode.speech` entries for every acronym or symbol the voice will misread (spec FR-008); remove any markup
- [X] T019 [US3] Source check (spec FR-012): search the module's narration and slide text for "video", the source's author or title, and timestamps like 01:31; remove them (hedge neutrally instead). The title-card subtitle MUST NOT reuse the chapter subtitle's "Video …" part
- [X] T020 [US3] Full render: `python video/make_episode.py intro` (one at a time; waits for a render slot)
- [X] T021 [US3] Verify with ffprobe: duration in range, audio and video durations within 0.1 s, chapters = sections + Introduction + Recap; extract 4 frames mid-animation with ffmpeg and view them

## Phase 6: Polish & report

- [X] T022 Write `report.md` in this folder: duration, beats, words, figures shown, animations, pronunciation entries, anything a maintainer should fix in shared code; end with a "Review notes" list of 3 to 5 timestamps a reviewer should watch (spec FR-011)
- [X] T023 Set spec.md **Status** to `Implemented` and tick every task in this file. If you cannot finish: tick only completed tasks, set Status to `Blocked`, and record the failure in report.md (spec FR-013)

## Dependencies & Execution Order

- Setup → Foundational → US1 → US2 → US3 → Polish. Tasks marked [P] in Setup can run together.
- All work is in one module, so story tasks run in sequence.
- This feature is independent of every other episode feature; it can run in parallel with them.
