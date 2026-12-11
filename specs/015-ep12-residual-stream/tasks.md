# Tasks: Episode 12 · Rewiring the residual stream: mHC and attention residuals

**Input**: Design documents from `/specs/015-ep12-residual-stream/`

**Prerequisites**: plan.md, spec.md (both present)

**Tests**: requested (Constitution VI): the generic episode tests in `tests/test_16_video_episodes.py`.

## Format: `[ID] [P?] [Story] Description`

## Phase 1: Setup

- [X] T001 Read `.specify/memory/constitution.md`, this folder's spec.md and plan.md, and the reference episode `video/episodes/ep00_foundations.py` end to end
- [X] T002 [P] Read the chapter source `scripts/guide/ch_frontier.py` (function `residual_stream`) and the `src/llm_arch/` functions listed in spec FR-005
- [X] T003 [P] Render the chapter's figures alone to learn their layout: `python -c` with `tutor.visuals.figure_image(record(CHAPTER).figure_by_tag(tag))` saved under `video/build/ep12/figs/`; view them as images to plan `cam`/`spot` rectangles

## Phase 2: Foundational (test first)

- [X] T004 Create `video/episodes/ep12_residual_stream.py` with KEY/ORDER/CHAPTER/WORDS and a `build()` that returns only the title card and agenda beats
- [X] T005 Run `python -m pytest tests/test_16_video_episodes.py -q` and confirm it FAILS (length and missing figures): this is the red test

**Checkpoint**: skeleton imports, tests fail for the right reasons

## Phase 3: User Story 1 - Narrated walk-through (Priority: P1) 🎯 MVP

**Goal**: every part of the chapter taught step by step with every figure shown

**Independent Test**: `python -m pytest tests/test_16_video_episodes.py -q` passes

- [X] T006 [US1] Write the beats for "12.1 The problem: every edit is added at weight exactly 1" (section card with `section=`; show figure(s) 12.1 with spotlight/camera beats; cover every inventory item listed for it in spec.md)
- [X] T007 [US1] Write the beats for "12.2 Hyper-connections: four lanes instead of one" (section card with `section=`; show figure(s) 12.2 with spotlight/camera beats; cover every inventory item listed for it in spec.md)
- [X] T008 [US1] Write the beats for "12.3 mHC: only allow junctions that cannot amplify (DeepSeek V4)" (section card with `section=`; show figure(s) 12.3, 12.4 with spotlight/camera beats; cover every inventory item listed for it in spec.md)
- [X] T009 [US1] Write the beats for "12.4 Attention residuals: each layer chooses what to read (Kimi K3)" (section card with `section=`; show figure(s) 12.5 with spotlight/camera beats; cover every inventory item listed for it in spec.md)
- [X] T010 [US1] Write the recap callout (`section="Recap"`) and the outro card naming: Episode 13 · New lookup and new output: Engram, MTP, diffusion
- [X] T011 [US1] Run the episode tests until they pass; check the word count is inside WORDS

**Checkpoint**: US1 complete; the episode is watchable without animations

## Phase 4: User Story 2 - Animations (Priority: P2)

**Goal**: the chapter's hardest mechanisms unfold on screen

- [X] T012 [US2] Animation (required): Growing stream: the residual vector's length after each of 64 layers (plain residual stream). Write it as an `Anim` function with numbers from the code; replace or follow the matching static beat
- [X] T013 [US2] Animation (required): Sinkhorn-Knopp: a 4 by 4 matrix alternately normalising rows and columns until every row and column sums to 1. Write it as an `Anim` function with numbers from the code; replace or follow the matching static beat
- [X] T014 [US2] Animation (required): Amplification race: the product of 64 slightly-too-big junctions blowing up versus mHC junctions staying flat. Write it as an `Anim` function with numbers from the code; replace or follow the matching static beat
- [X] T015 [US2] Re-run the episode tests (every beat renders at p=0 and p=1)

## Phase 5: User Story 3 - Navigation, captions, delivery (Priority: P3)

- [X] T016 [US3] `python video/make_episode.py 12 --stills` then `python video/contact_sheet.py 12`; open EVERY sheet with the Read tool and fix clipped/overlapping text, off-target spotlights, bad crops
- [X] T017 [US3] Read the whole narration aloud in your head: add `Episode.speech` entries for every acronym or symbol the voice will misread (spec FR-008); remove any markup
- [X] T018 [US3] Source check (spec FR-012): search the module's narration and slide text for "video", the source's author or title, and timestamps like 01:31; remove them (hedge neutrally instead). The title-card subtitle MUST NOT reuse the chapter subtitle's "Video …" part
- [X] T019 [US3] Full render: `python video/make_episode.py 12` (one at a time; waits for a render slot)
- [X] T020 [US3] Verify with ffprobe: duration in range, audio and video durations within 0.1 s, chapters = sections + Introduction + Recap; extract 4 frames mid-animation with ffmpeg and view them

## Phase 6: Polish & report

- [X] T021 Write `report.md` in this folder: duration, beats, words, figures shown, animations, pronunciation entries, anything a maintainer should fix in shared code; end with a "Review notes" list of 3 to 5 timestamps a reviewer should watch (spec FR-011)
- [X] T022 Set spec.md **Status** to `Implemented` and tick every task in this file. If you cannot finish: tick only completed tasks, set Status to `Blocked`, and record the failure in report.md (spec FR-013)

## Dependencies & Execution Order

- Setup → Foundational → US1 → US2 → US3 → Polish. Tasks marked [P] in Setup can run together.
- All work is in one module, so story tasks run in sequence.
- This feature is independent of every other episode feature; it can run in parallel with them.
