# Tasks: Episode 03 · Better parts: positions, norms, MLP

**Input**: Design documents from `/specs/006-ep03-better-parts/`

**Prerequisites**: plan.md, spec.md (both present)

**Tests**: requested (Constitution VI): the generic episode tests in `tests/test_16_video_episodes.py`.

## Format: `[ID] [P?] [Story] Description`

## Phase 1: Setup

- [X] T001 Read `.specify/memory/constitution.md`, this folder's spec.md and plan.md, and the reference episode `video/episodes/ep00_foundations.py` end to end
- [X] T002 [P] Read the chapter source `scripts/guide/ch_attention.py` (function `better_parts`) and the `src/llm_arch/` functions listed in spec FR-005
- [X] T003 [P] Render the chapter's figures alone to learn their layout: `python -c` with `tutor.visuals.figure_image(record(CHAPTER).figure_by_tag(tag))` saved under `video/build/ep03/figs/`; view them as images to plan `cam`/`spot` rectangles

## Phase 2: Foundational (test first)

- [X] T004 Create `video/episodes/ep03_better_parts.py` with KEY/ORDER/CHAPTER/WORDS and a `build()` that returns only the title card and agenda beats
- [X] T005 Run `python -m pytest tests/test_16_video_episodes.py -q` and confirm it FAILS (length and missing figures): this is the red test

**Checkpoint**: skeleton imports, tests fail for the right reasons

## Phase 3: User Story 1 - Narrated walk-through (Priority: P1) 🎯 MVP

**Goal**: every part of the chapter taught step by step with every figure shown

**Independent Test**: `python -m pytest tests/test_16_video_episodes.py -q` passes

- [X] T006 [US1] Write the opening beats after the agenda: first a "last time" bridge of 20 to 40 seconds (about 50 to 100 words) that recaps the 1 to 3 earlier ideas this episode needs and names the episode each came from, then the opening content (no section card; cover every opening inventory item listed in spec.md)
- [X] T007 [US1] Write the beats for "3.1 The problem: attention cannot see word order" (section card with `section=`; show figure(s) 3.1 with spotlight/camera beats; cover every inventory item listed for it in spec.md)
- [X] T008 [US1] Write the beats for "3.2 GPT-2's answer: a learned table of positions" (section card with `section=`; cover every inventory item listed for it in spec.md)
- [X] T009 [US1] Write the beats for "3.3 RoPE: rotate queries and keys by their position" (section card with `section=`; show figure(s) 3.2, 3.3, 3.4 with spotlight/camera beats; cover every inventory item listed for it in spec.md)
- [X] T010 [US1] Write the beats for "3.4 LayerNorm → RMSNorm" (section card with `section=`; show figure(s) 3.5 with spotlight/camera beats; cover every inventory item listed for it in spec.md)
- [X] T011 [US1] Write the beats for "3.5 QK-Norm: stop one loud key from winning every match" (section card with `section=`; show figure(s) 3.6 with spotlight/camera beats; cover every inventory item listed for it in spec.md)
- [X] T012 [US1] Write the beats for "3.6 GELU MLP → SwiGLU" (section card with `section=`; show figure(s) 3.7 with spotlight/camera beats; cover every inventory item listed for it in spec.md)
- [X] T013 [US1] Write the beats for "3.7 Dropping the biases" (section card with `section=`; cover every inventory item listed for it in spec.md)
- [X] T014 [US1] Write the recap callout (`section="Recap"`) and the outro card naming: Episode 4 · Attention's two costs, and FlashAttention
- [X] T015 [US1] Run the episode tests until they pass; check the word count is inside WORDS

**Checkpoint**: US1 complete; the episode is watchable without animations

## Phase 4: User Story 2 - Animations (Priority: P2)

**Goal**: the chapter's hardest mechanisms unfold on screen

- [X] T016 [US2] Animation (required): RoPE clock: two number pairs drawn as hands rotating at different speeds as the position counter increases; then a query and key moved together keep the same angle between them, so the same score. Write it as an `Anim` function with numbers from the code; replace or follow the matching static beat
- [X] T017 [US2] Animation (required): Order blindness: shuffle the three words and watch the attention outputs shuffle identically (no positions), then add positions and watch them change. Write it as an `Anim` function with numbers from the code; replace or follow the matching static beat
- [X] T018 [US2] Animation (required): LayerNorm versus RMSNorm on one vector: centre then scale, versus scale only (arrow keeps direction). Write it as an `Anim` function with numbers from the code; replace or follow the matching static beat
- [X] T019 [US2] Animation (required): SwiGLU gate: the up row and the gate row computed from one token, multiplied cell by cell, then narrowed. Write it as an `Anim` function with numbers from the code; replace or follow the matching static beat
- [X] T020 [US2] Re-run the episode tests (every beat renders at p=0 and p=1)

## Phase 5: User Story 3 - Navigation, captions, delivery (Priority: P3)

- [X] T021 [US3] `python video/make_episode.py 03 --stills` then `python video/contact_sheet.py 03`; open EVERY sheet with the Read tool and fix clipped/overlapping text, off-target spotlights, bad crops
- [X] T022 [US3] Read the whole narration aloud in your head: add `Episode.speech` entries for every acronym or symbol the voice will misread (spec FR-008); remove any markup
- [X] T023 [US3] Source check (spec FR-012): search the module's narration and slide text for "video", the source's author or title, and timestamps like 01:31; remove them (hedge neutrally instead). The title-card subtitle MUST NOT reuse the chapter subtitle's "Video …" part
- [X] T024 [US3] Full render: `python video/make_episode.py 03` (one at a time; waits for a render slot)
- [X] T025 [US3] Verify with ffprobe: duration in range, audio and video durations within 0.1 s, chapters = sections + Introduction + Recap; extract 4 frames mid-animation with ffmpeg and view them

## Phase 6: Polish & report

- [X] T026 Write `report.md` in this folder: duration, beats, words, figures shown, animations, pronunciation entries, anything a maintainer should fix in shared code; end with a "Review notes" list of 3 to 5 timestamps a reviewer should watch (spec FR-011)
- [X] T027 Set spec.md **Status** to `Implemented` and tick every task in this file. If you cannot finish: tick only completed tasks, set Status to `Blocked`, and record the failure in report.md (spec FR-013)

## Dependencies & Execution Order

- Setup → Foundational → US1 → US2 → US3 → Polish. Tasks marked [P] in Setup can run together.
- All work is in one module, so story tasks run in sequence.
- This feature is independent of every other episode feature; it can run in parallel with them.
