# Tasks: Episode 01 · The GPT-2 block, step by step

**Input**: Design documents from `/specs/004-ep01-gpt2-block/`

**Prerequisites**: plan.md, spec.md (both present)

**Tests**: requested (Constitution VI): the generic episode tests in `tests/test_16_video_episodes.py`.

## Format: `[ID] [P?] [Story] Description`

## Phase 1: Setup

- [X] T001 Read `.specify/memory/constitution.md`, this folder's spec.md and plan.md, and the reference episode `video/episodes/ep00_foundations.py` end to end
- [X] T002 [P] Read the chapter source `scripts/guide/ch_basics.py` (function `gpt_block`) and the `src/llm_arch/` functions listed in spec FR-005
- [X] T003 [P] Render the chapter's figures alone to learn their layout: `python -c` with `tutor.visuals.figure_image(record(CHAPTER).figure_by_tag(tag))` saved under `video/build/ep01/figs/`; view them as images to plan `cam`/`spot` rectangles

## Phase 2: Foundational (test first)

- [X] T004 Create `video/episodes/ep01_gpt2_block.py` with KEY/ORDER/CHAPTER/WORDS and a `build()` that returns only the title card and agenda beats
- [X] T005 Run `python -m pytest tests/test_16_video_episodes.py -q` and confirm it FAILS (length and missing figures): this is the red test

**Checkpoint**: skeleton imports, tests fail for the right reasons

## Phase 3: User Story 1 - Narrated walk-through (Priority: P1) 🎯 MVP

**Goal**: every part of the chapter taught step by step with every figure shown

**Independent Test**: `python -m pytest tests/test_16_video_episodes.py -q` passes

- [X] T006 [US1] Write the opening beats after the agenda: first a "last time" bridge of 20 to 40 seconds (about 50 to 100 words) that recaps the 1 to 3 earlier ideas this episode needs and names the episode each came from, then the opening content (no section card; show figure(s) 1.1 with spotlight/camera beats; cover every opening inventory item listed in spec.md)
- [X] T007 [US1] Write the beats for "1.1 Step 1: look up tokens, add positions" (section card with `section=`; show figure(s) 1.2 with spotlight/camera beats; cover every inventory item listed for it in spec.md)
- [X] T008 [US1] Write the beats for "1.2 Step 2: attention, the part where tokens talk" (section card with `section=`; show figure(s) 1.3, 1.4 with spotlight/camera beats; cover every inventory item listed for it in spec.md)
- [X] T009 [US1] Write the beats for "1.3 Step 3: many heads look for different things" (section card with `section=`; show figure(s) 1.5 with spotlight/camera beats; cover every inventory item listed for it in spec.md)
- [X] T010 [US1] Write the beats for "1.4 Step 4: the MLP, where each token thinks alone" (section card with `section=`; show figure(s) 1.6 with spotlight/camera beats; cover every inventory item listed for it in spec.md)
- [X] T011 [US1] Write the beats for "1.5 Step 5: the residual stream and LayerNorm" (section card with `section=`; show figure(s) 1.7 with spotlight/camera beats; cover every inventory item listed for it in spec.md)
- [X] T012 [US1] Write the beats for "1.6 Step 6: from the last vector to the next token" (section card with `section=`; show figure(s) 1.8 with spotlight/camera beats; cover every inventory item listed for it in spec.md)
- [X] T013 [US1] Write the beats for "1.7 Step 7: writing text, and why the KV cache exists" (section card with `section=`; show figure(s) 1.9 with spotlight/camera beats; cover every inventory item listed for it in spec.md)
- [X] T014 [US1] Write the beats for "1.8 Counting GPT-2 small's 124,439,808 parameters" (section card with `section=`; cover every inventory item listed for it in spec.md)
- [X] T015 [US1] Write the recap callout (`section="Recap"`) and the outro card naming: Episode 2 · The three budgets
- [X] T016 [US1] Run the episode tests until they pass; check the word count is inside WORDS

**Checkpoint**: US1 complete; the episode is watchable without animations

## Phase 4: User Story 2 - Animations (Priority: P2)

**Goal**: the chapter's hardest mechanisms unfold on screen

- [X] T017 [US2] Animation (required): Attention step by step on TinyGPT2's real numbers: the score matrix fills cell by cell, the causal mask greys out the future, each row is softmaxed, then the output row is built as a weighted sum of value rows. Write it as an `Anim` function with numbers from the code; replace or follow the matching static beat
- [X] T018 [US2] Animation (required): The residual highway: one token's vector (bars) passing through the layers, each half-block adding a small edit. Write it as an `Anim` function with numbers from the code; replace or follow the matching static beat
- [X] T019 [US2] Animation (required): Generation with a KV cache: each step computes one new query and appends one new row to K and V, while the old rows are reused (contrast with recomputing everything). Write it as an `Anim` function with numbers from the code; replace or follow the matching static beat
- [X] T020 [US2] Animation (required): Parameter counter: the GPT-2 small parameter table stacks into a bar that ticks up to 124,439,808. Write it as an `Anim` function with numbers from the code; replace or follow the matching static beat
- [X] T021 [US2] Re-run the episode tests (every beat renders at p=0 and p=1)

## Phase 5: User Story 3 - Navigation, captions, delivery (Priority: P3)

- [X] T022 [US3] `python video/make_episode.py 01 --stills` then `python video/contact_sheet.py 01`; open EVERY sheet with the Read tool and fix clipped/overlapping text, off-target spotlights, bad crops
- [X] T023 [US3] Read the whole narration aloud in your head: add `Episode.speech` entries for every acronym or symbol the voice will misread (spec FR-008); remove any markup
- [X] T024 [US3] Source check (spec FR-012): search the module's narration and slide text for "video", the source's author or title, and timestamps like 01:31; remove them (hedge neutrally instead). The title-card subtitle MUST NOT reuse the chapter subtitle's "Video …" part
- [X] T025 [US3] Full render: `python video/make_episode.py 01` (one at a time; waits for a render slot)
- [X] T026 [US3] Verify with ffprobe: duration in range, audio and video durations within 0.1 s, chapters = sections + Introduction + Recap; extract 4 frames mid-animation with ffmpeg and view them

## Phase 6: Polish & report

- [X] T027 Write `report.md` in this folder: duration, beats, words, figures shown, animations, pronunciation entries, anything a maintainer should fix in shared code; end with a "Review notes" list of 3 to 5 timestamps a reviewer should watch (spec FR-011)
- [X] T028 Set spec.md **Status** to `Implemented` and tick every task in this file. If you cannot finish: tick only completed tasks, set Status to `Blocked`, and record the failure in report.md (spec FR-013)

## Dependencies & Execution Order

- Setup → Foundational → US1 → US2 → US3 → Polish. Tasks marked [P] in Setup can run together.
- All work is in one module, so story tasks run in sequence.
- This feature is independent of every other episode feature; it can run in parallel with them.
