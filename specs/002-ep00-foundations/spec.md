# Feature Specification: Episode 00 · Foundations (reference episode)

**Feature Branch**: `002-ep00-foundations`

**Created**: 2026-12-10

**Status**: Implemented (approved pilot; the reference for every other episode)

**Input**: User description: "Pilot episode for guide Chapter 0 so voice, pacing and look can be approved before the rest are built."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Learn the five foundations (Priority: P1)
Tokens become vectors; dot products score matches; a matrix multiply is many dot products (2 FLOPs per
weight); softmax turns scores into shares; bytes, FLOPs and the prefill/decode phases.

**Independent Test**: `VIDEO_EPISODES=00 python -m pytest tests/test_16_video_episodes.py -q`.

## What makes it the reference
- 40 beats, about 1,750 words, 11.0 minutes, 7 chapters, 173 caption cards.
- All 5 chapter figures shown, with spotlight and camera beats.
- 6 custom animations: dot-product sum, rotating key, column-by-column matmul, softmax morph,
  temperature sweep, decode loop with KV cache.
- Every number computed (`budgets.dense_param_breakdown(...)["total"]`, a regression test guards the
  double-count bug).

## Implementation
`video/episodes/ep00_foundations.py` → `video/out/episode_00.mp4` (+ `.srt`).
