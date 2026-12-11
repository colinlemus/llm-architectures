# Feature Specification: Video tutorial pipeline

**Feature Branch**: `001-video-pipeline`

**Created**: 2026-12-10

**Status**: Implemented

**Input**: User description: "Convert the PDF guide into an end-to-end in-depth video tutorial, narrated with Kokoro, with captions; episodes built in parallel and combined into one video."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Author an episode as code (Priority: P1)
An author writes `video/episodes/ep<KEY>_<slug>.py` (beats = narration + visual) and renders it with one command.

**Independent Test**: `python video/make_episode.py 00` produces `video/out/episode_00.mp4`.

**Acceptance Scenarios**:
1. **Given** an episode module, **When** `make_episode.py <KEY> --stills` runs, **Then** one PNG per beat is written in seconds.
2. **Given** an episode module, **When** `make_episode.py <KEY>` runs, **Then** an MP4 with narration, burned-in captions, chapters and a sidecar SRT is written.

### User Story 2 - Build episodes in parallel (Priority: P1)
Several agents build different episodes at once without touching each other's files.

**Acceptance Scenarios**:
1. **Given** a half-written episode Y, **When** episode X is tested or rendered, **Then** Y is never imported (`VIDEO_EPISODES`, `registry.discover(keys)`).
2. **Given** many simultaneous full renders, **When** more than 4 start, **Then** the rest wait for a render slot.
3. **Given** two renders synthesising the same sentence, **When** both write the TTS cache, **Then** writes are atomic.

### User Story 3 - Join the course (Priority: P2)
`python video/make_series.py` joins every episode, in ORDER, into one MP4 with prefixed chapters and merged captions.

## Requirements *(mandatory)*
- **FR-001**: Reuse the guide's figure code exactly (`tutor.recorder.record`).
- **FR-002**: Kokoro voice `af_heart` at 1.0, per-sentence cache, per-episode pronunciations (`Episode.speech`).
- **FR-003**: Burned-in captions (≤2 lines of 42 characters, balanced, gaps bridged), soft subtitle track, `.srt`, chapters.
- **FR-004**: Episodes are discovered by file name; KEY must match the file name.
- **FR-005**: The series join refuses mismatched encodings and missing episodes (unless `--partial`).

## Success Criteria *(mandatory)*
- **SC-001**: `tests/test_15_video_pipeline.py` and `tests/test_16_video_episodes.py` pass.
- **SC-002**: Episode 0 renders an 11-minute episode in about 4 minutes, with audio and video durations equal within 0.1 s.

## Implementation
`video/tutor/{core,recorder,visuals,tts,episode,registry,slots}.py`, `video/make_episode.py`,
`video/make_series.py`, `video/contact_sheet.py`, `scripts/make_video_specs.py`, `scripts/video_spec_data.py`.
