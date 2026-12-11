# Implementation Plan: Full-course assembly

**Branch**: `018-full-course-assembly` | **Date**: 2026-12-10 | **Spec**: [spec.md](./spec.md)

## Summary
Gate on every episode being Implemented and on the maintainer's sign-off of the first finished episode
(`review.md`), then run the existing `video/make_series.py` (concat demuxer,
stream copy, merged chapters via `tutor.core.series_chapters`, merged SRT via `tutor.core.merge_srts`)
and verify the result.

## Technical Context
**Dependencies**: ffmpeg/ffprobe 8; `video/make_series.py` (already implemented and tested)  
**Constraints**: no re-encode; no edits to episode modules (report problems back to that episode's feature)

## Constitution Check
V (Isolation): this feature runs only after all episode features finish, so it may read everything; it writes only
`video/out/LLM_Architectures_Full_Course.*`, `video/build/series/` and this spec folder.

## Commands
```bash
python video/make_episode.py --list                 # every episode should say "rendered"
grep -l "Status\*\*: Implemented" specs/0*/spec.md  # every episode spec Implemented
python -m pytest -q
python video/make_series.py
ffprobe -v error -show_entries format=duration -show_chapters -of compact video/out/LLM_Architectures_Full_Course.mp4
```
