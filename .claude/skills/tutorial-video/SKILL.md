---
name: tutorial-video
description: Turn the LLM Architectures PDF guide into long-form narrated tutorial episodes (MP4 + captions + chapters). Use when asked to write, revise, or render a video episode of the guide.
---

# Tutorial video episodes from the guide

The pipeline lives in `video/`. It reuses the guide's own figure code (`scripts/guide/ch_*.py`),
so every picture in a video is identical to the PDF, and every number is computed by `src/llm_arch`.

## Pieces
- `video/tutor/core.py`: timing, captions (SRT), chapters (ffmetadata), and `SPEECH`, the pronunciation table.
- `video/tutor/recorder.py`: `record(chapter_fn)` runs a guide chapter against a fake doc and keeps
  its blocks; `doc.figure_by_tag("3.2")` gives a figure you can show.
- `video/tutor/visuals.py`: the frame template, title and section cards, and slides
  (`slide_equation`, `slide_list`, `slide_callout`, `slide_table`, `slide_code`, `slide_statement`),
  plus `figure_image` and `view_figure` (the camera and spotlight).
- `video/tutor/tts.py`: Kokoro narration (local, voice `af_heart`), cached per sentence in `video/build/tts_cache`.
- `video/tutor/episode.py`: `Episode.add(say, visual, section=None)` and `render()`.
- `video/episodes/ep<KEY>_<slug>.py`: one module per episode, defining `KEY`, `ORDER`, `CHAPTER`, optionally
  `WORDS`, and `build()`. Discovered by file name (`tutor/registry.py`); there is no list to edit.

## Writing an episode
1. Record the chapter: `doc = record(ch_xxx.fn)`. Take figures by tag.
2. Each beat is one narration passage (2 to 5 sentences) plus one visual:
   - `Still(lambda: V.slide_...(...))` for a slide; add `full=True` for cards.
   - `FigureView(block, cam=(x0,y0,x1,y1), spot=(...))`. Rects are fractions of the figure, measured from the top-left.
     Consecutive views of the same figure glide between cameras and spotlights.
   - `Anim(fn, dur="beat"|seconds, fps=15)`, where `fn(slide, p)` draws in inches on a 17.8 × 8.9 in canvas.
3. Narration is plain spoken English: no markup, `$`, or backticks (checked). Write numbers the
   way they should be said when that matters ("four thousand and ninety six"). Add new jargon to `SPEECH`.
4. Pass `section="N.M  Title"` on the first beat of each part. That sets the header and a chapter marker.
5. Take numbers from the code (`llm_arch.budgets` etc.), not by hand. Check dicts for `total` keys.

## Rendering
```
python video/make_episode.py KEY --stills   # one PNG per beat in video/build/epKEY/stills (seconds)
python video/contact_sheet.py KEY           # tile stills for review
python video/make_episode.py KEY            # MP4 + SRT in video/out/ (waits for one of 4 render slots)
python video/make_series.py                 # join all episodes into the full-course MP4
```
Captions are burned into the picture by default (this ffmpeg has no libass, so `visuals.burn_caption`
draws them with PIL). Use `--no-captions` to turn that off. The soft subtitle track and `.srt` are always written.
Always look at the stills (as contact sheets) before the full render. Look for clipped text, spotlight
boxes that miss their target, and camera crops that cut through labels.
Tests: `python -m pytest tests/test_15_video_pipeline.py -q`; per episode:
`VIDEO_EPISODES=KEY python -m pytest tests/test_16_video_episodes.py -q` (every chapter figure shown, length, renders).

## Parallel builds with Spec Kit
Every episode is a feature in `specs/NNN-ep<KEY>-*/` under `.specify/memory/constitution.md`.
`video/run_agents.sh` runs one headless agent per Draft episode spec; `specs/018-full-course-assembly` joins them.
Regenerate specs with `python scripts/make_video_specs.py` (episode teaching plans: `scripts/video_spec_data.py`).
