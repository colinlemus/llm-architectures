# Implementation Plan: Episode 12 · Rewiring the residual stream: mHC and attention residuals

**Branch**: `015-ep12-residual-stream` | **Date**: 2026-12-10 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `specs/015-ep12-residual-stream/spec.md`

## Summary

Write `video/episodes/ep12_residual_stream.py`: a beat-by-beat narrated walk-through of guide chapter `ch_frontier.residual_stream` that reuses the chapter's own figures (recorded with `tutor.recorder.record`) and adds custom animations, then render it with the existing pipeline. No shared code changes.

## Technical Context

**Language/Version**: Python 3 (project venv/pyenv as already used)  
**Primary Dependencies**: matplotlib, Pillow, NumPy, Kokoro TTS (local), ffmpeg 8  
**Storage**: files only: `video/build/ep12/`, `video/out/episode_12.*`, shared TTS cache `video/build/tts_cache/` (atomic writes, safe to share)  
**Testing**: pytest; `python -m pytest tests/test_16_video_episodes.py -q`  
**Target Platform**: macOS (Apple silicon), 1920×1080 H.264 MP4  
**Project Type**: single project (content module in an existing pipeline)  
**Performance Goals**: stills in under a minute; full render in about 3 to 6 minutes (render-slot lock, 4 at once)  
**Constraints**: 1350 to 2000 narration words; every chapter figure shown; edit only own files  
**Scale/Scope**: one episode, about 35 to 60 beats

## Constitution Check

| Principle | How this plan satisfies it |
|---|---|
| I Faithful | Figures come from the chapter's own draw code; numbers come from `src/llm_arch/` (see spec FR-005) |
| II Step by step | Beats of 2 to 5 sentences; a worked example before each generalisation; every listed animation (FR-004) |
| III Spoken English | `check_speakable` enforced; pronunciations in `Episode.speech` |
| IV Look before render | Stills → contact sheets → fix → render → ffprobe |
| V Isolation | Only the episode module, this spec folder, own build/out files |
| VI Test-first | Skeleton first, watch the generic tests fail, then fill in |
| VII One format | No changes to voice, speed, template or captions |
| VIII Resources | One full render at a time through the slot lock |

## Project Structure

```text
specs/015-ep12-residual-stream/
├── spec.md   plan.md   tasks.md
└── report.md        # written at the end

video/episodes/ep12_residual_stream.py   # the only code file this feature creates

read-only references:
video/episodes/ep00_foundations.py   # approved reference episode: copy its structure
video/tutor/{episode,visuals,core,recorder}.py
scripts/guide/ch_frontier.py::residual_stream   # chapter source: text, figures, numbers
src/llm_arch/                        # numbers
```

## Episode outline (one row per chapter part)

| Part | Figures to show | Inventory items |
|---|---|---|
| 12.1 The problem: every edit is added at weight exactly 1 | 12.1 | 2 |
| 12.2 Hyper-connections: four lanes instead of one | 12.2 | 4 |
| 12.3 mHC: only allow junctions that cannot amplify (DeepSeek V4) | 12.3, 12.4 | 4 |
| 12.4 Attention residuals: each layer chooses what to read (Kimi K3) | 12.5 | 3 |

Suggested shape (adjust to the content): title card → 2 to 3 agenda beats → "last time" bridge (20 to 40 s, FR-007) → for each part: section card, the problem in plain words, the idea with an analogy, then step by step (figure beats with spotlights, equations, animations), the numbers, and what the tests prove → recap callout → outro card.

## Pipeline API (what the module may use)

```python
from guide import ch_frontier                  # the chapter's source (figures are reused exactly)
from tutor import visuals as V
from tutor.episode import Anim, Episode, FigureView, Still
from tutor.recorder import record

KEY, ORDER, CHAPTER = "12", 12, ch_frontier.residual_stream
WORDS = (1350, 2000)                         # narration word range checked by the tests

def build() -> Episode:
    doc = record(CHAPTER); fig = doc.figure_by_tag("3.2")      # KeyError if the tag is wrong
    ep = Episode("12", "Rewiring the residual stream: mHC and attention residuals", speech=[(r"\bGQA\b", "G Q A")])   # speech: example entry
    ep.add("spoken narration ...", visual, section="3.1  Title")   # section= starts a chapter marker
    return ep
```
Visuals (see `video/episodes/ep00_foundations.py` for working examples of every one):
- Full-frame cards: `Still(lambda: V.card_episode(num, title, subtitle, agenda, active=i), full=True)`,
  (write your own `subtitle`; never copy the chapter's "Video 01:31-…" subtitle, spec FR-012),
  `Still(lambda: V.card_section(kicker, title, line), full=True)`.
- Slides: `V.slide_equation(tex, caption)`, `V.slide_list(title, items, "steps"|"bullets", active=i)`,
  `V.slide_callout(kind, title, items)` (kinds: idea, analogy, warn, why, test, recap),
  `V.slide_table(header, rows, widths, highlight=i)`, `V.slide_code(text, title)`, `V.slide_statement(text, sub)`.
  Slide text supports `**bold**`, `*italic*`, `` `code` ``, `$math$`.
- `FigureView(fig_block, cam=(x0, y0, x1, y1), spot=(x0, y0, x1, y1))`: fractions of the trimmed figure,
  top-left origin. Consecutive views of the same figure glide between cameras and spotlights. Find
  coordinates from the stills, not by guessing.
- `Anim(fn, dur="beat" | seconds, fps=15, eased=False)`: `fn(s, p)` draws frame p ∈ [0, 1] on `s`, a
  `V.Slide` of 17.8 × 8.9 in (top-left origin, inches). Helpers: `s.text`, `s.rich`, `s.box`, `s.rect`, `s.badge`,
  `s.axes(x, y, w, h)` (matplotlib Axes), `s.canvas(x, y, w, h, xlim, ylim)`, `V.style_axes(ax)`. Colours:
  `guide.draw.COL`, `guide.draw.tint`, `V.NAVY`, `V.GOLD`, `V.ACCENT`, `V.INK`, `V.MUTED`.
- Keep slide text at 20 pt or more; the frame is scaled about 7% to leave room for captions.

## Commands

```bash
python -m pytest tests/test_16_video_episodes.py -q   # own episode only
python video/make_episode.py 12 --stills       # one PNG per beat (seconds)
python video/contact_sheet.py 12                # tiles stills into video/build/ep12/sheets/
python video/make_episode.py 12                # full render (waits for a free render slot)
ffprobe -v error -show_entries format=duration -show_chapters -of compact video/out/episode_12.mp4
```

## Risks

- Figure coordinates for `cam`/`spot` guessed wrong → always check them in the contact sheets.
- Narration too short to cover the chapter in depth → stay inside the WORDS range; depth beats brevity.
- Copying numbers from the PDF by hand → compute them (Episode 0's double-count bug).
- Chapter text naming the source video → leave it out of narration and slides (FR-012).
- Agent stops early → tick only finished tasks, set Blocked, explain in report.md; the runner retries once (FR-013).
