"""Write Spec Kit features (specs/NNN-*/spec.md, plan.md, tasks.md) for every video episode.

    python scripts/make_video_specs.py            # create missing spec folders only
    python scripts/make_video_specs.py --force    # rewrite generated files (loses checked-off tasks!)

Episode content comes from two places: the hand-written teaching plan in video_spec_data.py and the
chapter inventory (sections, figures, equations, tables) recorded from the guide's own chapter code.
"""
from __future__ import annotations

import importlib
import os
import sys
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts"), os.path.join(ROOT, "video")):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from tutor.recorder import record  # noqa: E402
from video_spec_data import EPISODES  # noqa: E402

TODAY = date.today().isoformat()
WPM = 146   # measured on the approved Episode 0: 1,601 words in 11.0 minutes, pauses and animations included


def words_for(minutes: str) -> tuple[int, int]:
    """Word range that lands inside the minute range at Episode 0's pace (analyze finding F1)."""
    lo, hi = (int(x) for x in minutes.split(" to "))
    return (-(-lo * WPM // 50) * 50, hi * WPM // 50 * 50)

# Answers from /speckit-clarify sessions (applied to every episode spec): (session date, question, answer)
CLARIFICATIONS = [
    ("2026-12-10", "Should every animation listed in an episode's spec be required, rather than \"at least two of "
                   "them, ideally all\"?",
     "B: all listed animations are required (2 to 4 per episode, as listed); extra ones are allowed if they fit the length target"),
    ("2026-12-10", "Should you review and approve each finished episode before it's joined into the full-course video?",
     "B: agents self-check; the maintainer watches the first finished episode while the other agents keep building; "
     "the join waits for that sign-off"),
    ("2026-12-10", "Should each episode assume the viewer has just watched the previous ones, or briefly re-explain "
                   "what it builds on so it also works on its own?",
     "B: short bridge: open with a 20–40 s recap of the 1–3 earlier ideas this episode needs, naming the episode "
     "they came from (Start Here is exempt)"),
    ("2026-12-10", "How should episodes credit the original YouTube video by Zachary Huang that this course is built from?",
     "C: no credits in the videos; attribution stays in the README and the PDF"),
    ("2026-12-10", "If an episode's agent fails (tests won't pass, the render crashes, or it stops partway), what should happen?",
     "B: retry once automatically (a fresh agent resumes from tasks.md); if it fails again, mark it Blocked with a "
     "report; the join waits for every episode"),
]

BRIDGE = ("a \"last time\" bridge of 20 to 40 seconds (about 50 to 100 words) that recaps the 1 to 3 earlier ideas "
          "this episode needs and names the episode each came from")


def clarifications_md() -> list[str]:
    if not CLARIFICATIONS:
        return []
    out = ["## Clarifications", ""]
    for session in dict.fromkeys(c[0] for c in CLARIFICATIONS):
        out += [f"### Session {session}", ""]
        out += [f"- Q: {q} → A: {a}" for d, q, a in CLARIFICATIONS if d == session]
        out.append("")
    return out
SPECS = os.path.join(ROOT, "specs")


def clean(s: str, n: int = 160) -> str:
    s = " ".join(str(s).replace("|", "/").split())
    return s if len(s) <= n else s[: n - 1] + "…"


def inventory(module: str, fn: str) -> list[dict]:
    """[{title, items: [str], figures: [tag]}] grouped by section, from the recorded chapter."""
    doc = record(getattr(importlib.import_module(f"guide.{module}"), fn))
    groups = [dict(title="Opening (before the first section)", items=[], figures=[])]
    for b in doc.blocks:
        k = b["kind"]
        if k == "section":
            groups.append(dict(title=b["title"], items=[], figures=[]))
            continue
        g = groups[-1]
        if k == "subsection":
            g["items"].append(f"Subsection: {clean(b['title'])}")
        elif k == "figure":
            g["figures"].append(b["tag"])
            g["items"].append(f"**Figure {b['tag']}**: {clean(b['caption'], 220)}")
        elif k == "equation":
            g["items"].append(f"Equation: `{clean(b['tex'], 140)}`")
        elif k == "table":
            g["items"].append(f"Table: {clean(' / '.join(map(str, b['header'])), 100)} ({len(b['rows'])} rows)")
        elif k == "callout":
            first = clean(b["items"][0], 130) if b.get("items") else ""
            g["items"].append(f"Callout ({b['callout']}): {clean(b['title'])}{' : ' + first if first else ''}")
        elif k == "code":
            g["items"].append(f"Code listing ({len(b['text'].splitlines())} lines)")
        elif k in ("steps", "bullets"):
            g["items"].append(f"{k.title()} list ({len(b['items'])} items): {clean(b['items'][0], 110)}")
    return [g for g in groups if g["items"] or g["title"].startswith("Opening") is False]


def feature_dir(e) -> str:
    sep = "" if e["key"].isdigit() else "-"
    return os.path.join(SPECS, f"{e['num']:03d}-ep{sep}{e['key']}-{e['slug'].replace('_', '-')}")


def module_file(e) -> str:
    return f"video/episodes/ep{e['key']}_{e['slug']}.py"


API = """\
```python
from guide import <module>                  # the chapter's source (figures are reused exactly)
from tutor import visuals as V
from tutor.episode import Anim, Episode, FigureView, Still
from tutor.recorder import record

KEY, ORDER, CHAPTER = "<KEY>", <ORDER>, <module>.<fn>
WORDS = (<lo>, <hi>)                         # narration word range checked by the tests

def build() -> Episode:
    doc = record(CHAPTER); fig = doc.figure_by_tag("3.2")      # KeyError if the tag is wrong
    ep = Episode("<number>", "<title>", speech=[(r"\\bGQA\\b", "G Q A")])   # speech: example entry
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
- Keep slide text at 20 pt or more; the frame is scaled about 7% to leave room for captions."""


def spec_md(e, inv) -> str:
    lo, hi = words_for(e["minutes"])
    figs = [t for g in inv for t in g["figures"]]
    sections = [g["title"] for g in inv if not g["title"].startswith("Opening")]
    lines = [f"# Feature Specification: Episode {e['key']} · {e['title']}", "",
             f"**Feature Branch**: `{os.path.basename(feature_dir(e))}`", "", f"**Created**: {TODAY}", "",
             "**Status**: Draft", "",
             f"**Input**: User description: \"Turn guide chapter `{e['module']}.{e['fn']}` ({e['title']}) into an "
             f"in-depth narrated tutorial episode ({e['minutes']} minutes) that matches the approved Episode 0 pilot, "
             "built independently of the other episodes so all can be built in parallel and joined into one video.\"",
             "", *clarifications_md(), "## User Scenarios & Testing *(mandatory)*", "",
             "### User Story 1 - Learn the chapter end to end from the narrated walk-through (Priority: P1)", "",
             "A learner who has watched the earlier episodes plays this episode from start to finish and comes away "
             "able to explain every idea below in their own words, having seen every figure of the chapter explained "
             "step by step with real numbers.", "",
             "**Why this priority**: This is the episode. Without it there is nothing to watch.", "",
             f"**Independent Test**: `python -m pytest tests/test_16_video_episodes.py -q` "
             f"passes, and `python video/make_episode.py {e['key']}` produces `video/out/episode_{e['key']}.mp4`.", "",
             "**Acceptance Scenarios**:", ""]
    for i, g in enumerate(e["goals"], 1):
        lines.append(f"{i}. **Given** a learner at this point in the course, **When** the episode reaches this "
                     f"part, **Then** it teaches: {g}")
    if e["key"] != "intro":
        lines.append(f"{len(e['goals']) + 1}. **Given** a viewer who jumps straight to this episode (or to it in the "
                     "joined video), **When** the episode opens, **Then** " + BRIDGE + " before new material starts.")
    lines += ["", "---", "",
              "### User Story 2 - Build intuition from animations (Priority: P2)", "",
              "The hardest mechanisms of the chapter unfold on screen as custom animations, so the learner sees the "
              "process happen rather than reading a static diagram.", "",
              "**Why this priority**: Animations are what a video adds over the PDF; they make the hard steps click.", "",
              "**Independent Test**: The stills and the rendered episode show each animation below, with numbers "
              "matching the project's code.", "", "**Acceptance Scenarios**:", ""]
    for i, a in enumerate(e["animations"], 1):
        lines.append(f"{i}. **Given** the relevant section, **When** it plays, **Then** the viewer sees: {a}")
    lines += ["", "---", "",
              "### User Story 3 - Navigate, read along, and continue (Priority: P3)", "",
              "The learner can jump to any part using chapter markers, read burned-in captions that match the "
              "narration, and is told what comes next.", "",
              "**Why this priority**: Navigation and captions matter for a multi-hour course, but only after the content exists.", "",
              "**Independent Test**: ffprobe shows one chapter per section plus Introduction and Recap; the SRT "
              "matches the narration; the last beat names the next episode.", "",
              "**Acceptance Scenarios**:", "",
              "1. **Given** the rendered MP4, **When** opened in QuickTime or VLC, **Then** the chapter list shows "
              "Introduction, each section below, and Recap.",
              "2. **Given** any moment of narration, **When** a sentence is spoken, **Then** its caption is on screen "
              "(burned in), at most 2 lines, never a single orphaned word.",
              f"3. **Given** the end of the episode, **When** the outro plays, **Then** it names: {e['next_title']}.",
              "", "### Edge Cases", "",
              "- Jargon and acronyms that the voice mispronounces: add them to `Episode.speech`; never edit the shared table.",
              "- A figure whose labels are tiny at video size: use a camera zoom (`cam=`) on the region being "
              "discussed instead of the whole figure.",
              "- Numbers that would need a hand calculation: compute them in the module from `src/llm_arch/`.",
              "- Very long sentences: split them; one sentence should fit in two caption cards.",
              "- Shared code missing a feature or having a bug: work around it inside the episode module and write "
              "it up in `report.md`; do not edit shared files.",
              "- Chapter text, figure captions or subtitles that mention the source video (its title, author or "
              "timestamps): leave those words out of narration and slides (FR-012); the figures themselves are fine.",
              "- The agent crashes, runs out of turns, or the render fails: the runner starts one fresh agent that "
              "resumes from `tasks.md` and `report.md` (FR-013); if that also fails, the spec is marked Blocked.", "",
              "## Requirements *(mandatory)*", "", "### Functional Requirements", "",
              f"- **FR-001**: The episode MUST live in `{module_file(e)}` and define `KEY = \"{e['key']}\"`, "
              f"`ORDER = {e['order']}`, `CHAPTER = {e['module']}.{e['fn']}`, `WORDS = ({lo}, {hi})` and `build()`."
              + (" Its `Episode` uses `number=\"\"`, so its label (file title, chapter names in the full course) is "
                 "just \"Start Here\" and the title card shows no episode number." if e["key"] == "intro" else ""),
              f"- **FR-002**: The episode MUST cover every section of the chapter, in order: "
              + "; ".join(f"\"{s}\"" for s in sections) + ".",
              f"- **FR-003**: The episode MUST show every chapter figure through `FigureView`: "
              + ", ".join(figs) + ". Figures with several panels MUST get one beat per panel or step, "
                                   "with a spotlight or camera on the part being narrated.",
              "- **FR-004**: The episode MUST include every custom animation listed in User Story 2. Extra animations "
              "are allowed if the episode stays inside its WORDS range.",
              "- **FR-005**: Every spoken or drawn number MUST be computed from: "
              + "; ".join(e["numbers"]) + ", or quoted from the chapter text.",
              f"- **FR-006**: Narration MUST total {lo} to {hi} words ({e['minutes']} minutes), in beats of 2 to 5 "
              "spoken sentences, plain spoken English (Constitution III).",
              "- **FR-007**: The episode MUST open with `V.card_episode` (title, subtitle, agenda), follow with the "
              "agenda beats, " + ("" if e["key"] == "intro" else "then " + BRIDGE + ", ") + "give each section a `V.card_section` with `section=`, end with a recap callout "
              "(`section=\"Recap\"`) and an outro card naming the next episode.",
              "- **FR-008**: Pronunciation fixes MUST go in `Episode.speech`. Candidates: "
              + ("; ".join(e["speech"]) if e["speech"] else "none known, check the narration for acronyms") + ".",
              "- **FR-009**: The build MUST NOT modify any file outside the episode module, this spec folder, "
              f"`video/build/ep{e['key']}/` and `video/out/episode_{e['key']}.*` (Constitution V).",
              f"- **FR-010**: The build MUST produce `video/out/episode_{e['key']}.mp4` and `.srt` with "
              "`python video/make_episode.py " + e["key"] + "` and write `report.md` in this folder.",
              "- **FR-011**: `Status: Implemented` means the agent's own checks passed (tests, contact sheets, ffprobe); "
              "it is not approval. `report.md` MUST end with a \"Review notes\" list of 3 to 5 timestamps a human reviewer "
              "should watch (hardest animations, uncertain pronunciations). If this is the first episode to finish, it is "
              "the maintainer's review sample (Clarifications 2026-12-10).",
              "- **FR-012**: The episode MUST NOT credit or name the source YouTube video or its author, in narration "
              "or on screen, and MUST NOT show the chapter subtitle's source-video timestamps (e.g. \"Video 01:31-21:36\"). "
              "Where the guide hedges (\"the video claims\", \"as given in the video\"), the narration hedges neutrally "
              "(\"as reported\", \"according to the published claims\"). Attribution lives in the README and the PDF.",
              "- **FR-013**: Status moves Draft → Implemented (finished: tests pass, `episode_" + e["key"] + ".mp4` rendered) "
              "or Draft → Blocked. An agent that cannot finish MUST tick only the tasks it completed, set Status to "
              "`Blocked`, and write in `report.md` what failed (command, error, last completed task). A resumed agent "
              "MUST continue from the first unticked task, reusing existing work rather than starting over. The runner "
              "retries a failed episode once; a second failure stays Blocked for the maintainer.",
              "", "### Key Entities", "",
              "- **Beat**: one narration passage plus one visual; optional `section` starts a chapter marker.",
              "- **Visual**: `Still` (slides and cards), `FigureView` (guide figure with camera and spotlight), `Anim` (custom animation).",
              "- **Chapter inventory**: the guide content this episode must cover (below).", "",
              "## Chapter inventory (from the guide's own code)", ""]
    for g in inv:
        lines.append(f"### {g['title']}")
        lines += [f"- {it}" for it in g["items"]] or ["- (prose only)"]
        lines.append("")
    lines += ["## Success Criteria *(mandatory)*", "", "### Measurable Outcomes", "",
              f"- **SC-001**: `python -m pytest tests/test_16_video_episodes.py -q`, with `VIDEO_EPISODES={e['key']}` "
              "in the environment (the runner sets it), passes "
              "(metadata, length, every figure shown, every beat renders).",
              f"- **SC-002**: The rendered episode lasts {e['minutes']} minutes; audio and video durations differ by under 0.1 s.",
              "- **SC-003**: Contact-sheet review finds zero clipped or overlapping text, zero spotlights off target.",
              f"- **SC-004**: All {len(figs)} chapter figures and all {len(e['animations'])} listed animations appear in the render.",
              "- **SC-005**: Every acronym in the narration is either pronounced correctly by default or has an `Episode.speech` entry.",
              "", "## Assumptions", "",
              "- The pipeline in `video/tutor/` and the approved Episode 0 define format, voice (Kokoro `af_heart`, 1.0) and style.",
              "- The guide chapter and `src/llm_arch/` are correct; the episode explains them and does not change them.",
              "- Other episodes are being built at the same time by other agents; nothing here depends on them.", ""]
    return "\n".join(lines)


def plan_md(e, inv) -> str:
    lo, hi = words_for(e["minutes"])
    api = (API.replace("<module>", e["module"]).replace("<KEY>", e["key"]).replace("<ORDER>", str(e["order"]))
           .replace("<fn>", e["fn"]).replace("<lo>", str(lo)).replace("<hi>", str(hi))
           .replace("<number>", (e["key"].lstrip("0") or "0") if e["key"].isdigit() else "Intro")
           .replace("<title>", e["title"]))
    outline = []
    for g in inv:
        figs = ", ".join(g["figures"]) or "none"
        outline.append(f"| {clean(g['title'], 70)} | {figs} | {len(g['items'])} |")
    return "\n".join([
        f"# Implementation Plan: Episode {e['key']} · {e['title']}", "",
        f"**Branch**: `{os.path.basename(feature_dir(e))}` | **Date**: {TODAY} | **Spec**: [spec.md](./spec.md)", "",
        f"**Input**: Feature specification from `specs/{os.path.basename(feature_dir(e))}/spec.md`", "",
        "## Summary", "",
        f"Write `{module_file(e)}`: a beat-by-beat narrated walk-through of guide chapter "
        f"`{e['module']}.{e['fn']}` that reuses the chapter's own figures (recorded with `tutor.recorder.record`) "
        "and adds custom animations, then render it with the existing pipeline. No shared code changes.", "",
        "## Technical Context", "",
        "**Language/Version**: Python 3 (project venv/pyenv as already used)  ",
        "**Primary Dependencies**: matplotlib, Pillow, NumPy, Kokoro TTS (local), ffmpeg 8  ",
        "**Storage**: files only: `video/build/ep" + e["key"] + "/`, `video/out/episode_" + e["key"] + ".*`, "
        "shared TTS cache `video/build/tts_cache/` (atomic writes, safe to share)  ",
        f"**Testing**: pytest; `python -m pytest tests/test_16_video_episodes.py -q`  ",
        "**Target Platform**: macOS (Apple silicon), 1920×1080 H.264 MP4  ",
        "**Project Type**: single project (content module in an existing pipeline)  ",
        "**Performance Goals**: stills in under a minute; full render in about 3 to 6 minutes (render-slot lock, 4 at once)  ",
        f"**Constraints**: {lo} to {hi} narration words; every chapter figure shown; edit only own files  ",
        f"**Scale/Scope**: one episode, about 35 to 60 beats", "",
        "## Constitution Check", "",
        "| Principle | How this plan satisfies it |", "|---|---|",
        "| I Faithful | Figures come from the chapter's own draw code; numbers come from `src/llm_arch/` (see spec FR-005) |",
        "| II Step by step | Beats of 2 to 5 sentences; a worked example before each generalisation; every listed animation (FR-004) |",
        "| III Spoken English | `check_speakable` enforced; pronunciations in `Episode.speech` |",
        "| IV Look before render | Stills → contact sheets → fix → render → ffprobe |",
        "| V Isolation | Only the episode module, this spec folder, own build/out files |",
        "| VI Test-first | Skeleton first, watch the generic tests fail, then fill in |",
        "| VII One format | No changes to voice, speed, template or captions |",
        "| VIII Resources | One full render at a time through the slot lock |", "",
        "## Project Structure", "", "```text",
        f"specs/{os.path.basename(feature_dir(e))}/", "├── spec.md   plan.md   tasks.md", "└── report.md        # written at the end",
        "", f"{module_file(e)}   # the only code file this feature creates", "", "read-only references:",
        "video/episodes/ep00_foundations.py   # approved reference episode: copy its structure",
        "video/tutor/{episode,visuals,core,recorder}.py",
        f"scripts/guide/{e['module']}.py::{e['fn']}   # chapter source: text, figures, numbers",
        "src/llm_arch/                        # numbers", "```", "",
        "## Episode outline (one row per chapter part)", "",
        "| Part | Figures to show | Inventory items |", "|---|---|---|", *outline, "",
        "Suggested shape (adjust to the content): title card → 2 to 3 agenda beats → "
        + ("" if e["key"] == "intro" else "\"last time\" bridge (20 to 40 s, FR-007) → ")
        + "for each part: section card, "
        "the problem in plain words, the idea with an analogy, then step by step (figure beats with spotlights, "
        "equations, animations), the numbers, and what the tests prove → recap callout → outro card.", "",
        "## Pipeline API (what the module may use)", "", api, "",
        "## Commands", "", "```bash",
        f"python -m pytest tests/test_16_video_episodes.py -q   # own episode only",
        f"python video/make_episode.py {e['key']} --stills       # one PNG per beat (seconds)",
        f"python video/contact_sheet.py {e['key']}                # tiles stills into video/build/ep{e['key']}/sheets/",
        f"python video/make_episode.py {e['key']}                # full render (waits for a free render slot)",
        f"ffprobe -v error -show_entries format=duration -show_chapters -of compact video/out/episode_{e['key']}.mp4",
        "```", "",
        "## Risks", "",
        "- Figure coordinates for `cam`/`spot` guessed wrong → always check them in the contact sheets.",
        "- Narration too short to cover the chapter in depth → stay inside the WORDS range; depth beats brevity.",
        "- Copying numbers from the PDF by hand → compute them (Episode 0's double-count bug).",
        "- Chapter text naming the source video → leave it out of narration and slides (FR-012).",
        "- Agent stops early → tick only finished tasks, set Blocked, explain in report.md; the runner retries once (FR-013).", ""])


def tasks_md(e, inv) -> str:
    k = e["key"]
    t = [0]

    def task(text, par=False, story=None):
        t[0] += 1
        return f"- [ ] T{t[0]:03d}{' [P]' if par else ''}{f' [{story}]' if story else ''} {text}"

    lines = [f"# Tasks: Episode {k} · {e['title']}", "",
             f"**Input**: Design documents from `/specs/{os.path.basename(feature_dir(e))}/`", "",
             "**Prerequisites**: plan.md, spec.md (both present)", "",
             "**Tests**: requested (Constitution VI): the generic episode tests in `tests/test_16_video_episodes.py`.", "",
             "## Format: `[ID] [P?] [Story] Description`", "",
             "## Phase 1: Setup", "",
             task("Read `.specify/memory/constitution.md`, this folder's spec.md and plan.md, and the reference "
                  "episode `video/episodes/ep00_foundations.py` end to end"),
             task(f"Read the chapter source `scripts/guide/{e['module']}.py` (function `{e['fn']}`) and the "
                  "`src/llm_arch/` functions listed in spec FR-005", par=True),
             task(f"Render the chapter's figures alone to learn their layout: `python -c` with "
                  f"`tutor.visuals.figure_image(record(CHAPTER).figure_by_tag(tag))` saved under `video/build/ep{k}/figs/`; "
                  "view them as images to plan `cam`/`spot` rectangles", par=True),
             "", "## Phase 2: Foundational (test first)", "",
             task(f"Create `{module_file(e)}` with KEY/ORDER/CHAPTER/WORDS and a `build()` that returns only the "
                  "title card and agenda beats"),
             task(f"Run `python -m pytest tests/test_16_video_episodes.py -q` and confirm it FAILS "
                  "(length and missing figures): this is the red test"),
             "", "**Checkpoint**: skeleton imports, tests fail for the right reasons", "",
             "## Phase 3: User Story 1 - Narrated walk-through (Priority: P1) 🎯 MVP", "",
             "**Goal**: every part of the chapter taught step by step with every figure shown",
             "",
             f"**Independent Test**: `python -m pytest tests/test_16_video_episodes.py -q` passes", ""]
    for g in inv:
        figs = ", ".join(g["figures"])
        what = f"; show figure(s) {figs} with spotlight/camera beats" if figs else ""
        if g["title"].startswith("Opening"):
            bridge = "" if e["key"] == "intro" else f"first {BRIDGE}, then "
            lines.append(task(f"Write the opening beats after the agenda: {bridge}the opening content (no section "
                              f"card{what}; cover every opening inventory item listed in spec.md)", story="US1"))
        else:
            lines.append(task(f"Write the beats for \"{clean(g['title'], 80)}\" (section card with `section=`{what}; "
                              "cover every inventory item listed for it in spec.md)", story="US1"))
    lines += [task("Write the recap callout (`section=\"Recap\"`) and the outro card naming: " + e["next_title"], story="US1"),
              task(f"Run the episode tests until they pass; check the word count is inside WORDS", story="US1"),
              "", "**Checkpoint**: US1 complete; the episode is watchable without animations", "",
              "## Phase 4: User Story 2 - Animations (Priority: P2)", "",
              "**Goal**: the chapter's hardest mechanisms unfold on screen", ""]
    for a in e["animations"]:
        lines.append(task(f"Animation (required): {clean(a, 400).rstrip('.')}. Write it as an `Anim` function with numbers from the code; "
                          "replace or follow the matching static beat", story="US2"))
    lines += [task("Re-run the episode tests (every beat renders at p=0 and p=1)", story="US2"), "",
              "## Phase 5: User Story 3 - Navigation, captions, delivery (Priority: P3)", "",
              task(f"`python video/make_episode.py {k} --stills` then `python video/contact_sheet.py {k}`; open "
                   "EVERY sheet with the Read tool and fix clipped/overlapping text, off-target spotlights, bad crops", story="US3"),
              task("Read the whole narration aloud in your head: add `Episode.speech` entries for every acronym or "
                   "symbol the voice will misread (spec FR-008); remove any markup", story="US3"),
              task("Source check (spec FR-012): search the module's narration and slide text for \"video\", the source's "
                   "author or title, and timestamps like 01:31; remove them (hedge neutrally instead). The title-card "
                   "subtitle MUST NOT reuse the chapter subtitle's \"Video …\" part", story="US3"),
              task(f"Full render: `python video/make_episode.py {k}` (one at a time; waits for a render slot)", story="US3"),
              task(f"Verify with ffprobe: duration in range, audio and video durations within 0.1 s, chapters = sections + Introduction + "
                   f"Recap; extract 4 frames mid-animation with ffmpeg and view them", story="US3"),
              "", "## Phase 6: Polish & report", "",
              task("Write `report.md` in this folder: duration, beats, words, figures shown, animations, "
                   "pronunciation entries, anything a maintainer should fix in shared code; end with a \"Review notes\" "
                   "list of 3 to 5 timestamps a reviewer should watch (spec FR-011)"),
              task("Set spec.md **Status** to `Implemented` and tick every task in this file. If you cannot finish: tick "
                   "only completed tasks, set Status to `Blocked`, and record the failure in report.md (spec FR-013)"), "",
              "## Dependencies & Execution Order", "",
              "- Setup → Foundational → US1 → US2 → US3 → Polish. Tasks marked [P] in Setup can run together.",
              "- All work is in one module, so story tasks run in sequence.",
              "- This feature is independent of every other episode feature; it can run in parallel with them.", ""]
    return "\n".join(lines)


def write(path, text, force):
    if os.path.exists(path) and not force:
        print(f"  keep    {os.path.relpath(path, ROOT)}")
        return
    with open(path, "w", encoding="utf-8") as fh:     # specs contain → and ·; the locale default may be cp1252
        fh.write(text)
    print(f"  wrote   {os.path.relpath(path, ROOT)}")


def main(argv):
    force = "--force" in argv
    for e in EPISODES:
        inv = inventory(e["module"], e["fn"])
        d = feature_dir(e)
        os.makedirs(d, exist_ok=True)
        write(os.path.join(d, "spec.md"), spec_md(e, inv), force)
        write(os.path.join(d, "plan.md"), plan_md(e, inv), force)
        write(os.path.join(d, "tasks.md"), tasks_md(e, inv), force)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
