# Video tutorial series

Narrated, step-by-step episodes built from `docs/LLM_Architectures_Guide.pdf`: one episode per guide
chapter, 8 to 16 minutes each, joined into one full-course video at the end. Pictures come from the guide's
own figure code; narration is Kokoro TTS, which runs locally with no account; captions are burned in.

    pip install kokoro soundfile              # narration (see Requirements); ffmpeg must be on PATH
    python video/make_episode.py --list       # episodes and whether they are rendered
    python video/make_episode.py 00 --stills  # quick layout check (one PNG per beat)
    python video/contact_sheet.py 00          # tile the stills for review
    python video/make_episode.py 00           # → video/out/episode_00.mp4 (+ .srt)
    python video/make_series.py               # → video/out/LLM_Architectures_Full_Course.mp4 (+ .srt)
    python video/make_thumbnail.py            # → video/out/youtube/thumbnail_A.png, thumbnail_B.png

The rendered `.mp4` files are not in git (too large); only their captions (`video/out/*.srt`) and the
YouTube texts and thumbnails are. `--stills` and `contact_sheet.py` need only the project's own
dependencies (numpy, matplotlib, Pillow): no Kokoro, no ffmpeg.

## Requirements for a full render
- **Python 3.10 to 3.12** for narration: `kokoro` (0.9.4) has no release for Python 3.13 yet. It pulls in
  torch, transformers and spaCy.
- **First run downloads**: the Kokoro-82M model and voice from Hugging Face, and spaCy's `en_core_web_sm`
  (a few hundred MB in all). Later runs work offline.
- **ffmpeg ≥ 5.1 with libx264, plus ffprobe**, on PATH (macOS: `brew install ffmpeg`; Ubuntu/Debian:
  `sudo apt install ffmpeg`; Windows: `winget install ffmpeg`). Tested with ffmpeg 8.0.1.
- **Disk**: `video/build/` (frames, audio, TTS cache) grows to about 12 GB for all episodes. It is git-ignored
  and can be deleted at any time; it is rebuilt as needed.

`make_episode.py` checks ffmpeg, kokoro and soundfile before a full render starts, and `make_series.py`
checks ffmpeg and ffprobe; each missing piece is one `ERROR:` line with the install command. Unknown or
mistyped options are errors (exit 2), never a silent full render.

**Platforms.** The pipeline is developed and tested on macOS (all published renders). It is written to
work on Linux and Windows too: text files are always UTF-8, and the render-slot lock uses `fcntl` on
macOS/Linux and `msvcrt` on Windows. The tests simulate both (no `fcntl`, an ASCII locale), but no full
render has been made on Linux or Windows yet. `make_thumbnail.py` uses the macOS fonts Impact and
Avenir Next; elsewhere it says so and falls back to DejaVu Sans Bold (bundled with matplotlib), so its
thumbnails look different from the committed ones. Its review sheet goes to `video/build/thumbnail_review.png`.

## Building every episode in parallel (Spec Kit)
Each episode is a Spec Kit feature in `specs/` (`spec.md`, `plan.md`, `tasks.md`), governed by
`.specify/memory/constitution.md`:

| feature | what |
|---|---|
| 001-video-pipeline | the pipeline (Implemented) |
| 002-ep00-foundations | Episode 0, the approved reference (Implemented) |
| 003 … 017 | Start Here and Episodes 1 to 14 (Implemented, one agent each) |
| 018-full-course-assembly | join everything into one video (Implemented) |

    video/run_agents.sh --dry-run             # what would run, and the agent prompt
    video/run_agents.sh --parallel=8          # one headless Claude Code agent per Draft episode spec
    video/run_agents.sh specs/009-ep06-mla    # just one (or a few)

With no folder named, the runner picks only specs whose **Status** is `Draft`. Every spec is now
`Implemented`, so a plain run prints "nothing to build": to rebuild an episode, name its folder, or set its
Status back to `Draft`. The runner needs the `claude` CLI (Claude Code) and `python3` (or `python`) on PATH;
if `claude` is missing it stops before doing anything and changes no spec.

Agents are isolated: each is pinned to its feature (`SPECIFY_FEATURE_DIRECTORY`) and episode
(`VIDEO_EPISODES`), may edit only its own module and spec folder, runs with an allow-list of tools,
and shares 4 render slots. Logs: `video/build/agents/`. Specs are generated from
`scripts/video_spec_data.py` plus the chapter inventory by `scripts/make_video_specs.py`
(it never overwrites existing specs without `--force`).
