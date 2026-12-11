# Video tutorial series

Narrated, step-by-step episodes built from `docs/LLM_Architectures_Guide.pdf`: one episode per guide
chapter, 8 to 16 minutes each, joined into one full-course video at the end. Pictures come from the guide's
own figure code; narration is Kokoro TTS on this machine; captions are burned in.

    pip install kokoro soundfile              # plus ffmpeg on PATH
    python video/make_episode.py --list       # episodes and whether they are rendered
    python video/make_episode.py 00 --stills  # quick layout check (one PNG per beat)
    python video/contact_sheet.py 00          # tile the stills for review
    python video/make_episode.py 00           # → video/out/episode_00.mp4 (+ .srt)
    python video/make_series.py               # → video/out/LLM_Architectures_Full_Course.mp4 (+ .srt)

## Building every episode in parallel (Spec Kit)
Each episode is a Spec Kit feature in `specs/` (`spec.md`, `plan.md`, `tasks.md`), governed by
`.specify/memory/constitution.md`:

| feature | what |
|---|---|
| 001-video-pipeline | the pipeline (Implemented) |
| 002-ep00-foundations | Episode 0, the approved reference (Implemented) |
| 003 … 017 | Start Here and Episodes 1 to 14 (Draft, one agent each) |
| 018-full-course-assembly | join everything into one video (after 003 to 017) |

    video/run_agents.sh --dry-run             # what would run, and the agent prompt
    video/run_agents.sh --parallel=8          # one headless Claude Code agent per Draft episode spec
    video/run_agents.sh specs/009-ep06-mla    # just one (or a few)

Agents are isolated: each is pinned to its feature (`SPECIFY_FEATURE_DIRECTORY`) and episode
(`VIDEO_EPISODES`), may edit only its own module and spec folder, runs with an allow-list of tools,
and shares 4 render slots. Logs: `video/build/agents/`. Specs are generated from
`scripts/video_spec_data.py` plus the chapter inventory by `scripts/make_video_specs.py`
(it never overwrites existing specs without `--force`).
