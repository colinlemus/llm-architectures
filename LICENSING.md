# Licensing

Copyright (c) 2026 Colin Lemus. This repository uses two licences: one for code and one for
written and visual material. Third-party files keep their own licences.

## Code: MIT ([`LICENSE`](LICENSE))

- `src/` (the `llm_arch` package)
- `tests/`
- `scripts/`, including the PDF guide builder in `scripts/guide/`
- the code of the video pipeline in `video/`: `*.py`, `*.sh`, `video/tutor/` and `video/episodes/`
- build and CI configuration: `pyproject.toml`, `.github/`

## Written and visual material: CC BY 4.0 ([`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0))

- the PDF guide `docs/LLM_Architectures_Guide.pdf`
- the chapter explanations `docs/*.md` and the figures in `docs/diagrams/`
- `README.md` and the other Markdown documents (`video/README.md`, `specs/`, `CONTRIBUTING.md`, ...)
- the narration text and captions: the spoken lines in `video/episodes/*.py`, the `video/out/*.srt`
  caption files, and the YouTube text in `video/out/youtube/`
- the rendered episodes and full-course video, and the thumbnails in `video/out/youtube/`

The episode scripts in `video/episodes/` hold both code and narration: you may use the code under
MIT and the narration text under CC BY 4.0.

To credit the CC BY material, a line like this is enough:

> "LLM Architectures" by Colin Lemus, https://github.com/colinlemus/llm-architectures, licensed under CC BY 4.0. Changes: (say what you changed).

## The source video is not covered

This course is an **independent, unofficial companion** to Zachary Huang's video
[“Give Me 2 Hours, I'll Make LLM Architectures Click Forever”](https://www.youtube.com/watch?v=CRHeytFA65g).
It is not affiliated with or endorsed by Zachary Huang. It follows the video's chapter order and refers
to claims made in it (marked as such), but the code, prose, figures and narration here were written for
this project, and none of the video's footage, slides or audio is included.

Zachary Huang's video is not covered by these licenses. The video and all of its content (title,
script, slides, footage, audio) belong to its author. To learn from it, watch it at the link above.

## Not covered by either licence

- **GitHub Spec Kit files** in `.specify/` and `.claude/skills/speckit-*/`: MIT, Copyright GitHub, Inc.
  See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`.specify/LICENSE`](.specify/LICENSE).
- **Dependencies** (NumPy, Matplotlib, Kokoro, ...) are installed by `pip`, not included here; each has its
  own licence (listed in `THIRD_PARTY_NOTICES.md`).
- **Names of models, companies and products** mentioned in the course belong to their owners. Facts about
  specific commercial models are reported claims, not statements by their owners.
