# Third-party notices

The project's own licences are described in [`LICENSING.md`](LICENSING.md). This file lists material
from other people: what is included in this repository, what is only installed alongside it, and what
it is based on but does not include.

## 1. Included: GitHub Spec Kit v1.0.13 (MIT)

The video episodes were planned and built with [GitHub Spec Kit](https://github.com/github/spec-kit)
version 1.0.13 (tag `v1.0.13`, commit `f1a548a`). `specify init` copied these files into the repo:

- `.specify/`: `init-options.json`, `integration.json`, `integrations/*.json`,
  `memory/.constitution-template.json`, `scripts/bash/*.sh`, `templates/*.md`, `workflows/**`.
  The upstream licence is next to them in [`.specify/LICENSE`](.specify/LICENSE).
- `.claude/skills/`: the Claude Code skills generated from Spec Kit's `templates/commands/*.md`:
  `speckit-analyze`, `speckit-checklist`, `speckit-clarify`, `speckit-constitution`, `speckit-converge`,
  `speckit-implement`, `speckit-plan`, `speckit-specify`, `speckit-tasks` and `speckit-taskstoissues`
  (each a `SKILL.md`).

Changes from upstream: when installing for Claude Code, `specify init` replaced Spec Kit's command
placeholders (such as `__SPECKIT_COMMAND_PLAN__`) with the skill names (such as `/speckit-plan`) in
`templates/{plan,tasks,checklist}-template.md` and `scripts/bash/{check-prerequisites,setup-tasks}.sh`.
The other script and template files are identical to the `v1.0.13` tag.

These are this project's own, not Spec Kit's: `.specify/memory/constitution.md` (written from Spec Kit's
constitution template) and `.claude/skills/tutorial-video/SKILL.md`. The feature folders in `specs/`
follow Spec Kit's layout, but their content was written for this project.

Spec Kit's licence, copied from <https://github.com/github/spec-kit/blob/v1.0.13/LICENSE>:

```text
MIT License

Copyright GitHub, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 2. Based on, not included: Zachary Huang's video

The course follows the chapters of Zachary Huang's video
[“Give Me 2 Hours, I'll Make LLM Architectures Click Forever”](https://www.youtube.com/watch?v=CRHeytFA65g).
It is an independent, unofficial companion, not affiliated with or endorsed by him. No footage, slides,
audio or transcript of the video is included in this repository, and the video is not covered by this
project's licences.

## 3. Installed, not included: dependencies

`pip` installs these from their own sources under their own licences (as declared in their package
metadata at the versions tested here):

| Package | Used for | Licence |
|---|---|---|
| NumPy | everything | BSD-3-Clause |
| Matplotlib | figures, PDF guide, video frames | Matplotlib License (PSF-based) |
| Pillow (`[dev]`, `[video]`) | video frames and thumbnails | MIT-CMU |
| pypdf (`[guide]`) | PDF bookmarks and clickable contents | BSD-3-Clause |
| Kokoro (`[video]`) and its Kokoro-82M voice model | narration (text to speech) | Apache-2.0 |
| soundfile (`[video]`) | writing the narration track (WAV) | BSD-3-Clause |
| pytest, tomli (`[dev]`) | tests | MIT |
| coverage (`[dev]`) | test coverage | Apache-2.0 |

Rendering videos also needs [FFmpeg](https://ffmpeg.org/) on your `PATH`. It is a separate program, not
distributed here; its licence (LGPL or GPL) depends on how your copy was built.
