# Contributing

Thanks for helping. This is a teaching repo: the goal is code a learner can read top to bottom and
tests that prove what each idea does. Bug reports, corrections to a formula or a number, clearer
explanations and new tests are all welcome. Please open an issue first for anything large (a new
architecture, a new chapter, a new episode).

## Set up

```bash
git clone https://github.com/colinlemus/llm-architectures
cd llm-architectures
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"                     # numpy, matplotlib, pytest, coverage
```

Optional extras: `".[guide]"` adds `pypdf` (PDF bookmarks), `".[video]"` adds Kokoro and soundfile for
narration (rendering videos also needs FFmpeg on your `PATH`).

## Check your change

```bash
python -m pytest                               # the whole suite; CI runs exactly this
python -m pytest -v tests/test_06_mla.py       # one chapter while you work
LLM_ARCH_SEED=7 python -m pytest               # the suite must pass for any seed, not just the default
```

CI runs the suite on Linux and macOS with Python 3.10 and 3.12, plus once with the oldest supported
numpy and matplotlib. A pull request needs a green run.

## House rules

- **Plain NumPy, readable first.** Small functions, float64, loops where they make the math clearer.
  Comments and docstrings explain *why*, not just what.
- **Every behaviour has a test, and every test says what it proves.** Write the test first and watch
  it fail. Its name reads as a sentence and its docstring states the property, for example
  `test_absorbed_mla_equals_rebuilding_every_key_and_value`. Prefer exact equalities against an
  independent reference over "it runs" checks.
- **Generated files stay in sync with the code.** If you change `src/llm_arch/`, `scripts/guide/` or
  `scripts/make_diagrams.py`, rebuild and commit the outputs in the same pull request:
  ```bash
  python scripts/make_diagrams.py       # docs/diagrams/*.png
  python scripts/make_guide_pdf.py      # docs/LLM_Architectures_Guide.pdf (install ".[guide]" for bookmarks)
  ```
- **Claims about real models need a source.** Numbers for a specific commercial model (parameter
  counts, context lengths, which tricks it uses) are reported claims: link the model card, paper or
  announcement, and word them as "reported".
- **Scripts print, they don't log.** Use `print()` for progress and errors.
- **Don't commit renders or caches.** `video/build/` and `video/out/*.mp4` are ignored on purpose.

## Licence of contributions

By contributing you agree that your code is licensed under MIT and your written or visual material
(docs, figures, narration, captions) under CC BY 4.0, the same as the rest of the repository. See
[`LICENSING.md`](LICENSING.md). Don't add material you didn't write unless its licence allows it, and
record it in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). In particular, don't copy text,
slides or footage from Zachary Huang's video: this course is an independent companion to it.
