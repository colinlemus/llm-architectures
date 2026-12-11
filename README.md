# LLM Architectures: every method, built and tested

> **An independent, unofficial companion** to Zachary Huang's video
> **[“Give Me 2 Hours, I'll Make LLM Architectures Click Forever”](https://www.youtube.com/watch?v=CRHeytFA65g)**.
> Watch his video first; this repo rebuilds what it teaches so you can run it, test it and break it.
> It is not affiliated with or endorsed by Zachary Huang, and his video is not part of this repo.

[![tests](https://github.com/colinlemus/llm-architectures/actions/workflows/tests.yml/badge.svg)](https://github.com/colinlemus/llm-architectures/actions/workflows/tests.yml)

Every architecture idea in the video is implemented in **plain NumPy** (no frameworks, every line of math visible). Each one has **tests that check how it works**, an **explanation doc with diagrams**, a chapter in an **illustrated PDF guide**, and an episode in a **narrated video course** you can build yourself.

> **The one idea:** nearly every LLM today is still **GPT-2's 2019 block** (attention, then an MLP, stacked), with a few parts swapped to spend less of one of three budgets: **weight memory**, **compute per token**, or the **KV cache**.

## Quick start
```bash
git clone https://github.com/colinlemus/llm-architectures
cd llm-architectures
python -m venv .venv && source .venv/bin/activate   # optional; on Windows: .venv\Scripts\activate
pip install -e ".[dev]"                             # numpy, matplotlib, plus pytest and Pillow for the tests
python -m pytest                                    # run the whole suite
python -m pytest -v tests/test_06_mla.py            # one chapter, with every test name printed
LLM_ARCH_SEED=7 python -m pytest                    # rerun with different random data
```
Read `pytest -v` output like a checklist: test names are sentences (`test_kv_cache_decoding_gives_identical_logits`, `test_absorbed_mla_equals_rebuilding_every_key_and_value`, …).

What the suite is made of:

| files | what they check |
|---|---|
| `test_01` … `test_13` | the methods, one file per chapter: every mechanism in the video, mostly as exact equalities |
| `test_14` | the PDF guide, the docs and this README (numbers, links, credits, the † marks) |
| `test_15`, `test_16` | the video pipeline: episode scripts, timing and still frames (no video is rendered) |
| `test_17` | reference values: each chapter's math against an independent re-implementation |
| `test_18` | robustness: bad inputs fail with a clear error, extreme inputs stay finite |
| `test_19` | release hygiene: licences, packaging metadata, CI |

## The step-by-step PDF guide
**[`docs/LLM_Architectures_Guide.pdf`](docs/LLM_Architectures_Guide.pdf)** is an illustrated walkthrough of about 90 pages: foundations, the GPT-2 block step by step, the three budgets, and then every swap in the video (Chapters 3–14). It has numbered steps, worked numbers and many figures, and closes with appendices for the test index, a glossary and formulas. Every matrix, curve and computed number in it comes from this project's code when the PDF is built, and each section names the tests behind it. It has bookmarks and a clickable table of contents.
```bash
pip install -e ".[guide]"                                # optional: pypdf, for bookmarks and the clickable contents
python scripts/make_guide_pdf.py                         # rebuild docs/LLM_Architectures_Guide.pdf
python scripts/make_guide_pdf.py out.pdf --png=pages/    # other path, plus PNG previews of every page
python scripts/make_diagrams.py                          # regenerate docs/diagrams/*.png from the code
```

## The video course
`video/` turns the PDF into a narrated tutorial: one episode per chapter, with the guide's own figures, custom animations, synthetic narration, burned-in captions and chapter markers, joined into one full-course video.

**The rendered videos are not in this repo** (they are too large for git, and `.gitignore` excludes them); only their caption files are. You can build them yourself: the pipeline needs FFmpeg and the `video` extra (`pip install -e ".[video]"`). [`video/README.md`](video/README.md) explains how to render one episode, the full course and the thumbnails. Each episode was planned as a Spec Kit feature in `specs/`.

## How to study each chapter
1. Read the doc in `docs/` (intuition → math → Mermaid diagram → generated figure), or the matching PDF chapter.
2. Read the module in `src/llm_arch/`. Each is short and commented.
3. Read the matching test file and run it alone, e.g. `python -m pytest -v tests/test_06_mla.py`.
4. **Break something on purpose** and watch which tests fail and why. Each break below was tried on this release, and the test named next to it fails:

| file → function | break it like this | a test that fails |
|---|---|---|
| `common.py` → `causal_mask` | return all `True`, so every token can read the future | `test_causal_mask_future_tokens_cannot_change_the_past` |
| `gpt2.py` → the forward pass | call attention without the causal mask | `test_causal_mask_future_tokens_cannot_change_the_past` |
| `attention.py` → `flash_attention` | drop the rescale of the running sums when a tile raises the max | `test_flash_attention_equals_softmax_attention` |
| `mla.py` → `mla_attention_naive` | apply RoPE to the rebuilt content keys | `test_absorbed_mla_equals_rebuilding_every_key_and_value` |
| `sinks.py` → `gated_attention` | replace the sigmoid gate with 1 | `test_gated_attention_can_silence_or_pass_a_head` |
| `linear_attention.py` → `gated_deltanet_recurrent` | skip the erase step and only add `β k vᵀ` | `test_delta_rule_overwrites_the_old_value` |
| `moe.py` → `sigmoid_bias_router` | ignore the bias when choosing the top-k | `test_aux_loss_free_balancing_evens_out_a_lopsided_router` |

Undo a break with `git checkout -- src`. If a break you invent fails no test, you have found a gap in the suite: please open an issue or add the test.

## Learning path and method index
PDF Chapter 0 (foundations) and *Start here* come before the first doc.

| # | Chapter (video time) | PDF chapter | Methods († = model named as a reported example) | Doc | Code | Tests |
|---|---|---|---|---|---|---|
| 1 | GPT block & three budgets (01:31) | 1–2 | GPT-2 block, causal attention, KV cache, weight/compute/KV budgets | [01](docs/01_gpt_block_and_budgets.md) | `gpt2.py`, `budgets.py` | `test_01`, `test_02` |
| 2 | Better parts (21:36) | 3 | learned positions, **RoPE**, Llama 3.1† RoPE scaling, **NoPE**, **QK-Norm**, **RMSNorm**, **SwiGLU**, no biases | [02](docs/02_better_parts.md) | `positions.py`, `norms.py`, `mlp.py` | `test_03`, `test_04` |
| 3 | Attention's two costs (32:02) | 4 | KV cache vs attention FLOPs, **FlashAttention** | [03](docs/03_attention_costs_flashattention.md) | `attention.py`, `budgets.py` | `test_05`, `test_01` |
| 4 | Sharing K/V (40:57) | 5 | **MHA, MQA, GQA** | [04](docs/04_mha_mqa_gqa.md) | `attention.py` | `test_05` |
| 5 | Compressing K/V (47:00) | 6 | **MLA**, weight absorption, decoupled RoPE | [05](docs/05_mla.md) | `mla.py` | `test_06` |
| 6 | Windows & sinks (52:11) | 7 | **sliding window**, **chunked** (Llama 4†), **StreamingLLM**, **learned sinks**, **gated attention** | [06](docs/06_sliding_window_and_sinks.md) | `attention.py`, `sinks.py` | `test_05`, `test_07` |
| 7 | Fixed-size memory (1:01:12) | 8 | **linear attention**, **Gated DeltaNet**, **Kimi Delta Attention**, **Mamba / Mamba-2**, **hybrids** | [07](docs/07_linear_attention_and_hybrids.md) | `linear_attention.py`, `hybrid.py` | `test_08` |
| 8 | Sparse attention (1:12:59) | 9 | **DSA** + lightning indexer, **block sparse** (MiniMax†), compressed sparse + heavily compressed (DeepSeek V4†) | [08](docs/08_sparse_attention.md) | `sparse_attention.py` | `test_09` |
| 9 | Mixture of Experts (1:22:06) | 10 | router, top-k, **Mixtral†**, total vs active params | [09](docs/09_mixture_of_experts.md) | `moe.py` | `test_10` |
| 10 | Better experts (1:29:25) | 11 | **fine-grained**, **shared expert**, aux loss, **aux-loss-free bias**, **zero experts** | [10](docs/10_fine_grained_shared_balancing_zero.md) | `moe.py` | `test_10` |
| 11 | Stream, lookup, output (1:36:40) | 12–13 | **mHC**, **attention residuals**, **Engram**, **multi-token prediction**, **diffusion** | [11](docs/11_stream_lookup_output.md) | `residuals.py`, `engram.py`, `mtp.py`, `diffusion.py` | `test_11`, `test_12` |
| 12 | The frontier (1:47:20) | 14 | DeepSeek V4, Kimi K3, MiniMax M3, Qwen 3.5, GLM 5, Gemma 4†, … swap by swap | [12](docs/12_frontier.md) | `frontier.py` | `test_13` |

## Cheat sheet: which budget each swap cuts
| swap | weight memory | compute / token | KV cache | long-context reading |
|---|:-:|:-:|:-:|:-:|
| GQA / MQA | | | ✅ | |
| MLA | | | ✅✅ | |
| Sliding window / chunks | | | ✅ | ✅ |
| Linear attention / GDN / KDA / Mamba (hybrids) | | | ✅✅ | ✅ |
| DSA / block sparse | | | | ✅✅ |
| Compressed sparse + window (as reported for DeepSeek V4†) | | | ✅✅ | ✅✅ |
| FlashAttention | | (faster, same math) | | |
| MoE / fine-grained / shared | ❌ (more) | ✅✅ | | |
| Zero experts | ✅ | ✅ | | |
| Engram | ❌ (lives in host RAM) | ✅ (frees early layers) | | |
| MTP / diffusion | | ✅ fewer passes per reply | | |
| mHC / attention residuals | | quality at ~same cost | | |

## Layout
```
src/llm_arch/        one small NumPy module per idea (read in the order of the table)
tests/               test_01-13 one file per chapter; test_14-19 guide/docs, video pipeline, reference values,
                     robustness and release checks; most tests have a docstring stating what they check
docs/                one explanation per chapter, Mermaid diagrams + figures, and the PDF guide
docs/diagrams/       PNGs drawn by scripts/make_diagrams.py from the tested code
scripts/             make_guide_pdf.py, make_diagrams.py, make_video_specs.py (+ video_spec_data.py)
scripts/guide/       the PDF guide: layout.py (page engine), draw.py (diagram kit), recipes.py, ch_*.py (chapters)
video/               the narrated video course pipeline (episodes, narration, captions, thumbnails)
specs/               one Spec Kit feature per video episode (spec, plan, tasks, review)
.specify/, .claude/  Spec Kit and agent tooling used to plan and build the episodes
```

## Notes on accuracy
* **† marks a reported claim**: a fact about a specific real model (its size, layer recipe, release date or results) as reported in the video or by its developers. This project does not verify those facts. The tests check the mechanisms and the arithmetic built on them; check the model cards before relying on the facts themselves.
* The math (RoPE, MLA absorption, FlashAttention, delta rule, Mamba-2 equivalence, Sinkhorn, speculative verification, …) is checked by the tests, many of them as exact equalities, and `test_17` checks it again against independent re-implementations.
* Headline numbers are computed from first principles: Llama 3.1 8B's published configuration† gives 8,030,261,248 parameters and 128 KiB/token of KV cache; on Sam's 80 GB GPU that is 0 / 3 / 29 / 13 long chats for MHA / GQA / MQA / MLA; Mixtral's published configuration† gives 46.7 B total / 12.9 B active; GPT-2 small is 124,439,808 parameters.
* Facts about the newest models (DeepSeek V4, Kimi K3, MiniMax M3†, …) are taken as stated in the video (`frontier.py`).
* These are teaching implementations: tiny sizes, float64, loops for clarity. Real kernels are fused and batched, but compute the same thing.

## How this was made
This project was built with AI assistance. The code, the tests, the PDF guide, the diagrams and the video pipeline were written with **Claude Code** (Anthropic's coding agent), directed and reviewed by the author. The narration in the video course is a **synthetic voice** (Kokoro text-to-speech), not a human recording.

The safeguard is the test suite: every mechanism the guide explains is checked by a test you can run and break yourself, and every number in the guide is computed by the code rather than typed in. If you find a mistake, please open an issue.

## License

- **Code** (`src/`, `tests/`, `scripts/`, the video pipeline code in `video/`): [MIT](LICENSE).
- **Written and visual material** (the PDF guide, `docs/` and its diagrams, narration text, captions,
  videos and thumbnails): [CC BY 4.0](LICENSE-CC-BY-4.0). Credit "LLM Architectures by Colin Lemus"
  with a link to this repo.
- This course is an **independent, unofficial companion** to Zachary Huang's video
  [“Give Me 2 Hours, I'll Make LLM Architectures Click Forever”](https://www.youtube.com/watch?v=CRHeytFA65g),
  not affiliated with or endorsed by him. **His video is not covered by these licenses.**
- The Spec Kit files in `.specify/` and `.claude/skills/speckit-*` are MIT-licensed by GitHub, Inc.

Details of what each licence covers: [`LICENSING.md`](LICENSING.md) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Citation

If you use this course in teaching or writing, cite it with [`CITATION.cff`](CITATION.cff) (GitHub's
"Cite this repository" button reads it), and please credit Zachary Huang's video as well.

## Contributing

Corrections and new tests are welcome. See [`CONTRIBUTING.md`](CONTRIBUTING.md): run
`python -m pytest`, rebuild the PDF and diagrams when the code they draw from changes, and give a source
for any claim about a specific model. CI runs the suite on Linux and macOS (Python 3.10 and 3.12).
