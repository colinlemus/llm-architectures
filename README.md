# LLM Architectures: every method, built and tested

A hands-on course built from Zachary Huang's video **[“Give Me 2 Hours, I'll Make LLM Architectures Click Forever”](https://www.youtube.com/watch?v=CRHeytFA65g)**.
Every architecture idea in the video is implemented in **plain NumPy** (no frameworks, every line of math visible), each one has **tests that prove how it works**, and each chapter has an **explanation doc with diagrams**.

> **The one idea:** nearly every LLM today is still **GPT-2's 2019 block** (attention, then an MLP, stacked), with a few parts swapped to spend less of one of three budgets: **weight memory**, **compute per token**, or the **KV cache**.

## The step-by-step PDF guide
**[`docs/LLM_Architectures_Guide.pdf`](docs/LLM_Architectures_Guide.pdf)** is an 80-page illustrated walkthrough: foundations, the GPT-2 block step by step, the three budgets, and then every swap in the video (Chapters 3-14). It has numbered steps, worked numbers, and 73 figures, and closes with appendices for the test index, a glossary and formulas. Every matrix, curve and number in it is computed by this project's code when the PDF is built, and each section names the tests that prove its claims. It has bookmarks and a clickable table of contents.
```bash
python scripts/make_guide_pdf.py                        # rebuild docs/LLM_Architectures_Guide.pdf (~10 s)
python scripts/make_guide_pdf.py out.pdf --png=pages/   # other path, plus PNG previews of every page
```
`pypdf` is optional (bookmarks and clickable contents); everything else uses numpy + matplotlib.

## Quick start
```bash
cd "LLM Architectures"
pip install numpy matplotlib pytest      # or: pip install -e ".[dev]"
python -m pytest -v                      # 144 tests (137 for the models + 7 for the PDF layout)
python scripts/make_diagrams.py          # regenerate docs/diagrams/*.png from the code
LLM_ARCH_SEED=7 python -m pytest         # rerun with different random data
```
Read `pytest -v` output like a checklist: test names are sentences (`test_kv_cache_decoding_gives_identical_logits`, `test_absorbed_mla_equals_rebuilding_every_key_and_value`, …).

## How to study each chapter
1. Read the doc in `docs/` (intuition → math → Mermaid diagram → generated figure).
2. Read the module in `src/llm_arch/`. Each is short and commented.
3. Read the matching test file and run it alone, e.g. `python -m pytest -v tests/test_06_mla.py`.
4. **Break something on purpose** (drop the causal mask, remove the rescale in FlashAttention, apply RoPE to MLA's latent) and watch which tests fail and why.

## The video course

`video/` turns the PDF into a narrated tutorial: one episode per chapter, with the guide's own figures,
custom animations, local Kokoro narration, burned-in captions and chapter markers, joined into one
full-course video. Episode 0 (`video/out/episode_00.mp4`, 11 min) is the approved reference. Every other
episode is a Spec Kit feature in `specs/`, built by parallel agents (`video/run_agents.sh`). See
[`video/README.md`](video/README.md).

## Learning path and method index
| # | Chapter (video time) | Methods | Doc | Code | Tests |
|---|---|---|---|---|---|
| 1 | GPT block & three budgets (01:31) | GPT-2 block, causal attention, KV cache, weight/compute/KV budgets | [01](docs/01_gpt_block_and_budgets.md) | `gpt2.py`, `budgets.py` | `test_01`, `test_02` |
| 2 | Better parts (21:36) | learned positions, **RoPE**, Llama 3.1 RoPE scaling, **NoPE**, **QK-Norm**, **RMSNorm**, **SwiGLU**, no biases | [02](docs/02_better_parts.md) | `positions.py`, `norms.py`, `mlp.py` | `test_03`, `test_04` |
| 3 | Attention's two costs (32:02) | KV cache vs attention FLOPs, **FlashAttention** | [03](docs/03_attention_costs_flashattention.md) | `attention.py` | `test_05` |
| 4 | Sharing K/V (40:57) | **MHA, MQA, GQA** | [04](docs/04_mha_mqa_gqa.md) | `attention.py` | `test_05` |
| 5 | Compressing K/V (47:00) | **MLA**, weight absorption, decoupled RoPE | [05](docs/05_mla.md) | `mla.py` | `test_06` |
| 6 | Windows & sinks (52:11) | **sliding window**, **chunked** (Llama 4), **StreamingLLM**, **learned sinks**, **gated attention** | [06](docs/06_sliding_window_and_sinks.md) | `attention.py`, `sinks.py` | `test_05`, `test_07` |
| 7 | Fixed-size memory (1:01:12) | **linear attention**, **Gated DeltaNet**, **Kimi Delta Attention**, **Mamba / Mamba-2**, **hybrids** | [07](docs/07_linear_attention_and_hybrids.md) | `linear_attention.py`, `hybrid.py` | `test_08` |
| 8 | Sparse attention (1:12:59) | **DSA** + lightning indexer, **block sparse** (MiniMax), **DeepSeek V4** compressed sparse + heavily compressed | [08](docs/08_sparse_attention.md) | `sparse_attention.py` | `test_09` |
| 9 | Mixture of Experts (1:22:06) | router, top-k, **Mixtral**, total vs active params | [09](docs/09_mixture_of_experts.md) | `moe.py` | `test_10` |
| 10 | Better experts (1:29:25) | **fine-grained**, **shared expert**, aux loss, **aux-loss-free bias**, **zero experts** | [10](docs/10_fine_grained_shared_balancing_zero.md) | `moe.py` | `test_10` |
| 11 | Stream, lookup, output (1:36:40) | **mHC**, **attention residuals**, **Engram**, **multi-token prediction**, **diffusion** | [11](docs/11_stream_lookup_output.md) | `residuals.py`, `engram.py`, `mtp.py`, `diffusion.py` | `test_11`, `test_12` |
| 12 | The frontier (1:47:20) | DeepSeek V4, Kimi K3, MiniMax M3, Qwen 3.5, GLM 5, Gemma 4, … swap by swap | [12](docs/12_frontier.md) | `frontier.py` | `test_13` |

## Cheat sheet: which budget each swap cuts
| swap | weight memory | compute / token | KV cache | long-context reading |
|---|:-:|:-:|:-:|:-:|
| GQA / MQA | | | ✅ | |
| MLA | | | ✅✅ | |
| Sliding window / chunks | | | ✅ | ✅ |
| Linear attention / GDN / KDA / Mamba (hybrids) | | | ✅✅ | ✅ |
| DSA / block sparse | | | | ✅✅ |
| DeepSeek V4 compressed sparse | | | ✅✅ | ✅✅ |
| FlashAttention | | (faster, same math) | | |
| MoE / fine-grained / shared | ❌ (more) | ✅✅ | | |
| Zero experts | ✅ | ✅ | | |
| Engram | ❌ (lives in host RAM) | ✅ (frees early layers) | | |
| MTP / diffusion | | ✅ fewer passes per reply | | |
| mHC / attention residuals | | quality at ~same cost | | |

## Layout
```
src/llm_arch/      one small NumPy module per idea (read in the order of the table)
tests/             one test file per chapter; every test docstring states the property it proves
docs/              one explanation per chapter, Mermaid diagrams + figures
docs/diagrams/     PNGs drawn by scripts/make_diagrams.py from the tested code
scripts/           make_diagrams.py, make_guide_pdf.py
scripts/guide/     the PDF guide: layout.py (page engine), draw.py (diagram kit), ch_*.py (chapters)
```

## Notes on accuracy
* The math (RoPE, MLA absorption, FlashAttention, delta rule, Mamba-2 equivalence, Sinkhorn, speculative verification, …) is verified by the tests, many of them as exact equalities.
* Headline numbers are reproduced from first principles where possible: Llama 3.1 8B = 8,030,261,248 params, 128 KiB/token KV cache, 0 / 3 / 29 / 13 chats on an 80 GB GPU, Mixtral 46.7 B / 12.9 B, GPT-2 small = 124,439,808.
* Facts about the newest models (DeepSeek V4, Kimi K3, MiniMax M3, …) are taken **as stated in the video** (`frontier.py`). Check the model cards before relying on them.
* These are teaching implementations: tiny sizes, float64, loops for clarity. Real kernels are fused and batched, but compute the same thing.
