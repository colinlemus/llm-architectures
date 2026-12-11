# Report: Episode 14 · The frontier, swap by swap

**Module**: `video/episodes/ep14_frontier.py` · **Output**: `video/out/episode_14.mp4` + `episode_14.srt`
**Status**: Implemented (agent self-check; not maintainer approval, FR-011)

## Numbers

| Item | Value |
|---|---|
| Duration | 14 min 31 s (870.7 s), inside the 9–15 min target |
| Audio vs video | 870.741 s vs 870.700 s (0.041 s apart, after the remux described below) |
| Beats | 47 |
| Narration words | 1,980 (WORDS = 1350–2150) |
| Chapters | 6: Introduction, 14.1, 14.2, 14.3, 14.4, Recap |
| Subtitles | burned-in captions + `mov_text` track + sidecar `.srt` |
| Figures shown | 14.1 (6 beats: full, legend spotlight, basics / experts / KV column spotlights), 14.2 (3 beats: left-panel camera, right-panel camera, full) |
| Tests | `python -m pytest tests/test_16_video_episodes.py -q` with `VIDEO_EPISODES=14`: 4 passed |

## Animations (all three required ones, FR-004)

1. **Swap matrix fills row by row** (`anim_matrix`, beats 8–9): the 16 models of `frontier.MODELS` fill in order, the 23 swaps
   regrouped into 7 column groups labelled by budget and episode (group colours and names from the chapter's own
   `GROUP_COL` / `GROUP_NAME` / `SWAP_BUDGET`). The current row is outlined in gold. Beat 8 holds the first row back
   for its introductory sentence (`delay=0.25`).
2. **Config walk-through** (`anim_config`, beats 28–30, plus a static intro still at beat 27): a `config.json` with the
   eight fields of the chapter's 14.3 table; each field is highlighted in turn and an "episode · budget" card with an
   arrow appears beside it.
3. **Whole-course recap** (`anim_course`, beats 42–44): a GPT block map (lookup, norms, attention, MLP, residual stream
   with adds, output head); each episode's swap tag (episodes 1 to 13) lights up in order and the part it touches gets
   a gold outline.

## Where the numbers come from (FR-005)

- `frontier.MODELS` / `frontier.active_fraction`: every model fact (V4 Pro 1.6 T / 49 B / 6 of 384; Flash 3,500 B per
  token and 284 B; Kimi K3 2.8 T / 896 / 16 / 104 B, 1 in 27; Gemma 4 31 B; the share-of-weights percentages), and the
  grid counts (basics in 14 of 16 rows, experts in 12, a KV-cutting swap in 11).
- `budgets.LLAMA_3_1_8B`, `kv_cache_bytes_per_token`, `kv_cache_bytes`, `LONG_CONTEXT`: Llama's 2 × 32 × 8 × 128 × 2 =
  131,072 B per token and 17.18 GB per 131,072-token conversation; Flash's 0.46 GB; the ratio of about 37.
- Quoted from the chapter's 14.3 table: `kv_lora_rank` 512 and `index_topk` 2048 (constants named in the module).

## Decisions made without a human

- **Bridge** (beat 3, about 68 words): recaps Episode 1 (the block), Episode 2 (three budgets) and Episodes 3–13 (swaps).
- **Hedging (FR-012)**: the chapter's "the video's claims" became "the published claims as the guide records them, so
  check each model card". No source-video name, author or timestamp appears anywhere (grep-checked); the title-card
  subtitle is new.
- **Config slide is a composite**: it is not one real model's file. Values appear only where the guide gives one
  (8 = Llama 3.1 8B's KV heads; 512 and 2048 from the chapter table; 896 and 16 = Kimi K3); other values are shown as
  "…", and the narration says so.
- **"The two questions"** (course wrap-up) are taken from the Start Here chapter: "which part did they swap?" and
  "which budget did it shrink?".
- **Course wrap-up lives inside the Recap chapter** (recap callout first with `section="Recap"`, then the course map, the
  two questions, "keep learning", and the outro) so the chapter list stays Introduction + 4 sections + Recap.
- **Outro** names the end of the course and points to the guide PDF, `src/llm_arch/` and `tests/`.
- **Matrix animation text size**: 16 rows plus 23 rotated column labels do not fit at 20 pt; model names are 18 pt and
  column labels 14–15 pt (group headers carry the budget labels). Readable at 1080p in the frame grabs.
- **Ratio "about 37 times"** (17.18 / 0.46) is plain arithmetic on two numbers the chapter gives, computed in code.

## Look-before-render fixes (Constitution IV)

- Contact sheets (8 sheets, all viewed): the first pass showed the column spotlights on Figure 14.1 clipping
  neighbouring dots and the model names, and the left-panel camera on Figure 14.2 cutting its title. Both were fixed
  (`_mx_cols`, camera widened to x = 0.52). The convergence list and budget table text were enlarged to fill the
  slide. The second pass was clean.
- Frame grabs from the first full render (2:25, 2:58, 8:45, 13:30) showed the first matrix beat running about one row
  ahead of the narration, so the fill now waits for the introductory sentence (`delay=0.25`). I re-rendered and
  grabbed 2:25 again: GPT-2's row is highlighted while the caption says GPT-2.

## Pronunciation entries (`Episode.speech`)

`config.json` → "config dot json"; underscores in field names → spaces; `kv lora` → "K V lora"; `nextn` → "next N";
`topk` → "top K"; `tok` → "token"; `n routed` → "N routed"; Kimi → "kimmy"; K3 → "K three"; Qwen → "chwen";
DeepSeek → "Deep Seek"; V4.1 → "V four point one"; V*n* → "V *n*"; MiniMax → "mini max"; M*n* → "M *n*"; GLM, GPT-OSS,
GPT-2('s), KV, MLA, MLP, MTP, mHC, GQA, MQA, GPU, PDF spelled out; LongCat, StepFun, Mixtral, Engram, FlashAttention,
8B. Every all-caps token in the narration (GLM, GPT-2, GPT-OSS, GPU, K3, KV, LLM, M1–M3, MLA, MLP, PDF, V3, V4, V4.1) is
covered by an entry or by the shared table; "LLM" is left as in Episode 0.

## Issues for maintainers (shared code; not edited)

1. **Audio/video length mismatch from `tutor/episode.py`'s ffmpeg call** (`-shortest`): the first render came out with
   audio 870.827 s vs video 870.700 s (0.127 s, over the 0.1 s limit of SC-002). Other episodes show the same drift at
   different sizes (Episode 0: 0.014 s; Episode 9: 0.076 s). Both of my renders gave the same 0.127 s. Workaround inside my own output only: a stream-copy remux
   `ffmpeg -i episode_14.mp4 -map 0:v -map 0:a -map 0:s -map_metadata 0 -map_chapters 0 -c copy -t <video duration>
   -movflags +faststart`, then replace the file. That drops only trailing silence after the outro; chapters and the
   subtitle track are kept. Suggested shared fix: trim the WAV to `round(total * FPS) / FPS` seconds before muxing,
   or pass `-t` with the frame-exact duration instead of relying on `-shortest`.
2. `FigureView` spotlights pad their rectangle by 8 px on each side. On dense figures (14.1's 0.033-wide columns) that
   padding is enough to clip neighbouring dots; I compensated in the module (`_mx_cols`). A note in the plan template
   would help other agents.
3. Housekeeping: `specs/017-ep14-frontier/tasks.md.tmp_unused` is a stray placeholder file I created by mistake and
   could not delete with the allowed commands; it is safe to delete.

## Review notes (timestamps to watch)

- **2:12–3:12**: the swap-matrix animation (two beats); check the row highlight keeps pace with the narration.
- **5:01–5:40**: the Flash vs Llama KV worked example; check "131,072" and "3,500" are read naturally.
- **8:30–9:50**: the config walk-through; check how the voice reads the field names ("num key value heads",
  "K V lora rank", "index top K", "num next N predict layers") and 2048.
- **12:36–13:45**: the whole-course block map lighting up episode by episode.
- **1:34–3:12, any line with "Kimi K3" or "Qwen"**: model-name pronunciations ("kimmy K three", "chwen").
