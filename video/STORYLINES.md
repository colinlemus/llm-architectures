# Video storylines: "LLM Architectures, Step by Step"

Source: docs/LLM_Architectures_Guide.pdf (every number below is in the PDF and computed by src/llm_arch).
The one idea: every LLM today is still GPT-2's block, with parts swapped to spend less of three
budgets: weight memory, compute per token, and the KV cache.
Format: 1920x1080, 30 fps, HyperFrames (HTML -> video). Length 2.5-3.5 min.

## A. "How many chats fit?" (recommended)
Device: a number lands, the worked example is Sam's 80 GB GPU. Form: one frame that rebuilds.
Sam wants to serve Llama 3.1 8B. The video is one GPU memory bar that keeps rebuilding. Each swap the
video names visibly changes how many 131k-token conversations fit, so the viewer follows a single
running count.
- First 2 s: an 80 GB bar fills with 16.1 GB of blue weights. A green 17.18 GB conversation drops in,
  and a counter reads "chats: ?".
- Beats: hook (how many fit?) -> the GPT-2 block drawn one part per beat -> the KV cache math
  (2 x 32 x 8 x 128 x 2 B = 128 KiB per token) -> MHA 0 chats -> GQA 3 -> MLA 13 -> MQA 29 -> the
  second budget (compute: FlashAttention tiles, Mixtral 46.7 B total vs 12.9 B active, DSA top-2,048)
  -> the newest swaps (linear hybrids, mHC lanes, MTP drafts) -> payoff: DeepSeek V4 Flash's
  0.46 GB vs 17.18 GB -> the one idea in one line.
- Look: the PDF's palette (navy #1f3a5f ground for titles, white working stage, gold #e0a43a accent,
  blue/orange/green for the three budgets). DejaVu-style sans; matrices drawn as real cell grids.
- Sound: a calm minimal pulse (~100 bpm) that stays sparse while chats read 0, opens up at GQA, and
  peaks once at the V4 Flash payoff. A pop on each counter change, a whoosh on chapter cuts.

## B. "The block that never changed"
Device: the object is the explanation. Form: an endless zoom.
The GPT-2 block is drawn as a machine. One real token, "dog", travels through it: embedding,
attention, MLP, output head. The camera then dives into each part and the part is swapped in place:
the RoPE clock hands, RMSNorm, GQA's shared heads, MLA's latent, the MoE router lighting 2 of 8
experts, mHC's four lanes, MTP drafts. It pulls back out at the end to show the 2026 swap matrix
lighting up model by model.
- First 2 s: "dog bites man" and "man bites dog" enter the block and come out identical, with the
  caption "attention can't see word order".
- Beats: hook (order-blindness) -> the block assembles -> 8 dives (positions, norms, MLP, KV sharing,
  latents, windows/sinks, linear memory, experts) -> stream/lookup/output -> pull back -> swap matrix
  -> one line.
- Look: blueprint machine on warm white, each part in its PDF chapter colour, with live numbers
  shown on the parts.
- Sound: a mechanical, ticking bed (~90 bpm). Each dive gets a low whoosh and the matrix reveal a
  riser.

## C. "2019 -> 2026 in one block" (the bold one)
Device: type carries the argument. Form: match cuts on the beat.
A model card morphs from one model into the next: GPT-2 -> Llama 3.1 -> Mixtral -> DeepSeek V3 ->
DeepSeek V4 -> Kimi K3. The block's outline holds still while each swap is stamped onto it, and large
numbers land on the beat: 0.124 B -> 8.03 B -> 46.7 B / 12.9 B active -> 671 B / 37 B -> 1.6 T / 49 B
-> 2.8 T / 104 B, "1 weight in 27".
- First 2 s: "124,439,808" fills the frame and resolves into "GPT-2, 2019".
- Beats: hook -> six model cards (each card adds 1-3 swaps and its budget bar moves) -> converging
  trends -> swap matrix -> one line.
- Look: full-bleed colour fields per budget, oversized numerals, the gold accent only on the payoff.
- Sound: a driving electronic track (~120 bpm). Cuts land on the beat, with a riser into Kimi K3.
