"""Teaching plan for each video episode: the hand-written half of every spec (the other half, the
chapter inventory, is read from the guide itself by make_video_specs.py)."""

EPISODES = [
    dict(num=3, key="intro", order=-1, slug="start_here", module="ch_basics", fn="start_here",
         title="Start Here", words=(700, 1500), minutes="6 to 10",
         goals=[
             "The one idea of the whole course: almost every LLM since 2019 is still GPT-2's block, and each lab "
             "swaps one or two parts to spend less of one of three budgets (weight memory, compute per token, KV cache).",
             "The two questions to ask of every method: which part did they swap, and which budget did it shrink?",
             "The running example: Sam serves Llama 3.1 8B on one 80 GB GPU and wants 131,072-token conversations "
             "(16 GB of weights, about 17 GB of KV cache per long conversation).",
             "The map (the GPT block with the part each episode swaps) and how every episode is built: problem, idea, "
             "step by step, numbers, proof by tests.",
             "The notation used everywhere (d, L, H, hd, T, V and friends) and how to follow along in the code and tests.",
         ],
         animations=[
             "Sam's GPU filling up: an 80 GB bar fills with the 16 GB of weights, then 17 GB conversation blocks drop "
             "in until it is full, with a live count (compute with `budgets.conversations_that_fit`).",
             "The course roadmap: five arcs (Foundations 0-2, Better attention 3-7, Fixed and sparse memory 8-9, "
             "Experts 10-11, Frontier 12-14) appear one by one on a timeline, each tagged with the budget it attacks.",
         ],
         numbers=["`llm_arch.budgets`: `LLAMA_3_1_8B`, `dense_param_breakdown(...)['total']`, `weight_memory_bytes`, "
                  "`kv_cache_bytes_per_token`, `kv_cache_bytes`, `LONG_CONTEXT`, `H100_BYTES`, `conversations_that_fit`"],
         speech=["Llama 3.1 8B reads fine; check 'BF16', 'KiB' (shared table already handles them)"],
         next_title="Episode 0 · Foundations"),
    dict(num=4, key="01", order=1, slug="gpt2_block", module="ch_basics", fn="gpt_block",
         title="The GPT-2 block, step by step", words=(1600, 2600), minutes="12 to 16",
         goals=[
             "The whole model at a glance: embeddings, a stack of identical blocks, the output head.",
             "Step 1: token and position embeddings are added (the two 'the' rows: same token, different position).",
             "Step 2: attention, the part where tokens talk: queries, keys, values, scores, the causal mask, "
             "division by the square root of the head size, softmax, weighted sum of values.",
             "Step 3: many heads read the same sentence differently.",
             "Step 4: the MLP widens, bends with GELU, narrows, one token at a time.",
             "Step 5: the residual stream and LayerNorm: every half-block reads a normalised copy and adds an edit.",
             "Step 6: from the last vector to next-token probabilities. Step 7: generating text and why the KV cache exists.",
             "Counting all 124,439,808 parameters of GPT-2 small.",
         ],
         animations=[
             "Attention step by step on TinyGPT2's real numbers: the score matrix fills cell by cell, the causal "
             "mask greys out the future, each row is softmaxed, then the output row is built as a weighted sum of value rows.",
             "The residual highway: one token's vector (bars) passing through the layers, each half-block adding a small edit.",
             "Generation with a KV cache: each step computes one new query and appends one new row to K and V, while "
             "the old rows are reused (contrast with recomputing everything).",
             "Parameter counter: the GPT-2 small parameter table stacks into a bar that ticks up to 124,439,808.",
         ],
         numbers=["`llm_arch.gpt2` (TinyGPT2 and its config, the forward pass functions); the parameter table "
                  "in the chapter (computed in `ch_basics.gpt_block`)"],
         speech=["TinyGPT2 → 'tiny G P T two'", "W_up / W_down → say 'the up matrix' / 'the down matrix'"],
         next_title="Episode 2 · The three budgets"),
    dict(num=5, key="02", order=2, slug="three_budgets", module="ch_basics", fn="three_budgets",
         title="The three budgets", words=(1100, 2300), minutes="9 to 14",
         goals=[
             "Budget 1, weight memory: parameters times 2 bytes; the MLPs dominate; 16.1 GB before a single token is read.",
             "Budget 2, compute per token: 2 FLOPs per weight, plus an attention term that grows linearly with the "
             "token's position.",
             "Budget 3, the KV cache: bytes per token for Llama 3.1 8B (128 KiB); the cache grows one row per token "
             "and passes the size of the whole model at about 122k tokens.",
             "Sam's GPU: how many 131k-token conversations fit next to the weights.",
             "The map of the course: which swap cuts which budget, and what each one costs.",
         ],
         animations=[
             "Parameter breakdown: the parts of Llama 3.1 8B (embedding, attention, MLP, norms, output head) stack "
             "into one bar, with the MLP share called out.",
             "Race to 122k: a KV-cache line grows token by token toward the flat weight-memory line and crosses it, "
             "with the crossing point labelled.",
             "Compute per token versus position: the flat weight cost plus a rising attention slice.",
             "Sam's GPU packing: weights, then 17 GB conversation segments, until no more fit.",
         ],
         numbers=["`llm_arch.budgets`: every function (param breakdown with `['total']`, weight memory, FLOPs per "
                  "token, attention FLOPs, KV bytes per token, conversations that fit)"],
         speech=[],
         next_title="Episode 3 · Better parts: positions, norms, MLP"),
    dict(num=6, key="03", order=3, slug="better_parts", module="ch_attention", fn="better_parts",
         title="Better parts: positions, norms, MLP", words=(1600, 2600), minutes="12 to 16",
         goals=[
             "The upgrade table: GPT-2 (2019) versus Llama-style (2023 onward) parts, and why.",
             "Attention cannot see word order (same words, two orders, same outputs), so positions are needed.",
             "GPT-2's learned position table, then RoPE: rotate each pair of query/key numbers by position, so the "
             "score depends only on the distance between tokens; Llama 3.1's RoPE scaling; NoPE.",
             "LayerNorm to RMSNorm: rescale only, keep the direction, cheaper.",
             "QK-Norm: stop one loud key from winning every match.",
             "GELU MLP to SwiGLU: a gate computed from the token decides what passes. Dropping the biases.",
         ],
         animations=[
             "RoPE clock: two number pairs drawn as hands rotating at different speeds as the position counter "
             "increases; then a query and key moved together keep the same angle between them, so the same score.",
             "Order blindness: shuffle the three words and watch the attention outputs shuffle identically "
             "(no positions), then add positions and watch them change.",
             "LayerNorm versus RMSNorm on one vector: centre then scale, versus scale only (arrow keeps direction).",
             "SwiGLU gate: the up row and the gate row computed from one token, multiplied cell by cell, then narrowed.",
         ],
         numbers=["`llm_arch.positions`, `llm_arch.norms`, `llm_arch.mlp` (as used by the chapter's figures)"],
         speech=["NoPE → 'no pe'", "θ → 'theta'", "LayerNorm/RMSNorm/QK-Norm/SwiGLU/GELU/RoPE already in the shared table"],
         next_title="Episode 4 · Attention's two costs, and FlashAttention"),
    dict(num=7, key="04", order=4, slug="attention_costs", module="ch_attention", fn="attention_costs",
         title="Attention's two costs, and FlashAttention", words=(1100, 2300), minutes="9 to 14",
         goals=[
             "The two costs: the T by T score matrix (memory and memory traffic) and the compute that grows with every pair.",
             "The family tree: four strategies change the model (share KV, compress KV, restrict who reads whom, "
             "fixed-size memory); FlashAttention changes only how the same attention is computed.",
             "FlashAttention: work tile by tile in fast on-chip memory and never build the whole matrix.",
             "The online softmax, step by step: running max m, running total ℓ, rescaling the accumulator; the "
             "exact table from the chapter.",
             "Proof: it gives the same answer as ordinary attention (the tests).",
         ],
         animations=[
             "Quadratic growth: the score matrix redraws as T doubles (area times four), with a memory counter.",
             "Tile sweep: 16 by 16 tiles light up one at a time across the causal score matrix (full tiles, diagonal "
             "tiles, skipped tiles), with only the current tile 'on chip'.",
             "Online softmax: the chapter's table played row by row: new scores arrive, m updates, the old total and "
             "accumulator are rescaled by e^(m − m'), and the final acc / ℓ equals the ordinary softmax result.",
         ],
         numbers=["`llm_arch.attention.flash_attention` and the chapter's online-softmax table values"],
         speech=["FlashAttention → 'flash attention'", "SRAM → 'S RAM'", "HBM → 'H B M'", "ℓ → 'ell'"],
         next_title="Episode 5 · Sharing keys and values: MHA, MQA, GQA"),
    dict(num=8, key="05", order=5, slug="kv_sharing", module="ch_attention", fn="kv_sharing",
         title="Sharing keys and values: MHA, MQA, GQA", words=(1000, 2100), minutes="8 to 12",
         goals=[
             "Multi-head (one KV head per query head), multi-query (one shared KV head) and grouped-query "
             "(a few KV heads, each shared by a group).",
             "Grouped-query attention step by step, following the chapter's code.",
             "What it buys Sam: cache per token, per 131k conversation, and conversations on an 80 GB GPU "
             "(MHA: none fit, GQA: 3, MQA: 29).",
             "The trade-off: fewer KV heads means less to read, but each head can see less.",
         ],
         animations=[
             "Heads merging: 32 query heads drawn in a row; their KV heads collapse from 32 to 8 to 1 while a "
             "cache-per-token bar shrinks alongside.",
             "Conversations on the GPU for the three layouts, side by side, filling the 80 GB bar.",
         ],
         numbers=["`llm_arch.attention.grouped_query_attention`, `llm_arch.budgets` (KV bytes per token, conversations that fit)"],
         speech=["MHA → 'M H A'", "MQA → 'M Q A'", "GQA → 'G Q A'"],
         next_title="Episode 6 · Compressing keys and values: MLA"),
    dict(num=9, key="06", order=6, slug="mla", module="ch_attention", fn="mla_chapter",
         title="Compressing keys and values: MLA", words=(1100, 2300), minutes="9 to 14",
         goals=[
             "MLA step by step: store one small latent per token (512 numbers of content plus a small RoPE key) "
             "instead of full keys and values for every head.",
             "The absorption trick: regroup the multiplication so the keys are never rebuilt per token.",
             "The wrinkle: RoPE sits in the middle of the product and breaks the trick, hence the separate RoPE key.",
             "The numbers: a model with almost twice the layers stores about half as much per token.",
         ],
         animations=[
             "Compress and expand: a token's vector squeezes into the small green latent (stored), and per-head keys "
             "and values unfold from it only when needed.",
             "Regrouping: the same score computed two ways, (q · W) · c versus q · (c · W), with a work counter "
             "showing which grouping avoids per-token work.",
             "Cache per token comparison bars (Llama-style GQA versus MLA).",
         ],
         numbers=["`llm_arch.mla` (as used in the chapter figures); `llm_arch.budgets` for cache sizes"],
         speech=["MLA → 'M L A'", "W_uk → 'the up-key matrix'"],
         next_title="Episode 7 · Sliding windows, chunks and attention sinks"),
    dict(num=10, key="07", order=7, slug="windows_sinks", module="ch_attention", fn="windows_and_sinks",
         title="Sliding windows, chunks and attention sinks", words=(1200, 2400), minutes="10 to 15",
         goals=[
             "Masks decide who may read whom: causal, sliding window, chunked.",
             "Why windows still work: interleave a few full-attention layers (layer recipes; Gemma 3's ratio).",
             "Windowed layers cap their cache; only the full layers keep growing.",
             "The trap: attention sinks. Softmax must spend all its attention, so a head with nothing to read dumps "
             "it on token 0, and evicting token 0 breaks the model.",
             "Three fixes: StreamingLLM (never evict the first tokens), a learned sink (an empty chair), gated attention.",
         ],
         animations=[
             "Window sweep: a reading token moves down the sequence and its blue window of readable tokens slides with it, "
             "compared with the causal and chunked masks.",
             "Reach through layers: how far information can travel after each layer when windowed layers are "
             "interleaved with occasional full layers.",
             "Sink soaking: a sink logit slider rises, the sink's share grows, and the head's output fades toward silence.",
         ],
         numbers=["`llm_arch.attention` (masks), `llm_arch.sinks`, chapter figures' data"],
         speech=["StreamingLLM → 'streaming L L M'", "GPT-OSS → 'G P T O S S'", "MiMo → 'mee-mo'", "Qwen → 'chwen'"],
         next_title="Episode 8 · Fixed-size memory: linear attention, DeltaNet, Mamba, hybrids"),
    dict(num=11, key="08", order=8, slug="linear_family", module="ch_memory", fn="linear_family",
         title="Fixed-size memory: linear attention, DeltaNet, Mamba, hybrids", words=(1600, 2600), minutes="12 to 16",
         goals=[
             "Drop the softmax and the multiplication can be regrouped: (QKᵀ)V = Q(KᵀV), a fixed d by d summary.",
             "The recurrent form: each token adds one outer product to the same memory matrix.",
             "The catch: one summary gets muddy (writing twice under the same key blurs).",
             "Fix 1: fade old memory with a gate (gated linear attention, Mamba-2). Fix 2: overwrite with the delta "
             "rule (Gated DeltaNet). Fix 3: a separate fade for every row (Kimi Delta Attention).",
             "Mamba-2 is the same machine under different names.",
             "Hybrids: mostly linear layers plus a few full-attention layers, and what that does to the cache.",
         ],
         animations=[
             "Memory writes: a 4 by 4 memory matrix accumulates one outer product per token with real numbers "
             "(as in figure 8.2), then a query reads from it.",
             "Add versus replace: the same key written twice; plain addition blurs the value, the delta rule replaces it.",
             "Fading: a written value decays step by step for gate values a = 1 and a = 0.6.",
             "Hybrid cache: per-layer memory bars where linear layers stay flat and the few full layers grow with tokens.",
         ],
         numbers=["`llm_arch.linear_attention`, `llm_arch.hybrid` (as used by the chapter figures)"],
         speech=["DeltaNet → 'delta net'", "GLA → 'G L A'", "KDA → 'K D A'", "Mamba-2 → 'mamba two'", "β → 'beta'", "Δ → 'delta'"],
         next_title="Episode 9 · Sparse attention: DSA, block sparse, DeepSeek V4"),
    dict(num=12, key="09", order=9, slug="sparse", module="ch_memory", fn="sparse",
         title="Sparse attention: DSA, block sparse, DeepSeek V4", words=(1100, 2300), minutes="9 to 14",
         goals=[
             "DSA: a cheap lightning indexer scores every past token, top-k selection keeps k, and full attention "
             "runs only on those.",
             "The cost: the expensive attention stops growing at k tokens; the indexer still touches everything, but cheaply.",
             "Block sparse (MiniMax): same budget of reads, very different memory access patterns.",
             "DeepSeek V4: shrink the cache and the reading (compress, then read a few entries).",
         ],
         animations=[
             "Indexer then pick: for one query row, indexer scores appear for every past token, the top k light up, "
             "and only those feed attention (DSA, 16 tokens, real data).",
             "Cost curves: dense attention cost rising with context versus sparse attention flattening at k.",
             "Token gather versus block gather: memory reads drawn as scattered single cells versus contiguous blocks.",
         ],
         numbers=["`llm_arch.sparse_attention` (`lightning_indexer`, `topk_select_mask`, `sparse_attention`, `compress_kv`)"],
         speech=["DSA → 'D S A'", "MiniMax → 'mini max'", "top-k → 'top k'"],
         next_title="Episode 10 · Mixture of Experts"),
    dict(num=13, key="10", order=10, slug="moe", module="ch_experts", fn="moe",
         title="Mixture of Experts", words=(1100, 2300), minutes="9 to 14",
         goals=[
             "A Mixtral-style MoE layer: a router sends each token to 2 of 8 experts and adds their outputs.",
             "The router step by step with real numbers: scores, top-k, softmax over the winners, weighted sum.",
             "Routing many tokens: every token picks exactly 2; some experts get more tokens than others.",
             "Total versus active parameters: Mixtral holds 46.7 B weights but each token computes with 12.9 B.",
             "The catch: experts don't specialise by topic the way people imagine.",
         ],
         animations=[
             "Router at work: one token's 8 expert scores appear, the top 2 light up, their weights renormalise to "
             "add to 1, and the two expert outputs combine.",
             "Token traffic: 24 tokens flow into 8 experts, with load counters per expert (figure 10.3 data).",
             "Total versus active: two bars, memory held versus compute used per token.",
         ],
         numbers=["`llm_arch.moe` (`softmax_topk_router`, `moe_layer`)", "chapter's model table"],
         speech=["MoE already in shared table", "Mixtral → 'mix-trawl'", "top-k → 'top k'"],
         next_title="Episode 11 · Better experts: fine-grained, shared, balanced, zero"),
    dict(num=14, key="11", order=11, slug="better_experts", module="ch_experts", fn="better_experts",
         title="Better experts: fine-grained, shared, balanced, zero", words=(1200, 2400), minutes="10 to 15",
         goals=[
             "Fine-grained experts (DeepSeekMoE): same compute, many more ways to combine knowledge.",
             "The shared expert: a front desk every token visits, so routed experts can specialise.",
             "Load balancing: routing collapse, the classic auxiliary loss, and DeepSeek V3's loss-free bias.",
             "Zero experts (LongCat): some tokens skip compute entirely.",
             "The trend: total parameters from 47 B to 2.8 T while active parameters grew far less.",
         ],
         animations=[
             "Combinations explode: choose 2 of 8 gives 28 combinations; choose 8 of 64 gives billions; a counter "
             "spins up as the experts get finer.",
             "Bias balancing: expert load bars start lopsided (router favours experts 1 and 2) and even out as the "
             "bias updates step by step (the chapter's simulation).",
             "Zero experts: tokens routed to a zero expert pass straight through, and the compute meter drops.",
         ],
         numbers=["`llm_arch.moe` (balancing simulation, `moe_layer(..., n_zero_experts=2)`); chapter's trend data"],
         speech=["DeepSeekMoE → 'deep seek M O E'", "LongCat → 'long cat'", "Meituan → 'may twan'"],
         next_title="Episode 12 · Rewiring the residual stream: mHC and attention residuals"),
    dict(num=15, key="12", order=12, slug="residual_stream", module="ch_frontier", fn="residual_stream",
         title="Rewiring the residual stream: mHC and attention residuals", words=(1100, 2300), minutes="9 to 14",
         goals=[
             "The problem: every layer's edit is added at weight exactly 1, so the stream grows and early edits get drowned.",
             "Hyper-connections: four lanes instead of one, with learned read, write and mixing weights.",
             "mHC (DeepSeek V4): only allow mixing matrices that cannot amplify (doubly stochastic, via Sinkhorn-Knopp).",
             "Why it matters: junctions slightly above the identity explode after 64 layers; mHC stays bounded.",
             "Attention residuals (Kimi K3): each layer chooses which earlier outputs to read with a softmax.",
         ],
         animations=[
             "Growing stream: the residual vector's length after each of 64 layers (plain residual stream).",
             "Sinkhorn-Knopp: a 4 by 4 matrix alternately normalising rows and columns until every row and column sums to 1.",
             "Amplification race: the product of 64 slightly-too-big junctions blowing up versus mHC junctions staying flat.",
         ],
         numbers=["`llm_arch.residuals` (`plain_residual_stream`, `sinkhorn_knopp`, `attention_residual_input`)"],
         speech=["mHC → 'M H C'", "Sinkhorn-Knopp → 'sink horn nop'", "Kimi K3 → 'kimmy K three'"],
         next_title="Episode 13 · New lookup and new output: Engram, MTP, diffusion"),
    dict(num=16, key="13", order=13, slug="lookup_output", module="ch_frontier", fn="lookup_and_output",
         title="New lookup and new output: Engram, MTP, diffusion", words=(1200, 2400), minutes="10 to 15",
         goals=[
             "Engram (DeepSeek): a giant phrase book at the entrance; n-gram hashes pick table rows to add.",
             "Multi-token prediction: draft several tokens ahead, verify them all in one pass; expected tokens per "
             "pass = 1 + p + p² + ….",
             "Diffusion decoding: fill a whole block of text at once over a few passes, most confident tokens first.",
         ],
         animations=[
             "Phrase book lookup: a sliding n-gram window over the tokens, each n-gram hashed to a table row that lights up.",
             "Draft and verify: drafted tokens appear ahead, the verifier ticks them green until the first red, "
             "and the accepted count is tallied per pass (real `speculative_decode` run).",
             "Diffusion canvas: 32 masked slots, 4 revealed per pass over 8 passes (real `masked_diffusion_decode` run).",
         ],
         numbers=["`llm_arch.engram` (`ngram_hash`), `llm_arch.mtp` (`speculative_decode`), `llm_arch.diffusion` "
                  "(`masked_diffusion_decode`)"],
         speech=["Engram → 'en gram'", "MTP → 'M T P'", "n-gram → 'N gram'"],
         next_title="Episode 14 · The frontier, swap by swap"),
    dict(num=17, key="14", order=14, slug="frontier", module="ch_frontier", fn="frontier_chapter",
         title="The frontier, swap by swap", words=(1100, 2400), minutes="9 to 15",
         goals=[
             "Who uses what: the swap matrix of frontier models, coloured by which part of the block each swap touches.",
             "Highlights: KV budget per conversation and compute as active over total parameters across models.",
             "Reading a model's config file: which field maps to which episode and budget.",
             "Where it is converging: for each budget, what grows it and which swaps cut it.",
             "Course wrap-up: the one idea again, the two questions, and how to keep learning with the code and tests.",
         ],
         animations=[
             "Swap matrix fills model by model (row by row), with the column groups labelled by budget.",
             "Config walk-through: a config file on screen with each field highlighted in turn, the episode and "
             "budget it maps to appearing beside it.",
             "Whole-course recap: the GPT block map with each episode's swap lighting up in order.",
         ],
         numbers=["`llm_arch.frontier` (`MODELS` and helpers), chapter tables"],
         speech=["model names: check each one in the stills' captions (e.g. 'Kimi K3' → 'kimmy K three', 'Qwen' → 'chwen')"],
         next_title="(end of course: thank the viewer, point to the PDF and the tests)"),
]
