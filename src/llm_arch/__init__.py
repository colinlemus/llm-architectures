"""llm_arch: every LLM architecture idea from the video, in plain NumPy.

Module map (read in this order, it follows the video):
  common            softmax, activations, validation helpers
  budgets           the three budgets: weight memory, compute per token, KV cache
  gpt2              a tiny but complete GPT-2 with a KV cache
  positions         learned positions, RoPE, Llama 3.1 RoPE scaling, NoPE
  norms             LayerNorm, RMSNorm, QK-Norm
  mlp               GELU MLP, SwiGLU MLP
  attention         masks, MHA / GQA / MQA, FlashAttention (tiled online softmax)
  mla               multi-head latent attention with decoupled RoPE + weight absorption
  sinks             StreamingLLM sinks, learned sinks, gated attention
  linear_attention  linear attention, Gated DeltaNet, Kimi Delta Attention, Mamba-2
  hybrid            linear/full layer patterns and their memory
  sparse_attention  DSA lightning indexer + top-k, block sparse, compressed sparse (V4)
  moe               routers, Mixtral, fine-grained + shared experts, balancing, zero experts
  residuals         plain stream, hyper-connections, mHC (Sinkhorn), attention residuals
  engram            hashed n-gram memory
  mtp               multi-token prediction drafts + verification
  diffusion         masked diffusion decoding on a canvas
  frontier          the frontier models and which swaps each one uses
"""
