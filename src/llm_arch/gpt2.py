"""Chapter 1: a complete, tiny GPT-2 in NumPy.

GPT-2's block (2019) is the skeleton every model in the video still uses:

    x = token_embedding + learned_position_embedding
    repeat n_layers times:
        x = x + Attention(LayerNorm(x))      # tokens talk to each other (causal mask)
        x = x + MLP(LayerNorm(x))            # each token thinks alone (GELU)
    logits = LayerNorm(x) @ token_embedding.T   # tied output head

`forward` processes a whole sequence. `forward_step` processes one new token using a
KV cache (stored keys/values of all previous tokens) so earlier tokens are never
recomputed. The tests prove both give identical logits.
"""
from __future__ import annotations

import numpy as np

from .common import causal_mask, gelu, require, rng, scaled_dot_product_attention


def layer_norm(x, gamma, beta, eps: float = 1e-5):
    mean = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta


class TinyGPT2:
    def __init__(self, vocab_size: int = 50, d_model: int = 32, n_heads: int = 4,
                 n_layers: int = 2, max_len: int = 64, seed: int = 0):
        require(vocab_size > 1 and d_model > 0 and n_layers > 0 and max_len > 0, "sizes must be positive")
        require(d_model % n_heads == 0, f"d_model {d_model} must be divisible by n_heads {n_heads}")
        self.vocab_size, self.d_model, self.n_heads = vocab_size, d_model, n_heads
        self.n_layers, self.max_len, self.head_dim = n_layers, max_len, d_model // n_heads
        g = rng(seed)
        s = 0.1
        d = d_model
        self.wte = g.normal(0, s, (vocab_size, d))
        self.wpe = g.normal(0, s, (max_len, d))
        self.layers = []
        for _ in range(n_layers):
            self.layers.append(dict(
                ln1_g=np.ones(d), ln1_b=np.zeros(d),
                W_qkv=g.normal(0, s, (d, 3 * d)), b_qkv=np.zeros(3 * d),
                W_o=g.normal(0, s, (d, d)), b_o=np.zeros(d),
                ln2_g=np.ones(d), ln2_b=np.zeros(d),
                W_fc=g.normal(0, s, (d, 4 * d)), b_fc=np.zeros(4 * d),
                W_proj=g.normal(0, s, (4 * d, d)), b_proj=np.zeros(d),
            ))
        self.lnf_g, self.lnf_b = np.ones(d), np.zeros(d)

    # ---------------------------------------------------------------- counting
    def num_params(self) -> int:
        n = self.wte.size + self.wpe.size + self.lnf_g.size + self.lnf_b.size
        for layer in self.layers:
            n += sum(p.size for p in layer.values())
        return n

    @staticmethod
    def expected_num_params(vocab_size: int, d_model: int, n_layers: int, max_len: int) -> int:
        """Closed form: V*d + ctx*d + L*(12 d^2 + 13 d) + 2d  (tied output head)."""
        d = d_model
        return vocab_size * d + max_len * d + n_layers * (12 * d * d + 13 * d) + 2 * d

    # ---------------------------------------------------------------- helpers
    def _check_tokens(self, tokens) -> np.ndarray:
        tokens = np.asarray(tokens)
        require(tokens.ndim == 1 and tokens.size > 0, "tokens must be a non-empty 1-D sequence")
        require(np.issubdtype(tokens.dtype, np.integer), "tokens must be integers")
        require(tokens.min() >= 0 and tokens.max() < self.vocab_size, "token id out of vocabulary")
        require(tokens.size <= self.max_len, f"sequence longer than max_len={self.max_len}")
        return tokens

    def _split(self, x):  # (T, d) -> (H, T, hd)
        t = x.shape[0]
        return x.reshape(t, self.n_heads, self.head_dim).transpose(1, 0, 2)

    def _merge(self, x):  # (H, T, hd) -> (T, d)
        return x.transpose(1, 0, 2).reshape(x.shape[1], self.d_model)

    def _mlp(self, layer, x):
        h = layer_norm(x, layer["ln2_g"], layer["ln2_b"])
        return gelu(h @ layer["W_fc"] + layer["b_fc"]) @ layer["W_proj"] + layer["b_proj"]

    def _logits(self, x):
        return layer_norm(x, self.lnf_g, self.lnf_b) @ self.wte.T

    # ---------------------------------------------------------------- forward
    def forward(self, tokens, return_attention: bool = False):
        """Full-sequence forward pass. Returns logits (T, vocab)."""
        tokens = self._check_tokens(tokens)
        t = tokens.size
        x = self.wte[tokens] + self.wpe[:t]
        mask = causal_mask(t)
        attn_maps = []
        for layer in self.layers:
            h = layer_norm(x, layer["ln1_g"], layer["ln1_b"])
            q, k, v = np.split(h @ layer["W_qkv"] + layer["b_qkv"], 3, axis=-1)
            out, w = scaled_dot_product_attention(self._split(q), self._split(k), self._split(v), mask)
            attn_maps.append(w)
            x = x + self._merge(out) @ layer["W_o"] + layer["b_o"]
            x = x + self._mlp(layer, x)
        logits = self._logits(x)
        return (logits, attn_maps) if return_attention else logits

    def new_cache(self) -> list[dict]:
        hd = self.head_dim
        return [dict(k=np.zeros((self.n_heads, 0, hd)), v=np.zeros((self.n_heads, 0, hd))) for _ in self.layers]

    def forward_step(self, token: int, cache: list[dict]):
        """Process ONE new token, reading earlier tokens only from the KV cache."""
        pos = cache[0]["k"].shape[1]
        require(pos < self.max_len, "KV cache is full (max_len reached)")
        require(0 <= int(token) < self.vocab_size, "token id out of vocabulary")
        x = (self.wte[int(token)] + self.wpe[pos])[None, :]
        for layer, c in zip(self.layers, cache):
            h = layer_norm(x, layer["ln1_g"], layer["ln1_b"])
            q, k, v = np.split(h @ layer["W_qkv"] + layer["b_qkv"], 3, axis=-1)
            c["k"] = np.concatenate([c["k"], self._split(k)], axis=1)
            c["v"] = np.concatenate([c["v"], self._split(v)], axis=1)
            out, _ = scaled_dot_product_attention(self._split(q), c["k"], c["v"])  # no mask: cache only holds the past
            x = x + self._merge(out) @ layer["W_o"] + layer["b_o"]
            x = x + self._mlp(layer, x)
        return self._logits(x)[0], cache

    def generate(self, prompt, n_new: int):
        """Greedy decoding with a KV cache: prefill the prompt, then one token per pass."""
        prompt = self._check_tokens(prompt)
        require(n_new >= 0 and prompt.size + n_new <= self.max_len, "too many tokens requested")
        cache = self.new_cache()
        logits = None
        for tok in prompt:
            logits, cache = self.forward_step(int(tok), cache)
        out = list(int(t) for t in prompt)
        for _ in range(n_new):
            nxt = int(np.argmax(logits))
            out.append(nxt)
            logits, cache = self.forward_step(nxt, cache)
        return out, cache

    @staticmethod
    def cache_values(cache: list[dict]) -> int:
        return sum(c["k"].size + c["v"].size for c in cache)
