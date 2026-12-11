"""Chapter 11b: Engram, a giant phrase book (DeepSeek).

GPT-2's embedding looks up ONE token at a time, so "Princess of Wales" must be
assembled over several layers. Engram adds tables indexed by the last 2, 3 (or 4)
tokens: hash the n-gram to a row number, read that row, and add it into the residual
stream (gated by the current hidden state). Every layer still runs; the early layers
are simply freed from rebuilding familiar phrases. Only rows for n-grams that appear
are read, so memory is conditional the way MoE makes compute conditional, and the
tables can live in ordinary host RAM.
"""
from __future__ import annotations

import numpy as np

from .common import as_array, require, require_int, rng, sigmoid
from .norms import rms_norm

_PRIME = (1 << 61) - 1


def ngram_hash(ngram, table_size: int, seed: int = 0) -> int:
    """Deterministic polynomial hash of a tuple of token ids into [0, table_size)."""
    table_size = require_int("table_size", table_size, 1)
    h = (seed * 1_000_003 + 0x9E3779B97F4A7C15) % _PRIME
    for tok in ngram:
        h = (h * 1_099_511_628_211 + require_int("token", tok, 0) + 1) % _PRIME
    return int(h % table_size)


class EngramMemory:
    def __init__(self, table_size: int = 4096, d_model: int = 16, orders=(2, 3), seed: int = 0):
        table_size, d_model = require_int("table_size", table_size, 1), require_int("d_model", d_model, 1)
        require(len(orders) > 0, "need at least one n-gram order")
        require(all(require_int("order", n) >= 2 for n in orders), "n-gram orders must be >= 2")
        require(len(set(orders)) == len(orders), f"n-gram orders must be distinct, got {tuple(orders)}")
        g = rng(seed)
        self.orders, self.table_size, self.d_model = tuple(orders), table_size, d_model
        self.tables = {n: g.normal(0, 0.5, (table_size, d_model)) for n in self.orders}

    def lookup(self, tokens):
        """Return (memory vectors (T, d), rows read per token, set of (order,row) touched)."""
        tokens = [require_int("token", t, 0) for t in tokens]
        require(len(tokens) > 0, "need at least one token")
        out = np.zeros((len(tokens), self.d_model))
        reads = np.zeros(len(tokens), dtype=int)
        touched = set()
        for t in range(len(tokens)):
            for n in self.orders:
                if t + 1 >= n:
                    row = ngram_hash(tokens[t - n + 1:t + 1], self.table_size, seed=n)
                    out[t] += self.tables[n][row]
                    reads[t] += 1
                    touched.add((n, row))
        return out, reads, touched

    def gated_add(self, hidden, tokens):
        """hidden + gate * memory, gate = sigmoid(rms(hidden) . rms(memory) / sqrt(d))."""
        hidden = as_array("hidden", hidden, 2)
        mem, _, _ = self.lookup(tokens)
        require(hidden.shape == mem.shape, "hidden must be (T, d_model)")
        gate = sigmoid(np.sum(rms_norm(hidden) * rms_norm(mem), axis=-1, keepdims=True) / np.sqrt(self.d_model))
        gate = np.where(np.any(mem != 0, axis=-1, keepdims=True), gate, 0.0)
        return hidden + gate * mem, gate[:, 0]
