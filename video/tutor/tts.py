"""Narration with Kokoro (runs locally, no account). One cached clip per sentence."""
from __future__ import annotations

import hashlib
import os
import warnings

import numpy as np

from .core import check_speakable, to_speech

SR = 24_000


class Narrator:
    def __init__(self, cache_dir: str, voice: str = "af_heart", speed: float = 1.0):
        if not 0.5 <= speed <= 2.0:
            raise ValueError("speed must be between 0.5 and 2.0")
        self.voice, self.speed, self.cache_dir = voice, speed, cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self._pipe = None

    def _pipeline(self):
        if self._pipe is None:
            print("NOTE: loading Kokoro voice model (first time takes ~20 s)")
            # Hide Kokoro's (and torch's) import-time warnings only; a process-wide filter would also hide
            # matplotlib, numpy and PIL warnings for the rest of the render.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from kokoro import KPipeline
                self._pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
        return self._pipe

    def sentence(self, text: str, extra=()) -> np.ndarray:
        check_speakable(text)
        spoken = to_speech(text, extra)
        key = hashlib.sha1(f"{self.voice}|{self.speed}|{spoken}".encode()).hexdigest()[:16]
        path = os.path.join(self.cache_dir, f"{key}.npy")
        if os.path.exists(path):
            return np.load(path)
        parts = [np.asarray(a, dtype=np.float32) for _, _, a in
                 self._pipeline()(spoken, voice=self.voice, speed=self.speed)]
        if not parts:
            raise RuntimeError(f"Kokoro produced no audio for: {text[:60]!r}")
        audio = np.concatenate(parts)
        tmp = f"{path}.{os.getpid()}.tmp.npy"          # atomic: parallel renders share this cache
        np.save(tmp, audio)
        os.replace(tmp, path)
        return audio
