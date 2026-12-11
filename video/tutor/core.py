"""Pure helpers for the tutorial-video pipeline: timing, captions, chapters, camera maths.

Nothing here touches files, fonts or audio, so all of it is unit-tested.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

FPS = 30
W, H = 1920, 1080


def ease(p: float) -> float:
    """Smoothstep: 0 -> 0, 1 -> 1, gentle start and stop."""
    p = min(max(p, 0.0), 1.0)
    return p * p * (3 - 2 * p)


@dataclass(frozen=True)
class BeatTime:
    start: float        # when the beat's picture appears
    duration: float     # how long the beat stays on screen
    audio_start: float  # when its narration starts


def layout_beats(audio_lengths, lead: float = 0.25, tail: float = 0.5, min_dur: float = 1.5) -> list[BeatTime]:
    """Place beats back to back: each starts `lead` before its narration and holds `tail` after."""
    out, t = [], 0.0
    for n in audio_lengths:
        if n < 0:
            raise ValueError(f"audio length must be >= 0, got {n}")
        dur = max(lead + n + tail, min_dur)
        out.append(BeatTime(round(t, 6), round(dur, 6), round(t + lead, 6)))
        t += dur
    return out


def total_duration(beats: list[BeatTime]) -> float:
    return 0.0 if not beats else beats[-1].start + beats[-1].duration


def srt_time(t: float) -> str:
    if t < 0:
        raise ValueError("negative time")
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(cues) -> str:
    blocks = []
    for i, (a, b, text) in enumerate(cues, 1):
        if b <= a:
            raise ValueError(f"cue {i} ends before it starts")
        if re.search(r"\n[ \t]*\n", text):     # a blank line ends a cue in SRT: the rest would be lost on reading
            raise ValueError(f"cue {i} text contains a blank line: {text[:60]!r}")
        blocks.append(f"{i}\n{srt_time(a)} --> {srt_time(b)}\n{text}\n")
    return "\n".join(blocks)


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_sentences(text: str) -> list[str]:
    """Split narration into sentences (a full stop inside a number like 3.1 does not split)."""
    return [s.strip() for s in _SENT.split(text.strip()) if s.strip()]


def _wrap(words, max_chars):
    lines, cur = [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > max_chars:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    if cur:
        lines.append(cur)
    return lines


def split_caption(text: str, max_chars: int = 42, max_lines: int = 2) -> list[str]:
    """Break a sentence into caption cards of at most `max_lines` lines of `max_chars`."""
    words = text.split()
    lines = _wrap(words, max_chars)
    cards = -(-len(lines) // max_lines)
    if cards > 1:                       # balance: narrowest width that still fits in the same number of cards
        for width in range(max(len(w) for w in words), max_chars + 1):
            trial = _wrap(words, width)
            if len(trial) <= cards * max_lines:
                lines = trial
                break
        per = -(-len(lines) // cards)
        return ["\n".join(lines[i:i + per]) for i in range(0, len(lines), per)]
    return ["\n".join(lines)] if lines else []


def close_caption_gaps(cues, max_gap: float = 0.6):
    """Keep a caption on screen through short pauses so the box does not blink between sentences."""
    out = [list(c) for c in cues]
    for cur, nxt in zip(out, out[1:]):
        if 0 <= nxt[0] - cur[1] <= max_gap:
            cur[1] = nxt[0]
    return [tuple(c) for c in out]


def caption_runs(start: int, n: int, cues, fps: int = FPS) -> list[tuple[int, str | None]]:
    """Split frames [start, start+n) wherever the caption on screen changes: [(frame_count, text or None)]."""
    if n <= 0:
        return []
    spans = [(int(round(t0 * fps)), int(round(t1 * fps)), text) for t0, t1, text in cues]
    end = start + n
    cuts = sorted({start, end} | {f for a, b, _ in spans for f in (a, b) if start < f < end})

    def at(f):
        for a, b, text in spans:
            if a <= f < b:
                return text
        return None

    runs: list[tuple[int, str | None]] = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        text = at(a)
        if runs and runs[-1][1] == text:
            runs[-1] = (runs[-1][0] + b - a, text)
        else:
            runs.append((b - a, text))
    return runs


def chapters_ffmetadata(title: str, chapters, total: float) -> str:
    """ffmpeg metadata with one chapter per (start_seconds, name); chapters must be in order."""
    starts = [c[0] for c in chapters]
    if starts != sorted(starts) or (starts and (starts[0] < 0 or starts[-1] >= total)):
        raise ValueError("chapters must be in time order and inside the video")
    out = [";FFMETADATA1", f"title={title}"]
    for i, (s, name) in enumerate(chapters):
        end = chapters[i + 1][0] if i + 1 < len(chapters) else total
        out += ["", "[CHAPTER]", "TIMEBASE=1/1000", f"START={int(round(s * 1000))}", f"END={int(round(end * 1000))}",
                f"title={name}"]
    return "\n".join(out) + "\n"


_MARKUP = re.compile(r"\*\*|`|\$|\\")


def check_speakable(text: str) -> str:
    """Narration is plain speech: no markup, maths or code that a voice would read literally."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("narration is empty")
    if _MARKUP.search(text):
        raise ValueError(f"narration contains markup: {text[:60]!r}")
    return text


# What the voice should say instead of what the captions show.
SPEECH = [
    (r"\bKiB\b", "kibibytes"), (r"\bGFLOPs\b", "giga-flops"), (r"\bFLOPs\b", "flops"), (r"\bFLOP\b", "flop"),
    (r"\bid\b", "I D"), (r"\bids\b", "I Ds"), (r"\bQK-Norm\b", "Q K norm"), (r"\bRMSNorm\b", "R M S norm"),
    (r"\bLayerNorm\b", "layer norm"), (r"\bSwiGLU\b", "swish glue"), (r"\bGELU\b", "gee-lu"),
    (r"\bRoPE\b", "rope"), (r"\bMoE\b", "M O E"), (r"\bBF16\b", "B F sixteen"), (r"\bT × T\b", "T by T"),
    (r"\bd × m\b", "d by m"), (r"(\d) × (\d)", r"\1 by \2"), (r"≈", "about"), (r"→", "to"),
]


def to_speech(text: str, extra=()) -> str:
    """What the voice says. `extra` (an episode's own (pattern, replacement) pairs) is applied first."""
    for pat, rep in list(extra) + SPEECH:
        text = re.sub(pat, rep, text)
    return text


_SRT_TIME = r"(\d+):(\d\d):(\d\d)[,.](\d{3})"          # "," is the standard; "." is a common hand-edit
_SRT_TIMING = re.compile(rf"^\s*{_SRT_TIME}\s*-->\s*{_SRT_TIME}\s*$")


def parse_srt(text: str) -> list[tuple[float, float, str]]:
    """SRT text -> [(start, end, text)]. Blocks are separated by blank lines; each is an optional index line,
    a timing line and the caption text. A block without a readable timing line raises ValueError: the
    full-course captions are merged from these, and a silently dropped cue would just vanish from the video."""
    def secs(h, m, s, ms):
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000
    cues = []
    body = text.replace("\r\n", "\n").lstrip("﻿").strip("\n")
    for block in re.split(r"\n[ \t]*\n", body):
        if not block.strip():
            continue
        lines = block.split("\n")
        if lines[0].strip().isdigit():
            lines = lines[1:]
        m = _SRT_TIMING.match(lines[0]) if lines else None
        if m is None:
            raise ValueError(f"SRT block without a readable timing line: {block[:80]!r}")
        g = m.groups()
        cues.append((round(secs(*g[0:4]), 3), round(secs(*g[4:8]), 3), "\n".join(lines[1:])))
    return cues


def concat_entry(path: str) -> str:
    """One `file` line of an ffmpeg concat list. Inside '...' a quote is written '\\'' (close, escaped quote,
    reopen), so a checkout under /home/o'brien/ still works."""
    return "file '" + path.replace("'", "'\\''") + "'"


def merge_srts(parts) -> str:
    """[(srt_text, offset_seconds)] -> one SRT with every cue shifted by its part's offset."""
    cues = []
    for text, offset in parts:
        cues += [(a + offset, b + offset, t) for a, b, t in parse_srt(text)]
    return build_srt(cues)


def series_chapters(episodes) -> list[tuple[float, str]]:
    """[(episode_label, offset, [(start, title)])] -> flat chapter list for the combined video.
    An episode's first chapter is renamed to the episode label; the rest get an "Ep N · " prefix."""
    out = []
    for label, offset, chapters in episodes:
        prefix = label.split(" · ")[0]
        for i, (start, title) in enumerate(chapters):
            out.append((offset + start, label if i == 0 else f"{prefix} · {title}"))
    return out


def check_rect(r) -> tuple:
    """A camera rect is (x0, y0, x1, y1) in fractions of the picture, top-left origin."""
    x0, y0, x1, y1 = r
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError(f"bad camera rect {r}")
    return tuple(float(v) for v in r)


def interp_rect(a, b, p: float) -> tuple:
    return tuple(x + (y - x) * p for x, y in zip(a, b))


def fit_rect(w: float, h: float, box) -> tuple:
    """Largest (x, y, w, h) with aspect w:h centred inside box (bx, by, bw, bh)."""
    bx, by, bw, bh = box
    s = min(bw / w, bh / h)
    return (bx + (bw - w * s) / 2, by + (bh - h * s) / 2, w * s, h * s)
