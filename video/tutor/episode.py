"""Episodes are lists of beats: one narration passage + one visual. This module times them
to the narration, renders frames, mixes the audio track and calls ffmpeg.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from . import visuals as V
from .core import (FPS, build_srt, caption_runs, close_caption_gaps, chapters_ffmetadata, check_rect, check_speakable,
                   concat_entry, ease, interp_rect, layout_beats, split_caption, split_sentences, total_duration)
from .tts import SR, Narrator

SENTENCE_GAP = 0.16   # seconds of silence between sentences inside a beat
XFADE = 0.35          # cross-fade between different visuals


# ------------------------------------------------------------------ visuals
class Visual:
    full = False        # True: draws the whole 1920x1080 frame (no header template)
    anim = 0.0          # seconds of animation at the start of the beat; "beat" = the whole beat
    anim_fps = FPS
    continues = False   # True: flows on from the previous visual without a cross-fade

    def frame(self, p: float) -> Image.Image:
        raise NotImplementedError

    def link(self, prev: "Visual | None"):
        """Called with the previous beat's visual before rendering (for camera moves)."""


class Still(Visual):
    def __init__(self, render, full: bool = False):
        self.render, self.full, self._img = render, full, None

    def frame(self, p):
        if self._img is None:
            self._img = self.render()
        return self._img


class Anim(Visual):
    """fn(slide, p) draws one frame of a content-area animation; p runs 0 -> 1."""

    def __init__(self, fn, dur="beat", fps: int = 15, eased: bool = False):
        self.fn, self.anim, self.anim_fps, self.eased = fn, dur, fps, eased

    def frame(self, p):
        s = V.Slide()
        self.fn(s, ease(p) if self.eased else p)
        return s.image()


class FigureView(Visual):
    """A guide figure seen through a camera (cam) with an optional spotlight (spot)."""

    def __init__(self, block: dict, cam=(0, 0, 1, 1), spot=None):
        self.block, self.cam, self.spot = block, check_rect(cam), None if spot is None else check_rect(spot)
        self.from_cam, self.from_spot = self.cam, None
        self.anim = 0.0

    def link(self, prev):
        if isinstance(prev, FigureView) and prev.block["tag"] == self.block["tag"]:
            self.from_cam, self.from_spot = prev.cam, prev.spot
            self.continues = True
            self.anim = 0.9 if (self.from_cam != self.cam or self.from_spot != self.spot) else 0.0

    def frame(self, p):
        img = V.figure_image(self.block)
        q = ease(p) if self.anim else 1.0
        cam = interp_rect(self.from_cam, self.cam, q)
        if self.spot is None and self.from_spot is None:
            return V.view_figure(img, cam, tag=self.block["tag"])
        if self.spot is None:                       # spotlight fading out
            return V.view_figure(img, cam, self.from_spot, 1 - q, tag=self.block["tag"])
        if self.from_spot is None:                  # spotlight fading in
            return V.view_figure(img, cam, self.spot, q, tag=self.block["tag"])
        return V.view_figure(img, cam, interp_rect(self.from_spot, self.spot, q), 1.0, tag=self.block["tag"])


@dataclass
class Beat:
    say: str
    visual: Visual
    section: str | None = None      # a new section starts here (header title + chapter marker)

    def __post_init__(self):
        check_speakable(self.say)


@dataclass
class Episode:
    number: str
    title: str
    beats: list[Beat] = field(default_factory=list)
    speech: list = field(default_factory=list)      # episode-specific (regex, spoken) pronunciations

    @property
    def label(self):
        return f"Episode {self.number} · {self.title}" if str(self.number).strip() else self.title

    def add(self, say: str, visual: Visual, section: str | None = None):
        self.beats.append(Beat(say, visual, section))
        return self


# ------------------------------------------------------------------ narration
def narrate(ep: Episode, narrator: Narrator):
    """Returns per-beat audio arrays and per-beat sentence timings [(text, t0, t1)] relative to the beat audio."""
    audios, timings = [], []
    gap = np.zeros(int(SENTENCE_GAP * SR), dtype=np.float32)
    for i, b in enumerate(ep.beats):
        parts, spans, t = [], [], 0.0
        for j, sent in enumerate(split_sentences(b.say)):
            a = narrator.sentence(sent, ep.speech)
            if j:
                parts.append(gap)
                t += SENTENCE_GAP
            parts.append(a)
            spans.append((sent, t, t + len(a) / SR))
            t += len(a) / SR
        audios.append(np.concatenate(parts))
        timings.append(spans)
        print(f"  narrated beat {i + 1}/{len(ep.beats)}", end="\r")
    print()
    return audios, timings


# ------------------------------------------------------------------ render
def render(ep: Episode, out_path: str, narrator: Narrator, work_dir: str, stills_only: bool = False,
           captions: bool = True):
    if not ep.beats:
        raise ValueError("episode has no beats")
    os.makedirs(work_dir, exist_ok=True)
    t_start = time.time()
    prev = None
    for b in ep.beats:
        b.visual.link(prev)
        prev = b.visual
    sections, cur = [], ep.title
    for b in ep.beats:
        cur = b.section or cur
        sections.append(cur)

    if stills_only:
        sdir = os.path.join(work_dir, "stills")
        shutil.rmtree(sdir, ignore_errors=True)
        os.makedirs(sdir)
        for i, (b, sec) in enumerate(zip(ep.beats, sections)):
            img = _frame(ep, b.visual, sec, i / len(ep.beats), 1.0)
            img.save(os.path.join(sdir, f"beat_{i + 1:03d}.png"))
        print(f"wrote {len(ep.beats)} stills to {sdir}")
        return sdir

    import soundfile as sf     # imported before narration so a missing package fails in seconds, not minutes
    audios, timings = narrate(ep, narrator)
    beats = layout_beats([len(a) / SR for a in audios])
    total = total_duration(beats)

    # audio track
    track = np.zeros(int(np.ceil(total * SR)) + SR, dtype=np.float32)
    for a, bt in zip(audios, beats):
        s0 = int(round(bt.audio_start * SR))
        track[s0:s0 + len(a)] += a
    peak = float(np.abs(track).max()) or 1.0
    track = track / peak * 0.89
    wav = os.path.join(work_dir, "audio.wav")
    sf.write(wav, track[:int(total * SR)], SR)

    # captions and chapters: always UTF-8 (the locale default is cp1252 on Windows, which has no ℓ or →,
    # and ffmpeg reads metadata files as UTF-8)
    cues = []
    for spans, bt in zip(timings, beats):
        for text, a0, a1 in spans:
            chunks = split_caption(text)
            weights = np.array([len(c) for c in chunks], dtype=float)
            edges = a0 + np.concatenate([[0], np.cumsum(weights / weights.sum())]) * (a1 - a0)
            for c, e0, e1 in zip(chunks, edges[:-1], edges[1:]):
                cues.append((bt.audio_start + e0, bt.audio_start + e1, c))
    cues = close_caption_gaps(cues)
    srt = os.path.join(work_dir, "captions.srt")
    with open(srt, "w", encoding="utf-8") as fh:
        fh.write(build_srt(cues))

    # chapters
    chap = [(0.0, "Introduction")]
    for b, bt in zip(ep.beats, beats):
        if b.section and bt.start > 0:
            chap.append((bt.start, b.section))
    meta = os.path.join(work_dir, "chapters.txt")
    with open(meta, "w", encoding="utf-8") as fh:
        fh.write(chapters_ffmetadata(ep.label, chap, total))

    # frames
    fdir = os.path.join(work_dir, "frames")
    shutil.rmtree(fdir, ignore_errors=True)
    os.makedirs(fdir)
    entries = []          # (png path, n_frames)
    last_img = None

    def put(img, text, n):
        if entries and img is last_emitted[0] and text == last_emitted[1]:
            entries[-1] = (entries[-1][0], entries[-1][1] + n)
            return
        p = os.path.join(fdir, f"{len(entries):06d}.png")
        V.burn_caption(img, text).save(p, compress_level=1)
        entries.append((p, n))
        last_emitted[:] = [img, text]

    def emit(img, n):
        if n <= 0:
            return
        for k, text in (caption_runs(frame_no[0], n, cues) if captions else [(n, None)]):
            put(img, text, k)
        frame_no[0] += n

    last_emitted = [None, None]
    frame_no = [0]
    for i, (b, bt, sec) in enumerate(zip(ep.beats, beats, sections)):
        v = b.visual
        f0, f1 = int(round(bt.start * FPS)), int(round((bt.start + bt.duration) * FPS))
        n = f1 - f0
        progress = bt.start / total
        anim_s = bt.duration if v.anim == "beat" else float(v.anim)
        n_anim = min(n, int(round(anim_s * FPS)))
        step = max(1, round(FPS / v.anim_fps)) if n_anim else 1
        n_x = 0 if (last_img is None or v.continues) else min(int(XFADE * FPS), n)
        done = 0
        if n_anim > 1:
            k = 0
            while k < n_anim:
                img = _frame(ep, v, sec, progress, k / max(n_anim - 1, 1))
                hold = min(step, n_anim - k)
                if k < n_x:
                    for j in range(min(hold, n_x - k)):
                        emit(Image.blend(last_img, img, (k + j + 1) / (n_x + 1)), 1)
                    hold -= min(hold, n_x - k)
                emit(img, hold)
                k += step
            done = n_anim
            final = _frame(ep, v, sec, progress, 1.0)
        else:
            final = _frame(ep, v, sec, progress, 1.0)
            for j in range(n_x):
                emit(Image.blend(last_img, final, (j + 1) / (n_x + 1)), 1)
            done = n_x
        emit(final, n - done)
        last_img = final
        el = time.time() - t_start
        print(f"  rendered beat {i + 1}/{len(ep.beats)}  ({el:.0f} s)", end="\r")
    print()
    lst = os.path.join(work_dir, "frames.txt")
    with open(lst, "w", encoding="utf-8") as fh:
        for p, k in entries:
            fh.write(f"{concat_entry(p)}\nduration {k / FPS:.6f}\n")
        fh.write(f"{concat_entry(entries[-1][0])}\n")     # the concat demuxer ignores the last entry's duration

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-i", wav, "-i", meta,
           "-i", srt, "-map", "0:v", "-map", "1:a", "-map", "3:s", "-map_metadata", "2", "-map_chapters", "2",
           "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-tune", "animation", "-pix_fmt", "yuv420p",
           "-r", str(FPS), "-fps_mode", "cfr", "-c:a", "aac", "-b:a", "160k", "-c:s", "mov_text",
           "-metadata:s:s:0", "language=eng", "-movflags", "+faststart", "-frames:v", str(frame_no[0]), out_path]
    # The video ends after exactly the frames rendered above. Not -shortest: it also counts the subtitle track,
    # which ends at the last caption, so it cut the final tail hold (0.1 to 0.6 s) off the picture and audio.
    # Not -t either: with -fps_mode cfr, a -t cut also drops the repeated frames that hold the last picture.
    # The audio track is already exactly `total` long.
    print(f"  encoding {len(entries)} distinct frames, {total / 60:.1f} min ...")
    subprocess.run(cmd, check=True)
    shutil.copy(srt, os.path.splitext(out_path)[0] + ".srt")
    print(f"wrote {out_path}: {total / 60:.1f} min, {len(ep.beats)} beats, {len(chap)} chapters "
          f"({time.time() - t_start:.0f} s)")
    return out_path


def _frame(ep, v: Visual, section, progress, p):
    img = v.frame(p)
    return img if v.full else V.compose(V.template(ep.label, section, progress), img)
