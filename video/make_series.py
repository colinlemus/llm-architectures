"""Join every rendered episode into one full-course video with chapters and captions.

    python video/make_series.py              # needs every episode in video/out/, in ORDER
    python video/make_series.py --partial    # join whatever is rendered so far (for previews)

Output: video/out/LLM_Architectures_Full_Course.mp4 (+ .srt). Episodes share one encoding
(same pipeline), so they are joined without re-encoding. Needs ffmpeg and ffprobe on PATH.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from make_episode import out_path  # noqa: E402
from tutor import deps, registry  # noqa: E402
from tutor.core import chapters_ffmetadata, concat_entry, merge_srts, series_chapters  # noqa: E402

TITLE = "LLM Architectures, Step by Step: the full course"
FINAL = os.path.join(HERE, "out", "LLM_Architectures_Full_Course.mp4")


def probe(path: str) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-show_chapters", "-of", "json",
                        path], check=True, capture_output=True, text=True, encoding="utf-8")
    return json.loads(r.stdout)


def signature(info: dict, name: str = "episode") -> tuple:
    """What must match for a join without re-encoding. ValueError (naming the file) if a stream is missing."""
    v = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    if v is None or a is None:
        raise ValueError(f"{name} has no {'video' if v is None else 'audio'} stream; re-render it")
    return (v["codec_name"], v["width"], v["height"], v["pix_fmt"], v["r_frame_rate"], a["codec_name"],
            a["sample_rate"], a["channels"])


def main(argv):
    p = argparse.ArgumentParser(prog="python video/make_series.py", allow_abbrev=False,
                                description="Join the rendered episodes into one full-course video.")
    p.add_argument("--partial", action="store_true", help="join whatever is rendered so far (for previews)")
    try:
        args = p.parse_args(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2
    if deps.report(deps.series_requirements()):
        return 1
    eps = registry.discover()
    missing = [e.key for e in eps if not os.path.exists(out_path(e.key))]
    if missing and not args.partial:
        print(f"ERROR: episodes not rendered yet: {', '.join(missing)} (use --partial to join the rest)")
        return 1
    eps = [e for e in eps if e.key not in missing]
    if not eps:
        print("ERROR: no rendered episodes found")
        return 1
    work = os.path.join(HERE, "build", "series")
    os.makedirs(work, exist_ok=True)

    parts, srt_parts, chapters, sig, offset = [], [], [], None, 0.0
    for e in eps:
        path = out_path(e.key)
        info = probe(path)
        try:
            s = signature(info, os.path.basename(path))
        except ValueError as err:
            print(f"ERROR: {err}")
            return 1
        if sig is None:
            sig = s
        elif s != sig:
            print(f"ERROR: episode {e.key} was encoded differently ({s} vs {sig}); re-render it")
            return 1
        dur = float(info["format"]["duration"])
        label = info["format"].get("tags", {}).get("title", f"Episode {e.key}")
        chaps = [(float(c["start_time"]), c.get("tags", {}).get("title", "")) for c in info.get("chapters", [])]
        chapters.append((label, offset, chaps or [(0.0, label)]))
        srt = os.path.splitext(path)[0] + ".srt"
        if os.path.exists(srt):
            with open(srt, encoding="utf-8") as fh:
                srt_parts.append((fh.read(), offset))
        parts.append(path)
        print(f"  {e.key:>6}  {dur / 60:5.1f} min  starts at {int(offset // 3600)}:{offset % 3600 / 60:04.1f}  {label}")
        offset += dur

    lst = os.path.join(work, "parts.txt")
    with open(lst, "w", encoding="utf-8") as fh:
        fh.writelines(f"{concat_entry(p)}\n" for p in parts)
    meta = os.path.join(work, "chapters.txt")
    with open(meta, "w", encoding="utf-8") as fh:
        fh.write(chapters_ffmetadata(TITLE, series_chapters(chapters), offset))
    try:
        captions = merge_srts(srt_parts)
    except ValueError as err:
        print(f"ERROR: an episode's .srt cannot be read: {err}")
        return 1
    srt_all = os.path.join(work, "captions.srt")
    with open(srt_all, "w", encoding="utf-8") as fh:
        fh.write(captions)

    # ffmpeg rejects an empty subtitle file, so with no captions at all the course has no subtitle track
    subs = (["-i", srt_all], ["-map", "2:s"], ["-c:s", "mov_text", "-metadata:s:s:0", "language=eng"]) \
        if captions else ([], [], [])
    if not captions:
        print("NOTE: no episode has captions (.srt); joining without a subtitle track")
    cmd = (["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-i", meta] + subs[0]
           + ["-map", "0:v", "-map", "0:a"] + subs[1] + ["-map_metadata", "1", "-map_chapters", "1",
                                                          "-c:v", "copy", "-c:a", "copy"] + subs[2]
           + ["-movflags", "+faststart", FINAL])
    print(f"joining {len(parts)} episodes, {offset / 3600:.2f} h ...")
    subprocess.run(cmd, check=True)
    if captions:
        shutil.copy(srt_all, os.path.splitext(FINAL)[0] + ".srt")
    print(f"wrote {FINAL}: {offset / 3600:.2f} h, {len(parts)} episodes, "
          f"{len(series_chapters(chapters))} chapters")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
