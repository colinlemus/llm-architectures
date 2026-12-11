"""Join every rendered episode into one full-course video with chapters and captions.

    python video/make_series.py              # needs every episode in video/out/, in ORDER
    python video/make_series.py --partial    # join whatever is rendered so far (for previews)

Output: video/out/LLM_Architectures_Full_Course.mp4 (+ .srt). Episodes share one encoding
(same pipeline), so they are joined without re-encoding.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from make_episode import out_path  # noqa: E402
from tutor import registry  # noqa: E402
from tutor.core import chapters_ffmetadata, merge_srts, series_chapters  # noqa: E402

TITLE = "LLM Architectures, Step by Step: the full course"
FINAL = os.path.join(HERE, "out", "LLM_Architectures_Full_Course.mp4")


def probe(path: str) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-show_chapters", "-of", "json",
                        path], check=True, capture_output=True, text=True)
    return json.loads(r.stdout)


def signature(info: dict) -> tuple:
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next(s for s in info["streams"] if s["codec_type"] == "audio")
    return (v["codec_name"], v["width"], v["height"], v["pix_fmt"], v["r_frame_rate"], a["codec_name"],
            a["sample_rate"], a["channels"])


def main(argv):
    partial = "--partial" in argv
    eps = registry.discover()
    missing = [e.key for e in eps if not os.path.exists(out_path(e.key))]
    if missing and not partial:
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
        s = signature(info)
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
            srt_parts.append((open(srt).read(), offset))
        parts.append(path)
        print(f"  {e.key:>6}  {dur / 60:5.1f} min  starts at {int(offset // 3600)}:{offset % 3600 / 60:04.1f}  {label}")
        offset += dur

    lst = os.path.join(work, "parts.txt")
    with open(lst, "w") as fh:
        fh.writelines(f"file '{p}'\n" for p in parts)
    meta = os.path.join(work, "chapters.txt")
    with open(meta, "w") as fh:
        fh.write(chapters_ffmetadata(TITLE, series_chapters(chapters), offset))
    srt_all = os.path.join(work, "captions.srt")
    with open(srt_all, "w") as fh:
        fh.write(merge_srts(srt_parts))

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-i", meta, "-i", srt_all,
           "-map", "0:v", "-map", "0:a", "-map", "2:s", "-map_metadata", "1", "-map_chapters", "1",
           "-c:v", "copy", "-c:a", "copy", "-c:s", "mov_text", "-metadata:s:s:0", "language=eng",
           "-movflags", "+faststart", FINAL]
    print(f"joining {len(parts)} episodes, {offset / 3600:.2f} h ...")
    subprocess.run(cmd, check=True)
    with open(os.path.splitext(FINAL)[0] + ".srt", "w") as fh:
        fh.write(open(srt_all).read())
    print(f"wrote {FINAL}: {offset / 3600:.2f} h, {len(parts)} episodes, "
          f"{len(series_chapters(chapters))} chapters")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
