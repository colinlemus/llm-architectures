"""Build docs/LLM_Architectures_Guide.pdf: a step-by-step illustrated guide to every method.

Every number and picture is computed from the project's own (tested) code in src/llm_arch.
Run:  python scripts/make_guide_pdf.py [output.pdf] [--png=DIR]   (--png also writes page previews)
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from guide import ch_attention, ch_basics, ch_experts, ch_frontier, ch_memory  # noqa: E402
from guide.layout import Doc, add_navigation  # noqa: E402

DEFAULT_OUT = os.path.join(ROOT, "docs", "LLM_Architectures_Guide.pdf")
CHAPTERS = [
    ch_basics.start_here, ch_basics.foundations, ch_basics.gpt_block, ch_basics.three_budgets,
    ch_attention.better_parts, ch_attention.attention_costs, ch_attention.kv_sharing, ch_attention.mla_chapter,
    ch_attention.windows_and_sinks, ch_memory.linear_family, ch_memory.sparse,
    ch_experts.moe, ch_experts.better_experts,
    ch_frontier.residual_stream, ch_frontier.lookup_and_output, ch_frontier.frontier_chapter,
    ch_frontier.appendix_tests, ch_frontier.appendix_glossary, ch_frontier.appendix_formulas,
]


TITLE = "LLM Architectures, Step by Step"
# The cover credits the source video by name: this guide follows its chapters and running example.
SUBTITLE = ("An unofficial companion to Zachary Huang's video \"Give Me 2 Hours, I'll Make LLM Architectures "
            "Click Forever\": every method, explained and tested")
COVER_LINES = [
    "Every method in the video, from GPT-2's block to today's frontier, rebuilt in plain NumPy.",
    "Every computed number and figure comes from this project's code; every mechanism is tested.",
    "Not affiliated with or endorsed by Zachary Huang. Watch his video first:",
    "www.youtube.com/watch?v=CRHeytFA65g",
]


def build() -> Doc:
    doc = Doc(title=TITLE, subtitle=SUBTITLE, header=TITLE)
    doc.cover_lines = list(COVER_LINES)
    doc.cover_art = ch_basics.draw_map
    for chapter in CHAPTERS:
        t0 = time.time()
        chapter(doc)
        print(f"built {chapter.__name__:<28} pages so far: {doc.n_content_pages:>3}  ({time.time() - t0:.1f}s)")
    return doc


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if not a.startswith("--png=")]
    png = next((a.split("=", 1)[1] for a in argv[1:] if a.startswith("--png=")), None)
    out = args[0] if args else DEFAULT_OUT
    if not out.lower().endswith(".pdf"):
        print(f"ERROR: output path must end in .pdf, got {out}")
        return 2
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    doc = build()
    n = doc.save(out, png_dir=png)
    add_navigation(out, doc)
    print(f"wrote {os.path.relpath(out, ROOT)}: {n} pages, {os.path.getsize(out) / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
