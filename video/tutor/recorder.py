"""Run a guide chapter function against a recorder instead of a page layout.

The chapter code (scripts/guide/ch_*.py) is the single source of truth: the recorder keeps
every block it emits, including each figure's own draw function, so the video can render
exactly the PDF's figures at video resolution.
"""
from __future__ import annotations

from guide.layout import CALLOUTS, MB, MT, PAGE_H


class RecordingDoc:
    def __init__(self):
        self.blocks: list[dict] = []
        self.chapter_no = ""
        self.fig_no = 0

    def _add(self, kind, **kw):
        self.blocks.append(dict(kind=kind, **kw))

    def chapter(self, number, title, subtitle="", tags=()):
        self.chapter_no, self.fig_no = number, 0
        self._add("chapter", number=number, title=title, subtitle=subtitle, tags=tuple(tags))

    def section(self, title, toc=True):
        self._add("section", title=title)

    def subsection(self, title):
        self._add("subsection", title=title)

    def para(self, text, size=None, color=None, indent=0.0, after=0.0, align="left"):
        self._add("para", text=text)

    def note(self, text):
        self._add("note", text=text)

    def bullets(self, items, size=None, indent=0.0, symbol="•"):
        self._add("bullets", items=list(items))

    def steps(self, items, size=None, start=1):
        self._add("steps", items=list(items), start=start)

    def equation(self, tex, size=13.0, label=""):
        self._add("equation", tex=tex)

    def code(self, text, size=None, title=""):
        self._add("code", text=text, title=title)

    def callout(self, kind, title, body, size=None):
        if kind not in CALLOUTS:
            raise ValueError(f"unknown callout kind {kind!r}")
        self._add("callout", callout=kind, title=title or CALLOUTS[kind][0],
                  items=list(body) if isinstance(body, (list, tuple)) else [body])

    def figure(self, draw, height, caption="", width=None):
        if not (0.3 <= height <= PAGE_H - MT - MB - 0.5):
            raise ValueError(f"figure height {height} in does not fit on a page")
        self.fig_no += 1
        tag = f"{self.chapter_no}.{self.fig_no}" if self.chapter_no else str(self.fig_no)
        self._add("figure", draw=draw, height=height, width=width, caption=caption, tag=tag)

    def table(self, header, rows, widths=None, size=None, align=None, bold_first=False):
        self._add("table", header=list(header), rows=[list(r) for r in rows], widths=widths, align=align,
                  bold_first=bold_first)

    def pagebreak(self):
        pass

    def spacer(self, h=0.12):
        pass

    def keep(self, h):
        pass

    def room(self):
        return 99.0

    # ---------------------------------------------------------------- lookups
    def figures(self):
        return [b for b in self.blocks if b["kind"] == "figure"]

    def figure_by_tag(self, tag):
        for f in self.figures():
            if f["tag"] == tag:
                return f
        raise KeyError(f"no figure {tag}; have {[f['tag'] for f in self.figures()]}")

    def of_kind(self, kind):
        return [b for b in self.blocks if b["kind"] == kind]


def record(chapter_fn) -> RecordingDoc:
    doc = RecordingDoc()
    chapter_fn(doc)
    return doc
