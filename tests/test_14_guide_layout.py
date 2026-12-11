"""The PDF guide's layout engine (scripts/guide/layout.py): markup, wrapping, validation."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from guide.layout import Doc, parse_markup, wrap_runs  # noqa: E402


def test_markup_splits_bold_italic_code_and_math():
    runs = parse_markup("plain **bold** *it* `code` $x^2$ end")
    styles = [s for t, s in runs if t.strip()]
    texts = [t.strip() for t, _ in runs if t.strip()]
    assert texts == ["plain", "bold", "it", "code", "$x^2$", "end"]
    assert styles == ["normal", "bold", "italic", "code", "math", "normal"]


def test_markup_keeps_a_lone_asterisk_and_multiplication():
    runs = parse_markup("2 * 3 = 6")
    assert "".join(t for t, _ in runs) == "2 * 3 = 6"
    assert all(s == "normal" for _, s in runs)


def test_unclosed_markup_is_an_error():
    with pytest.raises(ValueError, match="unclosed"):
        parse_markup("this **never closes")


def test_wrapping_never_exceeds_the_width_and_keeps_every_word():
    text = "the quick brown fox jumps over the lazy dog " * 20
    lines = wrap_runs(parse_markup(text), width_pt=200, size=10)
    assert len(lines) > 5
    for line in lines:
        assert sum(w for _, _, w in line) <= 200 + 1e-6
    words = [t for line in lines for t, _, _ in line]
    assert " ".join(" ".join(words).split()) == " ".join(text.split())


def test_a_single_word_longer_than_the_line_gets_its_own_line():
    lines = wrap_runs(parse_markup("a " + "x" * 300 + " b"), width_pt=100, size=10)
    assert [len(line) for line in lines] == [1, 1, 1]


def test_doc_rejects_bad_requests():
    doc = Doc()
    with pytest.raises(ValueError):
        doc.callout("nonsense-kind", "t", "body")
    with pytest.raises(ValueError):
        doc.figure(lambda fig, rect: None, height=50.0)   # taller than a page
    with pytest.raises(ValueError):
        doc.table(["a", "b"], [["only one cell"]])


def test_doc_flows_onto_new_pages_and_builds_a_pdf(tmp_path):
    doc = Doc(title="t")
    doc.chapter("1", "First chapter", "a test")
    for i in range(60):
        doc.para(f"Paragraph {i} with **bold** and `code` and $\\sqrt{{d}}$ so it wraps across the line " * 2)
    doc.section("A section")
    doc.steps(["one", "two", "three"])
    doc.table(["a", "b"], [["1", "2"], ["3", "4"]])
    assert doc.n_content_pages >= 2
    out = tmp_path / "guide.pdf"
    n_pages = doc.save(str(out))
    assert out.exists() and out.stat().st_size > 1000
    assert n_pages >= 3  # cover + contents + content pages
