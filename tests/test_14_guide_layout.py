"""The PDF guide (scripts/guide), the docs and the README: layout engine, numbers, and the promises they make.

The guide's text is checked by building every chapter into a RecordingDoc, which keeps every paragraph,
bullet, caption and table but skips drawing the figures, so the whole guide is inspected in about 2 seconds.
"""
import ast
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from guide import layout  # noqa: E402
from guide.layout import Doc, parse_markup, wrap_runs  # noqa: E402

from llm_arch import budgets  # noqa: E402
from llm_arch.mla import mla_values_per_token_per_layer  # noqa: E402
from llm_arch.positions import rope_inv_freq  # noqa: E402

REPO_URL = "https://github.com/colinlemus/llm-architectures"
VIDEO_URL = "https://www.youtube.com/watch?v=CRHeytFA65g"
DOCS = sorted(os.path.join(ROOT, "docs", f) for f in os.listdir(os.path.join(ROOT, "docs")) if f.endswith(".md"))
README = os.path.join(ROOT, "README.md")

# A fact about one of these models is a *reported claim* (from the video or the lab's own report): the tests can
# check the mechanism and our arithmetic, never the vendor's numbers. Such text must carry a dagger (†).
# Llama 3.1 8B and GPT-2 small are left out on purpose: the guide computes their numbers from the published
# configs, and those configs are flagged once, where they are introduced. Method names that merely contain a
# lab's name (Kimi Delta Attention, DeepSeekMoE, DeepSeek/MiniMax Sparse Attention) and "X-style" labels are
# names, not claims.
MODEL_NAME = re.compile(
    r"DeepSeek(?!MoE| Sparse Attention)|Kimi(?! Delta Attention)|MiniMax(?! Sparse Attention)|Qwen|GLM|Gemma|"
    r"Gemini|Mistral|Mixtral|Llama (?:2|3|4)(?!\.1 8B)|LongCat|Meituan|StepFun|Step 5|Nemotron|MiMo|GPT-OSS|"
    r"Maverick|Google")
STYLE_LABEL = re.compile(r"\S+[- ]style")


def names_a_model(text: str) -> bool:
    return bool(MODEL_NAME.search(STYLE_LABEL.sub("", text)))


def read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def defined_tests(files=None):
    """{test function name: file name} for every top-level test function in tests/."""
    tdir = os.path.join(ROOT, "tests")
    out = {}
    for fn in sorted(os.listdir(tdir)):
        if fn.startswith("test_") and fn.endswith(".py") and (files is None or fn in files):
            for node in ast.parse(read(os.path.join(tdir, fn))).body:
                if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                    out[node.name] = fn
    return out


# ============================================================================ the layout engine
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


def test_escaped_text_is_printed_exactly_as_written():
    """escape_markup() lets text such as a test docstring 'k=dt*B, decay=exp(dt*A)' print verbatim, not as italics."""
    for text in ("k=dt*B, v=x, decay=exp(dt*A)", "a `b` and $c$ and **d** and \\$e", "*", "plain"):
        runs = parse_markup(layout.escape_markup(text))
        assert "".join(t for t, _ in runs) == text
        assert all(s == "normal" for _, s in runs)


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


def test_every_page_that_shows_a_dagger_explains_it_in_a_footnote(tmp_path):
    """A † anywhere on a page (text, table cell or caption) adds the 'reported claim' footnote to that page only."""
    doc = Doc(title="t")
    doc.chapter("1", "First chapter")
    doc.para("No claims about real models on this page.")
    for page_content in ("para", "table", "caption"):
        doc.pagebreak()
        if page_content == "para":
            doc.para("Model X has 3 B weights†.")
        elif page_content == "table":
            doc.table(["model", "size"], [["Model X†", "3 B"]])
        else:
            doc.figure(lambda fig, rect: None, height=1.0, caption="Model X's layout†.")
    doc.save(str(tmp_path / "g.pdf"))
    has_note = [any(layout.DAGGER_NOTE in t.get_text() for t in page.texts) for page in doc.pages]
    assert has_note == [False, True, True, True]


def test_a_contents_page_listing_a_dagger_title_explains_it_too(tmp_path):
    """A section title with a † shows that † again in the table of contents, so that contents page needs the
    footnote as well; a contents page without one does not."""
    for title, expected in (("A section (Model X, 2025†)", True), ("A plain section", False)):
        doc = Doc(title="t")
        doc.chapter("1", "First chapter")
        doc.section(title)
        doc.para("Body text.")
        doc.save(str(tmp_path / "g.pdf"))
        contents = doc.front_figures[1]   # [0] is the cover
        assert any(layout.DAGGER_NOTE in t.get_text() for t in contents.texts) == expected, title


# ============================================================================ the guide's text
class RecordingDoc(Doc):
    """A Doc that remembers every piece of text it is given, and skips drawing figures (fast)."""

    def __init__(self):
        super().__init__(title="t")
        self.units = []   # (chapter number, kind, text)

    def _rec(self, kind, text):
        self.units.append((self.chapter_no, kind, str(text)))

    def para(self, text, *a, **k):
        self._rec("para", text)
        return super().para(text, *a, **k)

    def bullets(self, items, *a, **k):
        for it in items:
            self._rec("bullet", it)
        return super().bullets(items, *a, **k)

    def steps(self, items, *a, **k):
        for it in items:
            self._rec("step", it)
        return super().steps(items, *a, **k)

    def callout(self, kind, title, body, *a, **k):
        for it in (body if isinstance(body, (list, tuple)) else [body]):
            self._rec("callout", it)
        return super().callout(kind, title, body, *a, **k)

    def figure(self, draw, height, caption="", width=None):
        self._rec("caption", caption)
        return super().figure(lambda fig, rect: None, height, caption, width)

    def table(self, header, rows, *a, **k):
        self._rec("table", "\n".join(" | ".join(map(str, r)) for r in [header, *rows]))
        return super().table(header, rows, *a, **k)

    def code(self, text, *a, **k):
        self._rec("code", text)
        return super().code(text, *a, **k)

    def equation(self, tex, *a, **k):
        self._rec("equation", tex)
        return super().equation(tex, *a, **k)

    def subsection(self, title):
        self._rec("subsection", title)
        return super().subsection(title)


@pytest.fixture(scope="module")
def guide():
    import make_guide_pdf
    doc = RecordingDoc()
    for chapter in make_guide_pdf.CHAPTERS:
        chapter(doc)
    return doc.units


def units_of(guide, kind=None, chapter=None):
    return [t for c, k, t in guide if (kind is None or k == kind) and (chapter is None or c == chapter)]


def test_guide_mla_cache_matches_the_budget_code(guide):
    """MLA on Sam's GPU: 32 layers x 576 values x 2 bytes = 36 KiB per token, which fits 13 long chats (docs-01)."""
    from guide import ch_attention
    bpt = ch_attention.sam_mla_bytes_per_token()
    assert bpt == 32 * mla_values_per_token_per_layer(512, 64) * budgets.BF16 == 36_864
    weights = budgets.weight_memory_bytes(budgets.dense_param_breakdown(budgets.LLAMA_3_1_8B)["total"])
    assert budgets.conversations_that_fit(weights, bpt) == 13
    text = next(t for t in units_of(guide, "bullet", "6") if "test_mla_on_sams_model_fits_13_conversations" in t)
    assert "36 KiB" in text and "**13**" in text


def test_rope_figure_caption_uses_the_real_turning_speed(guide):
    """With hd = 16, pair 6 turns 10000^(-12/16) = 0.001 rad per token: 1,000 tokens to turn as far as pair 0 (docs-06)."""
    inv = rope_inv_freq(16)
    assert inv[0] / inv[6] == pytest.approx(1000)
    caption = next(t for t in units_of(guide, "caption", "3") if "Pair 6" in t)
    assert "1,000 tokens" in caption


def test_guide_numbers_are_computed_not_copied():
    """No hand-copied model result such as 16.06e9 in the guide sources: floats of a million or more must be round
    powers of ten (unit constants like GB = 1e9). Everything else comes from src/llm_arch (docs-16)."""
    offenders = []
    gdir = os.path.join(ROOT, "scripts", "guide")
    for fn in sorted(os.listdir(gdir)):
        if fn.endswith(".py"):
            for node in ast.walk(ast.parse(read(os.path.join(gdir, fn)))):
                if isinstance(node, ast.Constant) and isinstance(node.value, float) and abs(node.value) >= 1e6:
                    exponent = round(float(f"{abs(node.value):e}".split("e")[1]))
                    if abs(node.value) != 10.0 ** exponent:
                        offenders.append(f"{fn}:{node.lineno} {node.value!r}")
    assert offenders == []


def test_gemma_style_recipe_is_defined_once():
    """The PDF and docs/diagrams draw the same 5:1 windowed recipe: 27 windowed + 5 global layers of 32 (docs-15)."""
    from guide import recipes
    assert recipes.windowed_and_global_layers(32, 5) == (27, 5)
    for rel in ("scripts/guide/ch_attention.py", "scripts/make_diagrams.py"):
        src = read(os.path.join(ROOT, rel))
        assert "gemma_style_kv_bytes" in src, rel
        assert "5 // 6" not in src and "27 * per_layer" not in src, rel


def test_map_tags_engram_with_the_budget_the_budget_table_gives_it():
    """Engram moves knowledge out of compute into cheap host memory: the map chip and Table 2.5 both say compute (docs-09)."""
    from guide import ch_basics
    engram = [tags for _, text, tags in ch_basics.MAP_NOTES if "Engram" in text]
    assert engram == [("C",)]


def test_appendix_lists_the_method_tests_but_not_the_video_pipeline(guide):
    """Appendix A covers the tests behind the guide's claims; the video pipeline's tests are not in it (docs-05)."""
    from guide import ch_frontier
    tests = ch_frontier.collect_tests()
    files = {fn for fn, _, _, _ in tests}
    tdir = os.path.join(ROOT, "tests")
    expected = {fn for fn in os.listdir(tdir) if re.match(r"test_\d+_\w+\.py$", fn) and "video" not in fn}
    assert files == expected
    header = next(t for t in units_of(guide, "para", "A") if "test functions" in t)
    assert re.search(r"(\d+) test functions", header).group(1) == str(len(tests))


def test_appendix_prints_every_test_docstring_verbatim(guide):
    """A docstring like 'k=dt*B, decay=exp(dt*A)' must not be eaten by the inline-markup parser (docs-14d)."""
    from guide import ch_frontier
    shown = {"".join(t for t, _ in parse_markup(u)) for u in units_of(guide, "para", "A")}
    for fn, name, desc, _ in ch_frontier.collect_tests():
        if desc:
            assert desc in shown, f"{fn}::{name}"


def test_appendix_c_uses_the_notation_table_symbols(guide):
    """The notation table says hd for head dimension, so Appendix C does too; its FLOPs row covers attention too (docs-18)."""
    eqs = units_of(guide, "equation", "C")
    assert eqs and not any("d_h" in e for e in eqs)
    assert not any("Weights FLOPs" in t for t in units_of(guide, "subsection", "C"))


def test_units_table_has_a_column_that_fits_every_row(guide):
    """The units table mixes bytes and FLOPs, so its column is not headed 'bytes' (docs-17)."""
    table = next(t for t in units_of(guide, "table", "0") if "GFLOP" in t)
    assert "bytes" not in table.splitlines()[0].split(" | ")


def test_guide_marks_every_claim_about_a_named_model(guide):
    """Every paragraph, bullet, step, callout, caption or table row of the PDF that states something about a real
    model carries a †, the 'reported claim' mark (docs-04). Appendix A only quotes test docstrings."""
    missing = []
    for chapter, kind, text in guide:
        if chapter == "A" or kind in ("code", "equation", "subsection"):
            continue
        if kind == "table":
            header, *rows = text.split("\n")
            if "†" not in header:
                missing += [f"[{chapter}:table] {r}" for r in rows if names_a_model(r) and "†" not in r]
        elif names_a_model(text) and "†" not in text:
            missing.append(f"[{chapter}:{kind}] {text[:90]}")
    assert missing == []


def test_guide_explains_the_dagger_up_front(guide):
    """Start here defines the † convention before any chapter uses it."""
    start = units_of(guide, chapter="")
    assert any("†" in t and "reported" in t.lower() for t in start)


def test_pdf_cover_and_start_here_credit_the_source_video(guide):
    """The cover and Start here name Zachary Huang's video and say this is an unofficial companion (release-02)."""
    import make_guide_pdf
    cover = " ".join([make_guide_pdf.SUBTITLE, *make_guide_pdf.COVER_LINES])
    assert "Zachary Huang" in cover and "unofficial" in cover.lower()
    start = " ".join(units_of(guide, chapter=""))
    for must in ("Zachary Huang", VIDEO_URL.split("//")[1], "not affiliated", "Claude Code", "synthetic"):
        assert must in start, must


def test_guide_quick_start_clones_into_the_right_folder(guide):
    """The terminal box in Start here works from a fresh clone (docs-03)."""
    code = "\n".join(units_of(guide, "code", ""))
    assert f"git clone {REPO_URL}" in code and "cd llm-architectures" in code
    assert 'cd "LLM Architectures"' not in code


def test_guide_break_it_exercises_name_real_tests(guide):
    """Every test the 'break something on purpose' list in Start here promises will fail actually exists."""
    text = " ".join(t for t in units_of(guide, chapter="") if "on purpose" in t or "→" in t)
    names = set(re.findall(r"`(test_\w+)`", text))
    assert len(names) >= 3
    assert names <= set(defined_tests())


# ============================================================================ README
def readme_section(title):
    text = read(README)
    m = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    assert m, f"README has no '## {title}' section"
    return m.group(1)


def test_readme_credits_the_source_video_first():
    """The first lines of README credit Zachary Huang's video and say this course is an unofficial companion (release-02)."""
    top = "\n".join(read(README).splitlines()[:8])
    for must in ("Zachary Huang", VIDEO_URL, "unofficial", "not affiliated"):
        assert must in top, must


def test_readme_says_how_it_was_made():
    """README discloses the AI assistance and the synthetic narration voice (release-10)."""
    text = readme_section("How this was made")
    assert "Claude Code" in text and "synthetic" in text


def test_readme_quick_start_works_from_a_fresh_clone():
    """The quick start clones the repo and enters the folder git creates (docs-03, release-05)."""
    text = readme_section("Quick start")
    assert f"git clone {REPO_URL}" in text and "cd llm-architectures" in text
    assert 'cd "LLM Architectures"' not in read(README)


def test_readme_does_not_promise_an_exact_test_count():
    """The number of tests changes; README says how to run them and what each part is instead (docs-02, release-04)."""
    text = read(README)
    assert not re.search(r"\b\d+\s+tests\b", text)
    assert "python -m pytest" in text
    for part in ("test_01", "test_13", "test_14", "test_15", "test_16"):
        assert part in text, part


def test_readme_does_not_point_at_videos_git_does_not_ship():
    """The rendered MP4s are git-ignored, so README must not present one as a file in the repo (video-07, release-06)."""
    assert not re.search(r"`[^`]*\.mp4`", read(README))


def test_readme_does_not_claim_every_test_has_a_docstring():
    """Not every test has a docstring, so README does not say so (tests-27)."""
    assert "every test docstring" not in read(README)


def test_readme_break_it_exercises_name_real_tests():
    """Each row of README's 'break something on purpose' table names a test that exists (tests-11).
    That each break really fails its test was checked by applying it to a scratch copy of the repo."""
    text = readme_section("How to study each chapter")
    rows = [ln for ln in text.splitlines() if ln.startswith("|") and "test_" in ln]
    assert len(rows) >= 5
    known = defined_tests()
    for row in rows:
        names = re.findall(r"`(test_\w+)`", row)
        assert names and all(n in known for n in names), row


def test_readme_table_gives_the_pdf_chapter_of_each_doc():
    """docs/ is numbered 01-12 and the PDF/video 0-14, so the learning-path table maps one to the other (docs-08)."""
    text = readme_section("Learning path and method index")
    header = next(ln for ln in text.splitlines() if ln.startswith("|"))
    assert "PDF" in header


# ============================================================================ docs/*.md
def test_each_doc_names_its_pdf_chapter():
    """Every doc's header line says which PDF chapter it matches (docs-08)."""
    for path in DOCS:
        assert re.search(r"PDF [Cc]hapters? \d+", read(path).split("\n\n")[1]), os.path.basename(path)


def test_docs_cite_only_tests_from_the_files_in_their_header():
    """A test named in a doc lives in one of the test files its header lists, so readers can find it (docs-12)."""
    for path in DOCS:
        text = read(path)
        header = text.split("\n\n")[1]
        files = {f + ".py" if not f.endswith(".py") else f for f in re.findall(r"(test_\d+_\w+?)(?:\.py)?`", header)}
        known = defined_tests(files)
        cited = set(re.findall(r"`(test_\w+)`", text))
        assert cited <= set(known), f"{os.path.basename(path)}: {sorted(cited - set(known))}"


def test_docs_relative_links_resolve():
    """Every relative link and image in README.md and docs/*.md points at a file that exists."""
    for path in [README, *DOCS]:
        for target in re.findall(r"\]\(([^)#\s]+)", read(path)):
            if not re.match(r"[a-z]+:", target):
                assert os.path.exists(os.path.join(os.path.dirname(path), target)), f"{path}: {target}"


def markdown_claim_lines(path):
    """Lines of a markdown file that state something about a real model but carry no †.
    A table whose header row has a † covers all its rows; plain code blocks are skipped, mermaid blocks are not."""
    out, fence, table_ok = [], None, None
    for ln in read(path).splitlines():
        if ln.startswith("```"):
            fence = None if fence is not None else ln[3:].strip()
            continue
        if fence not in (None, "mermaid"):
            continue
        if ln.startswith("|"):
            if table_ok is None:
                table_ok = "†" in ln
            if table_ok:
                continue
        else:
            table_ok = None
        if ln.startswith("#"):
            continue
        if names_a_model(ln) and "†" not in ln:
            out.append(ln.strip()[:100])
    return out


def test_docs_mark_every_claim_about_a_named_model():
    """In README and every doc, each line that states something about a real model carries a † (docs-04), and a
    file that uses † explains it."""
    for path in [README, *DOCS]:
        assert markdown_claim_lines(path) == [], os.path.basename(path)
        text = read(path)
        if "†" in text:
            assert re.search(r"† .*reported", text), f"{os.path.basename(path)} uses † without explaining it"


def test_docs_and_guide_agree_on_the_moe_trend(guide):
    """Active parameters grew from ~13 B (Mixtral) to 104 B; docs/10 and the PDF say the same (docs-07)."""
    doc10 = read(os.path.join(ROOT, "docs", "10_fine_grained_shared_balancing_zero.md"))
    assert "~13 B" in doc10 and "~3 B" not in doc10
    assert any("~13 B" in t for t in units_of(guide, "caption", "11"))
