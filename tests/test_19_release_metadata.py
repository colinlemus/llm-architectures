"""Release hygiene: licences, packaging metadata, CI and ignore rules.

These tests guard the things a public repo needs besides correct code: anyone who clones it
must be told what they may reuse (and what is not ours to license), `pip install` must know
every package the code imports, and CI must run the suite on the platforms we claim.
They read files only; nothing is built or installed.
"""
import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

try:  # tomllib is in the standard library from Python 3.11; tomli is the same parser for 3.10
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised on Python 3.10 only
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
AUTHOR = "Colin Lemus"
SOURCE_VIDEO_AUTHOR = "Zachary Huang"


def read(rel):
    path = ROOT / rel
    assert path.is_file(), f"{rel} is missing"
    return path.read_text(encoding="utf-8")


def pyproject():
    return tomllib.loads(read("pyproject.toml"))


def requirement_names(requirements):
    """'numpy>=1.26' -> 'numpy', "tomli>=1; python_version < '3.11'" -> 'tomli' (PEP 503 normalised)."""
    names = set()
    for req in requirements:
        match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", req)
        assert match, f"not a requirement: {req!r}"
        names.add(re.sub(r"[-_.]+", "-", match.group(1)).lower())
    return names


# ---------------------------------------------------------------- licences


def test_code_is_mit_licensed_by_the_author():
    """LICENSE is the plain MIT text (so GitHub can detect it) with the author as copyright holder."""
    text = read("LICENSE")
    assert text.startswith("MIT License")
    assert re.search(rf"Copyright \(c\) \d{{4}}(-\d{{4}})? {AUTHOR}", text)
    assert "Permission is hereby granted, free of charge" in text
    assert 'THE SOFTWARE IS PROVIDED "AS IS"' in text


def test_written_and_visual_material_has_the_full_cc_by_4_licence():
    """The guide, docs, diagrams and captions are CC BY 4.0, and the full legal code ships with them."""
    text = read("LICENSE-CC-BY-4.0")
    assert "Attribution 4.0 International" in text
    for section in ("Section 1 -- Definitions.", "Section 2 -- Scope.", "Section 3 -- License Conditions.",
                    "Section 5 -- Disclaimer of Warranties and Limitation of Liability."):
        assert section in text, section


def test_licensing_says_which_licence_covers_what_and_excludes_the_source_video():
    """LICENSING.md maps folders to licences, names the author, and keeps Zachary Huang's video out of scope."""
    text = read("LICENSING.md")
    for needle in ("MIT", "CC BY 4.0", AUTHOR, "src/", "tests/", "scripts/", "video/",
                   "docs/", "LLM_Architectures_Guide.pdf", ".srt", "THIRD_PARTY_NOTICES.md"):
        assert needle in text, needle
    assert SOURCE_VIDEO_AUTHOR in text
    assert re.search(r"independent", text, re.I) and re.search(r"not (affiliated|endorsed)", text, re.I)
    assert re.search(r"video is not covered", text, re.I)


def test_vendored_spec_kit_files_keep_their_mit_notice():
    """Spec Kit (MIT, GitHub, Inc.) files are copies, so its licence must travel with them.

    .specify/ carries the upstream LICENSE itself; the generated .claude/skills/speckit-* files
    are covered by the full text in THIRD_PARTY_NOTICES.md, which lists each of them."""
    notices = read("THIRD_PARTY_NOTICES.md")
    for rel, text in ((".specify/LICENSE", read(".specify/LICENSE")), ("THIRD_PARTY_NOTICES.md", notices)):
        assert "Copyright GitHub, Inc." in text, rel
        assert "Permission is hereby granted, free of charge" in text, rel
    assert "Spec Kit" in notices and "1.0.13" in notices
    for skill in sorted((ROOT / ".claude" / "skills").glob("speckit-*/SKILL.md")):
        assert skill.parent.name in notices, f"{skill.parent.name} is not listed in THIRD_PARTY_NOTICES.md"
    assert SOURCE_VIDEO_AUTHOR in notices


def test_citation_file_credits_the_author_and_the_source_video():
    """CITATION.cff is valid CFF 1.2 with the author, repo URL, version and the source video as a reference."""
    text = read("CITATION.cff")
    assert re.search(r"^cff-version: 1\.2\.0$", text, re.M)
    assert re.search(r"^title: ", text, re.M)
    assert "family-names: Lemus" in text and "given-names: Colin" in text
    assert "https://github.com/colinlemus/llm-architectures" in text
    version = re.escape(pyproject()["project"]["version"])
    assert re.search(rf'^version: "?{version}"?$', text, re.M), "CITATION.cff version differs from pyproject"
    assert "references:" in text and SOURCE_VIDEO_AUTHOR.split()[1] in text
    assert "@" not in text.replace("https://", ""), "no e-mail addresses in CITATION.cff"


def test_contributing_guide_explains_how_to_check_a_change():
    """CONTRIBUTING.md tells contributors to run the tests and rebuild generated material."""
    text = read("CONTRIBUTING.md")
    for needle in ("python -m pytest", "make_guide_pdf.py", "make_diagrams.py", "LICENSING.md"):
        assert needle in text, needle


# ---------------------------------------------------------------- packaging


def test_pyproject_declares_build_system_readme_licence_authors_and_urls():
    """Without these, pip falls back to legacy builds and PyPI/GitHub show no licence, author or links."""
    data = pyproject()
    build = data["build-system"]
    assert build["build-backend"] == "setuptools.build_meta"
    assert any(r.startswith("setuptools>=") for r in build["requires"])
    project = data["project"]
    assert project["readme"] == "README.md" and (ROOT / "README.md").is_file()
    assert project["license"] == "MIT"
    for pattern in project["license-files"]:
        assert list(ROOT.glob(pattern)), f"license-files pattern {pattern} matches nothing"
    assert project["authors"] == [{"name": AUTHOR}], "authors: name only, no e-mail"
    urls = project["urls"]
    assert urls and all(u.startswith("https://") for u in urls.values())
    assert "https://github.com/colinlemus/llm-architectures" in urls.values()
    assert SOURCE_VIDEO_AUTHOR in project["description"]


def test_pyproject_classifiers_match_requires_python():
    """The version classifiers start at requires-python, the licence is not repeated as a classifier."""
    project = pyproject()["project"]
    match = re.search(r">=\s*(\d+)\.(\d+)", project["requires-python"])
    assert match, "requires-python needs a lower bound such as >=3.10"
    floor = tuple(int(x) for x in match.groups())
    versions = [tuple(int(x) for x in c.rsplit(":: ", 1)[1].split("."))
                for c in project["classifiers"] if re.fullmatch(r"Programming Language :: Python :: 3\.\d+", c)]
    assert versions and min(versions) == floor
    assert not [c for c in project["classifiers"] if c.startswith("License ::")], \
        "PEP 639: the licence lives in project.license, not in classifiers"
    assert len(project["keywords"]) >= 5


# Import names that differ from the name of the package you install.
IMPORT_TO_DIST = {"PIL": "pillow", "yaml": "pyyaml"}


def python_files():
    """Every .py file that is tracked or would be committed (git), else every .py outside ignored folders."""
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.py"],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
        files = [ROOT / f for f in out if (ROOT / f).is_file()]
    except (OSError, subprocess.CalledProcessError):
        files = []
    if not files:
        files = [p for p in ROOT.rglob("*.py")
                 if not any(part.startswith(".") or part in {"build", "dist"}
                            for part in p.relative_to(ROOT).parts)]
    return files


def local_module_names(files):
    """Top-level names that resolve to this repo's own modules or folders (llm_arch, tutor, guide, ...).

    Built from the repo's own .py files only, so a virtualenv inside the checkout can't make
    numpy look 'local'."""
    names = {p.stem for p in files}
    for p in files:
        names |= set(p.relative_to(ROOT).parts[:-1])
    return names


def imported_modules(path) -> set[str]:
    """Top-level module names imported anywhere in the file, lazy imports inside functions included."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_every_third_party_import_is_declared_in_pyproject():
    """The library needs only core dependencies; every other import is in core or an optional extra."""
    project = pyproject()["project"]
    core = requirement_names(project["dependencies"])
    everything = core.union(*(requirement_names(v) for v in project["optional-dependencies"].values()))
    files = python_files()
    # tomllib joined the standard library in 3.11; on 3.10 this file falls back to tomli (declared in dev).
    not_third_party = set(sys.stdlib_module_names) | {"tomllib"} | local_module_names(files)
    missing = []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        allowed = core if rel.startswith("src/llm_arch/") else everything
        for module in sorted(imported_modules(path) - not_third_party):
            dist = IMPORT_TO_DIST.get(module, module).lower().replace("_", "-")
            if dist not in allowed:
                missing.append(f"{rel}: import {module} (install name {dist})")
    assert not missing, "undeclared imports:\n" + "\n".join(missing)


def test_optional_extras_cover_the_guide_video_and_dev_workflows():
    """guide = PDF bookmarks, video = narration, dev = tests + coverage (and tomli for Python 3.10)."""
    extras = {k: requirement_names(v) for k, v in pyproject()["project"]["optional-dependencies"].items()}
    assert {"pypdf"} <= extras["guide"]
    assert {"kokoro", "soundfile", "pillow"} <= extras["video"]
    assert {"pytest", "coverage", "tomli", "pillow"} <= extras["dev"]


# ---------------------------------------------------------------- CI and ignore rules


def test_ci_runs_the_suite_on_linux_and_macos_for_python_3_10_and_3_12():
    """The workflow installs only declared dependencies and runs the full suite on both OSes and Pythons."""
    yaml = pytest.importorskip("yaml")
    path = ROOT / ".github" / "workflows" / "tests.yml"
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    job = workflow["jobs"]["tests"]
    matrix = job["strategy"]["matrix"]
    assert set(matrix["os"]) >= {"ubuntu-latest", "macos-latest"}
    assert set(matrix["python-version"]) >= {"3.10", "3.12"}
    claimed = [c.rsplit(":: ", 1)[1] for c in pyproject()["project"]["classifiers"]
               if re.fullmatch(r"Programming Language :: Python :: 3\.\d+", c)]
    by_version = sorted(claimed, key=lambda v: tuple(map(int, v.split("."))))
    assert {by_version[0], by_version[-1]} <= set(matrix["python-version"]), \
        "CI must test the oldest and newest Python the classifiers claim"
    assert job["runs-on"] == "${{ matrix.os }}"
    runs = "\n".join(step.get("run", "") for step in job["steps"])
    assert 'pip install -e ".[dev]"' in runs
    assert "python -m pytest" in runs
    assert not re.search(r"\b(kokoro|ffmpeg|brew install|apt-get)\b", runs), "tests must not need system extras"
    triggers = workflow.get("on", workflow.get(True))  # YAML 1.1 reads a bare `on:` key as True
    assert "push" in triggers and "pull_request" in triggers


def test_gitignore_covers_packaging_artifacts_and_temp_files():
    """`pip install -e .` and builds create egg-info/build/dist; stray *.tmp* files once got committed."""
    rules = {line.strip() for line in read(".gitignore").splitlines()}
    for rule in ("build/", "dist/", "*.egg-info/", "*.tmp*", ".coverage", "htmlcov/", ".audit/"):
        assert rule in rules, rule
