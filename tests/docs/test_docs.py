"""The public docs stay true: links resolve, settings exist, diagrams match their generator."""

from __future__ import annotations

import importlib.util
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PAGES = sorted(
    [ROOT / name for name in ("README.md", "CONTRIBUTING.md", "SECURITY.md", "CHANGELOG.md")]
    + list((ROOT / "docs").glob("*.md"))
    + list((ROOT / "docs" / "development").glob("*.md"))
    + list((ROOT / "docs" / "benchmarks").glob("*.md"))
)
spec = importlib.util.spec_from_file_location("render_diagrams", ROOT / "scripts" / "render_diagrams.py")
assert spec and spec.loader
diagrams = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagrams)


def _prose(path: Path) -> str:
    return re.sub(r"```.*?```", "", path.read_text(), flags=re.S)


def _anchors(path: Path) -> set[str]:
    text = _prose(path)
    heads = re.findall(r"^#+ (.+)$", text, re.M)
    slugs = {re.sub(r"[^\w\- ]", "", re.sub(r"`|\*", "", head).lower()).replace(" ", "-") for head in heads}
    return slugs | set(re.findall(r"<a id=\"([^\"]+)\"", text))


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links_and_images_resolve(page: Path) -> None:
    text = _prose(page)
    targets = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r"(?:src|srcset)=\"([^\"]+)\"", text)
    for target in targets:
        if re.match(r"[a-z]+:", target):
            continue
        name, _, anchor = target.partition("#")
        found = (page.parent / name) if name else page
        assert found.exists(), f"{page.name} links to a missing file: {target}"
        if anchor and found.suffix == ".md":
            assert anchor in _anchors(found), f"{page.name} links to a missing section: {target}"


def test_every_documented_setting_is_read_by_the_code() -> None:
    source = "\n".join(path.read_text() for path in (ROOT / "src").rglob("*.py"))
    for page in (ROOT / "README.md", ROOT / "docs" / "configuration.md"):
        for name in set(re.findall(r"SEVERIAN_[A-Z0-9_]+[A-Z0-9]", page.read_text())):
            assert name in source, f"{page.name} documents {name}, which nothing reads"


def test_each_setting_has_one_row() -> None:
    names = re.findall(r"^\| `(SEVERIAN_[A-Z0-9_]+)`", (ROOT / "docs" / "configuration.md").read_text(), re.M)
    assert len(names) >= 50 and len(names) == len(set(names))


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("name", ["architecture", "lifecycle", "layers"])
def test_diagrams_match_the_generator_and_no_text_overflows(name: str, theme: str) -> None:
    canvas = diagrams.DIAGRAMS[name](theme)
    assert canvas.overflows == []
    svg = canvas.svg()
    ET.fromstring(svg)
    assert (ROOT / "assets" / "diagrams" / f"{name}-{theme}.svg").read_text() == svg


def test_layers_diagram_is_true() -> None:
    """The diagram says the inner layers import no framework, driver or infrastructure module."""
    outside = re.compile(
        r"^\s*(?:from|import) (sqlalchemy|sqlite3|psycopg|fastapi|typer|httpx|mcp|severian\.(?:api|cli|mcp|"
        r"sdk|integrations))\b",
        re.M,
    )
    for layer in ("domain", "application"):
        for path in (ROOT / "src" / "severian" / layer).rglob("*.py"):
            assert not outside.findall(path.read_text()), path.name
