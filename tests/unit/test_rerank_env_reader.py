"""The whole-number environment reader in ``application/rerank.py`` has a public name (B-3).

The sidecar daemon and the sidecar guard both read ``SEVERIAN_*`` whole-number switches the same way the reranker
does. They used to import the reader's private name (``_positive_int``) across modules. It is public now, and this
gate fails if any module imports a private name from another module's ``rerank`` again.
"""

from __future__ import annotations

import ast
import logging
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from severian.application.rerank import positive_int_env  # noqa: E402

SRC = REPO_ROOT / "src" / "severian"


def test_unset_or_blank_is_none_and_says_nothing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("SEVERIAN_TEST_WHOLE", raising=False)
    with caplog.at_level(logging.WARNING):
        assert positive_int_env("SEVERIAN_TEST_WHOLE") is None
        monkeypatch.setenv("SEVERIAN_TEST_WHOLE", "   ")
        assert positive_int_env("SEVERIAN_TEST_WHOLE") is None
    assert caplog.records == []


@pytest.mark.parametrize(("raw", "expected"), [("1", 1), (" 30 ", 30), ("2048", 2048)])
def test_a_positive_whole_number_is_returned(monkeypatch: pytest.MonkeyPatch, raw: str, expected: int) -> None:
    monkeypatch.setenv("SEVERIAN_TEST_WHOLE", raw)
    assert positive_int_env("SEVERIAN_TEST_WHOLE") == expected


@pytest.mark.parametrize("raw", ["0", "-5", "abc", "1.5"])
def test_a_bad_value_is_none_with_a_warning_that_names_the_switch(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, raw: str
) -> None:
    monkeypatch.setenv("SEVERIAN_TEST_WHOLE", raw)
    with caplog.at_level(logging.WARNING):
        assert positive_int_env("SEVERIAN_TEST_WHOLE") is None
    assert "SEVERIAN_TEST_WHOLE" in caplog.text


def _private_imports_from_rerank() -> list[str]:
    """Every ``from severian.application.rerank import _name`` (or a relative form) outside rerank.py itself."""
    offenders: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        if path == SRC / "application" / "rerank.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.module is None:
                continue
            if node.module.split(".")[-1] != "rerank":
                continue
            for alias in node.names:
                if alias.name.startswith("_"):
                    offenders.append(f"{path.relative_to(REPO_ROOT).as_posix()}: {alias.name}")
    return offenders


def test_no_module_imports_a_private_name_from_rerank() -> None:
    assert _private_imports_from_rerank() == []


def test_the_scanner_finds_a_private_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_src = tmp_path / "severian"
    (fake_src / "application").mkdir(parents=True)
    (fake_src / "application" / "rerank.py").write_text("def _hidden(): ...\n", encoding="utf-8")
    (fake_src / "other.py").write_text("from severian.application.rerank import _hidden, public\n", encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "SRC", fake_src)
    monkeypatch.setattr(sys.modules[__name__], "REPO_ROOT", tmp_path)
    assert _private_imports_from_rerank() == ["severian/other.py: _hidden"]
