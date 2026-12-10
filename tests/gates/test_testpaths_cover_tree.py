"""The default pytest run covers every test module under ``tests/`` (R-20).

``pyproject.toml`` lists ``testpaths`` by hand. A directory that is not listed is skipped by a bare ``pytest``
and by CI (``uv run pytest -q -ra``) without any message, so tests can sit in the tree for months and never run.
At v0.6.7 four locations were outside the list (``tests/infrastructure``, ``tests/ci``, ``tests/examples`` and
``tests/test_extraction_warning_regression.py``: 55 tests). This gate fails, naming each location, whenever a
test module is added somewhere the default run does not reach.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# The two file-name patterns pytest collects by default.
TEST_FILE_PATTERNS = ("test_*.py", "*_test.py")


def configured_testpaths(pyproject: Path) -> list[Path]:
    """The ``testpaths`` entries of ``pyproject.toml``, resolved against the repository root."""
    config = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    entries = config["tool"]["pytest"]["ini_options"]["testpaths"]
    return [(pyproject.parent / entry).resolve() for entry in entries]


def uncovered_locations(tests_root: Path, testpaths: list[Path]) -> list[str]:
    """Where a test module sits outside ``testpaths``, relative to the tests' parent, sorted.

    A module directly under ``tests/`` is reported by its own path (it is only covered when listed as a file).
    A module in a directory is reported by that directory (it is covered when the directory, or any directory
    above it, is listed).
    """
    base = tests_root.parent
    found: set[str] = set()
    for pattern in TEST_FILE_PATTERNS:
        for module in tests_root.rglob(pattern):
            relative = module.relative_to(tests_root)
            if any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
                continue
            module = module.resolve()
            if any(entry == module or entry in module.parents for entry in testpaths):
                continue
            location = module if module.parent == tests_root.resolve() else module.parent
            found.add(location.relative_to(base.resolve()).as_posix())
    return sorted(found)


def test_every_test_module_is_reachable_from_the_default_run() -> None:
    missing = uncovered_locations(ROOT / "tests", configured_testpaths(ROOT / "pyproject.toml"))
    assert missing == [], (
        "these test locations are outside [tool.pytest.ini_options] testpaths in pyproject.toml, so a bare "
        f"`pytest` and CI never run them: {missing}"
    )


def _tree(base: Path, files: list[str]) -> Path:
    for name in files:
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("def test_x() -> None:\n    pass\n", encoding="utf-8")
    return base / "tests"


def test_the_gate_names_a_directory_that_is_not_listed(tmp_path: Path) -> None:
    tests = _tree(tmp_path, ["tests/unit/test_a.py", "tests/extra/test_b.py", "tests/extra/deep/test_c.py"])
    assert uncovered_locations(tests, [tmp_path / "tests" / "unit"]) == ["tests/extra", "tests/extra/deep"]


def test_the_gate_accepts_a_nested_directory_under_a_listed_one(tmp_path: Path) -> None:
    tests = _tree(tmp_path, ["tests/extra/test_b.py", "tests/extra/deep/test_c.py"])
    assert uncovered_locations(tests, [tmp_path / "tests" / "extra"]) == []


def test_the_gate_names_a_module_directly_under_tests_unless_it_is_listed(tmp_path: Path) -> None:
    tests = _tree(tmp_path, ["tests/test_top.py", "tests/test_other.py"])
    listed = [tmp_path / "tests" / "test_top.py"]
    assert uncovered_locations(tests, listed) == ["tests/test_other.py"]


def test_the_gate_covers_both_default_file_name_patterns(tmp_path: Path) -> None:
    tests = _tree(tmp_path, ["tests/odd/widget_test.py"])
    assert uncovered_locations(tests, []) == ["tests/odd"]


def test_the_gate_ignores_cache_and_hidden_directories(tmp_path: Path) -> None:
    tests = _tree(tmp_path, ["tests/__pycache__/test_a.py", "tests/.hidden/test_b.py"])
    assert uncovered_locations(tests, []) == []
