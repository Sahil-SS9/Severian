"""`severian search` goes through the same service call as the agent surfaces, so the switch masks it too."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from severian.application.secretmask import PLACEHOLDER, SECRET_MASK_SWITCH
from severian.cli.app import cli

_KEY = "sk-proj-" + "".join("AbCdEfGh1234"[(index * 5) % 12] for index in range(32))


def _run(root: Path, query_flags: list[str]) -> str:
    runner = CliRunner()
    flags = [
        "--database", str(root / "severian.db"), "--fts", str(root / "fts.db"), "--vectors", str(root / "vectors.db"),
        "--tenant", "t1", "--profile", "p1", "--collection", "c1", "--agent", "a1", "--session", "s1",
    ]
    return " ".join(
        runner.invoke(cli, [*query_flags[:1], *flags, *query_flags[1:]]).output.splitlines()
    )


def _seed_and_search(root: Path) -> str:
    seed = CliRunner().invoke(
        cli,
        [
            "ingest", "--database", str(root / "severian.db"), "--fts", str(root / "fts.db"),
            "--vectors", str(root / "vectors.db"),
            "--tenant", "t1", "--profile", "p1", "--collection", "c1", "--agent", "a1", "--session", "s1",
            "--content", f"Ada stores the deploy credential {_KEY} for the pipeline", "--source", "{}",
        ],
    )
    assert seed.exit_code == 0, seed.output
    return _run(root, ["search", "--query", "Ada deploy credential", "--derive"])


def test_search_command_is_masked_when_the_switch_is_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SECRET_MASK_SWITCH, "1")
    out = _seed_and_search(tmp_path)
    assert json.loads(out)["hits"]
    assert _KEY not in out
    assert PLACEHOLDER in out


def test_search_command_is_verbatim_when_the_switch_is_unset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(SECRET_MASK_SWITCH, raising=False)
    out = _seed_and_search(tmp_path)
    assert _KEY in out
