"""The turn-index command as a `severian` subcommand, and two gaps in its dry run (pre-push clean-up, 11/12).

- `severian index-turns` is the operator's way in. Until now the command only ran as
  `python -m severian.infrastructure.backfill_memory_sources` with the store named through the environment.
- A dry run on a cold WAL store (no `-wal`/`-shm` beside it) used to leave those two files behind: SQLite creates
  them on a read-only open. The dry run now reads a private copy in that case, as `doctor` does.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from severian.cli.app import cli
from severian.domain.models import Collection, Memory, Observation, Scope
from severian.infrastructure.sqlite import SQLiteRepository

SCOPE = Scope(tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1", session_id="s1")


def _store(folder: Path, *, with_index: bool = True) -> None:
    repository = SQLiteRepository(folder / "severian.db")
    repository.initialize()
    repository.create_collection(Collection(id="c1", tenant_id="t1", name="Primary"))
    turn = repository.add_observation(Observation(scope=SCOPE, content="a turn", source={"session_id": "c", "turn": 0}))
    repository.add_memory(
        Memory(scope=SCOPE, kind="fact", content="a fact", source_observation_ids=[turn.id],
               model_id="local/test-model", prompt_version="prompt-v1", confidence=0.9)
    )
    repository.close()
    connection = sqlite3.connect(folder / "severian.db")
    try:
        if not with_index:
            connection.execute("DROP TABLE memory_sources")
            connection.execute("DROP TABLE memory_sources_state")
            connection.commit()
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        connection.close()


def _run(*args: str, env: dict[str, str] | None = None) -> Any:
    clean = {key: value for key, value in os.environ.items() if not key.startswith("SEVERIAN_")}
    return CliRunner().invoke(cli, ["index-turns", *args], env={**clean, **(env or {})}, catch_exceptions=False)


def _run_out(*args: str) -> str:
    result = _run(*args)
    assert result.exit_code == 0, result.output
    return str(result.stdout)


def _sidecars(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir() if path.name.endswith(("-wal", "-shm")))


# -- the subcommand --------------------------------------------------------------------------------


def test_it_refuses_without_a_named_store() -> None:
    result = _run()
    assert result.exit_code == 2, result.output
    assert "refusing" in result.output


def test_it_refuses_a_folder_with_no_store(tmp_path: Path) -> None:
    missing = tmp_path / "nothing-here"
    result = _run("--storage", str(missing))
    assert result.exit_code == 2 and "no store at" in result.output, result.output
    assert not missing.exists()


def test_storage_and_dsn_are_mutually_exclusive(tmp_path: Path) -> None:
    result = _run("--storage", str(tmp_path), "--dsn", "postgresql://nobody@127.0.0.1:1/none")
    assert result.exit_code == 2 and "one store" in result.output, result.output


def test_apply_and_rollback_are_mutually_exclusive(tmp_path: Path) -> None:
    _store(tmp_path)
    result = _run("--storage", str(tmp_path), "--apply", "--rollback")
    assert result.exit_code == 2 and "--apply or --rollback" in result.output, result.output


def test_dry_run_apply_and_rollback_through_the_cli(tmp_path: Path) -> None:
    _store(tmp_path, with_index=False)
    dry = json.loads(_run_out("--storage", str(tmp_path)))
    assert dry["format"] == "severian-index-turns-v1" and dry["mode"] == "dry-run"
    assert dry["index_present"] is False and dry["written"] == 0 and dry["missing"] == 1

    applied = json.loads(_run_out("--storage", str(tmp_path), "--apply"))
    assert applied["mode"] == "apply" and applied["links"] == 1 and applied["written"] == 1

    again = json.loads(_run_out("--storage", str(tmp_path)))
    assert again["index_present"] is True and again["missing"] == 0

    back = json.loads(_run_out("--storage", str(tmp_path), "--rollback"))
    assert back["mode"] == "rollback" and back["deleted"] == 1


def test_the_environment_still_names_the_store(tmp_path: Path) -> None:
    """The module entry point's way of naming a store keeps working through the subcommand."""
    _store(tmp_path)
    result = _run(env={"SEVERIAN_STORAGE": str(tmp_path)})
    assert result.exit_code == 0 and json.loads(result.stdout)["index_present"] is True, result.output


# -- a cold WAL store ------------------------------------------------------------------------------


def test_a_dry_run_on_a_cold_wal_store_leaves_no_files_beside_it(tmp_path: Path) -> None:
    store = tmp_path / "store"
    store.mkdir()
    _store(store)
    assert _sidecars(store) == [], "the fixture should be a cold store"
    digest = hashlib.sha256((store / "severian.db").read_bytes()).hexdigest()
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    result = _run("--storage", str(store), "--scratch", str(scratch))

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["read"]["mode"] == "private copy"
    assert _sidecars(store) == [], "the dry run left -wal/-shm files beside a cold store"
    assert hashlib.sha256((store / "severian.db").read_bytes()).hexdigest() == digest
    assert list(scratch.iterdir()) == [], "the private copy was not removed"


def test_a_dry_run_on_an_open_store_reads_it_in_place(tmp_path: Path) -> None:
    _store(tmp_path)
    holder = sqlite3.connect(tmp_path / "severian.db")  # a service holding the store open: -wal and -shm exist
    try:
        holder.execute("SELECT COUNT(*) FROM records").fetchone()
        assert _sidecars(tmp_path) == ["severian.db-shm", "severian.db-wal"]
        result = _run("--storage", str(tmp_path))
        assert result.exit_code == 0 and json.loads(result.stdout)["read"]["mode"] == "in place", result.output
    finally:
        holder.close()


# -- whether the index is on (final fix batch, 11/12) -------------------------------------------------
#
# Found on the live deploy: after a rollback the dry run still said "index_present": true (it means "the tables
# exist"), and nothing an operator runs said whether the index is certified, which is what switches the fill over.


def test_the_dry_run_says_whether_the_index_is_certified(tmp_path: Path) -> None:
    _store(tmp_path, with_index=False)
    before = json.loads(_run_out("--storage", str(tmp_path)))
    assert before["certified"] is False and before["certified_at"] is None

    applied = json.loads(_run_out("--storage", str(tmp_path), "--apply"))
    assert applied["certified"] is True

    on = json.loads(_run_out("--storage", str(tmp_path)))
    assert on["certified"] is True and on["certified_at"]

    back = json.loads(_run_out("--storage", str(tmp_path), "--rollback"))
    assert back["certified"] is False

    off = json.loads(_run_out("--storage", str(tmp_path)))
    assert off["index_present"] is True and off["certified"] is False and off["certified_at"] is None
    assert off["missing"] == 1


def test_the_plain_line_says_on_or_off() -> None:
    from severian.infrastructure.backfill_memory_sources import describe

    common = {"mode": "dry-run", "links": 1, "missing": 0, "written": 0, "index_present": True}
    assert "on (certified 2026-12-11T11:05:02" in describe({**common, "certified": True,
                                                           "certified_at": "2026-12-11T11:05:02+00:00"})
    assert "off" in describe({**common, "certified": False, "certified_at": None})
