"""Review findings on ``severian index-turns`` and the read-only commands (pre-push review, 11/12/2026).

The command's promise is that a store must be named and is never guessed, a dry run writes nothing, and a refusal is
exit code 2 with a reason. The review found six ways round it:

- ``--storage ""`` (an unset shell variable) became the current folder, and ``--apply`` created a store there.
- ``--apply`` and ``--rollback`` on a folder with no store, or a PostgreSQL database with no Severian tables, created
  a whole new store and reported success.
- With ``SEVERIAN_STORAGE`` and ``SEVERIAN_DSN`` both set, PostgreSQL was silently chosen.
- A dry run on a PostgreSQL database with no Severian tables died with a traceback (exit 1, no JSON).
- A dry run on a cold WAL store whose private copy could not be made read the store in place and left ``-wal``/``-shm``
  beside it, exit 0.
- ``audit``, ``prune-index`` and ``doctor`` created their cache folder even when no copy was needed, so a read-only
  home broke them with a traceback where 0.6.7 worked.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from severian.cli.app import cli
from severian.domain.models import Collection, Memory, Observation, Scope
from severian.infrastructure.sqlite import SQLiteRepository

SCOPE = Scope(tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1", session_id="s1")


def _store(folder: Path) -> None:
    repository = SQLiteRepository(folder / "severian.db")
    repository.initialize()
    repository.create_collection(Collection(id="c1", tenant_id="t1", name="Primary"))
    turn = repository.add_observation(Observation(scope=SCOPE, content="a turn", source={"session_id": "c"}))
    repository.add_memory(Memory(scope=SCOPE, kind="fact", content="a fact", source_observation_ids=[turn.id],
                                 model_id="local/test-model", prompt_version="prompt-v1", confidence=0.9))
    repository.close()


def _run(*args: str, env: dict[str, str] | None = None, cwd: Path | None = None) -> Any:
    clean = {key: value for key, value in os.environ.items() if not key.startswith("SEVERIAN_")}
    runner = CliRunner()
    if cwd is None:
        return runner.invoke(cli, list(args), env={**clean, **(env or {})}, catch_exceptions=False)
    previous = Path.cwd()
    os.chdir(cwd)
    try:
        return runner.invoke(cli, list(args), env={**clean, **(env or {})}, catch_exceptions=False)
    finally:
        os.chdir(previous)


@pytest.mark.parametrize("mode", [[], ["--apply"], ["--rollback"]])
def test_a_blank_storage_option_is_refused_not_read_as_this_folder(tmp_path: Path, mode: list[str]) -> None:
    result = _run("index-turns", "--storage", "", *mode, cwd=tmp_path)
    assert result.exit_code == 2, result.output
    assert list(tmp_path.iterdir()) == [], "a store was created in the current folder"


@pytest.mark.parametrize("mode", ["--apply", "--rollback"])
def test_apply_and_rollback_refuse_a_folder_with_no_store_and_create_nothing(tmp_path: Path, mode: str) -> None:
    typo = tmp_path / "typo-not-a-store"
    typo.mkdir()
    result = _run("index-turns", "--storage", str(typo), mode)
    assert result.exit_code == 2 and "no store at" in result.output, result.output
    assert list(typo.iterdir()) == []


def test_both_stores_named_in_the_environment_is_refused(tmp_path: Path) -> None:
    _store(tmp_path)
    result = _run("index-turns", env={"SEVERIAN_STORAGE": str(tmp_path), "SEVERIAN_DSN": "postgresql://x@127.0.0.1:1/x"})
    assert result.exit_code == 2 and "not both" in result.output, result.output


def test_a_dry_run_that_cannot_make_its_private_copy_refuses_and_leaves_nothing(tmp_path: Path) -> None:
    store = tmp_path / "store"
    store.mkdir()
    _store(store)
    before = sorted(path.name for path in store.iterdir())
    scratch = tmp_path / "read-only-scratch"
    scratch.mkdir()
    scratch.chmod(0o500)
    try:
        result = _run("index-turns", "--storage", str(store), "--scratch", str(scratch))
    finally:
        scratch.chmod(0o700)
    assert result.exit_code == 2 and "private copy" in result.output, result.output
    assert sorted(path.name for path in store.iterdir()) == before, "the dry run left files beside a cold store"


def test_read_only_commands_need_no_cache_folder_when_the_store_is_open(tmp_path: Path) -> None:
    from severian.composition import build_bundle

    folder = tmp_path / "store"
    folder.mkdir()
    bundle = build_bundle(database=folder / "s.db", fts=folder / "s.fts", vectors=folder / "s.vec")
    try:
        bundle.repository.create_collection(Collection(id="c1", tenant_id="t1", name="Primary"))
        holders = [sqlite3.connect(folder / name) for name in ("s.db", "s.fts", "s.vec")]
        for holder in holders:
            holder.execute("SELECT 1").fetchone()
        cache = tmp_path / "read-only-cache"
        cache.mkdir()
        cache.chmod(0o500)
        try:
            for command in ("audit", "prune-index", "doctor"):
                result = _run(command, "--database", str(folder / "s.db"), "--fts", str(folder / "s.fts"),
                              "--vectors", str(folder / "s.vec"), env={"XDG_CACHE_HOME": str(cache)})
                assert result.exit_code in (0, 1), (command, result.output)
                assert json.loads(result.stdout), command
        finally:
            cache.chmod(0o700)
            for holder in holders:
                holder.close()
    finally:
        bundle.close()


@pytest.fixture
def empty_pg_database() -> str:
    dsn = os.environ.get("SEVERIAN_PG_DSN", "")
    if not dsn:
        pytest.skip("SEVERIAN_PG_DSN not set")
    import psycopg
    from psycopg import sql

    name = "severian_not_a_store"
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    return dsn.rsplit("/", 1)[0] + f"/{name}"


@pytest.mark.parametrize("mode", [[], ["--apply"], ["--rollback"]])
def test_a_postgres_database_with_no_store_is_refused_and_left_empty(empty_pg_database: str, mode: list[str]) -> None:
    result = _run("index-turns", "--dsn", empty_pg_database, *mode)
    assert result.exit_code == 2 and "no Severian store" in result.output, result.output
    import psycopg

    with psycopg.connect(empty_pg_database) as conn:
        tables = conn.execute("SELECT COUNT(*) FROM pg_tables WHERE schemaname = 'public'").fetchone()
    assert tables is not None and tables[0] == 0, "the command created tables in a database it was refusing"


@pytest.mark.parametrize("mode", [[], ["--apply"], ["--rollback"]])
def test_a_dsn_naming_a_database_that_does_not_exist_is_a_refusal(mode: list[str]) -> None:
    dsn = os.environ.get("SEVERIAN_PG_DSN", "")
    if not dsn:
        pytest.skip("SEVERIAN_PG_DSN not set")
    missing = dsn.rsplit("/", 1)[0] + "/severian_no_such_database_anywhere"
    result = _run("index-turns", "--dsn", missing, *mode)
    assert result.exit_code == 2, result.output
    assert "cannot reach" in result.output and "Traceback" not in result.output, result.output
