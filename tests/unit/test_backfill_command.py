"""LA-K14: the backfill command never guesses a store, and a dry run writes nothing at all.

The first version opened `~/.hermes/severian` when nothing was named, created the folder if it was missing,
and ran `initialize()` — table creation — before it knew whether this was a dry run.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, event

from severian.domain.models import Collection, Memory, Observation, Scope
from severian.infrastructure.backfill_memory_sources import main, postgres_dry_run
from severian.infrastructure.sqlite import SQLiteRepository


def _store(folder: Path, *, with_index: bool) -> list[str]:
    """A store at ``folder/severian.db``, optionally stripped of the R-7 index tables."""
    repository = SQLiteRepository(folder / "severian.db")
    repository.initialize()
    repository.create_collection(Collection(id="c1", tenant_id="t1", name="Primary"))
    scope = Scope(tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1", session_id="s1")
    turn = repository.add_observation(
        Observation(scope=scope, content="a turn", source={"session_id": "conv-1", "turn": 0})
    )
    repository.add_memory(
        Memory(
            scope=scope,
            kind="fact",
            content="a fact",
            source_observation_ids=[turn.id],
            model_id="local/test-model",
            prompt_version="prompt-v1",
            confidence=0.9,
        )
    )
    repository.close()
    if not with_index:
        connection = sqlite3.connect(folder / "severian.db")
        connection.execute("DROP TABLE memory_sources")
        connection.execute("DROP TABLE memory_sources_state")
        connection.commit()
        connection.close()
    return [
        hashlib.sha256((folder / name).read_bytes()).hexdigest()
        for name in ("severian.db",)
    ]


def test_it_refuses_when_no_store_is_named(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    """No SEVERIAN_STORAGE and no SEVERIAN_DSN: refuse, and touch nothing (never the live store)."""
    monkeypatch.delenv("SEVERIAN_DSN", raising=False)
    monkeypatch.delenv("SEVERIAN_STORAGE", raising=False)
    assert main([]) == 2
    assert "refusing" in capsys.readouterr().err


def test_it_refuses_a_named_store_that_is_not_there(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """A folder with no store in it is not created: the command reports and stops."""
    missing = tmp_path / "not-a-store"
    monkeypatch.setenv("SEVERIAN_STORAGE", str(missing))
    assert main([]) == 2
    assert "no store at" in capsys.readouterr().err
    assert not missing.exists(), "the command created a folder it was only asked to inspect"


def test_a_dry_run_writes_nothing_and_reports_an_absent_index(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """A store from before R-7: no tables are created, the file is untouched, and it says so."""
    before = _store(tmp_path, with_index=False)
    monkeypatch.setenv("SEVERIAN_STORAGE", str(tmp_path))
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "absent" in out, out
    assert "nothing was written" in out, out
    after = [hashlib.sha256((tmp_path / "severian.db").read_bytes()).hexdigest()]
    assert after == before, "the dry run wrote to the store"
    connection = sqlite3.connect(f"file:{tmp_path / 'severian.db'}?mode=ro", uri=True)
    try:
        tables = {
            str(row[0])
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
    finally:
        connection.close()
    assert "memory_sources" not in tables, "the dry run created the index table"


def test_a_dry_run_on_an_indexed_store_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """The index exists (the write path already linked it): the dry run reports it and writes nothing."""
    _store(tmp_path, with_index=True)

    def link_count() -> int:
        connection = sqlite3.connect(f"file:{tmp_path / 'severian.db'}?mode=ro", uri=True)
        try:
            return int(connection.execute("SELECT COUNT(*) FROM memory_sources").fetchone()[0])
        finally:
            connection.close()

    before = link_count()
    monkeypatch.setenv("SEVERIAN_STORAGE", str(tmp_path))
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "index present" in out, out
    assert "nothing was written" in out, out
    assert link_count() == before, "the dry run wrote links"


# -- PostgreSQL: the dry run only reads --------------------------------------------------------------
# Until 11/12 this was true by construction only, and the dry run could not run at all with a bare postgresql:// DSN
# (SQLAlchemy read it as psycopg2, which Severian does not install).


@pytest.fixture
def pg_dsn() -> str:
    dsn = os.environ.get("SEVERIAN_PG_DSN", "")
    if not dsn or os.environ.get("SEVERIAN_PG_ALLOW_RESET") != "1":
        pytest.skip("SEVERIAN_PG_DSN and SEVERIAN_PG_ALLOW_RESET=1 are needed for the PostgreSQL dry-run proof")
    return dsn


def test_the_postgres_dry_run_sends_only_selects_and_creates_nothing(pg_dsn: str) -> None:
    from sqlalchemy import create_engine, text

    from severian.infrastructure.postgresql import PostgreSQLBackend, psycopg_url

    backend = PostgreSQLBackend(dsn=pg_dsn)
    backend.reset(acknowledge=True)
    backend.initialize()
    backend.close()
    engine = create_engine(psycopg_url(pg_dsn))
    with engine.begin() as connection:  # a store from before R-7
        connection.execute(text("DROP TABLE IF EXISTS memory_sources_state"))
        connection.execute(text("DROP TABLE IF EXISTS memory_sources"))
    statements: list[str] = []

    def capture(conn: Any, cursor: Any, statement: str, parameters: Any, context: Any, many: bool) -> None:
        statements.append(statement)

    event.listen(Engine, "before_cursor_execute", capture)
    try:
        counts = postgres_dry_run(pg_dsn)
    finally:
        event.remove(Engine, "before_cursor_execute", capture)

    assert counts["index_present"] is False and counts["written"] == 0
    sent = [statement.strip().split(None, 1)[0].upper() for statement in statements]
    assert "SELECT" in sent and set(sent) <= {"SELECT", "SHOW"}, statements  # SHOW: the driver reading settings
    with engine.connect() as connection:
        assert connection.execute(text("SELECT to_regclass('memory_sources')")).scalar() is None
    engine.dispose()
