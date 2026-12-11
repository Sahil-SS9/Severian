"""Review findings on the R-7 turn index (pre-push review, 11/12/2026).

- The dream merge's ``add_memory_sources`` wrote no turn links: with the index certified, the surviving memory dropped
  out of the neighbour fill for the turns it gained. Both backends.
- The backfill wrote every link in ONE transaction: about 42 s of write lock on 120k memories, and a live writer on
  its 30 s timeout failed with "database is locked". It commits in chunks now, and the certificate (the marker that
  switches the fill to the index) lands alone, after the last chunk.
- Branch builds before 11/12 created a full ``ix_records_replaced_by``; ``initialize()`` drops it now that the partial
  ``ix_records_replaced_by_set`` replaces it.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import event, text

from severian.domain.models import Collection, Memory, Observation, Scope
from severian.infrastructure.postgresql import PostgreSQLBackend
from severian.infrastructure.sqlite import SQLiteRepository

PG_DSN = os.environ.get("SEVERIAN_PG_DSN", "")


@pytest.fixture(params=["sqlite", "postgres"])
def store(request: pytest.FixtureRequest, tmp_path: Path):
    if request.param == "postgres":
        if not PG_DSN:
            pytest.skip("SEVERIAN_PG_DSN not set")
        repository: SQLiteRepository | PostgreSQLBackend = PostgreSQLBackend(dsn=PG_DSN)
    else:
        repository = SQLiteRepository(tmp_path / "s.db")
    repository.initialize()
    suffix = uuid4().hex[:8]
    scope = Scope(tenant_id=f"t-r7-{suffix}", profile_id="p1", collection_id=f"c-r7-{suffix}", agent_id="a1",
                  session_id="s1")
    repository.create_collection(Collection(id=scope.collection_id, tenant_id=scope.tenant_id, name="r7"))
    yield repository, scope
    repository.close()


def _fact(repository, scope: Scope, text_: str, session: str, turn: int) -> tuple[Observation, Memory]:
    observation = repository.add_observation(
        Observation(scope=scope, content=f"{text_} turn", source={"session_id": session, "turn": turn})
    )
    memory = repository.add_memory(
        Memory(scope=scope, kind="fact", content=f"{text_} fact", source_observation_ids=[observation.id],
               model_id="local/test-model", prompt_version="prompt-v1", confidence=0.9)
    )
    return observation, memory


def test_sources_added_by_a_dream_merge_are_linked(store) -> None:
    repository, scope = store
    _turn, survivor = _fact(repository, scope, "survivor", "conv-1", 0)
    extra = repository.add_observation(
        Observation(scope=scope, content="the duplicate's turn", source={"session_id": "conv-2", "turn": 5})
    )
    repository.backfill_memory_sources(apply=True)
    assert repository.memory_sources_complete()

    repository.add_memory_sources(scope, survivor.id, [extra.id])

    assert survivor.id in {item.id for item in repository.memories_for_turns(scope, [extra.id])}
    with repository.engine.connect() as connection:
        sessions = connection.execute(
            text("SELECT source_session FROM memory_sources WHERE memory_id = :memory AND observation_id = :turn"),
            {"memory": survivor.id, "turn": extra.id},
        ).scalars().all()
    assert sessions == ["conv-2"]


def test_the_backfill_commits_in_chunks_and_certifies_alone_and_last(store, monkeypatch: pytest.MonkeyPatch) -> None:
    import severian.infrastructure.postgresql as postgresql_module
    import severian.infrastructure.sqlite as sqlite_module

    repository, scope = store
    monkeypatch.setattr(sqlite_module, "_BACKFILL_CHUNK", 2)
    monkeypatch.setattr(postgresql_module, "_BACKFILL_CHUNK", 2)
    for number in range(5):
        _fact(repository, scope, f"fact {number}", "conv", number)
    repository.clear_memory_sources()

    events: list[str] = []

    def statement(conn, cursor, sql: str, parameters, context, many) -> None:  # type: ignore[no-untyped-def]
        if "INTO memory_sources_state" in sql:
            events.append("marker")
        elif "INTO memory_sources" in sql:
            events.append("link")

    event.listen(repository.engine, "before_cursor_execute", statement)
    event.listen(repository.engine, "commit", lambda connection: events.append("commit"))
    try:
        counts = repository.backfill_memory_sources(apply=True)
    finally:
        event.remove(repository.engine, "before_cursor_execute", statement)

    assert counts["written"] >= 5
    transactions: list[list[str]] = [[]]
    for item in events:
        if item == "commit":
            transactions.append([])
        else:
            transactions[-1].append(item)
    transactions = [found for found in transactions if found]
    with_links = [found for found in transactions if "link" in found]
    assert len(with_links) >= 3, f"links were written in {len(with_links)} transaction(s), not in chunks of 2"
    assert transactions[-1] == ["marker"], "the certificate must land alone, after the last chunk"
    assert repository.memory_sources_complete()


def test_initialize_drops_the_full_replaced_by_index_of_unreleased_builds(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    repository = SQLiteRepository(path)
    repository.initialize()
    repository.close()
    with sqlite3.connect(path) as raw:
        raw.execute("CREATE INDEX ix_records_replaced_by ON records (json_extract(payload, '$.replaced_by_id'))")
    again = SQLiteRepository(path)
    again.initialize()
    again.close()
    with sqlite3.connect(path) as raw:
        names = {row[0] for row in raw.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
    assert "ix_records_replaced_by" not in names and "ix_records_replaced_by_set" in names
