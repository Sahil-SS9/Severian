"""R-7: the turn→memory index — links written with the memory, indexed reads, dry run, backfill, rollback.

The neighbour fill reads a shown item's conversation to find the turns either side of it. It did that by
scanning every observation's payload for its session, then every memory's payload for its source turns.
This is the additive index those two reads become: one row per (memory, source turn), carrying that
turn's conversation, written in the memory's own transaction.
"""

from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

import pytest

from severian.domain.models import Collection, Memory, Observation, Scope
from severian.infrastructure.sqlite import SQLiteRepository

PG_DSN = os.environ.get("SEVERIAN_PG_DSN", "")


def _scope(tenant: str = "t1", collection: str = "c1") -> Scope:
    return Scope(
        tenant_id=tenant, profile_id="p1", collection_id=collection, agent_id="a1", session_id="s1"
    )


def _store(tmp_path: Path) -> SQLiteRepository:
    repository = SQLiteRepository(tmp_path / "severian.db")
    repository.initialize()
    repository.create_collection(Collection(id="c1", tenant_id="t1", name="Primary"))
    return repository


def _turn(repository, scope: Scope, number: int, *, session: str = "conv-1") -> Observation:
    return repository.add_observation(
        Observation(scope=scope, content=f"turn {number}", source={"session_id": session, "turn": number})
    )


def _memory(scope: Scope, source_ids: list[str], content: str = "a fact about the garden") -> Memory:
    return Memory(
        scope=scope,
        kind="fact",
        content=content,
        source_observation_ids=source_ids,
        model_id="local/test-model",
        prompt_version="prompt-v1",
        confidence=0.9,
    )


def test_the_links_are_written_with_the_memory(tmp_path: Path) -> None:
    """One transaction: a stored memory always has its links, and its conversation is on them."""
    repository = _store(tmp_path)
    scope = _scope()
    turns = [_turn(repository, scope, number) for number in range(3)]
    memory = repository.add_memory(_memory(scope, [turns[0].id, turns[1].id]))
    try:
        assert repository.turn_sessions(scope, [turns[0].id, turns[1].id, turns[2].id]) == {
            turns[0].id: "conv-1",
            turns[1].id: "conv-1",
        }
        assert repository.memories_for_turns(scope, [turns[0].id]) == [memory]
    finally:
        repository.close()


def test_a_failed_memory_leaves_no_links(tmp_path: Path) -> None:
    """The links live or die with the memory: nothing is written for a memory that is refused."""
    repository = _store(tmp_path)
    scope = _scope()
    turn = _turn(repository, scope, 0)
    bad = _memory(scope, ["not-an-observation"])
    with pytest.raises(Exception):  # noqa: B017 - the repository's own refusal is the point
        repository.add_memory(bad)
    try:
        assert repository.turn_sessions(scope, ["not-an-observation"]) == {}
        assert repository.memories_for_turns(scope, [turn.id]) == []
    finally:
        repository.close()


def test_the_turns_come_back_in_conversation_order(tmp_path: Path) -> None:
    """The fill's ordering rule: turn number, then save time, then id."""
    repository = _store(tmp_path)
    scope = _scope()
    turns = [_turn(repository, scope, number) for number in (2, 0, 1)]
    for turn in turns:
        repository.add_memory(_memory(scope, [turn.id], content=f"fact for {turn.id}"))
    try:
        ordered = [observation_id for observation_id, _session in repository.session_turns(scope, ["conv-1"])]
        assert ordered == [turns[1].id, turns[2].id, turns[0].id]
    finally:
        repository.close()


def test_the_dry_run_writes_nothing_and_the_backfill_is_idempotent_and_reversible(tmp_path: Path) -> None:
    """Dry run, apply, apply again, rollback, apply again — the sequence the review asked for."""
    repository = _store(tmp_path)
    scope = _scope()
    turns = [_turn(repository, scope, number) for number in range(2)]
    repository.add_memory(_memory(scope, [turns[0].id, turns[1].id]))
    try:
        assert repository.clear_memory_sources() == 2  # start from the pre-R-7 state
        assert repository.memories_for_turns(scope, [turns[0].id]) == []

        dry = repository.backfill_memory_sources()
        assert dry["missing"] == 2 and dry["written"] == 0
        assert repository.memories_for_turns(scope, [turns[0].id]) == [], "a dry run wrote links"

        applied = repository.backfill_memory_sources(apply=True)
        assert applied["written"] == 1
        assert len(repository.memories_for_turns(scope, [turns[0].id])) == 1

        again = repository.backfill_memory_sources(apply=True)
        assert again["missing"] == 0 and again["written"] == 0, "the backfill is not idempotent"

        assert repository.clear_memory_sources() == 2
        assert repository.memories_for_turns(scope, [turns[0].id]) == []
        assert repository.backfill_memory_sources(apply=True)["written"] == 1
    finally:
        repository.close()


def test_the_turn_lookup_uses_the_index(tmp_path: Path) -> None:
    """No full scan of the records table: the plan is a search on the index, not a scan."""
    repository = _store(tmp_path)
    scope = _scope()
    turns = [_turn(repository, scope, number) for number in range(5)]
    repository.add_memory(_memory(scope, [turn.id for turn in turns]))
    try:
        # the same predicates the two reads use: all five scope columns, then the indexed key
        scope_sql = (
            "ms.tenant_id = 't1' AND ms.profile_id = 'p1' AND ms.collection_id = 'c1' "
            "AND ms.agent_id = 'a1' AND ms.session_id = 's1'"
        )
        with repository.engine.connect() as connection:
            plan = connection.exec_driver_sql(
                "EXPLAIN QUERY PLAN SELECT DISTINCT ms.observation_id "
                "FROM memory_sources ms JOIN records r ON r.id = ms.observation_id "
                f"WHERE {scope_sql} AND ms.source_session = 'conv-1' ORDER BY ms.observation_id"
            ).all()
            memories_plan = connection.exec_driver_sql(
                "EXPLAIN QUERY PLAN SELECT r.payload FROM memory_sources ms JOIN records r ON r.id = ms.memory_id "
                f"WHERE {scope_sql} AND ms.observation_id = '{turns[0].id}'"
            ).all()
        rendered = " | ".join(str(row) for row in plan)
        # either index on the table serves the scope prefix; what matters is that it is a search, not a scan
        assert "USING INDEX ix_memory_sources" in rendered, rendered
        assert "SCAN ms" not in rendered, rendered
        memories_rendered = " | ".join(str(row) for row in memories_plan)
        assert "USING INDEX ix_memory_sources" in memories_rendered, memories_rendered
        assert "SCAN ms" not in memories_rendered, memories_rendered
    finally:
        repository.close()


@pytest.mark.skipif(not PG_DSN, reason="SEVERIAN_PG_DSN not set; skipping the live PostgreSQL index test")
def test_the_postgres_turn_lookup_uses_the_index() -> None:
    """EXPLAIN on PostgreSQL: an index scan on the turn index, not a sequential scan of memory_sources."""
    from sqlalchemy import text as sa_text

    from severian.infrastructure.postgresql import PostgreSQLBackend

    suffix = uuid4().hex[:8]
    tenant = f"t-r7p-{suffix}"
    collection = f"c-r7p-{suffix}"
    repository = PostgreSQLBackend(dsn=PG_DSN)
    repository.initialize()
    repository.create_collection(Collection(id=collection, tenant_id=tenant, name=collection))
    scope = _scope(tenant, collection)
    turns = [_turn(repository, scope, number) for number in range(3)]
    repository.add_memory(_memory(scope, [turn.id for turn in turns]))
    try:
        # On a table this small the planner rightly prefers a sequential scan, so the question the test
        # asks is "can the index serve this query at all": with sequential scans disabled, it must.
        with repository.engine.connect() as connection:
            connection.execute(sa_text("SET LOCAL enable_seqscan = off"))
            plan = "\n".join(
                str(row[0])
                for row in connection.execute(
                    sa_text(
                        "EXPLAIN SELECT DISTINCT ms.observation_id FROM memory_sources ms "
                        "JOIN records r ON r.id = ms.observation_id "
                        "WHERE ms.tenant_id = :tenant AND ms.source_session = 'conv-1'"
                    ),
                    {"tenant": tenant},
                ).all()
            )
        assert "memory_sources" in plan, plan
        assert "Index" in plan, plan
        assert "Seq Scan on memory_sources" not in plan, plan
    finally:
        repository.clear_memory_sources()
        repository.close()
