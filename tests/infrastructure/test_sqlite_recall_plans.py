"""SQLite picks the right index for the bounded recall reads (R-18 follow-up).

Without `ANALYZE` statistics SQLite treats every single-column equality index as equally good. Given
`record_type = 'memory' AND id IN (...)` it chose the `record_type` index and walked every memory in the store
(about 100 ms a recall on the live copy) instead of looking the ids up by primary key (about 1 ms). The same
happened to the history view's `replaced_by_id` lookup, which has its own expression index (about 260 ms).
These tests read the plan SQLite chooses for the exact statement each method sends, on a store with no statistics.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from sqlalchemy import event

from severian.domain.models import Collection, Memory, Observation, Scope
from severian.infrastructure.sqlite import SQLiteRepository

SCOPE = Scope(tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1", session_id="s1")
OTHER = Scope(tenant_id="t1", profile_id="p2", collection_id="c1", agent_id="a2", session_id="s1")


def _store(tmp_path: Path) -> SQLiteRepository:
    repository = SQLiteRepository(tmp_path / "severian.db")
    repository.initialize()
    repository.create_collection(Collection(id="c1", tenant_id="t1", name="Primary"))
    return repository


def _memory(repository: SQLiteRepository, scope: Scope, text: str, **extra: Any) -> Memory:
    turn = repository.add_observation(Observation(scope=scope, content=f"turn {text}", source={"session_id": "c"}))
    return repository.add_memory(
        Memory(scope=scope, kind="fact", content=text, source_observation_ids=[turn.id],
               model_id="local/test", prompt_version="v1", confidence=0.9, **extra)
    )


def _plan_of_last_statement(repository: SQLiteRepository, call: Any) -> tuple[Any, str]:
    captured: list[tuple[str, Any]] = []

    def capture(conn: Any, cursor: Any, statement: str, parameters: Any, context: Any, many: bool) -> None:
        captured.append((statement, parameters))

    event.listen(repository.engine, "before_cursor_execute", capture)
    try:
        result = call()
    finally:
        event.remove(repository.engine, "before_cursor_execute", capture)
    statement, parameters = captured[-1]
    with sqlite3.connect(repository.path) as raw:
        plan = " | ".join(row[-1] for row in raw.execute("EXPLAIN QUERY PLAN " + statement, parameters))
    return result, plan


def test_get_memories_looks_ids_up_by_primary_key(tmp_path: Path) -> None:
    repository = _store(tmp_path)
    mine = [_memory(repository, SCOPE, f"fact {n}") for n in range(5)]
    theirs = _memory(repository, OTHER, "someone else's fact")
    found, plan = _plan_of_last_statement(
        repository, lambda: repository.get_memories(SCOPE, [mine[0].id, mine[3].id, theirs.id, "missing"])
    )
    assert "ix_records_record_type" not in plan, plan
    assert "sqlite_autoindex_records_1" in plan or "PRIMARY KEY" in plan, plan
    assert {memory.id for memory in found} == {mine[0].id, mine[3].id}  # scope still enforced


def test_the_replaced_by_lookup_uses_its_own_index(tmp_path: Path) -> None:
    repository = _store(tmp_path)
    new = _memory(repository, SCOPE, "the current fact")
    old = _memory(repository, SCOPE, "the old fact", replaced_by_id=new.id)
    _memory(repository, OTHER, "elsewhere", replaced_by_id=new.id)
    found, plan = _plan_of_last_statement(repository, lambda: repository.list_memories_replaced_by(SCOPE, [new.id]))
    assert "ix_records_replaced_by_set" in plan, plan
    assert [memory.id for memory in found] == [old.id]  # scope still enforced


def test_both_reads_keep_their_index_after_analyze(tmp_path: Path) -> None:
    """ANALYZE statistics must not turn either read back into a scan (a full index of NULLs did)."""
    repository = _store(tmp_path)
    new = _memory(repository, SCOPE, "the current fact")
    _memory(repository, SCOPE, "the old fact", replaced_by_id=new.id)
    for n in range(60):
        _memory(repository, SCOPE, f"an unrelated fact {n}")
    with sqlite3.connect(repository.path) as raw:
        raw.execute("ANALYZE")
    _, by_id = _plan_of_last_statement(repository, lambda: repository.get_memories(SCOPE, [new.id]))
    _, replaced = _plan_of_last_statement(repository, lambda: repository.list_memories_replaced_by(SCOPE, [new.id]))
    assert "sqlite_autoindex_records_1" in by_id or "PRIMARY KEY" in by_id, by_id
    assert "ix_records_replaced_by_set" in replaced, replaced
