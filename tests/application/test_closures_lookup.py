"""R-22: closures by lookup, not by reading the whole scope.

On a question about the past the search switches to the history view and ``_apply_closures`` wants
the memories a hit replaced. Today it lists EVERY memory in the scope to find the few that name one of
the hits: on the default profile that is about 81,000 records decoded per affected recall, 3 to 5
seconds, regardless of the message's length.

The fix is a repository lookup of the memories whose ``replaced_by_id`` is one of the hits, in the
port, both backends and the test fake together. The output must be identical: the same predecessors,
in the same order, with the same labels.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest

from severian.application.derivation import DerivationService
from severian.application.ingestion import IngestionService
from severian.application.projections import ProjectionCoordinator
from severian.application.retrieval import ContextAssembler, RetrievalService
from severian.application.service import BuildMemoryService
from severian.domain.models import Collection, Memory, Observation, Scope
from severian.infrastructure.fts import FTS5Index
from severian.infrastructure.sqlite import SQLiteRepository
from severian.infrastructure.vector import HashEmbedding, LocalVectorIndex

SCOPE = Scope(
    tenant_id="t1",
    profile_id="p1",
    collection_id="c1",
    agent_id="a1",
    session_id="s1",
)
NOW = datetime(2024, 6, 1, 12, 0, tzinfo=UTC)


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A store with 40 memories, three of which a newer fact closed."""
    monkeypatch.setenv("SEVERIAN_TRUTH_RESOLUTION", "1")
    repository = SQLiteRepository(tmp_path / "severian.db")
    repository.initialize()
    repository.create_collection(Collection(id="c1", tenant_id="t1", name="Primary"))
    fts = FTS5Index(tmp_path / "fts.db")
    vector = LocalVectorIndex(tmp_path / "vectors.db", HashEmbedding(dimension=32))
    service = BuildMemoryService(
        repository=repository,
        ingestion=IngestionService(repository),
        retrieval=RetrievalService(repository, fts, vector),
        projection=ProjectionCoordinator(repository, fts, vector),
        derivation=DerivationService(repository),
        context=ContextAssembler(),
    )
    yield {"service": service, "repository": repository, "fts": fts, "vector": vector}
    fts.close()
    vector.close()
    repository.close()


def _memory(content: str, *, observation: str, created: datetime, scope: Scope | None = None) -> Memory:
    return Memory(
        scope=SCOPE if scope is None else scope,
        kind="fact",
        content=content,
        source_observation_ids=[observation],
        model_id="local/test-model",
        prompt_version="prompt-v1",
        confidence=0.9,
        created_at=created,
    )


def _observation(content: str, *, name: str) -> Observation:
    return Observation(scope=SCOPE, content=content, source={"platform": "cli", "turn": name})


def _seed(store, *, others: int = 37) -> dict[str, str]:
    """Three closed facts (each replaced by a newer one) plus ``others`` unrelated memories."""
    repository = store["repository"]
    ids: dict[str, str] = {}
    for number in range(3):
        old_turn = repository.add_observation(_observation(f"turn old{number}", name=f"old{number}"))
        old = _memory(
            f"the project codename was oldname{number} and it was green",
            observation=old_turn.id,
            created=NOW - timedelta(days=30),
        )
        repository.add_memory(old)
        new_turn = repository.add_observation(_observation(f"turn new{number}", name=f"new{number}"))
        new = _memory(
            f"the project codename is newname{number} and it is now blue",
            observation=new_turn.id,
            created=NOW - timedelta(days=2),
        )
        repository.add_memory(new)
        assert repository.close_memory(SCOPE, old.id, valid_until=NOW - timedelta(days=2), replaced_by_id=new.id)
        store["fts"].upsert(old)
        store["fts"].upsert(new)
        store["vector"].upsert(new)
        ids[f"old{number}"] = old.id
        ids[f"new{number}"] = new.id
    for number in range(others):
        filler_turn = repository.add_observation(_observation(f"filler turn {number}", name=f"fill{number}"))
        filler = _memory(
            f"unrelated note {number} about the office plants and the coffee machine",
            observation=filler_turn.id,
            created=NOW - timedelta(days=10),
        )
        repository.add_memory(filler)
        store["fts"].upsert(filler)
        ids[f"fill{number}"] = filler.id
    return ids


def test_a_history_search_does_not_read_the_whole_scope(store, monkeypatch: pytest.MonkeyPatch) -> None:
    """The fix: the closure read asks the repository for the predecessors, it does not list the scope."""
    _seed(store)
    repository = store["repository"]
    calls = {"list_memories": 0}
    original = repository.list_memories

    def counting(scope):  # noqa: ANN001, ANN202
        calls["list_memories"] += 1
        return original(scope)

    repository.list_memories = counting
    store["service"].search(SCOPE, query="what was the project codename", view="history")
    assert calls["list_memories"] == 0, "the history view still lists every memory in the scope"


def test_a_history_search_decodes_a_bounded_number_of_records(store) -> None:
    """40 memories in the scope: the closure read decodes a handful, not all 40."""
    _seed(store, others=37)
    decodes = {"count": 0}
    original = Memory.model_validate

    def counting(*args, **kwargs):  # noqa: ANN001, ANN202
        decodes["count"] += 1
        return original(*args, **kwargs)

    Memory.model_validate = staticmethod(counting)  # type: ignore[method-assign]
    try:
        hits = store["service"].search(SCOPE, query="what was the project codename", view="history")
    finally:
        Memory.model_validate = original  # type: ignore[method-assign]
    assert hits, "the fixture must return hits, or the counts below prove nothing"
    assert decodes["count"] < 25, f"decoded {decodes['count']} records for a scope of 40 memories"


PG_DSN = os.environ.get("SEVERIAN_PG_DSN", "")


@pytest.mark.skipif(not PG_DSN, reason="SEVERIAN_PG_DSN not set; skipping the live PostgreSQL lookup test")
def test_the_lookup_returns_the_predecessors_on_postgresql() -> None:
    """The new port method on the PostgreSQL backend: only the rows that name one of the hits."""
    from severian.infrastructure.postgresql import PostgreSQLBackend

    # The PostgreSQL lane shares one database across the suite, so every id here is its own.
    suffix = uuid4().hex[:10]
    collection_id = f"c-r22-{suffix}"
    scope = Scope(
        tenant_id=f"t-r22-{suffix}", profile_id="p1", collection_id=collection_id, agent_id="a1", session_id="s1"
    )
    backend = PostgreSQLBackend(dsn=PG_DSN)
    backend.initialize()
    backend.create_collection(Collection(id=collection_id, tenant_id=scope.tenant_id, name="R22"))
    try:
        old_turn = backend.add_observation(Observation(scope=scope, content="turn old", source={"platform": "cli"}))
        old = backend.add_memory(
            _memory("the codename was oldname", observation=old_turn.id, created=NOW - timedelta(days=30), scope=scope)
        )
        new_turn = backend.add_observation(Observation(scope=scope, content="turn new", source={"platform": "cli"}))
        new = backend.add_memory(
            _memory("the codename is newname", observation=new_turn.id, created=NOW - timedelta(days=2), scope=scope)
        )
        assert backend.close_memory(scope, old.id, valid_until=NOW - timedelta(days=2), replaced_by_id=new.id)
        found = backend.list_memories_replaced_by(scope, [new.id, "no-such-id"])
        assert [memory.id for memory in found] == [old.id]
        assert found[0].replaced_by_id == new.id
        assert backend.list_memories_replaced_by(scope, []) == []
    finally:
        backend.close()


def test_the_history_view_still_labels_the_predecessors(store) -> None:
    """Identical output: a replaced fact is labelled historical and carries the content that replaced it."""
    _seed(store)
    hits = store["service"].search(SCOPE, query="the project codename was oldname0", view="history")
    assert hits, "the fixture must find the replaced fact"
    historical = [hit for hit in hits if hit.truth_state == "historical"]
    assert historical, "a closed memory must still be labelled historical in the history view"
    labelled = [hit for hit in hits if hit.previous]
    assert labelled, "the memory that replaced it must still carry the earlier content"
    assert any("oldname0" in text for hit in labelled for text in hit.previous)
