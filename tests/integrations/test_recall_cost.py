"""R-8: one embedding per recall, one candidate read, and a bootstrap search that costs nothing."""
from __future__ import annotations

from pathlib import Path
from typing import Any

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
    session_id="shared",
)
WORDS = "alpha beta gamma delta epsilon zeta eta theta"


class CountingEmbedding(HashEmbedding):
    """HashEmbedding that counts the query-side encodes."""

    def __init__(self, dimension: int = 32) -> None:
        super().__init__(dimension=dimension)
        self.query_encodes = 0

    def encode_query(self, text: str) -> list[float]:
        self.query_encodes += 1
        return self.encode(text)


class Recorder:
    """Proxy connection that keeps the SQL strings it is asked to run."""

    def __init__(self, connection: Any) -> None:
        self._connection = connection
        self.statements: list[str] = []

    def execute(self, sql: str, parameters: Any = ()) -> Any:
        self.statements.append(sql)
        return self._connection.execute(sql, parameters)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)


def _memory(content: str, observation: str, scope: Scope = SCOPE) -> Memory:
    return Memory(
        scope=scope,
        kind="fact",
        content=content,
        source_observation_ids=[observation],
        model_id="local/test-model",
        prompt_version="prompt-v1",
        confidence=0.9,
    )


def _seed(repository, fts, vector, scope: Scope, rows: int = 20) -> None:
    for number in range(rows):
        turn = repository.add_observation(Observation(scope=scope, content=f"turn {scope.collection_id} {number}"))
        record = _memory(f"memory {number} {WORDS}", turn.id, scope)
        repository.add_memory(record)
        fts.upsert(record)
        vector.upsert(record)


def _provider(tmp_path: Path, *, bootstrap_rows: int = 0):
    from severian.integrations.hermes import SeverianMemoryProvider

    embedding = CountingEmbedding()
    repository = SQLiteRepository(tmp_path / "severian.db")
    repository.initialize()
    repository.create_collection(Collection(id="c1", tenant_id="t1", name="Primary"))
    fts = FTS5Index(tmp_path / "fts.db")
    vector = LocalVectorIndex(tmp_path / "vectors.db", embedding)
    service = BuildMemoryService(
        repository=repository,
        ingestion=IngestionService(repository),
        retrieval=RetrievalService(repository, fts, vector),
        projection=ProjectionCoordinator(repository, fts, vector),
        derivation=DerivationService(repository),
        context=ContextAssembler(),
    )
    _seed(repository, fts, vector, SCOPE)
    if bootstrap_rows:
        repository.create_collection(Collection(id="bootstrap", tenant_id="t1", name="Bootstrap"))
        boot = Scope(
            tenant_id="t1", profile_id="p1", collection_id="bootstrap", agent_id="a1", session_id="shared"
        )
        _seed(repository, fts, vector, boot, rows=bootstrap_rows)
    provider = SeverianMemoryProvider(service=service)
    provider.initialize("shared", tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1")
    return provider, embedding, repository, fts, vector


def test_one_prefetch_embeds_the_query_once(tmp_path: Path) -> None:
    """Both scopes ask the same question: it is encoded once (R-8)."""
    provider, embedding, repository, fts, vector = _provider(tmp_path)
    provider.prefetch("alpha beta gamma", session_id="shared")
    assert embedding.query_encodes == 1, f"the recall embedded the query {embedding.query_encodes} times"
    provider.shutdown()
    fts.close()
    vector.close()
    repository.close()


def test_one_prefetch_reads_each_index_once_without_bootstrap_rows(tmp_path: Path) -> None:
    """A profile with no bootstrap rows reads each index once, not twice (A10)."""
    provider, _embedding, repository, fts, vector = _provider(tmp_path)
    fts_recorder = Recorder(fts.connection)
    vector_recorder = Recorder(vector.connection)
    fts.connection = fts_recorder  # type: ignore[assignment]
    vector.connection = vector_recorder  # type: ignore[assignment]
    text = provider.prefetch("alpha beta gamma", session_id="shared")
    assert text, "the fixture must return context, or the counts prove nothing"
    lexical = [sql for sql in fts_recorder.statements if "MATCH" in sql]
    # the candidate read is the one that pulls the vectors for the scope; the tie-break lookup by id and
    # the cheap existence probe are not candidate reads
    # either backend's candidate read: the Python path's "SELECT memory_id, vector FROM" and the Rust path's
    # "SELECT memory_id, vector, content FROM" (CI's native lane, run 48789412916)
    vector_reads = [
        sql for sql in vector_recorder.statements
        if "SELECT memory_id, vector" in sql and "FROM memory_vectors" in sql
    ]
    assert len(lexical) == 1, f"the lexical index was read {len(lexical)} times"
    assert len(vector_reads) == 1, f"the vector index was read {len(vector_reads)} times"
    provider.shutdown()
    fts.close()
    vector.close()
    repository.close()


def test_the_candidates_are_read_in_one_statement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The ranking loop does not read the store once per candidate (R-8)."""
    provider, _embedding, repository, _fts, _vector = _provider(tmp_path)
    calls = {"get_memory": 0}
    original = repository.get_memory

    def counting(scope, memory_id):  # noqa: ANN001, ANN202
        calls["get_memory"] += 1
        return original(scope, memory_id)

    monkeypatch.setattr(repository, "get_memory", counting)
    hits = provider._service.search(SCOPE, query="alpha beta gamma", limit=10)
    assert hits, "the fixture must return hits, or the count proves nothing"
    assert calls["get_memory"] == 0, f"the ranking loop still read the store one row at a time: {calls['get_memory']}"
    provider.shutdown()
    _fts.close()
    _vector.close()
    repository.close()


def test_a_bootstrap_search_still_runs_when_the_scope_has_rows(tmp_path: Path) -> None:
    """The output is unchanged for a profile that does have bootstrap rows."""
    provider, _embedding, repository, fts, vector = _provider(tmp_path, bootstrap_rows=2)
    text = provider.prefetch("alpha beta gamma", session_id="shared")
    assert "[Profile bootstrap reference" in text, "the bootstrap reference must still be assembled"
    provider.shutdown()
    fts.close()
    vector.close()
    repository.close()
