"""R-21a, re-scoped: a recall asks the index for no excerpt, and nothing it returns changes.

Nothing in the product reads ``FTSHit.snippet``: it is built in ``fts.py`` and read by tests only. On a
long message the excerpt is most of the words stage (Kensei's K-8 and this lane's probe), so the index
gains a keyword that skips it, default keeping today's behaviour, and the retrieval pipeline — which
never reads it — asks for the cheap form. Ids, scores, order and the assembled prefetch text are
unchanged; a direct caller of the index still gets the excerpt.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
WORDS = "alpha beta gamma delta epsilon zeta eta theta"


def memory(content: str, *, observation: str) -> Memory:
    return Memory(
        scope=SCOPE,
        kind="fact",
        content=content,
        source_observation_ids=[observation],
        model_id="local/test-model",
        prompt_version="prompt-v1",
        confidence=0.9,
    )


class _StatementRecorder:
    """Proxy connection: records every SQL string the index is asked to run."""

    def __init__(self, connection: Any) -> None:
        self._connection = connection
        self.statements: list[str] = []

    def execute(self, sql: str, parameters: Any = ()) -> Any:
        self.statements.append(sql)
        return self._connection.execute(sql, parameters)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)


def _store(tmp_path: Path):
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
    for number in range(30):
        turn = repository.add_observation(Observation(scope=SCOPE, content=f"turn {number}"))
        record = memory(f"memory {number} {WORDS}", observation=turn.id)
        repository.add_memory(record)
        fts.upsert(record)
        vector.upsert(record)
    return service, fts, repository, vector


def test_a_recall_asks_the_index_for_no_excerpt(tmp_path: Path) -> None:
    """The recall path issues no ``snippet(`` to the index at all."""
    service, fts, repository, vector = _store(tmp_path)
    recorder = _StatementRecorder(fts.connection)
    fts.connection = recorder  # type: ignore[assignment]
    hits = service.search(SCOPE, query="alpha beta", limit=5)
    assert hits, "the fixture must return hits, or the recording proves nothing"
    assert recorder.statements, "the recall must have run a lexical statement"
    offenders = [sql for sql in recorder.statements if "snippet(" in sql]
    assert not offenders, f"the recall still builds the excerpt: {offenders[0][:120]}"
    fts.close()
    vector.close()
    repository.close()


def test_a_direct_caller_still_gets_the_excerpt(tmp_path: Path) -> None:
    """The default is unchanged: a caller of the index gets a real excerpt."""
    _, fts, repository, vector = _store(tmp_path)
    hits = fts.search(SCOPE, "alpha beta", limit=5)
    assert hits
    assert all(hit.snippet for hit in hits), "the default must still build the excerpt"
    assert any("[" in hit.snippet for hit in hits), "the excerpt must still bracket the match"
    fts.close()
    vector.close()
    repository.close()


def test_skipping_the_excerpt_changes_nothing_else(tmp_path: Path) -> None:
    """Same ids, same order, same scores; only the excerpt is absent."""
    _, fts, repository, vector = _store(tmp_path)
    with_excerpt = fts.search(SCOPE, "alpha beta gamma", limit=10)
    without = fts.search(SCOPE, "alpha beta gamma", limit=10, excerpts=False)
    assert [(hit.memory_id, hit.score) for hit in with_excerpt] == [(hit.memory_id, hit.score) for hit in without]
    assert all(hit.snippet == "" for hit in without), "no excerpt was asked for, so none must be built"
    fts.close()
    vector.close()
    repository.close()
