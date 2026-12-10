"""R-9: per-recall stage timings, and a recall deadline that stops the running search.

Two contracts, both off unless the caller asks for them:

1. **Timings.** With a ``RecallClock`` active, one recall records milliseconds per stage
   (``embed``, ``words``, ``vectors``, ``rerank``, ``neighbours``, ``assemble``) as numbers only.
   With no clock active nothing is recorded and every result is exactly as it was.
2. **A deadline.** ``SEVERIAN_RECALL_DEADLINE_MS`` (unset = no limit) bounds one recall. When it
   passes, the running search statement is stopped (SQLite progress handler; PostgreSQL statement
   timeout) and the recall returns what it has, with a logged reason naming the stage that was
   running.

The gate these tests exist for: a search that would run long returns within the limit and leaves
no statement running.
"""

from __future__ import annotations

import os
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from severian.application.retrieval import (
    RecallClock,
    RetrievalService,
    active_recall,
    recall_clock,
)
from severian.domain.models import Collection, Memory, Scope
from severian.infrastructure.fts import FTS5Index
from severian.infrastructure.sqlite import StatementDeadline
from severian.infrastructure.vector import HashEmbedding, LocalVectorIndex

SCOPE = Scope(
    tenant_id="t1",
    profile_id="p1",
    collection_id="c1",
    agent_id="a1",
    session_id="s1",
)
NOW = datetime(2024, 5, 1, 12, 0, tzinfo=UTC)

WORDS = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta")


def memory(index: int, *, content: str | None = None, replaced_by_id: str | None = None) -> Memory:
    return Memory(
        scope=SCOPE,
        kind="fact",
        content=content if content is not None else f"memory {index} " + " ".join(WORDS),
        source_observation_ids=[f"obs-{index}"],
        model_id="local/test-model",
        prompt_version="prompt-v1",
        confidence=0.9,
        replaced_by_id=replaced_by_id,
    )


def populated_fts(path: Path, rows: int = 400) -> FTS5Index:
    """An FTS index whose every row matches every test word (a long query matches everything)."""
    index = FTS5Index(path)
    for number in range(rows):
        index.upsert(memory(number))
    return index


# -- 1. timings ------------------------------------------------------------------------------------


def test_a_recall_records_milliseconds_per_stage(tmp_path: Path) -> None:
    """One recall under a clock reports milliseconds for the stages it ran, as numbers."""
    index = populated_fts(tmp_path / "fts.db", rows=50)
    clock = RecallClock()
    with recall_clock(clock):
        hits = index.search(SCOPE, "alpha beta", limit=5)
    assert hits, "the fixture must return hits, or the timings below prove nothing"
    record = clock.record()
    stages = record["stages_ms"]
    assert set(stages) == {"words"}, f"only the words stage ran, got {sorted(stages)}"
    assert isinstance(stages["words"], float)
    assert stages["words"] >= 0.0
    assert record["total_ms"] >= stages["words"]
    assert record["deadline_ms"] is None
    assert record["stopped"] is False
    index.close()


def test_no_clock_means_no_recording_and_the_same_results(tmp_path: Path) -> None:
    """Without a clock a recall is unchanged: nothing recorded, identical ids and order."""
    index = populated_fts(tmp_path / "fts.db", rows=50)
    plain = index.search(SCOPE, "alpha beta", limit=5)
    clock = RecallClock()
    with recall_clock(clock):
        timed = index.search(SCOPE, "alpha beta", limit=5)
    assert [hit.memory_id for hit in plain] == [hit.memory_id for hit in timed]
    assert [hit.score for hit in plain] == [hit.score for hit in timed]
    assert [hit.snippet for hit in plain] == [hit.snippet for hit in timed]
    assert active_recall() is None
    index.close()


def test_the_stage_record_holds_no_memory_or_query_text(tmp_path: Path) -> None:
    """The record is numbers only: no memory content, no query text (rule 6)."""
    index = populated_fts(tmp_path / "fts.db", rows=20)
    clock = RecallClock()
    with recall_clock(clock):
        index.search(SCOPE, "alpha beta", limit=5)
    record = clock.record()
    flat = repr(record)
    assert "alpha" not in flat and "memory 1" not in flat
    index.close()


# -- 2. the deadline stops the running statement ---------------------------------------------------


def test_fts_stops_the_running_statement_when_the_deadline_has_passed(tmp_path: Path) -> None:
    """An over-budget search returns at once with nothing, names the stage, and leaves no statement."""
    index = populated_fts(tmp_path / "fts.db", rows=400)
    clock = RecallClock(deadline_ms=0)  # already past: the first tick aborts
    started = time.perf_counter()
    with recall_clock(clock):
        hits = index.search(SCOPE, "alpha beta gamma", limit=20)
    elapsed = time.perf_counter() - started
    assert hits == []
    assert elapsed < 2.0, f"the stopped search must return at once, took {elapsed:.2f}s"
    record = clock.record()
    assert record["stopped"] is True
    assert record["stopped_stage"] == "words"
    assert record["reason"], "the stop must carry a reason"
    # nothing left running: the next statement on the same connection is a normal one
    after = index.search(SCOPE, "alpha", limit=3)
    assert len(after) == 3
    index.close()


def test_the_progress_handler_is_installed_then_cleared(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The handler is installed for the statement and removed after it, on the connection it used.

    LA-K1 moved the bounded statement onto a connection of its own, so the observation point is that
    connection, not the index's shared one: this wraps the factory and records the handler on whatever
    connection it yields.
    """
    from contextlib import contextmanager

    import severian.infrastructure.fts as fts_module

    calls: list[object] = []
    real_factory = fts_module.deadline_connection

    class RecordingConnection:
        def __init__(self, connection: object) -> None:
            self._connection = connection

        def set_progress_handler(self, handler, interval):  # noqa: ANN001, ANN202
            calls.append(handler)
            return self._connection.set_progress_handler(handler, interval)  # type: ignore[attr-defined]

        def __getattr__(self, name: str):  # noqa: ANN202
            return getattr(self._connection, name)

    @contextmanager
    def recording_factory(connection, path, clock):  # noqa: ANN001, ANN202
        with real_factory(connection, path, clock) as inner:
            yield RecordingConnection(inner)

    monkeypatch.setattr(fts_module, "deadline_connection", recording_factory)
    index = populated_fts(tmp_path / "fts.db", rows=50)
    with recall_clock(RecallClock(deadline_ms=60_000)):
        index.search(SCOPE, "alpha", limit=5)
    assert len(calls) == 2, f"expected install then clear, got {calls!r}"
    assert callable(calls[0]), "a handler must be installed while the statement runs"
    assert calls[1] is None, "the handler must be removed afterwards"
    index.close()


def test_a_generous_deadline_leaves_the_results_untouched(tmp_path: Path) -> None:
    """A deadline that does not pass changes nothing: same ids, same order, no stop."""
    index = populated_fts(tmp_path / "fts.db", rows=100)
    plain = index.search(SCOPE, "alpha beta", limit=10)
    clock = RecallClock(deadline_ms=60_000)
    with recall_clock(clock):
        timed = index.search(SCOPE, "alpha beta", limit=10)
    assert [hit.memory_id for hit in plain] == [hit.memory_id for hit in timed]
    assert clock.record()["stopped"] is False
    index.close()


def test_the_guard_does_nothing_without_a_deadline(tmp_path: Path) -> None:
    """No deadline means no progress handler at all: today's behaviour, to the instruction."""
    index = populated_fts(tmp_path / "fts.db", rows=10)
    calls: list[object] = []
    real = index.connection

    class RecordingConnection:
        def set_progress_handler(self, handler, interval):  # noqa: ANN001, ANN202
            calls.append(handler)
            return real.set_progress_handler(handler, interval)

        def __getattr__(self, name):  # noqa: ANN001, ANN202
            return getattr(real, name)

    index.connection = RecordingConnection()  # type: ignore[assignment]
    assert StatementDeadline(real, None).armed is False
    with recall_clock(RecallClock()):
        index.search(SCOPE, "alpha", limit=5)
    assert calls == [], "an unset deadline must not install a progress handler"
    index.close()


# -- 3. a whole recall over budget returns what it has --------------------------------------------


def test_a_recall_over_budget_returns_what_it_has(tmp_path: Path) -> None:
    """A recall whose vector stage overruns the deadline returns quickly and names that stage."""
    repository = _repository(tmp_path)
    fts = populated_fts(tmp_path / "fts.db", rows=30)
    vector = _SlowVector(tmp_path / "vectors.db")
    service = _service(repository, fts, vector)
    clock = RecallClock(deadline_ms=50)
    started = time.perf_counter()
    with recall_clock(clock):
        hits = service.search(SCOPE, query="alpha beta", limit=5)
    elapsed = time.perf_counter() - started
    assert elapsed < 2.0, f"the recall must return inside the limit, took {elapsed:.2f}s"
    assert hits == []
    record = clock.record()
    assert record["stopped"] is True
    assert record["stopped_stage"] in {"embed", "vectors"}
    assert "vectors" in record["stages_ms"]
    repository.close()
    fts.close()
    vector.close()


class _SlowVector:
    """A vector index whose embedding takes far longer than the deadline allows."""

    def __init__(self, path: Path) -> None:
        self._inner = LocalVectorIndex(path, HashEmbedding(dimension=32))
        self.delay_s = 0.35

    def search(self, scope: Scope, query: str, *, limit: int = 20, clock=None):  # noqa: ANN001, ANN202
        time.sleep(self.delay_s)
        return self._inner.search(scope, query, limit=limit)

    def close(self) -> None:
        self._inner.close()


def _repository(tmp_path: Path):
    from severian.infrastructure.sqlite import SQLiteRepository

    repository = SQLiteRepository(tmp_path / "severian.db")
    repository.initialize()
    repository.create_collection(Collection(id="c1", tenant_id="t1", name="Primary"))
    return repository


def _service(repository, fts, vector):  # noqa: ANN001, ANN202
    from severian.application.derivation import DerivationService
    from severian.application.ingestion import IngestionService
    from severian.application.projections import ProjectionCoordinator
    from severian.application.retrieval import ContextAssembler
    from severian.application.service import BuildMemoryService

    return BuildMemoryService(
        repository=repository,
        ingestion=IngestionService(repository),
        retrieval=RetrievalService(repository, fts, vector),
        projection=ProjectionCoordinator(repository, fts, vector),
        derivation=DerivationService(repository),
        context=ContextAssembler(),
    )


# -- 4. the switch that turns the deadline on ------------------------------------------------------


def test_the_deadline_comes_from_the_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """SEVERIAN_RECALL_DEADLINE_MS sets the deadline; unset, zero and nonsense mean no limit."""
    monkeypatch.delenv("SEVERIAN_RECALL_DEADLINE_MS", raising=False)
    assert RecallClock.from_env().deadline_ms is None
    monkeypatch.setenv("SEVERIAN_RECALL_DEADLINE_MS", "250")
    assert RecallClock.from_env().deadline_ms == 250
    # LA-K4: zero and negatives are "no limit", like a malformed value — never an empty recall.
    for value in ("0", "-1", "-500", "0.4", "soon", " "):
        monkeypatch.setenv("SEVERIAN_RECALL_DEADLINE_MS", value)
        assert RecallClock.from_env().deadline_ms is None, value


PG_DSN = os.environ.get("SEVERIAN_PG_DSN", "")


@pytest.mark.skipif(not PG_DSN, reason="SEVERIAN_PG_DSN not set; skipping live PostgreSQL deadline test")
def test_postgres_cancels_a_statement_that_outruns_the_deadline() -> None:
    """On PostgreSQL the deadline reaches the server: the statement is cancelled, not left running."""
    from sqlalchemy import text

    from severian.infrastructure.postgresql import PostgreSQLBackend

    backend = PostgreSQLBackend(dsn=PG_DSN)
    backend.initialize()
    clock = RecallClock(deadline_ms=150)
    with recall_clock(clock):
        started = time.perf_counter()
        with pytest.raises(Exception) as excinfo:  # noqa: PT011 - the driver's cancel error
            with backend.engine.connect() as connection:
                connection.execute(text("SELECT pg_sleep(5)"))
        elapsed = time.perf_counter() - started
    assert elapsed < 3.0, f"the statement must be cancelled by the deadline, took {elapsed:.2f}s"
    assert "timeout" in str(excinfo.value).lower() or "cancel" in str(excinfo.value).lower()
    # the cancelled statement is not left running on the server (its own query, not anyone else's)
    with backend.engine.connect() as connection:
        active = connection.execute(
            text(
                "SELECT count(*) FROM pg_stat_activity "
                "WHERE datname = current_database() AND state = 'active' "
                "AND query LIKE '%pg_sleep(5)%' AND pid <> pg_backend_pid()"
            )
        ).scalar()
    assert active == 0, f"{active} cancelled statement(s) still running after the deadline"
    backend.close()


@pytest.mark.skipif(not PG_DSN, reason="SEVERIAN_PG_DSN not set; skipping live PostgreSQL deadline test")
def test_postgres_is_untouched_without_a_deadline() -> None:
    """No deadline: no statement timeout is set, so a long statement runs to completion."""
    from sqlalchemy import text

    from severian.infrastructure.postgresql import PostgreSQLBackend

    backend = PostgreSQLBackend(dsn=PG_DSN)
    backend.initialize()
    with backend.engine.connect() as connection:
        connection.execute(text("SELECT pg_sleep(0.05)"))
        remaining = connection.execute(text("SHOW statement_timeout")).scalar()
    assert remaining in {"0", "0ms"}, f"a timeout was set with no deadline: {remaining!r}"
    backend.close()


@pytest.mark.skipif(not PG_DSN, reason="SEVERIAN_PG_DSN not set; skipping the live PostgreSQL stop test")
def test_postgres_returns_what_it_has_instead_of_raising() -> None:
    """A cancelled statement is the recall's stop, not an error handed to the caller (LA-K2).

    The server cancels a statement whose ``statement_timeout`` fired. That is the recall stopping, so the
    vector index returns what it has and the clock records why; only a caller that drives the engine
    itself sees the driver's error.
    """
    from uuid import uuid4

    from severian.infrastructure.pgvector_index import PGVectorIndex

    suffix = uuid4().hex[:8]
    scope = Scope(
        tenant_id=f"t-k2-{suffix}",
        profile_id="p1",
        collection_id=f"c-k2-{suffix}",
        agent_id="a1",
        session_id="shared",
    )
    index = PGVectorIndex(dsn=PG_DSN, embedding=HashEmbedding(), table_name=f"la_k2_{suffix}")
    index.initialize()
    try:
        for number in range(2000):
            index.upsert(
                Memory(
                    scope=scope,
                    kind="fact",
                    content=f"memory {number} alpha beta gamma delta {number % 97}",
                    source_observation_ids=[f"o-{suffix}-{number}"],
                    model_id="local/test-model",
                    prompt_version="prompt-v1",
                    confidence=0.9,
                )
            )
        assert index.search(scope, "alpha gamma", limit=20), "the fixture must return hits with no deadline"
        outcomes = []
        for _ in range(5):
            clock = RecallClock(deadline_ms=1)
            time.sleep(0.01)  # the deadline is spent before the statement starts
            with recall_clock(clock):
                hits = index.search(scope, "alpha gamma", limit=20)
            outcomes.append((hits, clock.record()))
        assert all(isinstance(hits, list) for hits, _record in outcomes), "the recall raised instead of returning"
        cancelled = [record for _hits, record in outcomes if record["stopped"]]
        assert cancelled, "no attempt was cancelled: the fixture is too small to outrun the deadline"
        for record in cancelled:
            assert record["reason"], "the stop must carry a reason"
            assert record["stopped_stage"], "the stop must name the stage"
    finally:
        index.reset()


class _UnusedRepository:
    """A repository that must not be reached: the recall ends before it is asked anything."""

    def get_memory(self, scope, memory_id):  # noqa: ANN001, ANN202
        raise AssertionError("the repository must not be read once the recall has stopped")

    def get_observation(self, scope, observation_id):  # noqa: ANN001, ANN202
        raise AssertionError("the repository must not be read once the recall has stopped")


class _SleepyLexical:
    """A lexical index that overruns the deadline without touching the clock itself."""

    @classmethod
    def is_searchable(cls, query: str) -> bool:
        return True

    def search(self, scope, query, *, limit=20, **kwargs):  # noqa: ANN001, ANN202, ANN003
        time.sleep(0.04)
        return []


class _EmptyVector:
    def search(self, scope, query, *, limit=20):  # noqa: ANN001, ANN202
        return []


def test_a_recall_that_ends_between_stages_records_the_stop() -> None:
    """LA-K3: when the deadline passes between stages, the record must say so and say where."""
    service = RetrievalService(_UnusedRepository(), _SleepyLexical(), _EmptyVector())
    clock = RecallClock(deadline_ms=25)
    with recall_clock(clock):
        hits = service.search(SCOPE, "alpha beta", limit=5)
    assert hits == []
    record = clock.record()
    assert record["stopped"] is True, "a recall that returns nothing on the deadline must say why"
    assert record["stopped_stage"] == "words"
    assert record["reason"], "the stop must carry a reason"
