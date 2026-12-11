"""R-6: the per-scope scoring matrix is cached in the process, keyed by a cheap change stamp.

The vector stage re-reads every stored vector on every search. Caching the matrix per scope in the
process removes the read; the cache must never serve a stale matrix, so it is keyed by a stamp that
changes on any write — through this index or through another connection to the same file — and it is
checked on every search. `SEVERIAN_VECTOR_CACHE=0` turns it off.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from severian.domain.models import Memory, Scope
from severian.infrastructure.vector import HashEmbedding, LocalVectorIndex

SCOPE = Scope(
    tenant_id="t1",
    profile_id="p1",
    collection_id="c1",
    agent_id="a1",
    session_id="s1",
)
WORDS = "alpha beta gamma delta epsilon zeta eta theta"


class Recorder:
    """Proxy connection that counts the candidate reads."""

    def __init__(self, connection: Any) -> None:
        self._connection = connection
        self.reads = 0

    def execute(self, sql: str, parameters: Any = ()) -> Any:
        if "SELECT memory_id, vector FROM memory_vectors" in sql:
            self.reads += 1
        return self._connection.execute(sql, parameters)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)


def _memory(number: int, *, scope: Scope = SCOPE) -> Memory:
    return Memory(
        scope=scope,
        kind="fact",
        content=f"memory {number} {WORDS}",
        source_observation_ids=[f"o{number}"],
        model_id="local/test-model",
        prompt_version="prompt-v1",
        confidence=0.9,
    )


@pytest.fixture(autouse=True)
def _python_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cache serves the Python/NumPy scoring path. With the optional Rust backend selected (``auto`` picks it when
    ``severian_native`` is installed, as in CI's native lane) a search reads its rows through ``_scope_rows`` instead,
    so these read counts would be zero (CI run 48789412916). Pin the path under test."""
    monkeypatch.setenv("SEVERIAN_VECTOR_BACKEND", "python")


@pytest.fixture
def index(tmp_path: Path) -> LocalVectorIndex:
    vector = LocalVectorIndex(tmp_path / "vectors.db", HashEmbedding(dimension=32))
    for number in range(20):
        vector.upsert(_memory(number))
    yield vector
    vector.close()


def recording(index: LocalVectorIndex) -> Recorder:
    recorder = Recorder(index.connection)
    index.connection = recorder  # type: ignore[assignment]
    return recorder


def test_two_searches_with_no_write_read_the_vectors_once(index: LocalVectorIndex) -> None:
    """The second search reuses the cached matrix: one read for two searches."""
    recorder = recording(index)
    first = index.search(SCOPE, "alpha beta", limit=5)
    second = index.search(SCOPE, "alpha gamma", limit=5)
    assert first and second, "the fixture must return hits, or the count proves nothing"
    assert recorder.reads == 1, f"the vectors were read {recorder.reads} times for two searches"


def test_a_write_through_the_index_is_seen(index: LocalVectorIndex) -> None:
    """A write invalidates the cache: the next search sees the new memory."""
    recorder = recording(index)
    before = index.search(SCOPE, "alpha", limit=50)
    added = _memory(99, scope=SCOPE)
    index.upsert(added)
    after = index.search(SCOPE, "alpha", limit=50)
    assert added.id not in {hit.memory_id for hit in before}
    assert added.id in {hit.memory_id for hit in after}, "the cached matrix served a stale result"
    assert recorder.reads == 2


def test_a_write_from_another_connection_is_seen(tmp_path: Path) -> None:
    """Another process's write is seen too: the stamp is the database's, not this object's."""
    path = tmp_path / "shared.db"
    first = LocalVectorIndex(path, HashEmbedding(dimension=32))
    for number in range(10):
        first.upsert(_memory(number))
    assert first.search(SCOPE, "alpha", limit=50)
    second = LocalVectorIndex(path, HashEmbedding(dimension=32))
    added = _memory(99)
    second.upsert(added)
    after = first.search(SCOPE, "alpha", limit=20)
    assert added.id in {hit.memory_id for hit in after}, "a write from another connection was not seen"
    first.close()
    second.close()


def test_the_switch_off_reads_every_time(index: LocalVectorIndex, monkeypatch: pytest.MonkeyPatch) -> None:
    """SEVERIAN_VECTOR_CACHE=0: no cache, one read per search, today's behaviour."""
    monkeypatch.setenv("SEVERIAN_VECTOR_CACHE", "0")
    recorder = recording(index)
    index.search(SCOPE, "alpha beta", limit=5)
    index.search(SCOPE, "alpha gamma", limit=5)
    assert recorder.reads == 2, f"the cache was used with the switch off ({recorder.reads} reads)"


def test_the_cached_results_equal_the_uncached_results(
    index: LocalVectorIndex, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Identical ids, order and scores with the cache on and off."""
    monkeypatch.delenv("SEVERIAN_VECTOR_CACHE", raising=False)
    cached = [(hit.memory_id, hit.score) for hit in index.search(SCOPE, "alpha beta gamma", limit=10)]
    monkeypatch.setenv("SEVERIAN_VECTOR_CACHE", "0")
    uncached = [(hit.memory_id, hit.score) for hit in index.search(SCOPE, "alpha beta gamma", limit=10)]
    assert cached == uncached


# -- LA-K7: a write in flight must not leave the cache permanently missing it ------------------------

class SlowEmbedding(HashEmbedding):
    """Encoding blocks on a gate for one marked write, like a sidecar call that takes a moment."""

    def __init__(self, dimension: int = 32) -> None:
        super().__init__(dimension=dimension)
        self.entered = threading.Event()
        self.release = threading.Event()

    def encode(self, text: str) -> list[float]:
        blocked = threading.current_thread().name == "writer" and "zebra-marker" in text
        if blocked and not self.release.is_set():
            self.entered.set()
            self.release.wait(10)
        return super().encode(text)


def test_a_write_in_flight_is_not_cached_over(tmp_path: Path) -> None:
    """A search that runs while a write is encoding must not leave the cache missing that write.

    `upsert` used to bump the write counter before it encoded and wrote, so a search in that window
    stamped its matrix with the new counter but read the rows from before the write — and after the
    commit the stamp still matched, so every later search served the stale matrix (Kensei's LA-K7 PoC).
    """
    embedding = SlowEmbedding()
    index = LocalVectorIndex(tmp_path / "x.vec", embedding)
    for number in range(20):
        index.upsert(_memory(number))
    index.search(SCOPE, "alpha", limit=5)  # the cache is warm before the write starts

    new = Memory(
        scope=SCOPE,
        kind="fact",
        content="zebra-marker the new memory",
        source_observation_ids=["o999"],
        model_id="local/test-model",
        prompt_version="prompt-v1",
        confidence=0.9,
    )
    writer = threading.Thread(target=index.upsert, args=(new,), name="writer")
    writer.start()
    assert embedding.entered.wait(10), "the writer never reached its encode step"
    index.search(SCOPE, "zebra-marker the new memory", limit=5)  # runs while the write is in flight
    embedding.release.set()
    writer.join()

    after = {hit.memory_id for hit in index.search(SCOPE, "zebra-marker the new memory", limit=5)}
    assert new.id in after, "the cache kept a matrix from before the write, forever"
    index.close()

# -- LA-K8: two scopes must not evict each other ----------------------------------------------------

def test_two_scopes_alternated_read_the_vectors_once_each(tmp_path: Path) -> None:
    """A recall asks the session scope, then the bootstrap one: neither may evict the other."""
    other = Scope(
        tenant_id="t1",
        profile_id="p1",
        collection_id="bootstrap",
        agent_id="a1",
        session_id="s1",
    )
    index = LocalVectorIndex(tmp_path / "two.vec", HashEmbedding(dimension=32))
    for number in range(10):
        index.upsert(_memory(number))
        index.upsert(_memory(number, scope=other))
    recorder = recording(index)
    for _ in range(5):
        index.search(SCOPE, "alpha beta", limit=5)
        index.search(other, "alpha beta", limit=5)
    assert recorder.reads == 2, f"two scopes alternating read the vectors {recorder.reads} times for 10 searches"
    index.close()


# -- LA-K11: a failed bulk upsert must roll back ------------------------------------------------

def test_a_failed_bulk_upsert_rolls_back(tmp_path: Path) -> None:
    """A mid-batch failure leaves nothing behind: the batch is one transaction, as its docstring says.

    The LA-K7 fix replaced `upsert_many`'s `except: rollback; raise` with a bare `finally`, so a batch
    that failed part-way left its rows in an open transaction and the next write committed them
    (Kensei's LA-K11 PoC: two rows where v0.6.7 leaves one).
    """
    index = LocalVectorIndex(tmp_path / "batch.vec", HashEmbedding(dimension=32))
    batch = [_memory(1), _memory(2), _memory(3)]
    index.connection.execute(
        f"CREATE TRIGGER fail_mid AFTER INSERT ON memory_vectors WHEN NEW.memory_id = '{batch[1].id}' "
        "BEGIN SELECT RAISE(ABORT, 'simulated mid-batch failure'); END"
    )
    index.connection.commit()

    with pytest.raises(Exception):  # noqa: B017 - the driver's error type is not the point
        index.upsert_many(batch)

    index.upsert(_memory(99))  # an ordinary later write must not commit the failed batch
    rows = index.connection.execute("SELECT count(*) FROM memory_vectors").fetchone()[0]
    assert rows == 1, f"the failed batch left {rows - 1} row(s) behind for the next write to commit"
    index.close()


def test_a_cached_search_does_not_revalidate_the_whole_matrix(
    index: LocalVectorIndex, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The matrix is checked for non-finite values once, when it is built, not on every search.

    The check reads every element: about 15 ms a search on the live scope (97,730 x 384), for a matrix that cannot
    change while it is cached.
    """
    import numpy as np

    index.search(SCOPE, "alpha beta", limit=5)  # builds and caches the matrix
    checked: list[int] = []
    real = np.isfinite

    def counting(value: Any, *args: Any, **kwargs: Any) -> Any:
        checked.append(int(np.size(value)))
        return real(value, *args, **kwargs)

    monkeypatch.setattr(np, "isfinite", counting)
    assert index.search(SCOPE, "alpha gamma", limit=5)
    whole = 20 * 32
    assert whole not in checked, f"a cached search re-checked the whole {whole}-value matrix"


def test_a_non_finite_stored_vector_is_still_refused(tmp_path: Path) -> None:
    """Moving the check to build time must keep the refusal: a stored NaN raises, cached or not."""
    import struct

    from severian.infrastructure.vector import VectorFormatError

    vector = LocalVectorIndex(tmp_path / "vectors.db", HashEmbedding(dimension=32))
    try:
        for number in range(5):
            vector.upsert(_memory(number))
        blob = struct.pack("<32f", *([float("nan")] + [0.0] * 31))
        vector.connection.execute("UPDATE memory_vectors SET vector = ? WHERE rowid = 1", (blob,))
        vector.connection.commit()
        with pytest.raises(VectorFormatError):
            vector.search(SCOPE, "alpha", limit=3)
        with pytest.raises(VectorFormatError):
            vector.search(SCOPE, "alpha", limit=3)
    finally:
        vector.close()
