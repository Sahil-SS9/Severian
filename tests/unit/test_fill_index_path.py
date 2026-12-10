"""R-7, smaller route: the fill fetches memories through the index, and falls back when it cannot.

The window, its ordering and the turns it selects are untouched — the index answers only "which memories
belong to these exact turns". The old read answers whenever the index has not been certified complete, so
a partial or rolled-back index can never change what the fill appends.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from severian.application.fillbudget import neighbour_memories
from severian.application.retrieval import RetrievalResult
from severian.domain.models import Collection, Memory, Observation, Scope
from severian.infrastructure.sqlite import SQLiteRepository

SCOPE = Scope(tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1", session_id="s1")


def _store(tmp_path: Path) -> SQLiteRepository:
    repository = SQLiteRepository(tmp_path / "severian.db")
    repository.initialize()
    repository.create_collection(Collection(id="c1", tenant_id="t1", name="Primary"))
    return repository


def _turn(repository: SQLiteRepository, source: dict[str, object], content: str = "a turn") -> Observation:
    return repository.add_observation(Observation(scope=SCOPE, content=content, source=source))


def _memory(repository: SQLiteRepository, source_ids: list[str], content: str) -> Memory:
    return repository.add_memory(
        Memory(
            scope=SCOPE,
            kind="fact",
            content=content,
            source_observation_ids=source_ids,
            model_id="local/test-model",
            prompt_version="prompt-v1",
            confidence=0.9,
        )
    )


def _result(memory: Memory) -> RetrievalResult:
    return RetrievalResult(
        memory=memory,
        source_observation_ids=list(memory.source_observation_ids),
        lexical_score=1.0,
        vector_score=1.0,
        fused_score=1.0,
    )


def _fixture(repository: SQLiteRepository) -> tuple[list[RetrievalResult], list[str]]:
    """Two seeds, memory-less turns inside both windows, a multi-source seed, and a tie at turn 0."""
    turns = [
        _turn(repository, {"session_id": "conv-1", "turn": 0}, content="turn zero"),  # no memory
        _turn(repository, {"session_id": "conv-1", "turn": 1}, content="turn one"),  # no memory, a source below
        _turn(repository, {"session_id": "conv-1", "turn": 2}, content="turn two"),
        _turn(repository, {"session_id": "conv-1", "turn": 3}, content="turn three"),  # the neighbour to append
        _turn(repository, {"session_id": "conv-1", "turn": 4}, content="turn four"),
        _turn(repository, {"session_id": "conv-1", "turn": 5}, content="turn five"),  # no memory
        _turn(repository, {"session_id": "conv-1"}, content="unnumbered one"),  # ties with turn 0
        _turn(repository, {"session_id": "conv-1"}, content="unnumbered two"),  # a genuine tie
    ]
    first = _memory(repository, [turns[2].id, turns[1].id], "a fact from two turns")
    _memory(repository, [turns[3].id], "the neighbour that must be appended")
    second = _memory(repository, [turns[4].id], "a fact from the fifth turn")
    _memory(repository, [turns[6].id], "a fact from a turn with no number")
    _memory(repository, [turns[7].id], "another fact from a turn with no number")
    return [_result(first), _result(second)], [turn.id for turn in turns]


def _appended_ids(repository: SQLiteRepository, results: list[RetrievalResult], *, window: int = 1) -> list[str]:
    return [memory.id for memory in neighbour_memories(repository, SCOPE, results, window=window, seeds=2)]


def test_the_two_paths_append_the_same_memories(tmp_path: Path) -> None:
    """The fixture the review asked for: an empty turn, a tie, a missing turn number, multiple sources."""
    repository = _store(tmp_path)
    try:
        results, _turns = _fixture(repository)
        old_path = _appended_ids(repository, results)
        assert old_path, "the fixture must append something, or the comparison proves nothing"

        repository.backfill_memory_sources(apply=True)
        assert repository.memory_sources_complete()
        index_path = _appended_ids(repository, results)
        assert index_path == old_path, "the index path changed what the fill appends"
    finally:
        repository.close()


def test_the_fill_falls_back_when_the_index_is_not_complete(tmp_path: Path) -> None:
    """No backfill has certified the index: the old read answers, and the result is unchanged."""
    repository = _store(tmp_path)
    try:
        results, _turns = _fixture(repository)
        expected = _appended_ids(repository, results)
        assert not repository.memory_sources_complete()
        assert _appended_ids(repository, results) == expected
    finally:
        repository.close()


def test_the_fill_falls_back_when_a_complete_index_returns_nothing(tmp_path: Path) -> None:
    """A marker without links (a rolled-back index the marker outlived) must not empty the fill."""
    repository = _store(tmp_path)
    try:
        results, _turns = _fixture(repository)
        expected = _appended_ids(repository, results)
        repository.backfill_memory_sources(apply=True)
        with repository.engine.begin() as connection:
            connection.exec_driver_sql("DELETE FROM memory_sources")
        assert repository.memory_sources_complete(), "the marker is still set on purpose"
        assert _appended_ids(repository, results) == expected, "an empty index emptied the fill"
    finally:
        repository.close()


def test_the_index_path_is_the_one_used_when_complete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With the marker set the old read is not called at all: the index answers it."""
    repository = _store(tmp_path)
    try:
        results, _turns = _fixture(repository)
        repository.backfill_memory_sources(apply=True)
        calls = {"old": 0}
        original = repository.list_memories_for_observations

        def counting(scope, observation_ids):  # noqa: ANN001, ANN202
            calls["old"] += 1
            return original(scope, observation_ids)

        monkeypatch.setattr(repository, "list_memories_for_observations", counting)
        appended = _appended_ids(repository, results)
        assert appended, "the fixture must append something"
        assert calls["old"] == 0, "the old read was used even though the index is complete"
    finally:
        repository.close()


def test_the_marker_tracks_apply_and_rollback(tmp_path: Path) -> None:
    """The certification is written by apply, cleared by rollback, and not by a dry run."""
    repository = _store(tmp_path)
    try:
        _fixture(repository)
        repository.backfill_memory_sources()
        assert not repository.memory_sources_complete(), "a dry run must not certify the index"
        repository.backfill_memory_sources(apply=True)
        assert repository.memory_sources_complete()
        repository.clear_memory_sources()
        assert not repository.memory_sources_complete(), "a rollback must withdraw the certification"
    finally:
        repository.close()
