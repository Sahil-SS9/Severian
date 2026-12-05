"""After the nightly merge, search still answers for the merged fact (0.6.7, board item 2.3).

Fix 1.5 takes a replaced copy out of both indexes and fix 1.6 makes search skip it even if a row is left, so
the surviving copy has to answer for the whole fact. These tests run the real dream merge and the real search
service end to end and pin three things:

- an "as of" date between the two copies' source messages still finds the fact, because the survivor carries
  the older copy's sources (fix 1.4);
- no search view returns the replaced copy, and the survivor comes back once;
- the "history" view still shows a fact a newer one closed (the README promise) while hiding a merged copy.
"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from severian.application.dreaming import ConsolidationService
from severian.application.markers import MARKER_KINDS
from severian.composition import ServiceBundle, build_bundle
from severian.domain.models import Memory, Observation, Scope

SCOPE = Scope(tenant_id="kensei", profile_id="merge", collection_id="profile", agent_id="merge", session_id="shared")
FACT = "the user keeps a steel kettle"
OLDER_WRITTEN = "2026-03-01T10:00:00Z"
NEWER_WRITTEN = "2026-03-20T10:00:00Z"


@pytest.fixture
def bundle(tmp_path: Path):
    built = build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")
    yield built
    built.close()


def remember(bundle: ServiceBundle, content: str, *, written: str) -> Memory:
    """A fact whose source message says it was written at ``written`` (what an "as of" search reads)."""
    observation = bundle.repository.add_observation(
        Observation(
            scope=SCOPE,
            content=content,
            raw_content=content,
            source={"uri": f"note://{uuid.uuid4().hex}", "timestamp": written},
        )
    )
    return bundle.repository.add_memory(
        Memory(
            scope=SCOPE,
            kind="fact",
            content=content,
            source_observation_ids=[observation.id],
            model_id="test",
            prompt_version="p1",
            confidence=0.9,
        )
    )


def project(bundle: ServiceBundle) -> None:
    events = bundle.repository.pending_outbox()
    if events:
        bundle.projection.apply(events)
        bundle.repository.ack_outbox_many([event.id for event in events])


def merged_pair(bundle: ServiceBundle) -> tuple[Memory, Memory]:
    """Two copies of one fact written 19 days apart, indexed, merged by the real dream pass, then projected.

    Returns ``(survivor, replaced)`` as the store has them afterwards.
    """
    first = remember(bundle, FACT, written=OLDER_WRITTEN)
    second = remember(bundle, FACT, written=NEWER_WRITTEN)
    project(bundle)
    report = ConsolidationService(bundle.repository).consolidate(SCOPE, exclude_kinds=MARKER_KINDS)
    assert report.duplicate_groups, "the setup must produce a real merge"
    project(bundle)
    stored = [bundle.repository.get_memory(SCOPE, memory.id) for memory in (first, second)]
    survivor = next(memory for memory in stored if memory.superseded_by_id is None)
    replaced = next(memory for memory in stored if memory.superseded_by_id is not None)
    return survivor, replaced


def found(bundle: ServiceBundle, query: str, **options: object) -> list[str]:
    return [hit.memory_id for hit in bundle.service.search(SCOPE, query=query, **options)]  # type: ignore[arg-type]


def test_an_as_of_date_between_the_two_copies_finds_the_merged_fact(bundle: ServiceBundle) -> None:
    """The older copy no longer answers, so the survivor must know the fact was already known on 10 March."""
    survivor, _replaced = merged_pair(bundle)

    assert found(bundle, "steel kettle", as_of=date(2026, 3, 10)) == [survivor.id]


def test_an_as_of_date_before_the_first_copy_finds_nothing(bundle: ServiceBundle) -> None:
    merged_pair(bundle)

    assert found(bundle, "steel kettle", as_of=date(2026, 2, 1)) == []


def test_an_as_of_date_after_both_copies_finds_the_survivor_once(bundle: ServiceBundle) -> None:
    survivor, _replaced = merged_pair(bundle)

    assert found(bundle, "steel kettle", as_of=date(2026, 4, 1)) == [survivor.id]


@pytest.mark.parametrize("view", ["now", "history"])
def test_every_view_returns_the_survivor_and_never_the_replaced_copy(bundle: ServiceBundle, view: str) -> None:
    survivor, replaced = merged_pair(bundle)

    assert found(bundle, "steel kettle", view=view) == [survivor.id]
    assert replaced.id not in bundle.vector.list_memory_ids(SCOPE)
    assert all(hit.memory_id != replaced.id for hit in bundle.lexical.search(SCOPE, "kettle", limit=50))


def test_history_keeps_a_fact_a_newer_one_closed_and_still_hides_a_merged_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The README promise ("replaced facts stay in history") is about closing, which fix 1.6 leaves alone."""
    monkeypatch.setenv("SEVERIAN_TRUTH_RESOLUTION", "1")
    built = build_bundle(database=tmp_path / "t.db", fts=tmp_path / "t.fts", vectors=tmp_path / "t.vec")
    try:
        old_teapot = remember(built, "the user's teapot is blue", written=OLDER_WRITTEN)
        new_teapot = remember(built, "the user's teapot is now green", written=NEWER_WRITTEN)
        project(built)
        assert built.repository.close_memory(
            SCOPE, old_teapot.id, valid_until=datetime(2026, 3, 20, tzinfo=UTC), replaced_by_id=new_teapot.id
        )
        survivor, replaced = merged_pair(built)

        now = found(built, "teapot", view="now")
        history = {hit.memory_id: hit for hit in built.service.search(SCOPE, query="teapot", view="history")}

        # The vector side hands back its nearest neighbours whatever the words, so the kettle survivor may
        # ride along on a teapot question; what matters is which teapot copies and which kettle copy appear.
        assert new_teapot.id in now
        assert old_teapot.id not in now
        assert replaced.id not in now
        assert {old_teapot.id, new_teapot.id} <= set(history)
        assert replaced.id not in history
        assert history[old_teapot.id].truth_state == "historical"
        assert history[old_teapot.id].replaced_by_id == new_teapot.id
        # Same neighbour effect here: the teapots may ride along on a kettle question. The merged copy never does.
        kettle_history = found(built, "steel kettle", view="history")
        assert survivor.id in kettle_history
        assert replaced.id not in kettle_history
    finally:
        built.close()
