"""A memory that has been replaced is never a search result, even if an index still holds its row (0.6.7).

The projections are meant to hold active heads only (``ProjectionCoordinator._converge``). Until 0.6.7 the
nightly merge replaced a memory in the store without telling them, and search then returned the old copy
beside its survivor. Removing the row (fix 1.5) cures the cause; this is the net under it: search checks
the canonical record of every hit, so a row left over from before the fix, from an index outage, or from
an older worker that does not know the new event can never put a replaced memory in front of the user.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest

from severian.application.retrieval import RetrievalService, SearchTuning
from severian.composition import ServiceBundle, build_bundle
from severian.domain.models import Memory, Observation, Scope

SCOPE = Scope(
    tenant_id="kensei", profile_id="stale", collection_id="profile", agent_id="stale", session_id="shared"
)


@pytest.fixture
def bundle(tmp_path: Path):
    built = build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")
    yield built
    built.close()


def remember(bundle: ServiceBundle, content: str) -> Memory:
    observation = bundle.repository.add_observation(
        Observation(scope=SCOPE, content=content, raw_content=content, source={"uri": f"note://{uuid.uuid4().hex}"})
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


def index(bundle: ServiceBundle, *memories: Memory) -> None:
    for memory in memories:
        bundle.projection.index_memory(memory)


def in_indexes(bundle: ServiceBundle, memory_id: str) -> tuple[bool, bool]:
    keyword = any(hit.memory_id == memory_id for hit in bundle.lexical.search(SCOPE, "kettle", limit=50))
    return keyword, memory_id in bundle.vector.list_memory_ids(SCOPE)


def stale_pair(bundle: ServiceBundle) -> tuple[Memory, Memory]:
    """An older copy replaced in the store while BOTH indexes still hold its row: the state found on 2026-12-05."""
    older = remember(bundle, "the user keeps a steel kettle")
    newer = remember(bundle, "the user keeps a steel kettle in the kitchen cupboard")
    index(bundle, older, newer)
    bundle.repository.supersede_memory(SCOPE, older.id, newer.id)  # the owed outbox event is NOT applied
    assert in_indexes(bundle, older.id) == (True, True), "the setup must leave the stale rows in place"
    return older, newer


@pytest.mark.parametrize("channel", ["both", "keyword_only", "vector_only"])
def test_retrieval_skips_a_replaced_memory_whichever_index_still_holds_it(
    bundle: ServiceBundle, channel: str
) -> None:
    older, newer = stale_pair(bundle)
    if channel == "keyword_only":
        bundle.vector.delete(older.id)
    elif channel == "vector_only":
        bundle.lexical.delete(older.id)
    retrieval = RetrievalService(bundle.repository, bundle.lexical, bundle.vector)

    found = [item.memory.id for item in retrieval.search(SCOPE, "steel kettle", limit=10)]

    assert older.id not in found
    assert newer.id in found


@pytest.mark.parametrize("view", ["now", "history", "changes"])
def test_a_replaced_memory_is_absent_from_every_search_view(bundle: ServiceBundle, view: str) -> None:
    older, newer = stale_pair(bundle)

    found = [hit.memory_id for hit in bundle.service.search(SCOPE, query="steel kettle", view=view)]

    assert older.id not in found
    if view != "changes":  # "changes" lists only what replaced something, which the store never recorded here
        assert newer.id in found


@pytest.mark.parametrize("view", ["now", "history"])
def test_an_erased_facts_leftover_row_is_never_returned(bundle: ServiceBundle, view: str) -> None:
    """The case that matters most: erased content must not come back through a row an index kept."""
    kept = remember(bundle, "the user keeps a steel kettle")
    index(bundle, kept)
    bundle.service.erase_memory(SCOPE, kept.id)
    index(bundle, kept)  # an index that missed the erase still holds the row (the in-memory copy still reads as active)
    assert in_indexes(bundle, kept.id) == (True, True)

    found = [hit.memory_id for hit in bundle.service.search(SCOPE, query="steel kettle", view=view)]

    assert kept.id not in found


def test_the_name_link_hop_does_not_pull_in_a_replaced_memory(bundle: ServiceBundle) -> None:
    """Name links (opt-in) fetch memories from keyword hits by another route: the net must cover it too."""
    seed = remember(bundle, "Priya keeps a steel kettle")
    replaced = remember(bundle, "Priya lives in Leeds")
    replacement = remember(bundle, "Priya lives in York")
    index(bundle, seed, replaced, replacement)
    bundle.repository.supersede_memory(SCOPE, replaced.id, replacement.id)  # the owed event is NOT applied
    retrieval = RetrievalService(
        bundle.repository, bundle.lexical, bundle.vector, tuning=SearchTuning(link_seeds=1, link_weight=0.5)
    )

    found = [item.memory.id for item in retrieval.search(SCOPE, "steel kettle", limit=10)]

    assert seed.id in found
    assert replacement.id in found  # the hop still works: the current memory naming Priya is pulled in
    assert replaced.id not in found


def test_guard_a_memory_closed_by_a_newer_fact_is_still_returned_by_retrieval(bundle: ServiceBundle) -> None:
    """Closing (``valid_until``) is not replacing (``superseded_by_id``): the history view needs the closed one."""
    older = remember(bundle, "the user keeps a steel kettle")
    newer = remember(bundle, "the user now keeps a copper kettle")
    index(bundle, older, newer)
    assert bundle.repository.close_memory(
        SCOPE, older.id, valid_until=datetime(2026, 1, 1, tzinfo=UTC), replaced_by_id=newer.id
    )
    retrieval = RetrievalService(bundle.repository, bundle.lexical, bundle.vector)

    found = [item.memory.id for item in retrieval.search(SCOPE, "kettle", limit=10)]

    assert {older.id, newer.id} <= set(found)


def test_guard_a_current_memory_is_unaffected(bundle: ServiceBundle) -> None:
    kept = remember(bundle, "the user keeps a steel kettle")
    index(bundle, kept)

    found = [hit.memory_id for hit in bundle.service.search(SCOPE, query="steel kettle")]

    assert found == [kept.id]
