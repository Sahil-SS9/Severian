"""M-2: memories written only by programs stay out of the search indexes and out of every recall surface.

They stay in the store, in history and in ``get``. ``SEVERIAN_INDEX_PROGRAM_TURNS=1`` restores the old behaviour.
Run on both backends; the audit and prune checks read SQLite files.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from severian.application.worker import DerivationWorker
from severian.composition import ServiceBundle, build_bundle
from severian.domain.models import PERSON, PROGRAM, Scope

PG_DSN = os.environ.get("SEVERIAN_PG_DSN", "")
NOTICE = "[IMPORTANT: Background process proc_7 completed] zanzibarquartz deploy finished"


def _scope() -> Scope:
    tag = uuid.uuid4().hex[:8]
    return Scope(tenant_id=f"t{tag}", profile_id="p", collection_id=f"c{tag}", agent_id="a", session_id="shared")


def _make(kind: str, tmp_path: Path) -> ServiceBundle:
    if kind == "postgresql":
        if not PG_DSN:
            pytest.skip("SEVERIAN_PG_DSN not set")
        return build_bundle(backend="postgresql", dsn=PG_DSN)
    return build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")


@pytest.fixture(params=["sqlite", "postgresql"])
def bundle(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[ServiceBundle]:
    for name in [n for n in os.environ if n.startswith("SEVERIAN_") and n != "SEVERIAN_PG_DSN"]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("SEVERIAN_MESSAGE_UNITS", "1")
    made = _make(request.param, tmp_path)
    yield made
    made.close()


def _drain(bundle: ServiceBundle) -> None:
    summary = DerivationWorker(bundle.repository, bundle.derivation, bundle.projection).drain(gateway=bundle.gateway)
    assert summary.failed == 0 and summary.projection_failed == 0


def _conversation(bundle: ServiceBundle, scope: Scope, *, labelled: bool = True) -> None:
    turns = [
        ("I bought a red kayak for the lake.", PERSON),
        (NOTICE, PROGRAM),
        ("The kayak needs a new paddle.", PERSON),
    ]
    for number, (said, origin) in enumerate(turns, 1):
        bundle.service.ingest_observation(
            scope, content=f"[2026/12/01 (Tue) 10:0{number}] user: {said}\nassistant: Okay.",
            source={"session_id": "chat-1", "turn": number}, origin=origin if labelled else None,
        )
    _drain(bundle)


def _texts(hits) -> str:  # type: ignore[no-untyped-def]
    return "\n".join(hit.content for hit in hits)


def test_a_program_turn_is_stored_but_not_searchable(bundle: ServiceBundle) -> None:
    scope = _scope()
    _conversation(bundle, scope)
    assert "zanzibarquartz" not in _texts(bundle.service.search(scope, query="zanzibarquartz deploy", limit=10))
    assert "kayak" in _texts(bundle.service.search(scope, query="red kayak", limit=10))
    kept = [m for m in bundle.repository.list_memories(scope) if "zanzibarquartz" in m.content]
    assert kept and {m.origin for m in kept} == {PROGRAM}  # still in the store, as itself
    assert bundle.service.get_memory(scope, kept[0].id).content == kept[0].content


def test_nothing_brings_a_program_turn_back_into_recall(bundle: ServiceBundle, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEVERIAN_FILL_BUDGET", "1")
    monkeypatch.setenv("SEVERIAN_NEIGHBOURS", "2")
    scope = _scope()
    _conversation(bundle, scope)
    hits = bundle.service.search(scope, query="kayak", limit=10)
    assert "zanzibarquartz" not in _texts(hits)
    assert "zanzibarquartz" not in bundle.service.assemble_context(scope, hits, max_chars=8000, query="kayak")
    assert "zanzibarquartz" not in _texts(bundle.service.search(scope, query="*", limit=50))


def test_unlabelled_and_mixed_rows_stay_searchable(bundle: ServiceBundle) -> None:
    scope = _scope()
    _conversation(bundle, scope, labelled=False)  # what every row before labels existed looks like
    assert "zanzibarquartz" in _texts(bundle.service.search(scope, query="zanzibarquartz deploy", limit=10))


def test_the_switch_restores_the_old_search_exactly(
    bundle: ServiceBundle, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SEVERIAN_INDEX_PROGRAM_TURNS", "1")
    labelled, unlabelled = _scope(), _scope()
    _conversation(bundle, labelled)
    _conversation(bundle, unlabelled, labelled=False)
    for query in ("zanzibarquartz deploy", "kayak", "paddle", "*"):
        a = [(h.content, round(h.fused_score, 9)) for h in bundle.service.search(labelled, query=query, limit=10)]
        b = [(h.content, round(h.fused_score, 9)) for h in bundle.service.search(unlabelled, query=query, limit=10)]
        assert (sorted(a) == sorted(b)) if query == "*" else (a == b)  # "*" lists in id order; ids differ per scope


def test_dreaming_never_reads_a_program_memory(bundle: ServiceBundle) -> None:
    from severian.application.dreaming import _dream_input

    scope = _scope()
    _conversation(bundle, scope)
    assert not [m for m in _dream_input(bundle.repository, scope, ()) if "zanzibarquartz" in m.content]


# -- the maintenance tools agree with the rule (SQLite files) ----------------------------------------------------------


def _legacy_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[ServiceBundle, Scope]:
    """A store as 0.6.8 left it (nothing labelled, every turn indexed), then labelled by ``label-origins``."""
    for name in [n for n in os.environ if n.startswith("SEVERIAN_") and n != "SEVERIAN_PG_DSN"]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("SEVERIAN_MESSAGE_UNITS", "1")
    monkeypatch.setenv("SEVERIAN_EMBEDDING", "hash")
    from severian.domain.models import Observation

    bundle = _make("sqlite", tmp_path)
    scope = _scope()
    for number, said in enumerate(["I bought a red kayak for the lake.", NOTICE, "The kayak needs a new paddle."], 1):
        bundle.repository.add_observation_and_enqueue(Observation(  # no origin at all: what 0.6.8 wrote
            scope=scope, content=f"[2026/12/01 (Tue) 10:0{number}] user: {said}\nassistant: Okay.",
            source={"session_id": "chat-1", "turn": number}))
    _drain(bundle)
    bundle.close()
    from severian.infrastructure.label_origins import run

    # The provider is what makes a turn judgeable; these rows carry no provider, so label them by hand the way the
    # command would label a Hermes turn (the command's own rules are tested in tests/cli/test_label_origins.py).
    from severian.infrastructure.sqlite import SQLiteRepository

    repo = SQLiteRepository(tmp_path / "s.db")
    observations = {o.id: (PROGRAM if "zanzibarquartz" in o.content else PERSON) for o in repo.list_observations(scope)}
    by_source = {m.id: observations[m.source_observation_ids[0]] for m in repo.list_memories(scope)}
    memories = {
        m.id: "assistant" if " assistant message " in m.content and by_source[m.id] == PERSON else by_source[m.id]
        for m in repo.list_memories(scope)
    }
    repo.label_origins(scope, observations=observations, memories=memories)
    repo.close()
    assert run  # the command exists; the store is now what --apply leaves
    return _make("sqlite", tmp_path), scope


def test_audit_reports_leftover_rows_of_program_memories_and_prune_removes_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from severian.infrastructure.audit import audit_store
    from severian.infrastructure.indexprune import apply_prune, plan_prune

    bundle, scope = _legacy_store(tmp_path, monkeypatch)
    paths = (tmp_path / "s.db", tmp_path / "s.fts", tmp_path / "s.vec")
    report = audit_store(*paths)
    kinds = {f.kind for f in report.findings}
    assert "missing_lexical_row" not in kinds and "missing_vector_row" not in kinds  # hidden is not missing
    program_ids = {m.id for m in bundle.repository.list_memories(scope) if m.origin == PROGRAM}
    plan = plan_prune(report)
    planned = {mid for by_index in plan.values() for ids in by_index.values() for mid in ids}
    assert program_ids and program_ids <= planned
    outcome = apply_prune(bundle, plan)
    assert outcome["skipped_active"] == 0 and not outcome["errors"]
    after = audit_store(*paths)
    assert not [f for f in after.findings if f.kind.startswith(("orphan_", "missing_"))]
    assert "zanzibarquartz" not in _texts(bundle.service.search(scope, query="zanzibarquartz deploy", limit=10))
    bundle.close()


def test_rebuild_vectors_leaves_program_memories_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sqlite3

    from severian.infrastructure.rebuild import rebuild_sqlite_vectors
    from severian.infrastructure.vector import HashEmbedding

    bundle, scope = _legacy_store(tmp_path, monkeypatch)
    program_ids = {m.id for m in bundle.repository.list_memories(scope) if m.origin == PROGRAM}
    bundle.close()
    from severian.infrastructure.sqlite import SQLiteRepository

    repo = SQLiteRepository(tmp_path / "s.db")
    result = rebuild_sqlite_vectors(tmp_path / "s.vec", repo, None, HashEmbedding())
    repo.close()
    assert result.status in {"swapped", "repaired"}, result
    with sqlite3.connect(tmp_path / "s.vec") as connection:
        indexed = {row[0] for row in connection.execute("SELECT memory_id FROM memory_vectors")}
    assert program_ids and not (program_ids & indexed)


# -- review finding P3-R1: nothing a program wrote changes or joins the person's memory ------------------------------


@pytest.mark.parametrize("backend", ["sqlite", "postgresql"])
def test_a_programs_claim_never_closes_the_persons_fact(
    backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in [n for n in os.environ if n.startswith("SEVERIAN_") and n != "SEVERIAN_PG_DSN"]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("SEVERIAN_TRUTH_RESOLUTION", "1")  # read when the service is built
    bundle = _make(backend, tmp_path)
    scope = _scope()
    try:
        for number, (said, origin) in enumerate([("I live in Bath.", PERSON), ("I live in York.", PROGRAM)], 1):
            bundle.service.ingest_observation(
                scope, content=f"[2026/12/0{number} (Tue) 10:00] user: {said}\nassistant: Okay.",
                source={"session_id": "chat-1", "turn": number}, origin=origin)
            _drain(bundle)
        bath = [m for m in bundle.repository.list_memories(scope) if "Bath" in m.content and m.kind == "fact"]
        assert bath and all(m.valid_until is None for m in bath)  # still the person's current fact
    finally:
        bundle.close()


def test_an_episode_never_carries_a_programs_text(bundle: ServiceBundle) -> None:
    from severian.application.episodes import EpisodeService

    scope = _scope()
    _conversation(bundle, scope)
    bundle.service.ingest_observation(  # a fourth turn: three of the person's, enough for an episode
        scope, content="[2026/12/01 (Tue) 10:04] user: I store the kayak in the garage.\nassistant: Okay.",
        source={"session_id": "chat-1", "turn": 4}, origin=PERSON)
    episode = EpisodeService(bundle.repository).consolidate_session(scope)
    assert episode is not None and "zanzibarquartz" not in episode.content
    assert episode.origin == PERSON
