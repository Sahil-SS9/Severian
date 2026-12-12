"""M-1 wiring: the origin declared at ingest reaches every record derived from the turn, on both backends.

Drives the real stores through the real worker: ingest, drain, the background fact pass, episodes, corrections and
snapshot round trips. The label is declared through ``ingest_observation(origin=...)`` and never through ``source``.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from severian.application.episodes import EpisodeService
from severian.application.userfacts import Extraction
from severian.application.worker import DerivationWorker
from severian.composition import ServiceBundle, build_bundle
from severian.domain.models import ASSISTANT, MIXED, PERSON, PROGRAM, UNKNOWN_ORIGIN, Scope

PG_DSN = os.environ.get("SEVERIAN_PG_DSN", "")


def _scope() -> Scope:
    tag = uuid.uuid4().hex[:8]
    return Scope(tenant_id=f"t{tag}", profile_id="p", collection_id=f"c{tag}", agent_id="a", session_id="shared")


@pytest.fixture(params=["sqlite", "postgresql"])
def bundle(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[ServiceBundle]:
    for name in [n for n in os.environ if n.startswith("SEVERIAN_") and n != "SEVERIAN_PG_DSN"]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("SEVERIAN_MESSAGE_UNITS", "1")
    monkeypatch.setenv("SEVERIAN_USER_FACTS", "1")
    if request.param == "postgresql":
        if not PG_DSN:
            pytest.skip("SEVERIAN_PG_DSN not set")
        made = build_bundle(backend="postgresql", dsn=PG_DSN)
    else:
        made = build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")
    yield made
    made.close()


def _drain(bundle: ServiceBundle) -> None:
    worker = DerivationWorker(bundle.repository, bundle.derivation, bundle.projection)
    summary = worker.drain(gateway=bundle.gateway)
    assert summary.failed == 0 and summary.projection_failed == 0


def _say(bundle: ServiceBundle, scope: Scope, user: str, *, origin: str | None, turn: int = 1,
         extra: dict[str, object] | None = None):
    return bundle.service.ingest_observation(
        scope, content=f"[2026/12/01 (Tue) 10:0{turn}] user: {user}\nassistant: Noted, thanks.",
        source={"session_id": "s1", "turn": turn, **(extra or {})}, origin=origin,
    )


def test_a_persons_turn_labels_the_turn_its_units_and_its_facts(bundle: ServiceBundle) -> None:
    scope = _scope()
    view = _say(bundle, scope, "I moved to Leeds last week.", origin=PERSON)
    assert bundle.repository.get_observation(scope, view.observation_id).origin == PERSON
    _drain(bundle)
    bundle.derivation._fact_extractor = type("F", (), {"model": "fake", "extract": staticmethod(
        lambda messages: Extraction(facts={1: ["The user moved to Leeds."]}))})()
    assert DerivationWorker(bundle.repository, bundle.derivation, bundle.projection).extract_facts().failed == 0
    origins = {m.kind if m.kind != "message_unit" else m.content.split(" message ")[0].split()[-1]: m.origin
               for m in bundle.repository.list_memories(scope)}
    assert origins == {"fact": PERSON, "user": PERSON, "assistant": ASSISTANT, "user_fact": PERSON}


def test_a_programs_turn_labels_everything_it_derives_as_program(bundle: ServiceBundle) -> None:
    scope = _scope()
    _say(bundle, scope, "[IMPORTANT: Background process proc_1 completed]", origin=PROGRAM)
    _drain(bundle)
    assert {m.origin for m in bundle.repository.list_memories(scope)} == {PROGRAM}


def test_source_can_never_set_the_label(bundle: ServiceBundle) -> None:
    scope = _scope()
    view = _say(bundle, scope, "remember this", origin=None, extra={"origin": PERSON})
    assert bundle.repository.get_observation(scope, view.observation_id).origin == UNKNOWN_ORIGIN
    _drain(bundle)
    assert {m.origin for m in bundle.repository.list_memories(scope) if m.kind == "fact"} == {UNKNOWN_ORIGIN}


def test_a_revised_turn_keeps_its_label(bundle: ServiceBundle) -> None:
    scope = _scope()
    view = _say(bundle, scope, "I live in Bath.", origin=PERSON)
    revised = bundle.service.revise_observation(
        scope, view.observation_id, content="user: I live in York.\nassistant: Noted."
    )
    assert bundle.repository.get_observation(scope, revised.id).origin == PERSON


def test_an_episode_of_mixed_turns(bundle: ServiceBundle, monkeypatch: pytest.MonkeyPatch) -> None:
    """A program's turns are left out of an episode (M-2), so it is the person's; with the old behaviour switched
    back on they are summarised too, and the episode is mixed."""
    scope = _scope()
    for turn in range(1, 4):
        _say(bundle, scope, f"person line {turn}", origin=PERSON, turn=turn)
    _say(bundle, scope, "work kanban task t_0000abcd", origin=PROGRAM, turn=4)
    episode = EpisodeService(bundle.repository).consolidate_session(scope)
    assert episode is not None and episode.origin == PERSON and "t_0000abcd" not in episode.content
    monkeypatch.setenv("SEVERIAN_INDEX_PROGRAM_TURNS", "1")
    episode = EpisodeService(bundle.repository).consolidate_session(scope)
    assert episode is not None and episode.origin == MIXED


def test_unlabelled_rows_stay_unlabelled(bundle: ServiceBundle) -> None:
    """A row written without a label (what 0.6.8 writes, and every row before it) stays "" and reads as unknown."""
    scope = _scope()
    from severian.domain.models import Observation

    stored, _job = bundle.repository.add_observation_and_enqueue(
        Observation(scope=scope, content="user: hi\nassistant: hello", source={"turn": 1}))
    assert bundle.repository.get_observation(scope, stored.id).origin == ""
    _drain(bundle)
    assert {m.origin for m in bundle.repository.list_memories(scope)} == {""}


def test_snapshots_keep_the_label_and_old_exports_still_import(bundle: ServiceBundle, tmp_path: Path) -> None:
    import json

    from severian.infrastructure.sqlite import SQLiteRepository

    scope = _scope()
    _say(bundle, scope, "I moved to Leeds.", origin=PERSON)
    _drain(bundle)
    want = sorted((m.kind, m.origin) for m in bundle.repository.list_memories(scope))
    document = json.loads(bundle.repository.export_json())
    document["records"] = [r for r in document["records"] if r.get("tenant_id") == scope.tenant_id]
    for name, records in (("labelled", document["records"]),
                          ("legacy", [{**r, "payload": {k: v for k, v in r["payload"].items() if k != "origin"}}
                                      if isinstance(r.get("payload"), dict) else r for r in document["records"]])):
        copy = {**document, "records": records}
        copy["checksum"] = bundle.repository.export_checksum(records)
        target = SQLiteRepository(tmp_path / f"{name}.db")
        target.initialize()
        try:
            target.import_json(json.dumps(copy, sort_keys=True))
            got = sorted((m.kind, m.origin) for m in target.list_memories(scope))
            assert got == (want if name == "labelled" else [(kind, "") for kind, _ in want])
        finally:
            target.close()
