"""Replay check: memories are held up against the turns they came from and what was said later.

The other dream passes compare memories with each other, so a memory that was wrong when it was
written stays trusted. ``ReplayCheckService`` goes back to the saved turns instead. These tests pin
its four verdicts, the cases it must leave alone, that it never changes a memory, that its record of
itself carries no content and stays out of search, and that it is reachable from the dream job.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from severian.application.datestamps import dated, undated
from severian.application.dreamqueue import DEFAULT_TICK_MODES, DREAM_MODES
from severian.application.dreamreplay import REPLAY_MARKER_KIND, ReplayCheckService
from severian.application.factanchors import grounded, holds
from severian.application.markers import MARKER_KINDS
from severian.application.worker import DerivationWorker
from severian.composition import ServiceBundle, build_bundle
from severian.domain.models import Job, Memory, Observation, Scope

SCOPE = Scope(
    tenant_id="kensei", profile_id="replay", collection_id="replay-tests", agent_id="replay", session_id="shared"
)
T0 = datetime(2026, 3, 1, 9, 0, tzinfo=UTC)


@pytest.fixture
def bundle(tmp_path: Path):
    built = build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")
    yield built
    built.close()


def turn(bundle: ServiceBundle, user: str, assistant: str = "Noted.", *, day: int = 0) -> Observation:
    content = f"user: {user}\nassistant: {assistant}"
    return bundle.repository.add_observation(
        Observation(
            scope=SCOPE,
            content=content,
            raw_content=content,
            source={"turn": day, "timestamp": (T0 + timedelta(days=day)).isoformat(), "uri": f"t://{uuid.uuid4()}"},
        )
    )


def remember(bundle: ServiceBundle, content: str, source: Observation, *, kind: str = "user_fact") -> Memory:
    return bundle.repository.add_memory(
        Memory(
            scope=SCOPE,
            kind=kind,
            content=content,
            source_observation_ids=[source.id],
            model_id="test",
            prompt_version="p1",
            confidence=0.9,
        )
    )


def verdicts(bundle: ServiceBundle) -> dict[str, str]:
    report = ReplayCheckService(bundle.repository).check(SCOPE, exclude_kinds=MARKER_KINDS, dry_run=True)
    return {finding.memory_id: finding.verdict for finding in report.findings}


# -- the verdicts ---------------------------------------------------------------------------------


def test_a_fact_the_user_stated_passes(bundle: ServiceBundle) -> None:
    good = remember(bundle, "The user lives in Leeds.", turn(bundle, "I live in Leeds"))
    assert good.id not in verdicts(bundle)


def test_dates_the_store_added_are_not_read_as_missing_words(bundle: ServiceBundle) -> None:
    source = turn(bundle, "I started at Monzo last Tuesday", day=10)
    stamped = remember(
        bundle, "[2026/03/11 (Wed) 09:00] The user started at Monzo last Tuesday (2026/03/03 Tue).", source
    )
    assert stamped.id not in verdicts(bundle)
    assert undated(stamped.content) == "The user started at Monzo last Tuesday."


def test_every_inserted_date_shape_is_removed_and_nothing_else() -> None:
    for shown in (
        "2026/04/14 Tue",
        "around 2026/04/14",
        "week of 2026/04/13",
        "2026/04",
        "2026",
        "2026/04/18-19",
        "2026/04/30-05/01",
    ):
        assert undated(f"The user moved last month ({shown}).") == "The user moved last month."
    assert undated("The user has flat 4 (top floor).") == "The user has flat 4 (top floor)."
    for said in ("The user moved last week.", "The user was ill yesterday.", "The user flew out 3 days ago."):
        assert dated(said, T0) != f"[x] {said}" and undated(dated(said, T0)) == said  # inverse of the real writer


def test_a_fact_whose_names_are_in_no_source_turn_is_unsupported(bundle: ServiceBundle) -> None:
    misfiled = remember(bundle, "The user owns a Tesla.", turn(bundle, "I drink a lot of tea"))
    assert verdicts(bundle)[misfiled.id] == "unsupported"


def test_a_fact_that_only_the_assistant_said_is_flagged_as_the_assistants_words(bundle: ServiceBundle) -> None:
    source = turn(bundle, "which car should I get?", "The Tesla Model 3 is a good choice.")
    echoed = remember(bundle, "The user owns a Tesla.", source)
    assert verdicts(bundle)[echoed.id] == "assistant_said"


def test_a_memory_whose_every_source_was_corrected_is_orphaned(bundle: ServiceBundle) -> None:
    source = turn(bundle, "I live in Leeds")
    stale = remember(bundle, "The user lives in Leeds.", source)
    # A correction that is not re-derived yet: the source is superseded, the memory still active.
    bundle.repository.revise_observation(SCOPE, source.id, "user: I live in York\nassistant: Noted.")
    if stale.id not in {m.id for m in bundle.repository.list_memories(SCOPE)}:
        pytest.skip("this backend withdraws derived memories on revise; nothing can be orphaned this way")
    assert verdicts(bundle)[stale.id] == "orphaned"


def test_a_fact_a_later_turn_replaces_is_outdated_and_names_that_turn(bundle: ServiceBundle) -> None:
    old = remember(bundle, "The user lives in Leeds.", turn(bundle, "I live in Leeds", day=0))
    later = turn(bundle, "I moved to York", day=30)
    report = ReplayCheckService(bundle.repository).check(SCOPE, exclude_kinds=MARKER_KINDS, dry_run=True)
    (finding,) = [f for f in report.findings if f.memory_id == old.id]
    assert (finding.verdict, finding.observation_id, finding.slot) == ("outdated", later.id, "home")


# -- what it must leave alone ---------------------------------------------------------------------


def test_an_earlier_turn_never_outdates_a_later_fact(bundle: ServiceBundle) -> None:
    turn(bundle, "I live in Leeds", day=0)
    current = remember(bundle, "The user lives in York.", turn(bundle, "I moved to York", day=30))
    assert current.id not in verdicts(bundle)


def test_an_additive_fact_is_not_outdated_by_another_value(bundle: ServiceBundle) -> None:
    likes = remember(bundle, "The user works at Starling.", turn(bundle, "I work at Starling", day=0))
    turn(bundle, "I also work at Monzo", day=10)
    assert likes.id not in verdicts(bundle)


def test_a_memory_already_closed_is_not_reported_as_outdated(bundle: ServiceBundle) -> None:
    old = remember(bundle, "The user lives in Leeds.", turn(bundle, "I live in Leeds", day=0))
    new = remember(bundle, "The user lives in York.", turn(bundle, "I moved to York", day=30))
    assert bundle.repository.close_memory(SCOPE, old.id, valid_until=T0 + timedelta(days=30), replaced_by_id=new.id)
    assert old.id not in verdicts(bundle)


def test_the_anchor_checks_skip_kinds_that_do_not_state_a_user_fact(bundle: ServiceBundle) -> None:
    summary = remember(bundle, "Session about Kubernetes upgrades.", turn(bundle, "help me upgrade"), kind="episode")
    assert summary.id not in verdicts(bundle)


# -- it proposes, never changes -------------------------------------------------------------------


def test_no_memory_changes_and_a_dry_run_writes_nothing(bundle: ServiceBundle) -> None:
    remember(bundle, "The user owns a Tesla.", turn(bundle, "I drink a lot of tea"))
    before = [m.model_dump() for m in bundle.repository.list_memories(SCOPE)]
    audit_before = len(bundle.repository.list_audit(SCOPE))
    report = ReplayCheckService(bundle.repository).check(SCOPE, exclude_kinds=MARKER_KINDS, dry_run=True)
    assert report.findings and not report.review_marker_ids
    assert [m.model_dump() for m in bundle.repository.list_memories(SCOPE)] == before
    assert len(bundle.repository.list_audit(SCOPE)) == audit_before


def test_a_real_run_writes_one_marker_and_an_audit_row_without_content(bundle: ServiceBundle) -> None:
    misfiled = remember(bundle, "The user owns a Tesla.", turn(bundle, "I drink a lot of tea"))
    report = ReplayCheckService(bundle.repository).check(SCOPE, exclude_kinds=MARKER_KINDS)
    markers = [m for m in bundle.repository.list_memories(SCOPE) if m.kind == REPLAY_MARKER_KIND]
    assert [m.id for m in markers] == report.review_marker_ids
    (row,) = [r for r in bundle.repository.list_audit(SCOPE) if r.action == "replay.report"]
    assert row.target_id == markers[0].id
    dumped = json.dumps(row.metadata)
    assert misfiled.id in dumped and "Tesla" not in dumped and "tea" not in dumped
    # The misfiled memory itself is untouched.
    assert bundle.repository.get_memory(SCOPE, misfiled.id).content == "The user owns a Tesla."


def test_the_marker_is_a_maintenance_record_and_the_pass_converges(bundle: ServiceBundle) -> None:
    remember(bundle, "The user owns a Tesla.", turn(bundle, "I drink a lot of tea"))
    service = ReplayCheckService(bundle.repository)
    first = service.check(SCOPE, exclude_kinds=MARKER_KINDS)
    second = service.check(SCOPE, exclude_kinds=MARKER_KINDS)
    assert REPLAY_MARKER_KIND in MARKER_KINDS
    assert first.checked == second.checked == 1
    assert first.review_marker_ids == second.review_marker_ids  # same findings: the same marker, not another
    hits = bundle.service.search(SCOPE, query="replay review memories checked")
    assert REPLAY_MARKER_KIND not in json.dumps(hits, default=lambda hit: getattr(hit, "__dict__", str(hit)))


# -- reachable ------------------------------------------------------------------------------------


def test_replay_is_a_dream_mode_but_not_queued_by_default(bundle: ServiceBundle) -> None:
    assert "replay" in DREAM_MODES and "replay" not in DEFAULT_TICK_MODES
    misfiled = remember(bundle, "The user owns a Tesla.", turn(bundle, "I drink a lot of tea"))
    worker = DerivationWorker(bundle.repository, bundle.derivation, bundle.projection)
    summary = worker.dream(Job(scope=SCOPE, kind="dream", payload={"mode": "replay"}), markers_out=True)
    assert summary["verdicts"]["unsupported"] == 1 and summary["memories_checked"] == 1
    assert misfiled.id in json.dumps([r.metadata for r in bundle.repository.list_audit(SCOPE)])


def test_grounded_is_unchanged_by_the_shared_anchor_check() -> None:
    assert holds("The user owns a Tesla.", "I bought a tesla") and grounded(
        "The user owns a Tesla.", "I bought a tesla"
    )
    pasted = "Q: a\nA: b\nQ: c\nA: Tesla"
    assert holds("The user owns a Tesla.", pasted) and not grounded("The user owns a Tesla.", pasted)
    assert not holds("The user owns a Tesla.", "I drink tea")
