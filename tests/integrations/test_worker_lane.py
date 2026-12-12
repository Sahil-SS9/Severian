"""M-4: the worker memory lane.

A worker session (Hermes's kanban board and cron, and any platform the operator names: ``machine_platforms``) gets a
short briefing at its first recall: the most relevant current facts for its task from the main profile's memory
(``SEVERIAN_WORKER_BRIEFING_PROFILE``; same tenant only; capped at ``SEVERIAN_WORKER_BRIEFING_CHARS``, default 1,500).
It keeps what it marks with ``severian_ingest(..., finding=true)``: saved as the assistant's, with its kanban task id.
Its dispatch prompt and transcript are stored for audit and are not searchable (M-2: a program's turns).
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from severian.application.worker import DerivationWorker
from severian.application.workerlane import BRIEFING_HEADER
from severian.composition import ServiceBundle, build_bundle
from severian.domain.models import ASSISTANT, PROGRAM, Scope
from severian.integrations.hermes import SeverianMemoryProvider

MAIN = dict(tenant_id="kensei", profile_id="default", collection_id="profile", agent_id="default")
WORKER = dict(tenant_id="kensei", profile_id="octacon-backend", collection_id="profile", agent_id="octacon-backend")
FACT = "The release deploy window is Thursday 14:00 UTC and needs a rollback plan."


@pytest.fixture
def bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[ServiceBundle]:
    for name in [n for n in os.environ if n.startswith("SEVERIAN_") or n == "HERMES_KANBAN_TASK"]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("SEVERIAN_WORKER_BRIEFING_PROFILE", "default")
    made = build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")
    main = SeverianMemoryProvider(service=made.service, gateway=made.gateway)
    main.initialize(session_id="shared", platform="discord", **MAIN)
    main.sync_turn(FACT, "Noted.")
    main.sync_turn("I had pasta for lunch.", "Nice.")
    _drain(made)
    yield made
    made.close()


def _drain(bundle: ServiceBundle) -> None:
    DerivationWorker(bundle.repository, bundle.derivation, bundle.projection).drain(gateway=bundle.gateway)


def _worker(bundle: ServiceBundle, platform: str = "kanban", **scope: str) -> SeverianMemoryProvider:
    provider = SeverianMemoryProvider(service=bundle.service, gateway=bundle.gateway, max_context_chars=4000)
    provider.initialize(session_id="shared", platform=platform, **(scope or WORKER))
    return provider


def test_a_worker_is_briefed_once_from_the_main_profile(bundle: ServiceBundle) -> None:
    worker = _worker(bundle)
    first = worker.prefetch("Plan the release deploy and its rollback", session_id="shared")
    assert first.startswith(BRIEFING_HEADER.format(profile="default"))
    assert "deploy window is Thursday" in first
    assert "pasta" not in first or first.index("deploy window") < first.index("pasta")  # most relevant first
    second = worker.prefetch("Plan the release deploy and its rollback", session_id="shared")
    assert BRIEFING_HEADER.format(profile="default") not in second


def test_the_briefing_is_capped(bundle: ServiceBundle, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEVERIAN_WORKER_BRIEFING_CHARS", "300")
    first = _worker(bundle).prefetch("Plan the release deploy and its rollback", session_id="shared")
    header = BRIEFING_HEADER.format(profile="default")
    briefing = first.split("\n\n" + "[", 1)[0] if first.count(header) else ""
    assert len(first) <= 4000 and header in first
    assert len(briefing) <= len(header) + 1 + 300


def test_no_briefing_outside_worker_sessions_or_without_the_switch(
    bundle: ServiceBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    header = BRIEFING_HEADER.format(profile="default")
    assert header not in _worker(bundle, platform="discord").prefetch("Plan the release deploy", session_id="shared")
    monkeypatch.delenv("SEVERIAN_WORKER_BRIEFING_PROFILE")
    assert header not in _worker(bundle).prefetch("Plan the release deploy", session_id="shared")


def test_the_briefing_never_crosses_a_tenant(bundle: ServiceBundle) -> None:
    other = dict(WORKER, tenant_id="someone-else")
    block = _worker(bundle, **other).prefetch("Plan the release deploy and its rollback", session_id="shared")
    assert "deploy window is Thursday" not in block


def test_a_marked_finding_is_kept_as_the_assistants_with_its_task(
    bundle: ServiceBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_0badc0de")
    worker = _worker(bundle)
    worker.sync_turn("work kanban task t_0badc0de", "Starting.")
    worker.sync_turn("[kanban] Task t_0badc0de moved to running", "Reading the code now; the zorblax cache is stale.")
    scope_args = {**WORKER, "session_id": "shared"}
    result = json.loads(worker.handle_tool_call("severian_ingest", {
        **scope_args, "content": "Finding: the zorblax cache must be cleared before each deploy.", "finding": True}))
    _drain(bundle)
    scope = Scope(**scope_args)
    saved = bundle.repository.get_observation(scope, result["observation_id"])
    assert saved.origin == ASSISTANT
    assert saved.source["event"] == "finding" and saved.source["task_id"] == "t_0badc0de"
    found = "\n".join(h.content for h in bundle.service.search(scope, query="zorblax cache", limit=10))
    assert "must be cleared before each deploy" in found  # the marked finding is searchable
    assert "Reading the code now" not in found  # the transcript is kept for audit, not for search
    assert {o.origin for o in bundle.repository.list_observations(scope) if o.id != saved.id} == {PROGRAM}


def test_a_worker_is_told_how_to_keep_a_finding(bundle: ServiceBundle) -> None:
    assert "finding=true" in _worker(bundle).system_prompt_block()
    assert "finding=true" not in _worker(bundle, platform="discord").system_prompt_block()


# -- review findings P3-R3: the briefing stays inside the budget, belongs to its session, and the hint is true -------


def test_the_briefing_never_takes_the_block_past_the_budget(
    bundle: ServiceBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SEVERIAN_WORKER_BRIEFING_CHARS", "8000")
    for budget in (300, 1000, 2500):
        provider = SeverianMemoryProvider(service=bundle.service, gateway=bundle.gateway, max_context_chars=budget)
        provider.initialize(session_id="shared", platform="kanban", **WORKER)
        block = provider.prefetch("Plan the release deploy and its rollback", session_id="shared")
        assert len(block) <= budget, (budget, len(block))


def test_a_recall_for_another_session_does_not_use_up_the_briefing(bundle: ServiceBundle) -> None:
    from severian.integrations.hermes import ScopeNotEstablishedError

    worker = _worker(bundle)
    with pytest.raises(ScopeNotEstablishedError):  # refused, as any other session's recall is
        worker.prefetch("Plan the release deploy and its rollback", session_id="some-other-session")
    assert BRIEFING_HEADER.format(profile="default") in worker.prefetch(
        "Plan the release deploy and its rollback", session_id="shared")


def test_the_hint_only_promises_what_is_true(bundle: ServiceBundle, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEVERIAN_INDEX_PROGRAM_TURNS", "1")
    block = _worker(bundle).system_prompt_block()
    assert "finding=true" in block and "not searchable" not in block
