"""M-1 backfill rules: a label for each row written before labels existed, from what the row itself records.

Only what was certainly written through the Hermes provider is judged; imported history (Mnemosyne, migrations,
bootstrap files) stays unknown, and unknown is never hidden.
"""

from __future__ import annotations

from severian.application.origins import legacy_memory_origin, legacy_observation_origin
from severian.domain.models import ASSISTANT, MIXED, PERSON, PROGRAM, TOOL, UNKNOWN_ORIGIN, Memory, Observation, Scope

SCOPE = Scope(tenant_id="t", profile_id="p", collection_id="c", agent_id="a", session_id="s")
HERMES = {"provider": "severian", "provider_version": "0.6.7", "session_id": "20261201_101010_ab"}


def _obs(content: str, **source: object) -> Observation:
    return Observation(scope=SCOPE, content=content, source=dict(source))


def _mem(kind: str, content: str = "x", origin: str = "") -> Memory:
    return Memory(scope=SCOPE, kind=kind, content=content, source_observation_ids=["o"], model_id="m",
                  prompt_version="v", confidence=1.0, origin=origin)


def test_hermes_turns_are_judged_like_live_ones() -> None:
    assert legacy_observation_origin(_obs("user: I moved to Leeds.\nassistant: Noted.", **HERMES)) == PERSON
    assert legacy_observation_origin(_obs("I moved to Leeds.", **HERMES)) == PERSON  # no reply yet, no turn number
    notice = "user: [IMPORTANT: Background process x]\nassistant: ok"
    assert legacy_observation_origin(_obs(notice, **HERMES)) == PROGRAM
    assert legacy_observation_origin(_obs("user: anything\nassistant: ok", **HERMES, platform="kanban")) == PROGRAM


def test_the_providers_other_writes() -> None:
    assert legacy_observation_origin(
        _obs("delegated task: x\ndelegated result: y", **HERMES, event="delegation")) == TOOL
    # The agent's own ingest tool records the provider but no chat: the agent wrote it.
    assert legacy_observation_origin(_obs("Agent note.", provider="severian")) == ASSISTANT


def test_imported_history_stays_unknown() -> None:
    assert legacy_observation_origin(_obs("[USER] hello", import_="mnemosyne", mnemosyne_id="1",
                                          table="working_memory", mnemosyne_source="conversation")) == UNKNOWN_ORIGIN
    assert legacy_observation_origin(_obs("user: hi\nassistant: hello", migrated_from="x")) == UNKNOWN_ORIGIN
    bootstrap = _obs("SOUL.md text", event="direct_bootstrap_activation", uri="f")
    assert legacy_observation_origin(bootstrap) == UNKNOWN_ORIGIN


def test_memories_follow_their_sources() -> None:
    unit = "[2026/12/01 (Tue) 10:00] {} message 3: text"
    assert legacy_memory_origin(_mem("message_unit", unit.format("user")), [PERSON]) == PERSON
    assert legacy_memory_origin(_mem("message_unit", unit.format("assistant")), [PERSON]) == ASSISTANT
    assert legacy_memory_origin(_mem("message_unit", unit.format("assistant")), [PROGRAM]) == PROGRAM
    assert legacy_memory_origin(_mem("fact"), [PROGRAM]) == PROGRAM
    assert legacy_memory_origin(_mem("user_fact"), [PERSON]) == PERSON
    assert legacy_memory_origin(_mem("episode"), [PERSON, PROGRAM]) == MIXED
    assert legacy_memory_origin(_mem("consolidated"), [PERSON]) == PROGRAM  # a merge note names ids, nothing else
    assert legacy_memory_origin(_mem("fact"), [UNKNOWN_ORIGIN]) == UNKNOWN_ORIGIN
    assert legacy_memory_origin(_mem("curation_review"), [PERSON]) == PROGRAM  # Severian's own note


def test_every_maintenance_marker_is_labelled_program() -> None:
    from severian.application.markers import MARKER_KINDS

    assert MARKER_KINDS == {"retention_archive", "curation_review", "consolidated", "replay_review"}
    assert {legacy_memory_origin(_mem(kind), [PERSON]) for kind in MARKER_KINDS} == {PROGRAM}
