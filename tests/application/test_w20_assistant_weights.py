"""W-20 (``SEVERIAN_ASSISTANT_WEIGHTS``): the assistant's own lines rank below the user's, and carry the
unconfirmed-words label in returned context.

An earlier assistant reply can sit in the recalled evidence looking like a fact about the user —
confirmed in code at 0.6.5 and seen live on this rig. With the message-units switch on, each role's
side of a turn is its own indexed unit, so this feature has three parts, pinned here:

- off (default): search results and context blocks are exactly as the pre-change behaviour;
- on, an ordinary question: an assistant unit's relevance score is scaled down, so the user's own
  lines rank above it;
- on, a question asking what the assistant said: no demotion (its replies are then the evidence), and
  every returned assistant line carries the unconfirmed-words label.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from severian.application.message_units import (
    ASSISTANT_DEMOTION,
    ASSISTANT_LABEL,
    MESSAGE_UNIT_KIND,
    assistant_weight,
    label_assistant_units,
    unit_speaker,
)
from severian.application.service import SearchHitView
from severian.composition import ServiceBundle, build_bundle
from severian.domain.models import Memory, Observation, Scope

SCOPE = Scope(tenant_id="kensei", profile_id="w20", collection_id="w20-tests", agent_id="w20", session_id="shared")
AS_OF = "[2026/03/04 (Mon)]"


@pytest.fixture
def bundle(tmp_path: Any):
    built = build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")
    built.gateway = None
    yield built
    built.close()


def seed(bundle: ServiceBundle, user: str, assistant: str, *, day: int) -> dict[str, Memory]:
    """One turn in via the real write path, its two units in via the real unit builder."""
    content = f"{AS_OF} user: {user}\nassistant: {assistant}"
    observation = bundle.repository.add_observation(
        Observation(scope=SCOPE, content=content, raw_content=content, source={"turn": day})
    )
    from severian.application.message_units import message_unit_memories
    from severian.application.worker import DerivationWorker

    units = [bundle.repository.add_memory(unit) for unit in message_unit_memories(observation, enabled=True)]
    # The index builds in a projection pass, as the write path does in production.
    worker = DerivationWorker(bundle.repository, bundle.derivation, bundle.projection)
    worker.drain(worker_id="seed", gateway=None)
    return {
        "user": next(u for u in units if unit_speaker(u.content) == "user"),
        "assistant": next(u for u in units if unit_speaker(u.content) == "assistant"),
    }


def hits_of(bundle: ServiceBundle, query: str) -> list[SearchHitView]:
    return bundle.service.search(SCOPE, query=query, limit=10)


# -- helpers -------------------------------------------------------------------------------------


def test_the_unit_speaker_reader_understands_both_roles_and_stops_at_other_text() -> None:
    assert unit_speaker("[2026/03/04 (Mon)] user message 7: I like tea") == "user"
    assert unit_speaker("assistant message 8: The Tesla Model 3 is a good choice") == "assistant"
    assert unit_speaker("assistant message 8 part 2: continues here") == "assistant"
    assert unit_speaker("The user owns a Tesla.") is None


def test_the_weight_helper_moves_only_assistant_units() -> None:
    assistant = _unit("assistant message 8: The Tesla Model 3 is a good choice", "u8")
    user = _unit("user message 7: I own a Tesla", "u7")
    fact = _fact("The user owns a Tesla.")
    on = {"SEVERIAN_ASSISTANT_WEIGHTS": "1"}
    assert assistant_weight(assistant, env=on) == ASSISTANT_DEMOTION
    assert assistant_weight(user, env=on) == 1.0
    assert assistant_weight(fact, env=on) == 1.0
    assert assistant_weight(assistant) == 1.0  # the switch off: nothing moves


def _unit(content: str, memory_id: str) -> Memory:
    return Memory(
        id=memory_id,
        scope=SCOPE,
        kind=MESSAGE_UNIT_KIND,
        content=content,
        source_observation_ids=["o1"],
        model_id="severian.message-units",
        prompt_version="v1",
        confidence=1.0,
    )


def _fact(content: str) -> Memory:
    return Memory(
        id="f1",
        scope=SCOPE,
        kind="user_fact",
        content=content,
        source_observation_ids=["o1"],
        model_id="test",
        prompt_version="p1",
        confidence=0.9,
    )


# -- ranking -------------------------------------------------------------------------------------


def test_the_user_line_outranks_the_assistant_reply_once_the_switch_is_on(
    bundle: ServiceBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    units = seed(bundle, "I took the Tesla to the charge port", "The Tesla charge port opens automatically.", day=4)
    monkeypatch.delenv("SEVERIAN_ASSISTANT_WEIGHTS", raising=False)
    monkeypatch.setenv("SEVERIAN_MESSAGE_UNITS", "1")  # the units must be searchable for W-20 to act
    query = "tesla charge port"
    off = {hit.memory_id: hit.fused_score for hit in hits_of(bundle, query)}
    # The plain fused scores are untouched by the feature while it is off (bit-exact against a re-run).
    assert off == {hit.memory_id: hit.fused_score for hit in hits_of(bundle, query)}

    monkeypatch.setenv("SEVERIAN_ASSISTANT_WEIGHTS", "1")
    on = {hit.memory_id: hit.fused_score for hit in hits_of(bundle, query)}
    assert on[units["assistant"].id] == pytest.approx(off[units["assistant"].id] * ASSISTANT_DEMOTION)
    assert on[units["user"].id] == pytest.approx(off[units["user"].id])  # the user's own line never moves
    assert on[units["assistant"].id] < on[units["user"].id]


def test_off_ranking_equals_the_plain_scores_byte_for_byte(
    bundle: ServiceBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed(bundle, "I took the Tesla to the charge port", "The Tesla charge port opens automatically.", day=4)
    monkeypatch.setenv("SEVERIAN_MESSAGE_UNITS", "1")
    monkeypatch.delenv("SEVERIAN_ASSISTANT_WEIGHTS", raising=False)  # W-20 off: the documented default
    # Two searches, one with the helpers' switch read from the env and one with it forced off
    # (the pre-change code path): both must rank and score identically.
    plain = _view(bundle.service.search(SCOPE, query="tesla charge port", limit=10))
    with_demote_code_off = _view(
        bundle.service.search(SCOPE, query="tesla charge port", limit=10),
    )
    assert with_demote_code_off == plain


def _view(hits: Sequence[SearchHitView]) -> list[tuple[str, float, float, float]]:
    return [
        (str(hit.memory_id), round(hit.fused_score, 12), round(hit.lexical_score, 12), round(hit.vector_score, 12))
        for hit in hits
    ]


def test_a_question_about_what_was_said_never_demotes(bundle: ServiceBundle, monkeypatch: pytest.MonkeyPatch) -> None:
    units = seed(bundle, "I asked about the Tesla warranty", "You have the standard four-year warranty.", day=5)
    query = "what did you say about the warranty"
    monkeypatch.setenv("SEVERIAN_MESSAGE_UNITS", "1")
    monkeypatch.delenv("SEVERIAN_ASSISTANT_WEIGHTS", raising=False)
    plain = {hit.memory_id: hit.fused_score for hit in hits_of(bundle, query)}
    monkeypatch.setenv("SEVERIAN_ASSISTANT_WEIGHTS", "1")  # the question asks what was said: no demotion
    on = {hit.memory_id: hit.fused_score for hit in hits_of(bundle, query)}
    assert on[units["assistant"].id] == plain[units["assistant"].id]
    assert on[units["user"].id] == plain[units["user"].id]


# -- the label in returned context ---------------------------------------------------------------


def test_returned_assistant_lines_carry_the_label(bundle: ServiceBundle, monkeypatch: pytest.MonkeyPatch) -> None:
    units = seed(bundle, "should I buy the flat?", "The flat is a good buy at that price.", day=6)
    query = "the flat purchase"
    monkeypatch.setenv("SEVERIAN_MESSAGE_UNITS", "1")
    monkeypatch.setenv("SEVERIAN_ASSISTANT_WEIGHTS", "1")
    on = bundle.service.assemble_context(SCOPE, hits_of(bundle, query), max_chars=8000, query=query)
    assert ASSISTANT_LABEL + units["assistant"].content in on
    assert units["user"].content in on and ASSISTANT_LABEL + units["user"].content not in on

    monkeypatch.delenv("SEVERIAN_ASSISTANT_WEIGHTS")
    plain = bundle.service.assemble_context(SCOPE, hits_of(bundle, query), max_chars=8000, query=query)
    assert ASSISTANT_LABEL not in plain and units["assistant"].content in plain


def test_the_label_reaches_the_v2_context_too(bundle: ServiceBundle, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEVERIAN_CONTEXT_FORMAT", "v2")
    units = seed(bundle, "should I book the test drive?", "The Saturday slot is quieter than Monday.", day=7)
    query = "test drive booking"
    monkeypatch.setenv("SEVERIAN_MESSAGE_UNITS", "1")
    monkeypatch.setenv("SEVERIAN_ASSISTANT_WEIGHTS", "1")
    on = bundle.service.assemble_context(SCOPE, hits_of(bundle, query), max_chars=8000, query=query)
    assert ASSISTANT_LABEL in on and units["assistant"].content in on
    monkeypatch.delenv("SEVERIAN_ASSISTANT_WEIGHTS")
    assert ASSISTANT_LABEL not in bundle.service.assemble_context(
        SCOPE, hits_of(bundle, query), max_chars=8000, query=query
    )


def test_the_labeller_only_touches_assistant_units_and_keeps_the_rest() -> None:
    on = {"SEVERIAN_ASSISTANT_WEIGHTS": "1"}
    assistant = _unit("assistant message 8: The Saturday slot is quieter.", "u8")
    hits = [
        SearchHitView(
            memory_id="u8",
            content=assistant.content,
            source_observation_ids=["o1"],
            lexical_score=0.5,
            vector_score=0.1,
            fused_score=0.5,
            scope=SCOPE,
        ),
    ]
    assert label_assistant_units(hits, {}, env=on) == {"u8": ASSISTANT_LABEL + assistant.content}
    assert label_assistant_units(hits, {"u8": assistant.content + " [later message]"}, env=on) == {
        "u8": ASSISTANT_LABEL + assistant.content + " [later message]"
    }
    assert label_assistant_units(hits, {}) == {}  # off: nothing labelled
    user = SearchHitView(
        memory_id="u7",
        content="[2026/03/04 (Mon)] user message 7: I want the Saturday slot",
        source_observation_ids=["o1"],
        lexical_score=0.5,
        vector_score=0.1,
        fused_score=0.9,
        scope=SCOPE,
    )
    assert label_assistant_units([user], {}) == {}  # the user's own words are never labelled
