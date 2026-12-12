"""M-3: recalled text is handed over as data, each item labelled with who wrote it.

``SEVERIAN_CONTEXT_ORIGIN=0`` restores the 0.6.8 block byte for byte; the reference layout below is 0.6.8's, copied,
so a change that only shows when everything fits is caught too.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from severian.application.compactcites import frame
from severian.application.originlabels import DATA_HEADER, origin_tag
from severian.application.retrieval import ContextAssembler, RetrievalResult
from severian.domain.models import ASSISTANT, PERSON, PROGRAM, Memory, Scope

SCOPE = Scope(tenant_id="t", profile_id="p", collection_id="c", agent_id="a", session_id="s")
BUDGETS = (40, 300, 1500, 4000, 8000, 200_000)


def _results() -> list[RetrievalResult]:
    rows = [("user: I moved to Leeds last week.\nassistant: Noted.", PERSON),
            ("assistant message 3: The move went well.", ASSISTANT),
            ("An old note with no label at all.", ""),
            ("A merged summary.", "mixed")]
    return [RetrievalResult(memory=Memory(id=f"m{n}", scope=SCOPE, kind="fact", content=text,
                                           source_observation_ids=[f"o{n}"], model_id="m", prompt_version="v",
                                           confidence=1.0, origin=origin),
                            source_observation_ids=[f"o{n}"], lexical_score=1.0, vector_score=1.0, fused_score=1.0)
            for n, (text, origin) in enumerate(rows)]


def _old_block(results: Sequence[RetrievalResult], limit: int, *, compact: bool) -> str:
    """0.6.8's ContextAssembler.assemble with no note, no trim and no sufficiency line, copied."""
    frames = [frame(r.memory.id, r.source_observation_ids, compact=compact) for r in results]
    blocks, used = [], 0
    for (prefix, suffix), text in zip(frames, [r.memory.content for r in results], strict=True):
        available = limit - used - len(prefix) - len(suffix) - 2
        if available <= 0:
            break
        block = f"{prefix}{text[:available]}{suffix}"
        blocks.append(block)
        used += len(block) + 2
    return "\n\n".join(blocks)


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("budget", BUDGETS)
def test_off_is_the_old_block_byte_for_byte(budget: int, compact: bool) -> None:
    results = _results()
    got = ContextAssembler(max_chars=budget).assemble(results, compact_cites=compact, origins=False,
                                                      sufficiency=False)
    assert got == _old_block(results, budget, compact=compact)


@pytest.mark.parametrize("budget", BUDGETS[1:])
def test_on_states_once_that_it_is_data_and_labels_every_item(budget: int) -> None:
    block = ContextAssembler(max_chars=budget).assemble(_results(), compact_cites=True, origins=True,
                                                        sufficiency=False)
    assert len(block) <= budget
    assert block.startswith(DATA_HEADER) and block.count(DATA_HEADER) == 1
    items = block.split("\n\n")[1:]
    assert items
    for item, origin in zip(items, ["person", "assistant", "unknown", "mixed"], strict=False):
        assert origin_tag(origin) in item  # an unlabelled row says unknown; nothing renders without an origin
    if budget >= 4000:
        assert len(items) == 4


def test_a_budget_too_small_for_the_statement_shows_nothing_rather_than_unlabelled_items() -> None:
    assert ContextAssembler(max_chars=40).assemble(_results(), origins=True, sufficiency=False) == ""


def test_origin_tags() -> None:
    assert origin_tag(PERSON) == "[from person] "
    assert origin_tag("") == "[from unknown] "
    assert origin_tag(PROGRAM) == "[from program] "
    assert origin_tag("robot") == "[from unknown] "


# -- through the service and the Hermes provider ---------------------------------------------------------------------


@pytest.fixture
def bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[object]:
    from severian.composition import build_bundle

    for name in [n for n in os.environ if n.startswith("SEVERIAN_")]:
        monkeypatch.delenv(name)
    made = build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")
    yield made
    made.close()


def _save(bundle: object, scope: Scope, text: str, origin: str) -> None:
    from severian.application.worker import DerivationWorker

    bundle.service.ingest_observation(scope, content=text, source={"session_id": "c1", "turn": 1},  # type: ignore[attr-defined]
                                      origin=origin)
    DerivationWorker(bundle.repository, bundle.derivation, bundle.projection).drain(  # type: ignore[attr-defined]
        gateway=bundle.gateway)  # type: ignore[attr-defined]


def test_the_provider_states_it_once_even_with_bootstrap_notes(bundle: object) -> None:
    from severian.integrations.hermes import SeverianMemoryProvider

    scope = Scope(tenant_id="kensei", profile_id="light", collection_id="profile", agent_id="light",
                  session_id="shared")
    boot = scope.model_copy(update={"collection_id": "bootstrap"})
    _save(bundle, scope, "user: My kayak is red.\nassistant: Noted.", PERSON)
    _save(bundle, boot, "Kayak care: rinse after salt water.", "unknown")
    provider = SeverianMemoryProvider(service=bundle.service, gateway=bundle.gateway,  # type: ignore[attr-defined]
                                      max_context_chars=4000)
    provider.initialize(session_id="shared", tenant_id="kensei", profile_id="light", collection_id="profile",
                        agent_id="light")
    block = provider.prefetch("kayak", session_id="shared")
    assert block.count(DATA_HEADER) == 1
    assert origin_tag(PERSON) in block and origin_tag("unknown") in block


def test_the_switch_off_restores_the_providers_block(bundle: object, monkeypatch: pytest.MonkeyPatch) -> None:
    from severian.integrations.hermes import SeverianMemoryProvider

    scope = Scope(tenant_id="kensei", profile_id="light", collection_id="profile", agent_id="light",
                  session_id="shared")
    _save(bundle, scope, "user: My kayak is red.\nassistant: Noted.", PERSON)
    monkeypatch.setenv("SEVERIAN_CONTEXT_ORIGIN", "0")
    provider = SeverianMemoryProvider(service=bundle.service, gateway=bundle.gateway,  # type: ignore[attr-defined]
                                      max_context_chars=4000)
    provider.initialize(session_id="shared", tenant_id="kensei", profile_id="light", collection_id="profile",
                        agent_id="light")
    block = provider.prefetch("kayak", session_id="shared")
    assert DATA_HEADER not in block and "[from " not in block and "kayak" in block


# -- the v2 block (SEVERIAN_CONTEXT_FORMAT=v2) ---------------------------------------------------------------------


def test_v2_labels_every_note_and_states_it_once_and_off_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    from severian.application.context_v2 import ContextItem, ContextV2Assembler

    items = [ContextItem(content="I moved to Leeds.", state="current", origin=PERSON),
             ContextItem(content="old note", state="current")]
    monkeypatch.delenv("SEVERIAN_CONTEXT_ORIGIN", raising=False)
    on = ContextV2Assembler(max_chars=4000).assemble(items)
    assert on.startswith(DATA_HEADER) and on.count(DATA_HEADER) == 1
    assert "1. [current, from person]" in on and "2. [current, from unknown]" in on
    monkeypatch.setenv("SEVERIAN_CONTEXT_ORIGIN", "0")
    off = ContextV2Assembler(max_chars=4000).assemble(items)
    assert DATA_HEADER not in off and "from person" not in off and "1. [current] I moved to Leeds." in off


def test_with_the_fill_and_the_disagreement_note_every_item_is_still_labelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from severian.composition import build_bundle

    for name in [n for n in os.environ if n.startswith("SEVERIAN_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("SEVERIAN_FILL_BUDGET", "1")  # read when the service is built
    bundle = build_bundle(database=tmp_path / "f.db", fts=tmp_path / "f.fts", vectors=tmp_path / "f.vec")
    scope = Scope(tenant_id="kensei", profile_id="light", collection_id="profile", agent_id="light",
                  session_id="shared")
    for number, said in enumerate(["The office is in Leeds.", "I had pasta for lunch.",
                                   "The office is not in Leeds, it moved to York."], 1):
        _save(bundle, scope, f"[2026/12/0{number} (Tue) 10:00] user: {said}\nassistant: Okay.", PERSON)
    hits = bundle.service.search(scope, query="Where is the office?", limit=2)  # type: ignore[attr-defined]
    block = bundle.service.assemble_context(scope, hits, max_chars=4000,  # type: ignore[attr-defined]
                                            query="Where is the office?")
    assert block.count(DATA_HEADER) == 1 and block.startswith(DATA_HEADER)
    items = [b for b in block.split("\n\n")[1:] if b.startswith("[") and not b.startswith("Memories that disagree")]
    assert len(items) >= 3  # the two hits and at least one filled neighbour
    assert all("[from person]" in item for item in items)
    assert len(block) <= 4000
    bundle.close()
