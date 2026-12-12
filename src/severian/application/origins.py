"""Origin labels (M-1) for rows written before labels existed.

Live writes are labelled at the write boundary (``MemoryService.ingest_observation(origin=...)``). These rules label
older rows from what each row itself records, for ``severian label-origins``. They judge only what was certainly
written through the Hermes provider, with the rules its live path uses; imported history (Mnemosyne, migrations,
bootstrap files) stays unknown, and unknown is never hidden.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from severian.application.markers import MARKER_KINDS
from severian.application.message_units import MESSAGE_UNIT_KIND, unit_speaker
from severian.application.userfacts import turn_origin
from severian.domain.models import (
    ASSISTANT,
    PROGRAM,
    TOOL,
    UNKNOWN_ORIGIN,
    Memory,
    Observation,
    inherited_origin,
    normalize_origin,
    unit_origin,
)

__all__ = ["legacy_memory_origin", "legacy_observation_origin"]

_HERMES_PROVIDER = "severian"
_MNEMOSYNE = "mnemosyne"
# ``[Mnemosyne working 2026-07-18] [USER] ...`` (or ``[ASSISTANT]``): an imported message and whose seat it was in.
_MNEMOSYNE_ROW = re.compile(r"\[Mnemosyne [a-z]+ [^\]]*\]\s*\[(USER|ASSISTANT)\]\s*")


def legacy_observation_origin(observation: Observation) -> str:
    """Who wrote an unlabelled observation, judged from its own record.

    - A delegation the provider recorded: ``tool`` (a delegation's result is a tool's output).
    - A turn the provider saved (it always records the chat it came from): the live rule, ``turn_origin``.
    - Anything else the provider wrote has no chat: the agent's own ingest tool, so ``assistant``.
    - Everything not written through the provider: ``unknown``.
    """
    source = observation.source or {}
    if source.get("import") == _MNEMOSYNE:
        return _imported_origin(observation.content)
    if source.get("provider") != _HERMES_PROVIDER:
        return UNKNOWN_ORIGIN
    if source.get("event") == "delegation":
        return TOOL
    if source.get("session_id"):
        return turn_origin(observation.content, source, conversation=True)
    return ASSISTANT


def _imported_origin(content: str) -> str:
    """History imported from the old memory system (Mnemosyne): ``[Mnemosyne <tier> <date>] [USER] text`` is a
    message in the user's seat, judged by the live turn rules (a Hermes notice is a program's); ``[ASSISTANT]`` is the
    assistant's. Anything else (the old system's own notes, conversation summaries) cannot be judged: unknown."""
    match = _MNEMOSYNE_ROW.match(content)
    if match is None:
        return UNKNOWN_ORIGIN
    if match.group(1) == "ASSISTANT":
        return ASSISTANT
    return turn_origin(f"user: {content[match.end():]}", {"turn": 1}, conversation=True)


def legacy_memory_origin(memory: Memory, source_origins: Iterable[str]) -> str:
    """Who wrote what an unlabelled memory was derived from, by the rules live derivation now applies."""
    if memory.kind in MARKER_KINDS:  # Severian's own maintenance notes (``severian.application.markers``)
        return PROGRAM
    origins = [normalize_origin(origin) for origin in source_origins]
    if memory.kind == MESSAGE_UNIT_KIND and len(origins) == 1:
        return unit_origin(origins[0], unit_speaker(memory.content) or "")
    return inherited_origin(origins) or UNKNOWN_ORIGIN

