"""M-2: memories written only by programs stay out of the search indexes and out of every recall surface.

One rule, used by every path that writes index rows (the projection, ``rebuild-vectors``, the message-unit backfill),
every recall surface that reads the store directly (recall-all, neighbours, the fill, links, the graph, reminders,
the context assembler), the dream passes, and the audit and ``prune-index``, which count what the indexes should hold.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from severian.domain.models import PROGRAM, Memory, normalize_origin

__all__ = [
    "INDEX_PROGRAM_TURNS",
    "SearchableMemories",
    "index_program_turns",
    "indexable",
    "program_hidden",
    "program_hidden_payload",
    "program_written",
]

#: ``1`` keeps program-written memories in the indexes and in recall, as before this release (the way back).
INDEX_PROGRAM_TURNS = "SEVERIAN_INDEX_PROGRAM_TURNS"
_TRUE = frozenset({"1", "true", "yes", "on"})


def index_program_turns(env: Mapping[str, str] | None = None) -> bool:
    """``SEVERIAN_INDEX_PROGRAM_TURNS=1``: index and recall program-written memories as before."""
    values = os.environ if env is None else env
    return values.get(INDEX_PROGRAM_TURNS, "").strip().lower() in _TRUE


def program_hidden(memory: Memory) -> bool:
    """``True`` when recall and the indexes leave ``memory`` out: every source it has was written by a program.

    Only the ``program`` label hides. ``mixed`` (a person's words among them), ``unknown`` and unlabelled rows are
    always kept: hiding is for what is certainly not a person's or the assistant's words. The memory stays in the
    store, in history and in ``get``.
    """
    return normalize_origin(memory.origin) == PROGRAM and not index_program_turns()


def program_written(origin: object) -> bool:
    """``program_hidden`` for anything carrying an origin (an observation, a label): ``True`` when a program wrote it
    and the old behaviour is not switched back on. Used where a program's words would otherwise enter or change the
    person's memory (truth resolution, episodes)."""
    return normalize_origin(origin) == PROGRAM and not index_program_turns()


def program_hidden_payload(payload: Mapping[str, Any]) -> bool:
    """``program_hidden`` for a memory payload read straight from the store (the audit reads rows, not models)."""
    return normalize_origin(payload.get("origin")) == PROGRAM and not index_program_turns()


def indexable(memory: Memory) -> bool:
    """What the keyword and vector indexes hold: active heads that ``program_hidden`` does not leave out."""
    return memory.superseded_by_id is None and not program_hidden(memory)


class SearchableMemories:
    """A repository seen as the indexes see it: ``list_memories`` returns only ``indexable`` memories.

    Handed to the index rebuild paths, which read ``list_memories`` and nothing else that this changes; every other
    attribute is the repository's own.
    """

    def __init__(self, repository: Any) -> None:
        self._repository = repository

    def list_memories(self, scope: Any) -> list[Memory]:
        return [memory for memory in self._repository.list_memories(scope) if not program_hidden(memory)]

    def list_memory_scopes(self) -> list[Any]:
        # Spelled out: ``isinstance`` against a runtime-checkable protocol reads attributes statically and never
        # sees ``__getattr__`` (``rebuild-vectors`` checks for this method that way before an all-scope rebuild).
        return list(self._repository.list_memory_scopes())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._repository, name)
