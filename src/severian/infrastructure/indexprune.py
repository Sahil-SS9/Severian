"""Remove search-index rows that belong to no active memory (0.6.7, ``severian prune-index``).

The keyword and vector indexes are projections: they should hold exactly the active memories of the
store. A row that belongs to a replaced or erased memory, or to no memory at all, is leftover. The store
audit reports such rows (``orphan_lexical_row``, ``orphan_vector_row``, ``orphan_cue_row``) and, by its own
promise, deletes nothing. This module is the one supported way to remove them.

Two rules keep it safe:

* It deletes only index rows, through the same ``delete`` the projector uses. It never touches the
  canonical store, and what it removes is derived data that ``rebuild-vectors`` or the worker would
  recreate for any memory that is still active.
* Before each delete it looks the memory up again. A report can be a moment old, and a memory that has
  become active since (a rollback, say) keeps its rows.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from severian.application.visibility import indexable
from severian.domain.errors import NotFoundError
from severian.domain.models import Scope
from severian.infrastructure.audit import AuditReport, ScopeKey

__all__ = ["apply_prune", "plan_prune"]

# The cue table lives in the keyword index file, and ``FTS5Index.delete`` clears the keyword, message-unit
# and cue rows of an id together, so a cue orphan is removed with the keyword orphans.
_ORPHAN_KINDS = {"orphan_lexical_row": "lexical", "orphan_cue_row": "lexical", "orphan_vector_row": "vector"}

_SCOPE_FIELDS = ("tenant_id", "profile_id", "collection_id", "agent_id", "session_id")
Plan = dict[ScopeKey, dict[str, set[str]]]


def plan_prune(report: AuditReport) -> Plan:
    """The orphan index rows the audit found, per scope and per index. Reads nothing else; changes nothing."""
    plan: Plan = defaultdict(lambda: {"lexical": set(), "vector": set()})
    for finding in report.findings:
        index = _ORPHAN_KINDS.get(finding.kind)
        if index is not None:
            plan[report.scope_keys[finding.scope]][index].update(finding.ids)
    return dict(plan)


def apply_prune(bundle: Any, plan: Plan) -> dict[str, Any]:
    """Delete the planned rows, skipping any whose memory is active when it is looked at.

    One failed delete is reported and does not stop the rest, as in ``repair_store``.
    """
    outcome: dict[str, Any] = {"deleted_lexical": 0, "deleted_vector": 0, "skipped_active": 0, "errors": []}
    for key, by_index in plan.items():
        scope = Scope(**dict(zip(_SCOPE_FIELDS, key, strict=True)))
        for index, ids in by_index.items():
            target = bundle.vector if index == "vector" else bundle.lexical
            for memory_id in sorted(ids):
                if _is_active(bundle.repository, scope, memory_id):
                    outcome["skipped_active"] += 1
                    continue
                try:
                    target.delete(memory_id)
                except Exception as error:  # noqa: BLE001 - report and continue
                    outcome["errors"].append(f"{index} {memory_id}: {error}")
                else:
                    outcome[f"deleted_{index}"] += 1
    return outcome


def _is_active(repository: Any, scope: Scope, memory_id: str) -> bool:
    """Whether the memory belongs in the indexes now: an active head the M-2 rule does not leave out."""
    try:
        return indexable(repository.get_memory(scope, memory_id))
    except NotFoundError:
        return False
