"""What ``label_origins`` accepts and what its audit row records; shared by the SQLite and PostgreSQL backends."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from severian.domain.models import ORIGINS

__all__ = ["ORIGIN_ACTIONS", "checked_origin_request", "origin_change"]

#: ``origin.label`` fills a label; ``origin.correct`` changes a judged one on evidence; ``origin.revert`` puts back what
#: an earlier label or correction wrote (audit F04), and is the only action that may write the empty label.
ORIGIN_ACTIONS = frozenset({"origin.label", "origin.correct", "origin.revert"})


def checked_origin_request(
    observations: Mapping[str, str], memories: Mapping[str, str], replace: Iterable[str], action: str
) -> tuple[dict[str, dict[str, str]], set[str]]:
    """The rows to label by record type, and the labels they may replace. ``ValueError`` before anything is written
    for an unknown action or a value that is not an origin (the empty label only for ``origin.revert``)."""
    if action not in ORIGIN_ACTIONS:
        raise ValueError(f"not an origin action: {action!r}")
    allowed = ORIGINS | {""} if action == "origin.revert" else ORIGINS
    wanted = {"observation": dict(observations), "memory": dict(memories)}
    for labels in wanted.values():
        for value in labels.values():
            if value not in allowed:
                raise ValueError(f"not an origin: {value!r}")
    return wanted, {"" if value is None else str(value) for value in replace}


def origin_change(
    record_type: str, record_id: str, before: str, after: str, reasons: Mapping[str, str]
) -> dict[str, str]:
    """One row of an origin audit's ``changes``: enough to reverse exactly this change and to see why it was made."""
    return {"type": record_type, "id": record_id, "from": before, "to": after, "reason": reasons.get(record_id, "")}
