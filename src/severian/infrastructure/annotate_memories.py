"""``severian annotate-memories``: give existing memories the write-time annotations later switches derive (0.6.10).

``SEVERIAN_ANTICIPATION`` gives each new memory a reminder trigger when it is an instruction for later, and
``SEVERIAN_EVENT_TIME`` gives it the time it happened. Memories saved before a switch went on have neither. This
fills them by the same rules (no model): the write path's reminder rule (``reminderwords``: only what a person
typed), and ``extract_event_span`` read
against the time its first source message was written. Message units, maintenance markers and program-written
memories are left alone, as the write path leaves them.

A store must be named. A dry run reads only (a cold SQLite store from a private copy); ``--apply`` fills only empty
fields, in transactions of at most ``BATCH_ROWS`` memories, each with one ``memory.annotate`` audit row, so a second
or interrupted run changes nothing it already did.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy.exc import OperationalError

from severian.application.eventtime import extract_event_span, message_time
from severian.application.markers import is_marker
from severian.application.message_units import MESSAGE_UNIT_KIND
from severian.application.reminderwords import person_wrote, reminder_trigger
from severian.domain.models import PROGRAM, Scope, normalize_origin
from severian.infrastructure.backfill_memory_sources import NoStore, writable_repository
from severian.infrastructure.doctor import PrivateCopyError, default_scratch, readable_files
from severian.infrastructure.label_origins import _scopes
from severian.infrastructure.postgresql import PostgreSQLBackend
from severian.infrastructure.sqlite import SQLiteRepository

__all__ = ["BATCH_ROWS", "describe", "plan_scope", "run"]

BATCH_ROWS = 1000
# The labels a saved memory's text opens with: its date (date stamps) and, for imported history, the old system's tag
# ("[Mnemosyne working 2026-09-20]"). They are stripped before the rules run: the event-time rules read an ISO date
# in an imported label as the event, which would date every imported memory by its label alone (20,391 of the live
# store's memories, against 2,502 with a time phrase of their own). New saves' date stamps are not read as events.
_LABELS = re.compile(r"^(?:\[[^\]\n]{1,80}\][ \t]*)+")


def _text(content: str) -> str:
    return _LABELS.sub("", content, count=1)


def plan_scope(
    repository: Any, scope: Scope, *, triggers: bool, event_time: bool
) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[datetime, datetime | None]]]:
    """The triggers and event times this scope's active memories would be given (only where still empty)."""
    turns = {o.id: o for o in repository.list_observations(scope)}
    said: dict[str, datetime] = {i: message_time(o.source, o.created_at) for i, o in turns.items()}
    planned_triggers: dict[str, dict[str, Any]] = {}
    planned_times: dict[str, tuple[datetime, datetime | None]] = {}
    for memory in repository.list_memories(scope):
        if memory.kind == MESSAGE_UNIT_KIND or is_marker(memory) or normalize_origin(memory.origin) == PROGRAM:
            continue
        text = _text(memory.content)
        if triggers and memory.trigger is None and person_wrote(memory.origin):
            # The write path's rule: only what the person typed in one of the memory's own turns.
            sources = (turns[i] for i in memory.source_observation_ids if i in turns)
            planned = (reminder_trigger(memory.content, turn) for turn in sources)
            found = next((trigger for trigger in planned if trigger is not None), None)
            if found is not None:
                planned_triggers[memory.id] = found.model_dump(mode="json")
        if event_time and memory.occurred_at is None and memory.occurred_until is None:  # audit F19: never overwrite
            first = next((said[i] for i in memory.source_observation_ids if i in said), memory.created_at)
            span = extract_event_span(text, first)
            if span is not None:
                planned_times[memory.id] = (span[0], span[1])
    return planned_triggers, planned_times


def _batches(items: dict[str, Any]) -> list[dict[str, Any]]:
    keys = list(items)
    return [{k: items[k] for k in keys[i: i + BATCH_ROWS]} for i in range(0, len(keys), BATCH_ROWS)]


def _walk(repository: Any, *, apply: bool, triggers: bool, event_time: bool) -> dict[str, Any]:
    to_fill = {"triggers": 0, "event_times": 0}
    filled = {"triggers": 0, "event_times": 0}
    by_profile: dict[str, dict[str, int]] = {}
    for scope in _scopes(repository):
        planned_triggers, planned_times = plan_scope(repository, scope, triggers=triggers, event_time=event_time)
        to_fill["triggers"] += len(planned_triggers)
        to_fill["event_times"] += len(planned_times)
        counts = by_profile.setdefault(scope.profile_id, {"triggers": 0, "event_times": 0})
        counts["triggers"] += len(planned_triggers)
        counts["event_times"] += len(planned_times)
        if not apply:
            continue
        for batch in _batches(planned_triggers):
            changed = repository.annotate_memories(scope, triggers=batch, event_times={})
            filled["triggers"] += changed["triggers"]
        for batch in _batches(planned_times):
            changed = repository.annotate_memories(scope, triggers={}, event_times=batch)
            filled["event_times"] += changed["event_times"]
    result: dict[str, Any] = {"to_fill": to_fill, "by_profile": dict(sorted(by_profile.items()))}
    if apply:
        result["filled"] = filled
    return result


def run(
    kind: str,
    target: str,
    *,
    mode: str,
    triggers: bool,
    event_time: bool,
    scratch: Path | None = None,
) -> dict[str, Any]:
    """One run. ``mode`` is ``dry-run`` or ``apply``; the result is plain data (counts only, no text)."""
    if not (triggers or event_time):
        raise NoStore("refusing: name what to fill (--triggers, --event-time or both)")
    asked = {"triggers": triggers, "event_time": event_time}
    try:
        if mode == "apply":
            repository = writable_repository(kind, target)
            if repository is None:
                raise NoStore("refusing: no writable Severian store there")
            try:
                return {"mode": mode, "asked": asked,
                        **_walk(repository, apply=True, triggers=triggers, event_time=event_time)}
            finally:
                repository.close()
        if kind == "postgresql":
            reader: Any = PostgreSQLBackend(dsn=target)
            try:
                walked = _walk(reader, apply=False, triggers=triggers, event_time=event_time)
                return {"mode": mode, "asked": asked, **walked, "read": {"in_place": True}}
            finally:
                reader.close()
        path = Path(target) / "severian.db"
        if not path.exists():
            raise NoStore(f"no store at {path}")
        try:
            with readable_files([path], scratch=scratch or default_scratch("annotate-memories"),
                                prefix="severian-annotate-", require_copy=True,
                                create_scratch=scratch is None) as (readable, note):
                reader = SQLiteRepository(readable[0])
                try:
                    walked = _walk(reader, apply=False, triggers=triggers, event_time=event_time)
                    return {"mode": mode, "asked": asked, **walked, "read": note}
                finally:
                    reader.close()
        except PrivateCopyError as error:
            raise NoStore(f"refusing: {error}") from error
    except OperationalError as error:
        if kind != "postgresql":
            raise
        reason = str(getattr(error, "orig", None) or error).strip().splitlines()[0]
        raise NoStore(f"refusing: cannot reach a usable store at that DSN ({reason})") from error


def describe(result: dict[str, Any]) -> str:
    """One plain line for an operator."""
    want = result["to_fill"]
    if result["mode"] == "apply":
        done = result["filled"]
        return f"applied: {done['triggers']} trigger(s) and {done['event_times']} event time(s) filled"
    return (f"dry run: {want['triggers']} trigger(s) and {want['event_times']} event time(s) to fill"
            " - nothing was written")
