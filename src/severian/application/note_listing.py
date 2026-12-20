"""R-12: a short page of task notes for ``severian_task_progress`` ``list``.

On the live store ``list`` returned every note with its whole text (272 notes, about 350 KB), more than a model can
read in one tool result. A page is now at most ``LIST_PAGE_SIZE`` notes, newest first, each with its name, the time it
was set and the first ``LIST_PREVIEW_CHARS`` characters of its text, and never more than ``LIST_PAGE_CHAR_BUDGET``
characters of entries (names can be long), so a page stays under 20,000 characters whatever the notes hold.
``next_cursor`` names where the next page starts; it is a position in the newest-first order (time, then name), so a
note set while paging cannot make a page repeat or skip one. The full text comes only from ``get``. Nothing here
changes a note.

``note_page`` pages a store that can list positions (B-6): it reads every current note's name and time, but only the
page's own notes in full, so a page costs the same whatever the notes hold. ``note_listing`` pages notes already in
memory. Both give the same pages.

``SEVERIAN_TASK_NOTE_STALE_DAYS`` (unset = off): when set to a whole number N, a current note not set again for N
days is left out of ``list`` pages and the page says how many were left out and how to see them (``include_stale``).
It is a read-time filter on the note's own time: ``get`` still returns the note, setting the task again brings it
back, and nothing is deleted or rewritten. An invalid value (zero, negative, not a number) is treated as off with
one warning.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from severian.application.eventtime import as_utc
from severian.domain.models import Scope, TaskNote

if TYPE_CHECKING:
    from severian.application.ports import TaskNotePages

LIST_PAGE_SIZE = 50
LIST_PREVIEW_CHARS = 200
LIST_PAGE_CHAR_BUDGET = 18_000  # characters of entries per page; the envelope and cursor stay well inside 20,000
MAX_CURSOR_CHARS = 400
STALE_DAYS_ENV = "SEVERIAN_TASK_NOTE_STALE_DAYS"
logger = logging.getLogger(__name__)
_WARNED_INVALID: set[str] = set()


def stale_days(env: Mapping[str, str] | None = None) -> int | None:
    """``SEVERIAN_TASK_NOTE_STALE_DAYS`` as a positive whole number of days, or None when unset or invalid.

    Zero, a negative number and a non-number are treated as off (today's behaviour exactly), with one warning per
    distinct invalid value so a misconfiguration cannot flood the log on every list call.
    """
    values = os.environ if env is None else env
    raw = values.get(STALE_DAYS_ENV, "").strip()
    if not raw:
        return None
    try:
        days = int(raw)
    except ValueError:
        days = 0
    if days <= 0:
        if raw not in _WARNED_INVALID:
            _WARNED_INVALID.add(raw)
            logger.warning("%s=%r is not a positive whole number of days; stale task notes stay listed",
                           STALE_DAYS_ENV, raw)
        return None
    return days


def _is_stale(created_at: datetime, *, days: int, now: datetime) -> bool:
    """A current note not set again for ``days`` days: exactly ``days`` old counts as stale."""
    return as_utc(created_at) <= as_utc(now) - timedelta(days=days)


def _with_stale_note(page: dict[str, Any], hidden: int, days: int) -> dict[str, Any]:
    """Add the count line when stale notes were left out; nothing is added when none were."""
    if not hidden:
        return page
    return {
        **page,
        "stale_hidden": hidden,
        "stale_note": (f"{hidden} task note(s) not set again for {days} day(s) were left out; "
                       "pass include_stale: true to see them (get still returns any task by name)"),
    }


class InvalidCursorError(ValueError):
    """The cursor is not one this listing produced."""


def _position(note: TaskNote) -> tuple[float, str]:
    """Newest first, the name breaking a tie: a total order, so a cursor names exactly one place in it."""
    return (-note.created_at.timestamp(), note.task)


def _encode(position: tuple[float, str]) -> str:
    raw = json.dumps([position[0], position[1]]).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode(cursor: str) -> tuple[float, str]:
    if not cursor or len(cursor) > MAX_CURSOR_CHARS:
        raise InvalidCursorError("invalid cursor")
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
        value = json.loads(raw.decode("utf-8"))
    except (binascii.Error, ValueError):
        raise InvalidCursorError("invalid cursor") from None
    if (
        not isinstance(value, list)
        or len(value) != 2
        or isinstance(value[0], bool)
        or not isinstance(value[0], int | float)
        or not isinstance(value[1], str)
        or not value[1]
    ):
        raise InvalidCursorError("invalid cursor")
    return (float(value[0]), value[1])


def _entry(note: TaskNote) -> dict[str, Any]:
    return {
        "task": note.task,
        "updated_at": note.created_at.isoformat(),
        "preview": note.state[:LIST_PREVIEW_CHARS],
        "truncated": len(note.state) > LIST_PREVIEW_CHARS,
    }


def note_listing(
    notes: Sequence[TaskNote],
    *,
    cursor: str | None = None,
    stale_days: int | None = None,
    include_stale: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """One page of ``notes`` as ``{"tasks": [...], "next_cursor": str | None, "total": int}``.

    With ``stale_days`` set (and ``include_stale`` false), current notes not set again for that many days are left
    out before paging, and a page that left any out carries ``stale_hidden`` and ``stale_note``. Raises
    ``InvalidCursorError`` for a cursor this listing did not produce.
    """
    moment = now if now is not None else datetime.now(UTC)
    visible = list(notes)
    hidden = 0
    if stale_days is not None and not include_stale:
        kept = [note for note in visible if not _is_stale(note.created_at, days=stale_days, now=moment)]
        hidden = len(visible) - len(kept)
        visible = kept
    by_key = {str(index): note for index, note in enumerate(visible)}
    positions = [(_position(note), key) for key, note in by_key.items()]
    page = _paged(positions, lambda keys: {key: by_key[key] for key in keys}, cursor=cursor, total=len(visible))
    return _with_stale_note(page, hidden, stale_days) if stale_days is not None else page


def note_page(
    store: TaskNotePages,
    scope: Scope,
    *,
    cursor: str | None = None,
    stale_days: int | None = None,
    include_stale: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """One page of the scope's current notes from ``store``, reading only the page's notes in full (B-6).

    The positions and the page's notes are two reads. A note set again or cleared in between is no longer current
    under the id that was read: it is left out of this page (a replaced note now sits at a newer position, so it is
    listed from the top next time, never twice), and the page goes on to the next notes in order. Stale notes are
    filtered on the position's own time, as in ``note_listing``.
    """
    moment = now if now is not None else datetime.now(UTC)
    raw = list(store.task_note_positions(scope))
    hidden = 0
    if stale_days is not None and not include_stale:
        kept = [item for item in raw if not _is_stale(item[2], days=stale_days, now=moment)]
        hidden = len(raw) - len(kept)
        raw = kept
    positions = [((-created_at.timestamp(), task), note_id) for note_id, task, created_at in raw]

    def fetch(keys: list[str]) -> dict[str, TaskNote]:
        return {note.id: note for note in store.task_notes_by_id(scope, keys)}

    page = _paged(positions, fetch, cursor=cursor, total=len(positions))
    return _with_stale_note(page, hidden, stale_days) if stale_days is not None else page


def _paged(
    positions: list[tuple[tuple[float, str], str]],
    fetch: Callable[[list[str]], dict[str, TaskNote]],
    *,
    cursor: str | None,
    total: int,
) -> dict[str, Any]:
    """The page after ``cursor``. ``fetch`` may leave out a key whose note changed since ``positions`` was read."""
    ordered = sorted(positions, key=lambda item: item[0])  # stable: equal positions keep their given order
    if cursor is not None:
        after = _decode(cursor)
        ordered = [item for item in ordered if item[0] > after]
    page: list[dict[str, Any]] = []
    used = 0
    last: tuple[float, str] | None = None
    taken = 0  # how many of ``ordered`` this page has used up, listed or left out
    full = False
    while not full and len(page) < LIST_PAGE_SIZE and taken < len(ordered):
        candidates = ordered[taken : taken + LIST_PAGE_SIZE - len(page)]
        notes = fetch([key for _, key in candidates])
        for position, key in candidates:
            note = notes.get(key)
            if note is not None:
                entry = _entry(note)
                size = len(json.dumps(entry))
                if page and used + size > LIST_PAGE_CHAR_BUDGET:
                    full = True
                    break
                page.append(entry)
                used += size
            last = position
            taken += 1
    more = taken < len(ordered)
    return {
        "tasks": page,
        "next_cursor": _encode(last) if more and last is not None else None,
        "total": total,
    }


__all__ = [
    "LIST_PAGE_CHAR_BUDGET",
    "LIST_PAGE_SIZE",
    "LIST_PREVIEW_CHARS",
    "STALE_DAYS_ENV",
    "InvalidCursorError",
    "note_listing",
    "note_page",
    "stale_days",
]
