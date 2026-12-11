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
"""

from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from severian.domain.models import Scope, TaskNote

if TYPE_CHECKING:
    from severian.application.ports import TaskNotePages

LIST_PAGE_SIZE = 50
LIST_PREVIEW_CHARS = 200
LIST_PAGE_CHAR_BUDGET = 18_000  # characters of entries per page; the envelope and cursor stay well inside 20,000
MAX_CURSOR_CHARS = 400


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


def note_listing(notes: Sequence[TaskNote], *, cursor: str | None = None) -> dict[str, Any]:
    """One page of ``notes`` as ``{"tasks": [...], "next_cursor": str | None, "total": int}``.

    Raises ``InvalidCursorError`` for a cursor this listing did not produce.
    """
    by_key = {str(index): note for index, note in enumerate(notes)}
    positions = [(_position(note), key) for key, note in by_key.items()]
    return _paged(positions, lambda keys: {key: by_key[key] for key in keys}, cursor=cursor, total=len(notes))


def note_page(store: TaskNotePages, scope: Scope, *, cursor: str | None = None) -> dict[str, Any]:
    """One page of the scope's current notes from ``store``, reading only the page's notes in full (B-6).

    The positions and the page's notes are two reads. A note set again or cleared in between is no longer current
    under the id that was read: it is left out of this page (a replaced note now sits at a newer position, so it is
    listed from the top next time, never twice), and the page goes on to the next notes in order.
    """
    positions = [
        ((-created_at.timestamp(), task), note_id) for note_id, task, created_at in store.task_note_positions(scope)
    ]

    def fetch(keys: list[str]) -> dict[str, TaskNote]:
        return {note.id: note for note in store.task_notes_by_id(scope, keys)}

    return _paged(positions, fetch, cursor=cursor, total=len(positions))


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
    "InvalidCursorError",
    "note_listing",
    "note_page",
]
