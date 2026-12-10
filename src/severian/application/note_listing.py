"""R-12: a short page of task notes for ``severian_task_progress`` ``list``.

On the live store ``list`` returned every note with its whole text (272 notes, about 350 KB), more than a model can
read in one tool result. A page is now at most ``LIST_PAGE_SIZE`` notes, newest first, each with its name, the time it
was set and the first ``LIST_PREVIEW_CHARS`` characters of its text, and never more than ``LIST_PAGE_CHAR_BUDGET``
characters of entries (names can be long), so a page stays under 20,000 characters whatever the notes hold.
``next_cursor`` names where the next page starts; it is a position in the newest-first order (time, then name), so a
note set while paging cannot make a page repeat or skip one. The full text comes only from ``get``. Nothing here
changes a note.
"""

from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Sequence
from typing import Any

from severian.domain.models import TaskNote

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
    ordered = sorted(notes, key=_position)
    if cursor is not None:
        after = _decode(cursor)
        ordered = [note for note in ordered if _position(note) > after]
    page: list[dict[str, Any]] = []
    used = 0
    last: TaskNote | None = None
    for note in ordered:
        entry = _entry(note)
        size = len(json.dumps(entry))
        if page and (len(page) >= LIST_PAGE_SIZE or used + size > LIST_PAGE_CHAR_BUDGET):
            break
        page.append(entry)
        used += size
        last = note
    more = len(page) < len(ordered)
    return {
        "tasks": page,
        "next_cursor": _encode(_position(last)) if more and last is not None else None,
        "total": len(notes),
    }


__all__ = [
    "LIST_PAGE_CHAR_BUDGET",
    "LIST_PAGE_SIZE",
    "LIST_PREVIEW_CHARS",
    "InvalidCursorError",
    "note_listing",
]
