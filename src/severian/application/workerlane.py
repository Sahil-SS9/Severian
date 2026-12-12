"""M-4: the worker memory lane.

A worker session is one whose "user" is a program: Hermes's kanban board or scheduler, or a platform the operator names
(``machine_platforms``). Its own turns are a program's (M-1) and stay out of search (M-2), so on its own a worker would
recall almost nothing. Instead it gets, at its first recall, a short briefing: the most relevant current facts for its
task from the main profile's memory, capped. And it keeps what it marks: ``severian_ingest(..., finding=true)`` saves
the finding as the assistant's, with the kanban task id, and that is what later recall finds.

``SEVERIAN_WORKER_BRIEFING_PROFILE`` names the main profile (unset: no briefing). The briefing reads only that profile's
own scope in the worker's own tenant. ``SEVERIAN_WORKER_BRIEFING_CHARS`` caps it (default 1,500; 200 to 8,000).
"""

from __future__ import annotations

import os
from collections.abc import Mapping

from severian.application.userfacts import machine_platforms
from severian.application.visibility import index_program_turns

__all__ = [
    "BRIEFING_CHARS",
    "BRIEFING_HEADER",
    "BRIEFING_PROFILE",
    "finding_hint",
    "briefing_chars",
    "briefing_profile",
    "is_worker_session",
    "mark_finding",
]

BRIEFING_PROFILE = "SEVERIAN_WORKER_BRIEFING_PROFILE"
BRIEFING_CHARS = "SEVERIAN_WORKER_BRIEFING_CHARS"
_DEFAULT_CHARS, _LOW, _HIGH = 1500, 200, 8000

BRIEFING_HEADER = "[Briefing for this task from {profile}'s memory: the most relevant current facts, capped.]"
_FINDING_HINT = (
    " This is a worker session: what you find that should be remembered, save with severian_ingest and finding=true"
)
_NOT_SEARCHABLE = "; the rest of this session is kept for audit only and is not searchable"


def finding_hint() -> str:
    """The line a worker's system prompt gets. It says the rest is not searchable only while that is true (M-2 on)."""
    return _FINDING_HINT + ("." if index_program_turns() else _NOT_SEARCHABLE + ".")


def mark_finding(source: dict[str, object], env: Mapping[str, str] | None = None) -> None:
    """Mark a save as a worker's finding: ``event`` ``finding`` and the kanban task it belongs to, when known
    (``HERMES_KANBAN_TASK``, set by the board for the worker it dispatches)."""
    values = os.environ if env is None else env
    source["event"] = "finding"
    task = values.get("HERMES_KANBAN_TASK", "").strip()
    if task:
        source["task_id"] = task


def is_worker_session(platform: str | None) -> bool:
    return bool(platform) and platform in machine_platforms()


def briefing_profile(env: Mapping[str, str] | None = None) -> str:
    values = os.environ if env is None else env
    return values.get(BRIEFING_PROFILE, "").strip()


def briefing_chars(env: Mapping[str, str] | None = None) -> int:
    values = os.environ if env is None else env
    try:
        chars = int(values.get(BRIEFING_CHARS, "").strip() or _DEFAULT_CHARS)
    except ValueError:
        return _DEFAULT_CHARS
    return max(_LOW, min(_HIGH, chars))
