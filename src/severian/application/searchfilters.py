"""Optional search filters shared by every surface: the memory kind and the inclusive said-time bounds.

``kind`` is one of the memory kinds the code stores: the four kinds search can return, plus the four maintenance
marker kinds (which search never returns, so filtering by one gives nothing). ``since``/``until`` compare with when
the memory's turn was said — ``message_time`` of its source observation, falling back to the memory's
``created_at`` — not event time (``occurred_at`` is a different question, behind its own switch).
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, timedelta
from typing import Any

from severian.application.eventtime import as_utc, parse_time
from severian.application.markers import MARKER_KINDS
from severian.application.message_units import MESSAGE_UNIT_KIND
from severian.application.userfacts import FACT_KIND

#: Kinds the code stores: fact, user_fact, episode, message_unit, and the maintenance markers.
MEMORY_KINDS = ("fact", FACT_KIND, "episode", MESSAGE_UNIT_KIND, *sorted(MARKER_KINDS))
_BARE_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def parse_kind(value: Any) -> str:
    """A stored memory kind; anything else is refused."""
    if not isinstance(value, str) or value not in MEMORY_KINDS:
        raise ValueError(f"invalid kind (must be one of: {', '.join(MEMORY_KINDS)})")
    return value


def parse_bound(value: Any, *, end_of_day: bool, name: str) -> datetime:
    """A UTC instant for ``since``/``until``: a bare date is that whole day, any ISO time is used as given."""
    if isinstance(value, datetime):
        return as_utc(value)
    if isinstance(value, date):
        moment = datetime(value.year, value.month, value.day, tzinfo=UTC)
        return moment + timedelta(days=1) - timedelta(microseconds=1) if end_of_day else moment
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"invalid {name} (must be a date YYYY-MM-DD or an ISO time)")
    text = value.strip()
    parsed = parse_time(text)
    if parsed is None:
        raise ValueError(f"invalid {name} (must be a date YYYY-MM-DD or an ISO time)")
    if _BARE_DATE.fullmatch(text):
        return parsed + timedelta(days=1) - timedelta(microseconds=1) if end_of_day else parsed
    return parsed


__all__ = ["MEMORY_KINDS", "parse_bound", "parse_kind"]
