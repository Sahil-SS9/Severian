"""``severian recall-ledger``: the M-5 record read back as totals (counts only). Reads only.

A store must be named (``--storage FOLDER`` or ``--dsn DSN``); a cold SQLite store is read from a private copy.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy import text as sa_text

from severian.infrastructure.backfill_memory_sources import NoStore
from severian.infrastructure.doctor import PrivateCopyError, default_scratch, readable_files
from severian.infrastructure.postgresql import psycopg_url

__all__ = ["report"]

_ACTIONS = ("recall.delivered", "recall.used")


def _rows_sqlite(path: Path) -> list[tuple[str, str]]:
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as connection:
        return [(str(p), str(raw)) for p, raw in connection.execute(
            "SELECT profile_id, payload FROM records WHERE record_type = 'audit' "
            "AND json_extract(payload, '$.action') IN (?, ?)", _ACTIONS)]


def _rows_postgres(dsn: str) -> list[tuple[str, str]]:
    engine = create_engine(psycopg_url(dsn))
    try:
        with engine.connect() as connection:
            return [(str(p), json.dumps(raw) if not isinstance(raw, str) else raw) for p, raw in connection.execute(
                sa_text("SELECT profile_id, payload FROM records WHERE record_type = 'audit' "
                        "AND payload->>'action' IN (:a, :b)"), {"a": _ACTIONS[0], "b": _ACTIONS[1]})]
    finally:
        engine.dispose()


def report(kind: str, target: str, *, days: int, scratch: Path | None = None,
           now: datetime | None = None) -> dict[str, Any]:
    """Recalls in the last ``days`` days, items handed over, items the following reply used; overall and per profile."""
    if kind == "postgresql":
        rows = _rows_postgres(target)
    else:
        path = Path(target) / "severian.db"
        if not path.exists():
            raise NoStore(f"no store at {path}")
        try:
            with readable_files([path], scratch=scratch or default_scratch("recall-ledger"), prefix="severian-ledger-",
                                require_copy=True, create_scratch=scratch is None) as (readable, _note):
                rows = _rows_sqlite(readable[0])
        except PrivateCopyError as error:
            raise NoStore(f"refusing: {error}") from error
    since = (now or datetime.now(UTC)) - timedelta(days=days)
    totals: Counter[str] = Counter()
    by_profile: dict[str, Counter[str]] = {}
    for profile, raw in rows:
        event = json.loads(raw)
        if datetime.fromisoformat(str(event["created_at"])) < since:
            continue
        counts = by_profile.setdefault(profile, Counter())
        metadata = event.get("metadata") or {}
        if event["action"] == "recall.delivered":
            for counter in (totals, counts):
                counter["recalls"] += 1
                counter["items_delivered"] += int(metadata.get("items", 0))
        else:
            for counter in (totals, counts):
                counter["recalls_with_a_reply"] += 1
                counter["items_used"] += len(metadata.get("used", []))
    delivered = totals["items_delivered"]
    return {
        "days": days,
        "recalls": totals["recalls"],
        "recalls_with_a_reply": totals["recalls_with_a_reply"],
        "items_delivered": delivered,
        "items_used": totals["items_used"],
        "used_share": round(totals["items_used"] / delivered, 4) if delivered else None,
        "by_profile": {name: dict(sorted(c.items())) for name, c in sorted(by_profile.items())},
    }
