"""The backfill command: dry run by default, never a guessed store, and no writes on a dry run.

Run as: ``python -m severian.infrastructure.backfill_memory_sources [--apply|--rollback]``.

A store must be named explicitly — ``SEVERIAN_STORAGE`` (a folder holding ``severian.db``) or
``SEVERIAN_DSN`` (PostgreSQL). There is no default: the first version opened ``~/.hermes/severian`` and ran
DDL on it during what was supposed to be a dry run (LA-K14). A dry run opens the store read-only, creates
nothing, and reports when the index tables are absent.

The ``severian`` CLI lives in ``cli/app.py``, which belongs to the other lane, so this is a module with its
own entry point; wiring it in is one line in that file.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any


class NoStore(Exception):
    """No store was named, or the named store is not there."""


def named_store() -> tuple[str, str]:
    """The store the operator named: ("postgresql", dsn) or ("sqlite", folder). Never a default."""
    dsn = os.environ.get("SEVERIAN_DSN", "").strip()
    storage = os.environ.get("SEVERIAN_STORAGE", "").strip()
    if dsn:
        return "postgresql", dsn
    if storage:
        return "sqlite", storage
    raise NoStore(
        "refusing: name the store with SEVERIAN_STORAGE (a folder holding severian.db) or SEVERIAN_DSN "
        "(PostgreSQL). This command never guesses the live store."
    )


def _pairs(payloads: list[str]) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for payload in payloads:
        record = json.loads(payload) if isinstance(payload, str) else payload
        memory_id = str((record or {}).get("id", ""))
        for observation_id in (record or {}).get("source_observation_ids") or []:
            pairs.add((memory_id, str(observation_id)))
    return pairs


def sqlite_dry_run(folder: str) -> dict[str, Any]:
    """Counts from a read-only connection: no DDL, no writes, absent tables reported rather than created."""
    path = Path(folder) / "severian.db"
    if not path.exists():
        raise NoStore(f"no store at {path}")
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = {
            str(row[0])
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        pairs = _pairs(
            [
                row[0]
                for row in connection.execute(
                    "SELECT payload FROM records WHERE record_type = 'memory' "
                    "AND json_extract(payload, '$.superseded_by_id') IS NULL"
                ).fetchall()
            ]
        )
        if "memory_sources" not in tables:
            return {"index_present": False, "links": len(pairs), "missing": len(pairs), "written": 0}
        known = {
            (str(memory_id), str(observation_id))
            for memory_id, observation_id in connection.execute(
                "SELECT memory_id, observation_id FROM memory_sources"
            ).fetchall()
        }
        return {"index_present": True, "links": len(pairs), "missing": len(pairs - known), "written": 0}
    finally:
        connection.close()


def postgres_dry_run(dsn: str) -> dict[str, Any]:
    """Counts from SELECTs only: no DDL, no writes."""
    from sqlalchemy import create_engine
    from sqlalchemy import text as sa_text

    from severian.infrastructure.postgresql import psycopg_url

    engine = create_engine(psycopg_url(dsn))
    try:
        with engine.connect() as connection:
            present = connection.execute(sa_text("SELECT to_regclass('memory_sources')")).scalar()
            pairs = _pairs(
                [
                    payload
                    for (payload,) in connection.execute(
                        sa_text(
                            "SELECT payload FROM records WHERE record_type = 'memory' "
                            "AND payload->>'superseded_by_id' IS NULL"
                        )
                    ).all()
                ]
            )
            if present is None:
                return {"index_present": False, "links": len(pairs), "missing": len(pairs), "written": 0}
            known = {
                (str(memory_id), str(observation_id))
                for memory_id, observation_id in connection.execute(
                    sa_text("SELECT memory_id, observation_id FROM memory_sources")
                ).all()
            }
        return {"index_present": True, "links": len(pairs), "missing": len(pairs - known), "written": 0}
    finally:
        engine.dispose()


def writable_repository(kind: str, target: str) -> Any:
    """A writable repository for --apply and --rollback: the only paths allowed to create tables."""
    if kind == "postgresql":
        from severian.infrastructure.postgresql import PostgreSQLBackend

        backend = PostgreSQLBackend(dsn=target)
        backend.initialize()
        return backend
    from severian.infrastructure.sqlite import SQLiteRepository

    folder = Path(target)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    repository = SQLiteRepository(folder / "severian.db")
    repository.initialize()
    return repository


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m severian.infrastructure.backfill_memory_sources",
        description="Build the turn->memory index (R-7). A dry run writes nothing; a store must be named.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--apply", action="store_true", help="write the missing links")
    group.add_argument("--rollback", action="store_true", help="delete every link (the way back)")
    args = parser.parse_args(argv)

    try:
        kind, target = named_store()
        if args.rollback:
            deleted = writable_repository(kind, target).clear_memory_sources()
            print(f"rollback: deleted {deleted} link row(s)")
            return 0
        if args.apply:
            counts = writable_repository(kind, target).backfill_memory_sources(apply=True)
            print(
                f"applied: memories {counts['memories']}, links {counts['links']}, "
                f"missing {counts['missing']}, memories written {counts['written']}"
            )
            return 0
        counts = postgres_dry_run(target) if kind == "postgresql" else sqlite_dry_run(target)
    except NoStore as error:
        print(str(error), file=sys.stderr)
        return 2
    state = "present" if counts["index_present"] else "absent (the index tables do not exist yet)"
    print(
        f"dry run: index {state}, links {counts['links']}, missing {counts['missing']}, "
        f"memories written {counts['written']} - nothing was written"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
