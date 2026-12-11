"""Build the turn->memory index (R-7): dry run by default, never a guessed store, and no writes on a dry run.

Operators run ``severian index-turns [--storage FOLDER | --dsn DSN] [--apply | --rollback]``. The module entry point
``python -m severian.infrastructure.backfill_memory_sources [--apply|--rollback]`` names the store through the
environment and runs the same code.

A store must be named explicitly — a folder holding ``severian.db``, or a PostgreSQL DSN (``SEVERIAN_STORAGE`` /
``SEVERIAN_DSN`` when not given as options). There is no default: the first version opened ``~/.hermes/severian`` and
ran DDL on it during what was supposed to be a dry run (LA-K14). A dry run reads only, creates nothing, and reports
when the index tables are absent. On a cold SQLite store (no ``-wal``/``-shm`` beside it) it reads a private copy,
because a read-only open would create those files.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, inspect
from sqlalchemy import text as sa_text
from sqlalchemy.exc import OperationalError

from severian.infrastructure.doctor import PrivateCopyError, default_scratch, readable_files
from severian.infrastructure.postgresql import PostgreSQLBackend, psycopg_url
from severian.infrastructure.sqlite import SQLiteRepository


class NoStore(Exception):
    """No store was named, or the named store is not there."""


def named_store(storage: str | None = None, dsn: str | None = None) -> tuple[str, str]:
    """The store the operator named: ("postgresql", dsn) or ("sqlite", folder). Never a default.

    Options win over the environment. Naming both kinds of store at once, in options or in the environment, is
    refused, and so is an option given as blank (an unset shell variable), which must never mean "this folder".
    """
    if (storage is not None and not storage.strip()) or (dsn is not None and not dsn.strip()):
        raise NoStore("refusing: --storage or --dsn was given but is blank; name the store")
    storage = (storage or "").strip()
    dsn = (dsn or "").strip()
    if not storage and not dsn:
        dsn = os.environ.get("SEVERIAN_DSN", "").strip()
        storage = os.environ.get("SEVERIAN_STORAGE", "").strip()
    if storage and dsn:
        raise NoStore("refusing: name one store, a folder or a DSN, not both")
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


_OFF: dict[str, Any] = {"certified": False, "certified_at": None}


def _certificate(completed_at: Any) -> dict[str, Any]:
    """Whether the index is certified: the fill reads it only then. ``index_present`` only says the tables exist."""
    return {"certified": completed_at is not None, "certified_at": None if completed_at is None else str(completed_at)}


def sqlite_dry_run(folder: str, *, scratch: Path | None = None) -> dict[str, Any]:
    """Counts from a read-only connection: no DDL, no writes, absent tables reported rather than created.

    A cold WAL store is read from a private copy in ``scratch`` (default: the user's cache folder), so nothing is
    created beside it; if that copy cannot be made the dry run refuses rather than read in place. The result's
    ``read`` says which way it was read.
    """
    path = Path(folder) / "severian.db"
    if not path.exists():
        raise NoStore(f"no store at {path}")
    try:
        with readable_files(
            [path],
            scratch=scratch or default_scratch("index-turns"),
            prefix="severian-index-",
            require_copy=True,
            create_scratch=scratch is None,
        ) as (readable, note):
            counts = _sqlite_counts(readable[0])
    except PrivateCopyError as error:
        raise NoStore(f"refusing: {error}") from error
    counts["read"] = note
    return counts


def _sqlite_counts(path: Path) -> dict[str, Any]:
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = {
            str(row[0])
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "records" not in tables:
            raise NoStore(f"no Severian store at {path} (it has no records table)")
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
            return {"index_present": False, **_OFF, "links": len(pairs), "missing": len(pairs), "written": 0}
        known = {
            (str(memory_id), str(observation_id))
            for memory_id, observation_id in connection.execute(
                "SELECT memory_id, observation_id FROM memory_sources"
            ).fetchall()
        }
        certified_at = (
            connection.execute("SELECT MAX(completed_at) FROM memory_sources_state").fetchone()[0]
            if "memory_sources_state" in tables
            else None
        )
        return {
            "index_present": True,
            **_certificate(certified_at),
            "links": len(pairs),
            "missing": len(pairs - known),
            "written": 0,
        }
    finally:
        connection.close()


def postgres_dry_run(dsn: str) -> dict[str, Any]:
    """Counts from SELECTs only: no DDL, no writes. A database with no Severian store is refused."""
    engine = create_engine(psycopg_url(dsn))
    try:
        with engine.connect() as connection:
            if connection.execute(sa_text("SELECT to_regclass('records')")).scalar() is None:
                raise NoStore("refusing: no Severian store at that DSN (it has no records table)")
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
                return {
                    "index_present": False,
                    **_OFF,
                    "links": len(pairs),
                    "missing": len(pairs),
                    "written": 0,
                    "read": {"mode": "in place", "why": "PostgreSQL: SELECT statements only"},
                }
            known = {
                (str(memory_id), str(observation_id))
                for memory_id, observation_id in connection.execute(
                    sa_text("SELECT memory_id, observation_id FROM memory_sources")
                ).all()
            }
            certified_at = (
                connection.execute(sa_text("SELECT MAX(completed_at) FROM memory_sources_state")).scalar()
                if connection.execute(sa_text("SELECT to_regclass('memory_sources_state')")).scalar() is not None
                else None
            )
        return {
            "index_present": True,
            **_certificate(certified_at),
            "links": len(pairs),
            "missing": len(pairs - known),
            "written": 0,
            "read": {"mode": "in place", "why": "PostgreSQL: SELECT statements only"},
        }
    finally:
        engine.dispose()


def _has_table(engine: Any, name: str) -> bool:
    return bool(inspect(engine).has_table(name))


def writable_repository(kind: str, target: str, *, need_index: bool = False) -> Any | None:
    """A writable repository for --apply and --rollback, on a store that already exists.

    Nothing is created where there is no Severian store: a folder without ``severian.db``, a file or database without
    the ``records`` table, are refused (``NoStore``). With ``need_index`` (a rollback) a store that has no index yet
    gives ``None``: there is nothing to delete, and no table is created just to delete nothing.
    """
    if kind == "postgresql":
        repository: Any = PostgreSQLBackend(dsn=target)
        where = "that DSN"
    else:
        path = Path(target) / "severian.db"
        if not path.is_file():
            raise NoStore(f"no store at {path}")
        repository = SQLiteRepository(path)
        where = str(path)
    if not _has_table(repository.engine, "records"):
        repository.close()
        raise NoStore(f"refusing: no Severian store at {where} (it has no records table)")
    if need_index and not _has_table(repository.engine, "memory_sources"):
        repository.close()
        return None
    repository.initialize()
    return repository


def run(kind: str, target: str, *, mode: str, scratch: Path | None = None) -> dict[str, Any]:
    """One run of the command. ``mode`` is ``dry-run``, ``apply`` or ``rollback``; the result is plain data.

    A PostgreSQL store that cannot be reached (no such database, no server, refused login) is a refusal
    (``NoStore``) with the driver's first line, not a traceback. An apply interrupted that way writes no certificate.
    """
    try:
        return _run(kind, target, mode=mode, scratch=scratch)
    except OperationalError as error:
        if kind != "postgresql":
            raise
        reason = str(getattr(error, "orig", None) or error).strip().splitlines()[0]
        raise NoStore(f"refusing: cannot reach a usable store at that DSN ({reason})") from error


def _run(kind: str, target: str, *, mode: str, scratch: Path | None) -> dict[str, Any]:
    if mode == "rollback":
        repository = writable_repository(kind, target, need_index=True)
        if repository is None:
            return {"mode": mode, "deleted": 0, "index_present": False, "certified": False}
        try:
            deleted = repository.clear_memory_sources()
            return {"mode": mode, "deleted": deleted, "index_present": True, "certified": False}
        finally:
            repository.close()
    if mode == "apply":
        repository = writable_repository(kind, target)
        assert repository is not None  # only a rollback (need_index) can get None
        try:
            return {"mode": mode, **repository.backfill_memory_sources(apply=True), "certified": True}
        finally:
            repository.close()
    counts = postgres_dry_run(target) if kind == "postgresql" else sqlite_dry_run(target, scratch=scratch)
    return {"mode": mode, **counts}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m severian.infrastructure.backfill_memory_sources",
        description="Build the turn->memory index (R-7). A dry run writes nothing; a store must be named. "
        "The same command is `severian index-turns`.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--apply", action="store_true", help="write the missing links")
    group.add_argument("--rollback", action="store_true", help="delete every link (the way back)")
    args = parser.parse_args(argv)
    mode = "rollback" if args.rollback else "apply" if args.apply else "dry-run"

    try:
        kind, target = named_store()
        result = run(kind, target, mode=mode)
    except NoStore as error:
        print(str(error), file=sys.stderr)
        return 2
    print(describe(result))
    return 0


def describe(result: dict[str, Any]) -> str:
    """One plain line for an operator."""
    if result["mode"] == "rollback":
        return f"rollback: deleted {result['deleted']} link row(s); the index is off (the fill uses its old read)"
    if result["mode"] == "apply":
        return (
            f"applied: memories {result['memories']}, links {result['links']}, "
            f"missing {result['missing']}, memories written {result['written']}; the index is on"
        )
    if result.get("certified"):
        state = f"present, on (certified {result['certified_at']})"
    elif result["index_present"]:
        state = "present, off (not certified: the fill uses its old read)"
    else:
        state = "absent (the index tables do not exist yet), off"
    return (
        f"dry run: index {state}, links {result['links']}, missing {result['missing']}, "
        f"memories written {result['written']} - nothing was written"
    )


if __name__ == "__main__":
    sys.exit(main())
