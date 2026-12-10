"""R-7: the backfill command (dry run / apply / rollback), runnable without the CLI's file.

The `severian` CLI lives in `cli/app.py`, which belongs to the other lane, so the command is a module
with its own entry point: `python -m severian.infrastructure.backfill_memory_sources [--apply|--rollback]`.
Wiring it into `severian` itself is a one-line follow-up in that file.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _repository() -> object:
    """The repository the environment points at, built the way the provider builds its own."""
    dsn = os.environ.get("SEVERIAN_DSN", "").strip()
    if dsn:
        from severian.infrastructure.postgresql import PostgreSQLBackend

        backend = PostgreSQLBackend(dsn=dsn)
        backend.initialize()
        return backend
    from severian.infrastructure.sqlite import SQLiteRepository

    storage = os.environ.get("SEVERIAN_STORAGE", "").strip()
    root = Path(storage) if storage else Path.home() / ".hermes" / "severian"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    repository = SQLiteRepository(root / "severian.db")
    # Idempotent DDL: a store written before R-7 does not have the tables yet.
    repository.initialize()
    return repository


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m severian.infrastructure.backfill_memory_sources",
        description="Build the turn->memory index (R-7). Idempotent; a dry run writes nothing.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--apply", action="store_true", help="write the missing links")
    group.add_argument("--rollback", action="store_true", help="delete every link (the way back)")
    args = parser.parse_args(argv)

    repository = _repository()
    if args.rollback:
        deleted = repository.clear_memory_sources()  # type: ignore[attr-defined]
        print(f"rollback: deleted {deleted} link row(s)")
        return 0
    counts = repository.backfill_memory_sources(apply=args.apply)  # type: ignore[attr-defined]
    verb = "applied" if args.apply else "dry run"
    print(
        f"{verb}: memories {counts['memories']}, links {counts['links']}, "
        f"missing {counts['missing']}, memories written {counts['written']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
