"""``severian label-origins``: label rows written before origin labels existed (M-1). Dry run by default.

A store must be named (``--storage FOLDER`` or ``--dsn DSN``, or ``SEVERIAN_STORAGE`` / ``SEVERIAN_DSN``); there is
no default. A dry run reads only: a cold SQLite store is read from a private copy, as ``index-turns`` does. ``--apply``
labels, scope by scope, every active observation and memory that has no label yet, with the rules in
``severian.application.origins``; a labelled row is never relabelled, so a second run changes nothing. Each scope's
labels land in one transaction with one ``origin.label`` audit row.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from sqlalchemy import text as sa_text
from sqlalchemy.exc import OperationalError

from severian.application.origins import legacy_memory_origin, legacy_observation_origin
from severian.domain.errors import NotFoundError
from severian.domain.models import Scope, normalize_origin
from severian.infrastructure.backfill_memory_sources import NoStore, writable_repository
from severian.infrastructure.doctor import PrivateCopyError, default_scratch, readable_files
from severian.infrastructure.postgresql import PostgreSQLBackend
from severian.infrastructure.sqlite import SQLiteRepository

__all__ = ["describe", "plan_scope", "run"]

_SCOPES = sa_text(
    "SELECT DISTINCT tenant_id, profile_id, collection_id, agent_id, session_id FROM records "
    "WHERE record_type IN ('observation', 'memory') ORDER BY 1, 2, 3, 4, 5"
)


def plan_scope(repository: Any, scope: Scope) -> tuple[dict[str, str], dict[str, str], Counter[str]]:
    """The labels one scope's unlabelled active rows would get, and every active memory's origin after them.

    A memory whose source observation is no longer active (a corrected turn) reads that observation's own label, or
    judges it by the same rules, so a memory is never labelled from a guess about a row that was not looked at.
    """
    observations = list(repository.list_observations(scope))
    known: dict[str, str] = {o.id: o.origin for o in observations}
    planned_observations = {o.id: legacy_observation_origin(o) for o in observations if not o.origin}
    known.update(planned_observations)

    def origin_of(observation_id: str) -> str:
        if observation_id not in known:
            try:
                found = repository.get_observation(scope, observation_id)
            except NotFoundError:
                known[observation_id] = ""
            else:
                known[observation_id] = found.origin or legacy_observation_origin(found)
        return known[observation_id]

    planned_memories: dict[str, str] = {}
    after: Counter[str] = Counter()
    for memory in repository.list_memories(scope):
        origin = memory.origin
        if not origin:
            origin = legacy_memory_origin(memory, [origin_of(i) for i in memory.source_observation_ids])
            planned_memories[memory.id] = origin
        after[normalize_origin(origin)] += 1
    return planned_observations, planned_memories, after


def _scopes(repository: Any) -> list[Scope]:
    with repository.engine.connect() as connection:
        rows = connection.execute(_SCOPES).all()
    return [Scope(tenant_id=r[0], profile_id=r[1], collection_id=r[2], agent_id=r[3], session_id=r[4]) for r in rows]


def _walk(repository: Any, *, apply: bool) -> dict[str, Any]:
    observations: Counter[str] = Counter()
    memories: Counter[str] = Counter()
    by_profile: dict[str, Counter[str]] = {}
    labelled = {"observations": 0, "memories": 0}
    for scope in _scopes(repository):
        planned_observations, planned_memories, after = plan_scope(repository, scope)
        observations.update(planned_observations.values())
        memories.update(after)
        by_profile.setdefault(scope.profile_id, Counter()).update(after)
        if apply and (planned_observations or planned_memories):
            changed = repository.label_origins(scope, observations=planned_observations, memories=planned_memories)
            labelled["observations"] += changed["observations"]
            labelled["memories"] += changed["memories"]
    result: dict[str, Any] = {
        "observations_to_label": dict(sorted(observations.items())),
        "active_memories_by_origin": dict(sorted(memories.items())),
        "active_memories": sum(memories.values()),
        "by_profile": {name: dict(sorted(counts.items())) for name, counts in sorted(by_profile.items())},
    }
    if apply:
        result["labelled"] = labelled
    return result


def run(kind: str, target: str, *, mode: str, scratch: Path | None = None) -> dict[str, Any]:
    """One run. ``mode`` is ``dry-run`` or ``apply``; the result is plain data (counts only, no text)."""
    try:
        if mode == "apply":
            repository = writable_repository(kind, target)
            assert repository is not None
            try:
                return {"mode": mode, **_walk(repository, apply=True)}
            finally:
                repository.close()
        if kind == "postgresql":
            reader: Any = PostgreSQLBackend(dsn=target)
            try:
                return {"mode": mode, **_walk(reader, apply=False), "read": {"in_place": True}}
            finally:
                reader.close()
        path = Path(target) / "severian.db"
        if not path.exists():
            raise NoStore(f"no store at {path}")
        try:
            with readable_files([path], scratch=scratch or default_scratch("label-origins"),
                                prefix="severian-origins-", require_copy=True,
                                create_scratch=scratch is None) as (readable, note):
                reader = SQLiteRepository(readable[0])
                try:
                    return {"mode": mode, **_walk(reader, apply=False), "read": note}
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
    by_origin = ", ".join(f"{k} {v}" for k, v in result["active_memories_by_origin"].items())
    to_label = sum(result["observations_to_label"].values())
    if result["mode"] == "apply":
        done = result["labelled"]
        return (f"applied: labelled {done['observations']} observation(s) and {done['memories']} memory(ies); "
                f"active memories now: {by_origin}")
    return f"dry run: {to_label} observation(s) to label; active memories would be: {by_origin} - nothing was written"
