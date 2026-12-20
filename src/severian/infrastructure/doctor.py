"""R-14 ``severian doctor``: one read-only report on whether this installation is healthy.

It reads and changes nothing. Every check ends in one of four states, and the difference matters:

* ``ok``      the check ran and found nothing wrong;
* ``warn``    it ran and found something an operator should look at (not broken yet);
* ``fault``   it ran and found something broken;
* ``not_run`` it could not run (no sidecar is configured, a store file is missing, a file could not be read). A check
  that could not run is never reported as a fault: "I could not look" is not "it is broken".

Areas: ``versions`` (every part it can see), ``sidecar`` (the shared embedding sidecar's ``describe``), ``jobs``
(waiting jobs, the oldest, dead letters, stuck leases), ``index`` (do the search indexes match the store?), ``store``
(the store's own consistency) and ``recall`` (the recall ledger's counts from its existing audit rows, and timings,
owned by the recall-speed work and joined when the branches merge).

The store is read through SQLite read-only connections, so no SQL it runs can change a row. That alone is not "reads
nothing on disk": opening a WAL-mode database read-only creates its ``-wal`` and ``-shm`` files when they are missing.
So the doctor looks first. A store a service has open (both files present) is read in place, which creates nothing and
sees rows not yet checkpointed. A store nothing has open (files missing) is read through a private copy that is deleted
before the doctor returns, even if it is killed; if no copy can be made it reads in place and says so. Which of the
two happened is in each store check's ``data["read"]``. Nothing here prints memory text: counts, ids, names, versions,
ages.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import shutil
import signal
import sqlite3
import tempfile
import threading
from collections import Counter
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from severian.infrastructure.audit import AuditReport, audit_store
from severian.infrastructure.remote_qwen_embedding import (
    RemoteEmbeddingConnectError,
    RemoteEmbeddingProtocolError,
    RemoteEmbeddingTimeoutError,
    RemoteEmbeddingTransportError,
    RemoteQwenEmbedding,
)

OK, WARN, FAULT, NOT_RUN = "ok", "warn", "fault", "not_run"
FORMAT = "severian-doctor-v1"
PENDING_WARN_AFTER_S = 24 * 3600  # a job that has waited more than a day is worth a look
SIDECAR_TIMEOUT_S = 3.0

# What ``severian audit`` calls a finding, sorted into the areas a person thinks in.
INDEX_KINDS = frozenset(
    {
        "missing_index",
        "missing_lexical_row",
        "orphan_lexical_row",
        "missing_vector_row",
        "orphan_vector_row",
        "low_vector_coverage",
        "unlabelled_unit_vector",
        "missing_cue_row",
        "orphan_cue_row",
    }
)
JOB_KINDS = frozenset({"stuck_job", "dead_letter_job", "failed_outbox_event"})


@dataclass(frozen=True)
class Check:
    area: str
    name: str
    status: str
    detail: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"area": self.area, "name": self.name, "status": self.status, "detail": self.detail, "data": self.data}


@dataclass(frozen=True)
class DoctorReport:
    checks: tuple[Check, ...]

    @property
    def ok(self) -> bool:
        """No check found a fault. Warnings and checks that could not run do not make a report fail."""
        return not any(check.status == FAULT for check in self.checks)

    def to_dict(self) -> dict[str, Any]:
        counts = Counter(check.status for check in self.checks)
        summary = {status: counts.get(status, 0) for status in (OK, WARN, FAULT, NOT_RUN)}
        if summary[FAULT]:
            verdict = f"{summary[FAULT]} fault(s) found"
        elif summary[WARN]:
            verdict = f"no faults; {summary[WARN]} warning(s)"
        else:
            verdict = "no faults"
        if summary[NOT_RUN]:
            verdict += f"; {summary[NOT_RUN]} check(s) could not run"
        return {
            "format": FORMAT,
            "ok": self.ok,
            "verdict": verdict,
            "summary": summary,
            "checks": [check.to_dict() for check in self.checks],
        }


# -- versions ----------------------------------------------------------------------------------


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _plugin_version() -> str | None:
    try:
        from severian.integrations.hermes import SeverianMemoryProvider

        return str(SeverianMemoryProvider.PROVIDER_VERSION)
    except Exception:  # noqa: BLE001 - the integration is optional here; a failure to import it is "not seen"
        return None


def check_versions() -> list[Check]:
    package = _package_version("severian")
    plugin = _plugin_version()
    parts = {
        "severian": package,
        "hermes_plugin": plugin,
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        **{name: _package_version(name) for name in ("sqlalchemy", "pydantic", "numpy", "sentence-transformers",
                                                     "torch", "severian-native")},
    }
    data = {"parts": {name: (version or "not installed") for name, version in parts.items()}}
    if package is not None and plugin is not None and package != plugin:
        return [Check("versions", "installed parts", WARN,
                      f"the installed package is {package} but the Hermes plugin code says {plugin}: they should match",
                      data)]
    return [Check("versions", "installed parts", OK, "every part it can see is listed", data)]


# -- the sidecar -------------------------------------------------------------------------------


def check_sidecar(socket_path: str | None, *, local_version: str | None = None) -> list[Check]:
    if not socket_path:
        return [Check("sidecar", "describe", NOT_RUN,
                      "no sidecar socket is configured (SEVERIAN_EMBED_SOCKET is unset and no --socket was given): "
                      "embeddings are made in this process")]
    path = Path(socket_path)
    if not path.exists():
        return [
            Check("sidecar", "describe", FAULT, "the configured sidecar socket does not exist", {"socket": str(path)})
        ]
    client = RemoteQwenEmbedding(path, timeout_seconds=SIDECAR_TIMEOUT_S, max_attempts=1)
    try:
        client.health()
    except RemoteEmbeddingConnectError:
        return [Check("sidecar", "describe", FAULT, "the sidecar socket exists but nothing answers on it",
                      {"socket": str(path)})]
    except RemoteEmbeddingTimeoutError:
        return [Check("sidecar", "describe", FAULT, f"the sidecar did not answer within {SIDECAR_TIMEOUT_S:g} s",
                      {"socket": str(path)})]
    except RemoteEmbeddingTransportError as error:
        # The client's own refusals ("socket permissions are insecure", ...) are fixed sentences with no secret in them.
        return [Check("sidecar", "describe", FAULT, f"the sidecar could not be used: {error}", {"socket": str(path)})]
    try:
        described = client.describe()
    except RemoteEmbeddingProtocolError:
        return [Check("sidecar", "describe", WARN,
                      "the sidecar is up but does not know `describe`: it predates this report, so its model, memory "
                      "and callers cannot be seen. Upgrade it to see them.", {"socket": str(path), "health": "ready"})]
    except RemoteEmbeddingTransportError as error:
        return [Check("sidecar", "describe", WARN, f"the sidecar is up but `describe` failed ({type(error).__name__})",
                      {"socket": str(path), "health": "ready"})]

    checks = [Check("sidecar", "describe", OK,
                    f"{described.get('model')} on {described.get('device')}, {described.get('gpu_mib')} MiB held, "
                    f"build {described.get('build')} running from {described.get('source')}", dict(described))]
    max_tokens = described.get("max_tokens")
    if max_tokens is not None:
        checks.append(Check(
            "sidecar", "token bound", WARN,
            f"the sidecar bounds every text to {max_tokens} tokens (SEVERIAN_SIDECAR_MAX_TOKENS): texts longer than "
            "that get different vectors from an unbounded model, and the store's fingerprint does not record the "
            "bound. An index built without it needs a re-index decision before it is queried with it (or the other "
            "way round).",
            {"max_tokens": max_tokens, "reindex_decision_needed": True}))
    build = described.get("build")
    if local_version and build and build not in {"unknown", local_version}:
        checks.append(Check(
            "sidecar", "build", WARN,
            f"the sidecar reports build {build} but this install is {local_version}; `source` "
            f"({described.get('source')}) shows the code it actually runs",
            {"sidecar_build": build, "local_version": local_version, "source": described.get("source")}))
    guard = described.get("guard")
    if isinstance(guard, dict) and int(guard.get("still_over_after_release", 0)) > 0:
        checks.append(Check(
            "sidecar", "memory ceiling", WARN,
            "the sidecar's GPU memory stayed above its ceiling after a release "
            f"({guard.get('still_over_after_release')} time(s)): the loaded models alone exceed it", dict(guard)))
    return checks


# -- the store: jobs, indexes, consistency -----------------------------------------------------


def _oldest_pending(database: Path, now: datetime) -> dict[str, Any]:
    pending: Counter[str] = Counter()
    waiting_for_retry = 0
    oldest: tuple[datetime, str, str, int] | None = None
    with closing(sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True, timeout=30)) as connection:
        connection.execute("PRAGMA query_only=ON")
        query = "SELECT id, payload FROM records WHERE record_type = 'job' AND status = 'pending'"
        for record_id, raw in connection.execute(query):
            payload = json.loads(raw)
            kind = str(payload.get("kind", "?"))
            pending[kind] += 1
            retry_after = payload.get("retry_after")
            if retry_after and datetime.fromisoformat(retry_after) > now:
                waiting_for_retry += 1
            created = datetime.fromisoformat(payload["created_at"])
            if oldest is None or created < oldest[0]:
                oldest = (created, str(record_id), kind, int(payload.get("attempts", 0)))
    data: dict[str, Any] = {"pending_by_kind": dict(sorted(pending.items())), "waiting_for_retry": waiting_for_retry}
    if oldest is not None:
        data["oldest_pending"] = {
            "id": oldest[1], "kind": oldest[2], "attempts": oldest[3],
            "age_seconds": int((now - oldest[0]).total_seconds()),
        }
    return data


def _by_kind(report: AuditReport, kinds: frozenset[str]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for finding in report.findings:
        if finding.kind in kinds:
            entry = found.setdefault(finding.kind, {"findings": 0, "example_ids": []})
            entry["findings"] += 1
            for item in finding.ids:
                if len(entry["example_ids"]) < 5:
                    entry["example_ids"].append(item)
    return found


_WAL_FORMAT = (2, 2)  # bytes 18 and 19 of a SQLite header: the write and read format versions, 2 = WAL


def _is_wal(path: Path) -> bool:
    with path.open("rb") as handle:
        header = handle.read(100)
    return len(header) >= 20 and header[:16] == b"SQLite format 3\x00" and (header[18], header[19]) == _WAL_FORMAT


def _sidecar(path: Path, suffix: str) -> Path:
    return Path(f"{path}{suffix}")


def _needs_private_copy(path: Path) -> bool:
    """A WAL database whose ``-wal`` or ``-shm`` is missing: a read-only open would create the missing file."""
    return _is_wal(path) and not (_sidecar(path, "-wal").exists() and _sidecar(path, "-shm").exists())


def _copy(source: Path, target: Path) -> None:
    """Copy a file, by the kernel's own copy (a reflink on a filesystem that has them), else by plain copy."""
    try:
        with source.open("rb") as src, target.open("wb") as dst:
            remaining = os.fstat(src.fileno()).st_size
            while remaining > 0:
                moved = os.copy_file_range(src.fileno(), dst.fileno(), remaining)
                if moved == 0:
                    break
                remaining -= moved
            if remaining > 0:
                raise OSError("short copy")
    except (OSError, AttributeError):
        shutil.copyfile(source, target)


@contextmanager
def _terminate_as_exit() -> Iterator[None]:
    """Turn SIGTERM into a normal exit while a private copy exists, so the copy is removed (main thread only)."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def handler(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def default_scratch(purpose: str) -> Path:
    """Where a cold store's private copy goes by default: the user's cache folder, never ``/tmp``.

    B-5: the live store is over a gigabyte and ``/tmp`` is RAM on many machines. The folder is created only when a
    copy is actually made (``readable_files`` with ``create_scratch``), so a read that needs no copy works under a
    read-only home.
    """
    base = os.environ.get("XDG_CACHE_HOME", "").strip()
    return (Path(base) if base else Path.home() / ".cache") / "severian" / purpose


class PrivateCopyError(OSError):
    """A cold store's private copy could not be made, and the caller may not read it in place."""


_COPY_ATTEMPTS = 3


def _signature(path: Path) -> tuple[tuple[int, int], ...]:
    """Size and modification time of a database file and its ``-wal``: what a writer arriving would change."""
    found = []
    for candidate in (path, _sidecar(path, "-wal")):
        try:
            status = candidate.stat()
        except FileNotFoundError:
            found.append((-1, -1))
            continue
        found.append((status.st_size, status.st_mtime_ns))
    return tuple(found)


def _copy_still(path: Path, target: Path) -> int:
    """Copy ``path`` (and its ``-wal``) to ``target``, again if the source moved while it was copied.

    A cold store has no service holding it, but one could open it mid-copy and leave a torn copy. Returns the number
    of attempts taken; raises ``OSError`` if the source never held still for a whole copy.
    """
    for attempt in range(1, _COPY_ATTEMPTS + 1):
        before = _signature(path)
        _copy(path, target)
        if _sidecar(path, "-wal").exists():
            _copy(_sidecar(path, "-wal"), _sidecar(target, "-wal"))
        else:
            _sidecar(target, "-wal").unlink(missing_ok=True)
        if _signature(path) == before:
            return attempt
    raise OSError(f"the store kept changing while it was copied ({_COPY_ATTEMPTS} attempts)")


@contextmanager
def readable_store(
    database: Path, fts: Path, vectors: Path, *, scratch: Path | None = None, create_scratch: bool = False
) -> Iterator[tuple[list[Path], dict[str, Any]]]:
    """The three store files as paths that are safe to open read-only, and a note of how they were read."""
    with readable_files(
        [database, fts, vectors], scratch=scratch, prefix="severian-doctor-", create_scratch=create_scratch
    ) as readable:
        yield readable


@contextmanager
def readable_files(
    paths: list[Path],
    *,
    scratch: Path | None = None,
    prefix: str = "severian-read-",
    require_copy: bool = False,
    create_scratch: bool = False,
) -> Iterator[tuple[list[Path], dict[str, Any]]]:
    """SQLite files as paths that are safe to open read-only, and a note of how they were read.

    A WAL database with no ``-wal``/``-shm`` beside it (a cold store) is copied first, because a read-only open
    creates the missing files; the copy is retaken if the store moved while it was copied. ``FileNotFoundError`` for a
    file that is not there. A private copy lives in a folder only this process can open and is removed on every way
    out, including SIGTERM. When no copy can be made the files are read in place and the note says so, unless
    ``require_copy`` is set: then ``PrivateCopyError`` is raised and nothing is opened. ``create_scratch`` makes a
    missing ``scratch`` folder (for the default folder, which this code owns); an operator's folder must exist.
    """
    cold = [path for path in paths if _needs_private_copy(path)]
    if not cold:
        yield paths, {"mode": "in place", "why": "every WAL file is already open by a service or the store is not WAL"}
        return
    folder: Path | None = None
    resolved: list[Path] = []
    try:
        with _terminate_as_exit():
            try:
                if scratch is not None and create_scratch:
                    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
                folder = Path(tempfile.mkdtemp(prefix=prefix, dir=scratch))
                attempts = 1
                for number, path in enumerate(paths):
                    if path not in cold:
                        resolved.append(path)
                        continue
                    target = folder / f"{number}-{path.name}"
                    attempts = max(attempts, _copy_still(path, target))
                    resolved.append(target)
                note: dict[str, Any] = {
                    "mode": "private copy",
                    "files_copied": len(cold),
                    "attempts": attempts,
                    "why": "a WAL file with no -wal/-shm open: a direct read-only open would create them",
                }
            except OSError as error:
                if require_copy:
                    raise PrivateCopyError(
                        f"a private copy of the cold store could not be made ({type(error).__name__}: {error}); "
                        "nothing was read, so nothing was created beside it"
                    ) from error
                resolved = paths
                note = {
                    "mode": "in place",
                    "why": f"a private copy could not be made ({type(error).__name__}); the read-only open may create "
                    "empty -wal and -shm files next to the store",
                }
            yield resolved, note
    finally:
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)


def _not_run_store(reason: str) -> list[Check]:
    return [
        Check("jobs", "waiting jobs", NOT_RUN, reason),
        Check("index", "index match", NOT_RUN, reason),
        Check("store", "consistency", NOT_RUN, reason),
        Check("recall", "ledger", NOT_RUN, reason),
    ]


def check_store(
    database: Path,
    fts: Path,
    vectors: Path,
    *,
    now: datetime,
    days: int = 7,
    scratch: Path | None = None,
    create_scratch: bool = False,
) -> list[Check]:
    try:
        with readable_store(database, fts, vectors, scratch=scratch, create_scratch=create_scratch) as (paths, read):
            report = audit_store(paths[0], paths[1], paths[2], now=now)
            pending = _oldest_pending(paths[0], now)
            turn_index = _turn_index(paths[0])
            recall = _recall_summary(paths[0], now=now, days=days)
    except FileNotFoundError as error:
        return _not_run_store(f"a store file was not found ({error}), so the store could not be read")
    except Exception as error:  # noqa: BLE001 - "could not read" is not a finding about the store
        return _not_run_store(f"the store could not be read ({type(error).__name__}), so nothing was checked")

    checks: list[Check] = []

    jobs_found = _by_kind(report, JOB_KINDS)
    oldest = pending.get("oldest_pending")
    data = {"jobs": dict(report.jobs), **pending, "findings": jobs_found, "read": read}
    if jobs_found:
        parts = ", ".join(f"{kind}: {entry['findings']}" for kind, entry in sorted(jobs_found.items()))
        checks.append(Check("jobs", "waiting jobs", FAULT, f"jobs need attention ({parts})", data))
    elif oldest and oldest["age_seconds"] > PENDING_WARN_AFTER_S:
        checks.append(Check(
            "jobs", "waiting jobs", WARN,
            f"the oldest waiting job ({oldest['kind']}) has waited {oldest['age_seconds'] // 3600} h", data))
    else:
        waiting = sum(pending["pending_by_kind"].values())
        detail = f"{waiting} job(s) waiting" + (f", the oldest {oldest['age_seconds']} s" if oldest else "")
        checks.append(Check("jobs", "waiting jobs", OK, detail, data))

    index_found = _by_kind(report, INDEX_KINDS)
    index_data: dict[str, Any] = {
        "scopes": report.counts, "vector_coverage": report.vector_coverage, "findings": index_found, "read": read,
        "turn_index": turn_index,
    }
    turn_line = ("turn index on, certified " + str(turn_index["certified_at"])) if turn_index["certified"] \
        else "turn index off (not certified: the neighbour fill uses its old read)"
    if index_found:
        parts = ", ".join(f"{kind}: {entry['findings']}" for kind, entry in sorted(index_found.items()))
        checks.append(Check("index", "index match", FAULT,
                            f"the search indexes do not match the store ({parts}); `severian audit` has the detail;"
                            f" {turn_line}",
                            index_data))
    else:
        checks.append(Check("index", "index match", OK,
                            f"the keyword and vector indexes hold exactly the active memories; {turn_line}",
                            index_data))

    other = {kind: entry for kind, entry in _by_kind(report, frozenset(f.kind for f in report.findings)).items()
             if kind not in INDEX_KINDS | JOB_KINDS}
    if other:
        parts = ", ".join(f"{kind}: {entry['findings']}" for kind, entry in sorted(other.items()))
        detail = f"the store is inconsistent ({parts})"
        checks.append(Check("store", "consistency", FAULT, detail, {"findings": other, "read": read}))
    else:
        checks.append(
            Check("store", "consistency", OK, "no memory lost its source and no replacement chain is broken",
                  {"read": read})
        )
    checks.append(Check("recall", "ledger", OK, _recall_detail(recall), {**recall, "read": read}))
    return checks


# -- the recall ledger: numbers from its existing audit rows ---------------------------------------

RECALL_ACTIONS = ("recall.delivered", "recall.used")


def _recall_summary(database: Path, *, now: datetime, days: int) -> dict[str, Any]:
    """Recall ledger totals over ``[now - days, now]`` from existing ``recall.delivered`` / ``recall.used`` rows.

    Counts only: the ledger stored ids and counts, never text. ``used`` counts replies that cited an item id or
    reused six words of its text, so it undercounts. A recall stopped by ``SEVERIAN_RECALL_DEADLINE_MS`` leaves no
    durable row (only a log line and process memory), so deadline hits are not recorded.
    """
    since = now - timedelta(days=days)
    with closing(sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True, timeout=30)) as connection:
        connection.execute("PRAGMA query_only=ON")
        rows = connection.execute(
            "SELECT payload FROM records WHERE record_type = 'audit' "
            "AND json_extract(payload, '$.action') IN (?, ?)",
            RECALL_ACTIONS,
        ).fetchall()
    delivered: dict[str, tuple[datetime, dict[str, Any]]] = {}
    used: dict[str, tuple[datetime, dict[str, Any]]] = {}
    for (raw,) in rows:
        event = json.loads(raw)
        try:
            when = datetime.fromisoformat(str(event.get("created_at", "")).replace("Z", "+00:00"))
        except ValueError:
            continue
        when = when.replace(tzinfo=UTC) if when.tzinfo is None else when.astimezone(UTC)
        if when < since or when > now:
            continue
        metadata = event.get("metadata") or {}
        if event.get("action") == "recall.delivered":
            delivered[str(event.get("target_id", ""))] = (when, metadata)
        else:
            used[str(event.get("target_id", ""))] = (when, metadata)
    recalls = len(delivered)
    items_delivered = sum(int(meta.get("items", 0) or 0) for _when, meta in delivered.values())
    empty_recalls = sum(1 for _when, meta in delivered.values() if int(meta.get("items", 0) or 0) == 0)
    recalls_with_any_used = 0
    items_used = 0
    per_day_recalls: Counter[str] = Counter()
    per_day_items: Counter[str] = Counter()
    per_day_used: Counter[str] = Counter()
    for when, meta in delivered.values():
        day_name = when.date().isoformat()
        per_day_recalls[day_name] += 1
        per_day_items[day_name] += int(meta.get("items", 0) or 0)
    for recall_id in delivered:
        answer = used.get(recall_id)
        if answer is None:
            continue
        used_ids = answer[1].get("used") or []
        count = len(used_ids) if isinstance(used_ids, list) else 0
        if count:
            recalls_with_any_used += 1
            items_used += count
            per_day_used[answer[0].date().isoformat()] += count
    per_day: list[dict[str, Any]] = []
    cursor_day = since.date()
    while cursor_day <= now.date():
        iso = cursor_day.isoformat()
        per_day.append({"date": iso, "recalls": per_day_recalls.get(iso, 0),
                        "items": per_day_items.get(iso, 0), "items_used": per_day_used.get(iso, 0)})
        cursor_day += timedelta(days=1)
    return {
        "days": days,
        "since": since.isoformat(),
        "recalls": recalls,
        "items_delivered": items_delivered,
        "recalls_with_any_used": recalls_with_any_used,
        "items_used": items_used,
        "empty_recalls": empty_recalls,
        "empty_rate": round(empty_recalls / recalls, 4) if recalls else None,
        "per_day": per_day,
        "deadline_hits": "not recorded",
        "used_note": "used counts citations and reused wording only, so it undercounts",
    }


def _recall_detail(summary: dict[str, Any]) -> str:
    recalls, days = summary["recalls"], summary["days"]
    if recalls == 0:
        head = (f"no recalls recorded in the last {days} day(s) (the recall ledger writes only while "
                "SEVERIAN_RECALL_LEDGER is on)")
    else:
        head = (f"last {days} day(s): {recalls} recall(s), {summary['items_delivered']} item(s) handed over, "
                f"{summary['recalls_with_any_used']} recall(s) with any item used, {summary['items_used']} item(s) "
                f"used, {summary['empty_recalls']} empty ({round((summary['empty_rate'] or 0.0) * 100)}%)")
    active = [entry for entry in summary["per_day"] if entry["recalls"] or entry["items_used"]]
    per_day = "; ".join(
        f"{entry['date']}: {entry['recalls']} recall(s), {entry['items']} item(s), {entry['items_used']} used"
        for entry in active
    ) or "none"
    return (f"{head}; per day: {per_day}; 'used' counts replies that cited an item id or reused six words of its "
            "text only, so it undercounts; deadline hits: not recorded")


def _turn_index(database: Path) -> dict[str, Any]:
    """Whether the turn index (R-7) is certified, read from the store copy the other checks read."""
    with closing(sqlite3.connect(f"file:{database}?mode=ro", uri=True)) as connection:
        has_state = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'memory_sources_state'"
        ).fetchone()
        at = None
        if has_state:
            at = connection.execute("SELECT MAX(completed_at) FROM memory_sources_state").fetchone()[0]
    return {"certified": at is not None, "certified_at": None if at is None else str(at)}


def check_recall() -> list[Check]:
    return [Check("recall", "timings", NOT_RUN,
                  "recall timings live in each bot's process (last_recall_timings) and are logged when"
                  " SEVERIAN_RECALL_DEADLINE_MS stops a recall; this report does not read bot logs")]


# -- the report --------------------------------------------------------------------------------


def run_doctor(
    database: Path,
    fts: Path,
    vectors: Path,
    *,
    socket_path: str | None = None,
    now: datetime | None = None,
    days: int = 7,
    scratch: Path | None = None,
    create_scratch: bool = False,
) -> DoctorReport:
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    checks = [
        *check_versions(),
        *check_sidecar(socket_path, local_version=_package_version("severian")),
        *check_store(database, fts, vectors, now=moment, days=days, scratch=scratch, create_scratch=create_scratch),
        *check_recall(),
    ]
    return DoctorReport(tuple(checks))


__all__ = [
    "Check",
    "DoctorReport",
    "check_sidecar",
    "check_store",
    "check_versions",
    "readable_store",
    "run_doctor",
]
