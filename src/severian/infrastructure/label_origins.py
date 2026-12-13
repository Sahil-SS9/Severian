"""``severian label-origins``: label rows written before origin labels existed (M-1). Dry run by default.

A store must be named (``--storage FOLDER`` or ``--dsn DSN``, or ``SEVERIAN_STORAGE`` / ``SEVERIAN_DSN``); there is
no default. A dry run reads only: a cold SQLite store is read from a private copy, as ``index-turns`` does. ``--apply``
labels every active observation and memory that has no label yet or is ``unknown``, with the rules in
``severian.application.origins``; with ``--program-sessions`` it also corrects ``person`` rows from the sessions named
there to ``program``. Each change goes in transactions of at most ``BATCH_ROWS`` rows, each with one ``origin.label``
or ``origin.correct`` audit row. A judged label is never changed otherwise, so a second or interrupted run changes
nothing it already did.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy import text as sa_text
from sqlalchemy.exc import OperationalError

from severian.application.origins import legacy_memory_origin, legacy_observation_origin
from severian.domain.errors import NotFoundError
from severian.domain.models import ASSISTANT, PERSON, PROGRAM, UNKNOWN_ORIGIN, Scope, normalize_origin
from severian.infrastructure.backfill_memory_sources import NoStore, writable_repository
from severian.infrastructure.doctor import PrivateCopyError, default_scratch, readable_files
from severian.infrastructure.postgresql import PostgreSQLBackend
from severian.infrastructure.sqlite import SQLiteRepository

__all__ = ["BATCH_ROWS", "ScopePlan", "describe", "plan_scope", "read_program_sessions", "run"]

#: Rows labelled per transaction. One transaction per scope held the live store's write lock for 46.8 s on its largest
#: scope (112,799 rows; P3-R2); at about 0.4 ms a row this keeps each one under half a second, so the bots' writes wait
#: at most that long. A batch is safe to repeat: a labelled row is never relabelled.
BATCH_ROWS = 1000

#: Labels a later run may refine: none yet, or one an earlier release could not judge.
_REFINABLE = ("", UNKNOWN_ORIGIN)

#: Memory labels a correction may move to ``program`` when the memory's sources make it a program's.
_CORRECTABLE_MEMORY = (PERSON, ASSISTANT)

_SCOPES = sa_text(
    "SELECT DISTINCT tenant_id, profile_id, collection_id, agent_id, session_id FROM records "
    "WHERE record_type IN ('observation', 'memory') ORDER BY 1, 2, 3, 4, 5"
)


@dataclass
class ScopePlan:
    """One scope's planned changes: labels (rows unlabelled or ``unknown``) and corrections (``person`` rows from a
    session named as a program's), and every active memory's origin after both."""

    label_observations: dict[str, str] = field(default_factory=dict)
    label_memories: dict[str, str] = field(default_factory=dict)
    correct_observations: dict[str, str] = field(default_factory=dict)
    correct_memories: dict[str, str] = field(default_factory=dict)
    after: Counter[str] = field(default_factory=Counter)
    #: Why each correction is made, keyed by row id; recorded in its audit row (audit F04).
    reasons: dict[str, str] = field(default_factory=dict)


def plan_scope(
    repository: Any, scope: Scope, program_sessions: frozenset[tuple[str, str, str]] = frozenset()
) -> ScopePlan:
    """What one scope's active rows would be labelled or corrected to, and every active memory's origin after.

    A row unlabelled or ``unknown`` is judged by the rules in ``severian.application.origins`` (a later release can
    judge what an earlier one could not). A ``person`` row is corrected to ``program`` only on evidence: its turn
    came from a session named in ``program_sessions`` for this scope's tenant and profile (sessions Hermes ran for a
    third-party tool). The general rules never relabel a ``person`` row on their own (audit F03). A memory follows
    the rows it was derived from; one whose source observation is no longer active reads that observation's own label,
    or judges it by the same rules, so a memory is never labelled from a guess about a row that was not looked at.
    """

    def tool_session(observation: Any) -> bool:
        session = str((observation.source or {}).get("session_id") or "")
        return (scope.tenant_id, scope.profile_id, session) in program_sessions

    def judge(observation: Any) -> str:
        origin = legacy_observation_origin(observation)
        if origin == PERSON and tool_session(observation):
            return PROGRAM
        return origin

    plan = ScopePlan()
    observations = list(repository.list_observations(scope))
    known: dict[str, str] = {o.id: o.origin for o in observations}
    for observation in observations:
        if observation.origin in _REFINABLE:
            judged = judge(observation)
            if judged != observation.origin:
                plan.label_observations[observation.id] = judged
        elif observation.origin == PERSON and tool_session(observation):
            plan.correct_observations[observation.id] = PROGRAM
            session = (observation.source or {}).get("session_id")
            plan.reasons[observation.id] = f"tool session {scope.profile_id}/{session}"
    known.update(plan.label_observations)
    known.update(plan.correct_observations)

    def origin_of(observation_id: str) -> str:
        if observation_id not in known:
            try:
                found = repository.get_observation(scope, observation_id)
            except NotFoundError:
                known[observation_id] = ""
            else:
                known[observation_id] = found.origin if found.origin not in _REFINABLE else judge(found)
        return known[observation_id]

    for memory in repository.list_memories(scope):
        origin = memory.origin
        if origin in _REFINABLE:
            judged = legacy_memory_origin(memory, [origin_of(i) for i in memory.source_observation_ids])
            if judged != origin:
                plan.label_memories[memory.id] = origin = judged
        elif origin in _CORRECTABLE_MEMORY and memory.revision_of_id is None:
            # Audits F01/F02: judged from its sources' labels as they are NOW (corrected by this run or an earlier,
            # interrupted one), so a correction always completes; an assistant's line in a program's run goes too.
            # Only ever towards ``program``: nothing here moves a row back into search. A revision is left alone
            # (audit N02): someone rewrote it, so its words are no longer just what its source turn said.
            judged = legacy_memory_origin(memory, [origin_of(i) for i in memory.source_observation_ids])
            if judged == PROGRAM:
                plan.correct_memories[memory.id] = origin = judged
                plan.reasons[memory.id] = "its sources are a program's"
        plan.after[normalize_origin(origin)] += 1
    return plan


#: One line of a program-sessions file: tenant, profile and session ids, TAB-separated, each of plain id characters only
#: (audits F03/N01: a stray newline or space inside an id must never make some other session look like a tool's, and a
#: session id is evidence only inside the tenant and profile it was recorded in).
_ID = r"[A-Za-z0-9][A-Za-z0-9_.:@-]{0,199}"
_SESSION_LINE = re.compile(rf"{_ID}\t{_ID}\t{_ID}")


def read_program_sessions(path: Path) -> frozenset[tuple[str, str, str]]:
    """(tenant, profile, session) ids, one ``tenant<TAB>profile<TAB>session`` a line; blank lines and ``#`` comments
    ignored. Any other line refuses the whole file: a session id is only evidence where it was recorded."""
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise NoStore(f"refusing: cannot read the program sessions file {path} ({error.strerror})") from error
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise NoStore(f"refusing: the program sessions file {path} is not UTF-8") from error
    triples: set[tuple[str, str, str]] = set()
    for number, line in enumerate(text.split("\n"), 1):
        if not line.strip() or line.startswith("#"):
            continue
        if _SESSION_LINE.fullmatch(line) is None:
            raise NoStore(
                f"refusing: line {number} of {path} is not 'tenant<TAB>profile<TAB>session' of plain id characters"
            )
        tenant, profile, session = line.split("\t")
        triples.add((tenant, profile, session))
    return frozenset(triples)


def _scopes(repository: Any) -> list[Scope]:
    with repository.engine.connect() as connection:
        rows = connection.execute(_SCOPES).all()
    return [Scope(tenant_id=r[0], profile_id=r[1], collection_id=r[2], agent_id=r[3], session_id=r[4]) for r in rows]


def _batches(
    observations: dict[str, str], memories: dict[str, str]
) -> list[tuple[dict[str, str], dict[str, str]]]:
    """The planned labels in transactions of at most ``BATCH_ROWS`` rows: observations first, so a memory is never
    labelled before the turn it was judged from (an interrupted run leaves only whole, consistent batches)."""
    rows = [("o", key, value) for key, value in observations.items()] + [("m", k, v) for k, v in memories.items()]
    out: list[tuple[dict[str, str], dict[str, str]]] = []
    for start in range(0, len(rows), BATCH_ROWS):
        chunk = rows[start : start + BATCH_ROWS]
        out.append(({k: v for t, k, v in chunk if t == "o"}, {k: v for t, k, v in chunk if t == "m"}))
    return out


def _apply(
    repository: Any, scope: Scope, audits: list[str], record: Callable[[str], None] | None, **kwargs: Any
) -> dict[str, int]:
    """One audited transaction under an id this run chose (audit N04): only an id whose transaction changed something
    (and so wrote its audit row) is this run's, never one inferred from what appeared in the store meanwhile. With a
    record, the id is written there (and flushed to disk) BEFORE the transaction, so a run killed right after a commit
    still names it (audit N05)."""
    audit_id = str(uuid4())
    if record is not None:
        record(audit_id)
    changed: dict[str, int] = repository.label_origins(scope, audit_id=audit_id, **kwargs)
    if changed["observations"] or changed["memories"]:
        audits.append(audit_id)
    return changed


def _walk(
    repository: Any,
    *,
    apply: bool,
    program_sessions: frozenset[tuple[str, str, str]],
    record: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    audits: list[str] = []
    to_label: Counter[str] = Counter()
    to_correct: Counter[str] = Counter()
    memories_to_label: Counter[str] = Counter()
    memories_to_correct: Counter[str] = Counter()
    memories: Counter[str] = Counter()
    by_profile: dict[str, Counter[str]] = {}
    labelled = {"observations": 0, "memories": 0}
    corrected = {"observations": 0, "memories": 0}
    for scope in _scopes(repository):
        plan = plan_scope(repository, scope, program_sessions)
        to_label.update(plan.label_observations.values())
        to_correct.update(plan.correct_observations.values())
        memories_to_label.update(plan.label_memories.values())
        memories_to_correct.update(plan.correct_memories.values())
        memories.update(plan.after)
        by_profile.setdefault(scope.profile_id, Counter()).update(plan.after)
        if not apply or not (plan.label_observations or plan.label_memories or plan.correct_observations
                             or plan.correct_memories):
            continue
        # Labels first, then corrections: each kind in its own short, audited transactions.
        for batch_observations, batch_memories in _batches(plan.label_observations, plan.label_memories):
            changed = _apply(repository, scope, audits, record, observations=batch_observations,
                             memories=batch_memories, replace=_REFINABLE,
                             reasons=dict.fromkeys([*batch_observations, *batch_memories], "the origin rules"))
            labelled["observations"] += changed["observations"]
            labelled["memories"] += changed["memories"]
        for batch_observations, batch_memories in _batches(plan.correct_observations, plan.correct_memories):
            changed = _apply(repository, scope, audits, record, observations=batch_observations,
                             memories=batch_memories, replace=_CORRECTABLE_MEMORY, action="origin.correct",
                             reasons=plan.reasons)
            corrected["observations"] += changed["observations"]
            corrected["memories"] += changed["memories"]
    result: dict[str, Any] = {
        "observations_to_label": dict(sorted(to_label.items())),
        "observations_to_correct": dict(sorted(to_correct.items())),
        "memories_to_label": dict(sorted(memories_to_label.items())),
        "memories_to_correct": dict(sorted(memories_to_correct.items())),
        "program_sessions": len(program_sessions),
        "active_memories_by_origin": dict(sorted(memories.items())),
        "active_memories": sum(memories.values()),
        "by_profile": {name: dict(sorted(counts.items())) for name, counts in sorted(by_profile.items())},
    }
    if apply:
        result["labelled"] = labelled
        result["corrected"] = corrected
        result["audits"] = sorted(audits)  # the audit rows this run wrote, sorted as before: each can be reverted
    return result



def _origin_audits(repository: Any) -> dict[str, tuple[Scope, Any]]:
    """Every ``origin.*`` audit row in the store, by id, with its scope (read once per run)."""
    return {audit.id: (scope, audit) for scope in _scopes(repository) for audit in repository.list_audit(scope)
            if audit.action.startswith("origin.")}


def _revert(
    repository: Any, audit_id: str, *, apply: bool, index: dict[str, tuple[Scope, Any]] | None = None
) -> dict[str, Any]:
    """Put back what one ``origin.label`` or ``origin.correct`` audit row recorded (audit F04).

    A row is put back only while its last origin change is still that audit (audit N03: not merely the same label, so
    a later correction is never undone by an older audit); a row changed since is left and counted as skipped.
    Audited as ``origin.revert``. A row put back into search needs its index rows again: ``severian audit --repair``
    writes them."""
    found = (index if index is not None else _origin_audits(repository)).get(audit_id)
    if found is None:
        raise NoStore(f"refusing: no audit row {audit_id!r} in this store")
    scope, audit = found
    changes = audit.metadata.get("changes")
    if audit.action not in ("origin.label", "origin.correct") or not isinstance(changes, list):
        raise NoStore(f"refusing: audit row {audit_id} is {audit.action}, not a label or correction listing its rows")
    by_target: dict[str, dict[str, dict[str, str]]] = {}
    still = {"observations": 0, "memories": 0}
    for change in changes:
        kind = "observations" if change["type"] == "observation" else "memories"
        get = repository.get_observation if kind == "observations" else repository.get_memory
        try:
            row = get(scope, change["id"])
        except NotFoundError:
            continue
        if row.origin == change["to"] and row.origin_audit_id == audit_id:  # audit N03: its last change is this one
            still[kind] += 1
            rows = by_target.setdefault(change["to"], {"observations": {}, "memories": {}})
            rows[kind][change["id"]] = change["from"]
    result: dict[str, Any] = {"audit": audit_id, "action": audit.action, "changes": len(changes), "to_revert": still}
    if not apply:
        return result
    reverted = {"observations": 0, "memories": 0}
    why = {change["id"]: f"revert {audit_id}" for change in changes}
    for target, rows in sorted(by_target.items()):
        for batch_observations, batch_memories in _batches(rows["observations"], rows["memories"]):
            done = repository.label_origins(scope, observations=batch_observations, memories=batch_memories,
                                            replace=(target,), action="origin.revert", reasons=why,
                                            audit_id=str(uuid4()), only_from_audit=audit_id)
            reverted["observations"] += done["observations"]
            reverted["memories"] += done["memories"]
    result["reverted"] = reverted
    result["skipped"] = len(changes) - reverted["observations"] - reverted["memories"]
    return result


_AUDIT_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def read_record(path: Path) -> list[str]:
    """The audit ids a ``--record`` file names, in order; blank lines and ``#`` comments ignored. Any other line
    refuses the file."""
    try:
        lines = path.read_text().splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise NoStore(f"refusing: cannot read the record {path} ({error})") from error
    ids: list[str] = []
    for number, line in enumerate(lines, 1):
        if not line.strip() or line.startswith("#"):
            continue
        if _AUDIT_ID.fullmatch(line) is None:
            raise NoStore(f"refusing: line {number} of {path} is not an audit row id")
        if line not in ids:
            ids.append(line)
    return ids


def _revert_record(repository: Any, ids: list[str], *, apply: bool) -> dict[str, Any]:
    """Revert every correction a ``--record`` file names (audit N05). Labels (rows never judged before) stay; an id
    whose transaction never committed (named before it ran, then killed) is counted as absent, not an error."""
    index = _origin_audits(repository)
    totals = {"observations": 0, "memories": 0}
    absent = labels_kept = skipped = 0
    for audit_id in ids:
        if audit_id not in index:
            absent += 1
            continue
        if index[audit_id][1].action != "origin.correct":
            labels_kept += 1
            continue
        one = _revert(repository, audit_id, apply=apply, index=index)
        counts = one["reverted"] if apply else one["to_revert"]
        totals["observations"] += counts["observations"]
        totals["memories"] += counts["memories"]
        skipped += one.get("skipped", 0)
    result: dict[str, Any] = {"record_ids": len(ids), "absent": absent, "labels_kept": labels_kept}
    if apply:
        result.update(reverted=totals, skipped=skipped)
    else:
        result["to_revert"] = totals
    return result


def run(
    kind: str,
    target: str,
    *,
    mode: str,
    scratch: Path | None = None,
    program_sessions: frozenset[tuple[str, str, str]] = frozenset(),
    revert: str | None = None,
    record: Path | None = None,
    revert_record: Path | None = None,
) -> dict[str, Any]:
    """One run. ``mode`` is ``dry-run`` or ``apply``; the result is plain data (counts and ids, no text). With
    ``revert`` (an audit row id) the run puts back what that row recorded instead of labelling; with
    ``revert_record`` it reverts the corrections a record file names. ``record`` (apply only) is the file each
    transaction's audit id is appended to, flushed, before that transaction runs."""
    sessions = program_sessions
    undo = [name for name, value in (("--revert", revert), ("--revert-record", revert_record)) if value is not None]
    if len(undo) > 1 or (undo and (sessions or record is not None)):
        raise NoStore("refusing: --revert and --revert-record each stand alone (no --program-sessions or --record)")
    if record is not None and mode != "apply":
        raise NoStore("refusing: --record goes with --apply")
    record_ids = read_record(revert_record) if revert_record is not None else None

    def write_record(audit_id: str) -> None:
        assert record is not None
        with open(record, "a") as out:
            out.write(f"{audit_id}\n")
            out.flush()
            os.fsync(out.fileno())

    def work(repo: Any, apply: bool) -> dict[str, Any]:
        if revert is not None:
            return _revert(repo, revert, apply=apply)
        if record_ids is not None:
            return _revert_record(repo, record_ids, apply=apply)
        return _walk(repo, apply=apply, program_sessions=sessions, record=write_record if record is not None else None)

    try:
        if mode == "apply":
            repository = writable_repository(kind, target)
            if repository is None:  # only for need_index=True, which this command never asks for
                raise NoStore("refusing: no writable Severian store there")
            try:
                return {"mode": mode, **work(repository, True)}
            finally:
                repository.close()
        if kind == "postgresql":
            reader: Any = PostgreSQLBackend(dsn=target)
            try:
                walked = work(reader, False)
                return {"mode": mode, **walked, "read": {"in_place": True}}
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
                    return {"mode": mode, **work(reader, False), "read": note}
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
    if "audit" in result:  # a --revert run
        if result["mode"] == "apply":
            return (f"reverted audit {result['audit']}: {result['reverted']}, {result['skipped']} row(s) changed since "
                    "and left")
        return f"dry run: audit {result['audit']} would put back {result['to_revert']} - nothing was written"
    by_origin = ", ".join(f"{k} {v}" for k, v in result["active_memories_by_origin"].items())
    to_label = sum(result["observations_to_label"].values())
    to_correct = sum(result["observations_to_correct"].values())
    if result["mode"] == "apply":
        done, fixed = result["labelled"], result["corrected"]
        return (f"applied: labelled {done['observations']} observation(s) and {done['memories']} memory(ies), "
                f"corrected {fixed['observations']} and {fixed['memories']}; active memories now: {by_origin}")
    return (f"dry run: {to_label} observation(s) to label, {to_correct} to correct; active memories would be: "
            f"{by_origin} - nothing was written")
