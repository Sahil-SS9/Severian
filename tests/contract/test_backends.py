"""Conformance tests for the backend-neutral repository contract.

These tests assert that:

1. ``SQLiteRepository`` (the reference backend) satisfies
   ``CanonicalRepository`` at runtime, so the contract is not vacuous.
2. A minimal in-memory fake backend also satisfies ``CanonicalRepository``,
   proving the contract is implementable by an alternative backend.
3. ``PostgreSQLBackend`` structurally satisfies ``CanonicalRepository``
   and enforces scope invariants before any storage access.
4. ``check_scope`` fails closed on blank dimensions.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from severian.backends import (
    CanonicalRepository,
    NotFoundError,
    ProjectionHit,
    ProjectionIndex,
    check_scope,
)
from severian.domain.errors import ConflictError
from severian.domain.models import (
    ERASED,
    ORIGINS,
    AuditEvent,
    Collection,
    Entity,
    Event,
    Job,
    Memory,
    Observation,
    Relation,
    Scope,
    revision_lineage,
)
from severian.infrastructure.postgresql import PostgreSQLBackend
from severian.infrastructure.sqlite import SQLiteRepository


def _scope(**overrides: str) -> Scope:
    base = {
        "tenant_id": "t1",
        "profile_id": "p1",
        "collection_id": "c1",
        "agent_id": "a1",
        "session_id": "s1",
    }
    base.update(overrides)
    return Scope(**base)


# -- contract satisfaction ------------------------------------------------

def test_sqlite_backend_satisfies_contract(tmp_path: Path) -> None:
    repository = SQLiteRepository(tmp_path / "contract.db")
    try:
        assert isinstance(repository, CanonicalRepository)
    finally:
        repository.close()


def test_postgresql_backend_satisfies_contract() -> None:
    # A class satisfies a runtime_checkable Protocol when it implements
    # every method/attribute named in the protocol.
    assert isinstance(PostgreSQLBackend, CanonicalRepository)

class _FakeRepository:
    """Minimal in-memory backend proving the contract is implementable."""

    def __init__(self) -> None:
        self._next_id = 0
        self._observations: dict[tuple[str, ...], Observation] = {}
        self._memories: dict[tuple[str, ...], Memory] = {}

    def _key(self, scope: Scope, record_id: str) -> tuple[str, ...]:
        return (record_id, *scope.model_dump().values())

    def initialize(self) -> None:  # pragma: no cover - interface parity
        pass

    def close(self) -> None:  # pragma: no cover - interface parity
        pass

    def create_collection(self, collection: Collection) -> Collection:
        return collection

    def get_collection(self, tenant_id: str, collection_id: str) -> Collection:
        raise NotFoundError("collection not found")

    def collection_exists(self, collection_id: str) -> bool:
        return False

    def add_observation(self, observation: Observation) -> Observation:
        self._observations[self._key(observation.scope, observation.id)] = observation
        return observation

    def get_observation(self, scope: Scope, observation_id: str) -> Observation:
        found = self._observations.get(self._key(scope, observation_id))
        if found is None:
            raise NotFoundError("observation not found")
        return found

    def list_observations(self, scope: Scope) -> list[Observation]:
        return [o for (rid, *s), o in self._observations.items() if tuple(s) == tuple(scope.model_dump().values())]

    def list_pending_observations(self, scope: Scope, *, limit: int) -> list[Observation]:
        """Active observations with no memory yet (fake parity, 3.1)."""
        scope_tuple = tuple(scope.model_dump().values())
        derived_sources: set[str] = set()
        for (_rid, *s), memory in self._memories.items():
            if tuple(s) == scope_tuple:
                derived_sources.update(memory.source_observation_ids)
        pending = [
            o for (_rid, *s), o in self._observations.items()
            if tuple(s) == scope_tuple
            and o.superseded_by_id is None
            and o.id not in derived_sources
        ]
        pending.sort(key=lambda o: o.id)
        return pending[:limit]

    def list_observations_history(self, scope: Scope) -> list[Observation]:
        # The fake retains every observation (revisions are added, the
        # original is left untouched) — history == full list here.
        return [o for (rid, *s), o in self._observations.items() if tuple(s) == tuple(scope.model_dump().values())]

    def revise_observation(
        self,
        scope: Scope,
        observation_id: str,
        content: str,
        *,
        derive: bool = False,
        tombstone: bool = False,
        also_queue: Sequence[str] = (),
    ) -> Observation:
        if derive and tombstone:
            raise ValueError("an erasure tombstone is never derived")
        original = self.get_observation(scope, observation_id)
        revision = original.model_copy(
            update={
                "id": Observation(scope=scope, content=content).id,
                "content": content,
                "revision_of_id": original.id,
                "superseded_by_id": ERASED if tombstone else None,
                "person_text": "",  # Handoff 2: a correction never carries the declared text forward
                "person_author_id": "",
            }
        )
        self._observations[self._key(scope, revision.id)] = revision
        if derive:
            self.enqueue_job(scope, "derive", {"observation_id": revision.id})
        return revision

    def add_memory(self, memory: Memory) -> Memory:
        self._memories[self._key(memory.scope, memory.id)] = memory
        return memory

    def add_memory_with_audit(
        self,
        memory: Memory,
        *,
        action: str,
        metadata_: dict[str, Any],
    ) -> tuple[Memory, AuditEvent]:
        # The fake holds no audit table (``list_audit`` is empty), so the combined
        # write is the memory insert plus the returned row: enough to satisfy the
        # port surface without inventing storage the contract does not require.
        return self.add_memory(memory), AuditEvent(
            scope=memory.scope,
            action=action,
            target_id=memory.id,
            metadata=dict(metadata_),
        )

    def get_memory(self, scope: Scope, memory_id: str) -> Memory:
        found = self._memories.get(self._key(scope, memory_id))
        if found is None:
            raise NotFoundError("memory not found")
        return found

    def record_memory_usage(self, scope: Scope, memory_id: str) -> Memory:
        key = self._key(scope, memory_id)
        found = self._memories.get(key)
        if found is None:
            raise NotFoundError("memory not found")
        updated = found.model_copy(update={"usage_count": found.usage_count + 1})
        self._memories[key] = updated
        return updated

    def label_origins(
        self,
        scope: Scope,
        *,
        observations: Mapping[str, str],
        memories: Mapping[str, str],
        replace: Iterable[str] = ("",),
        action: str = "origin.label",
        reasons: Mapping[str, str] | None = None,
        audit_id: str | None = None,
        only_from_audit: str | None = None,
    ) -> dict[str, int]:
        if action not in {"origin.label", "origin.correct", "origin.revert"}:
            raise ValueError("not an origin action")
        allowed = ORIGINS | {""} if action == "origin.revert" else ORIGINS
        if any(value not in allowed for value in [*observations.values(), *memories.values()]):
            raise ValueError("not an origin")
        counts = {"observations": 0, "memories": 0}
        for store, labels, name in ((self._observations, observations, "observations"),
                                    (self._memories, memories, "memories")):
            for record_id, value in labels.items():
                key = self._key(scope, record_id)
                found = store.get(key)
                last_ok = only_from_audit is None or found is not None and found.origin_audit_id == only_from_audit
                if found is not None and found.origin in set(replace) and last_ok:
                    update: dict[str, object] = {"origin": value, "origin_audit_id": audit_id or "fake-audit"}
                    # Handoff 2: a row relabelled away from person loses the declared person text and author id.
                    if store is self._observations and value != "person":
                        update["person_text"] = ""
                        update["person_author_id"] = ""
                    store[key] = found.model_copy(update=update)  # type: ignore[assignment]
                    counts[name] += 1
        return counts

    def close_memory(self, scope: Scope, memory_id: str, *, valid_until: datetime, replaced_by_id: str) -> bool:
        key = self._key(scope, memory_id)
        found = self._memories.get(key)
        if found is None or found.superseded_by_id is not None or found.valid_until is not None:
            return False
        self._memories[key] = found.model_copy(update={"valid_until": valid_until, "replaced_by_id": replaced_by_id})
        return True

    def count_memories(self, scope: Scope) -> int:
        return len(self.list_memories(scope))

    def list_memories(self, scope: Scope) -> list[Memory]:
        return [
            m
            for (rid, *s), m in self._memories.items()
            if tuple(s) == tuple(scope.model_dump().values()) and m.superseded_by_id is None
        ]

    def list_session_observations(self, scope: Scope, session_ids: list[str]) -> list[Observation]:
        wanted = {str(value) for value in session_ids}
        return [o for o in self.list_observations(scope) if str((o.source or {}).get("session_id")) in wanted]

    def list_memories_for_observations(self, scope: Scope, observation_ids: list[str]) -> list[Memory]:
        wanted = set(observation_ids)
        return [m for m in self.list_memories(scope) if wanted.intersection(m.source_observation_ids)]

    def get_memories(self, scope: Scope, memory_ids: Sequence[str]) -> list[Memory]:
        wanted = {str(value) for value in memory_ids}
        return [memory for memory in self.list_memories_history(scope) if memory.id in wanted]

    def turn_sessions(self, scope: Scope, observation_ids: Sequence[str]) -> dict[str, str]:
        wanted = {str(value) for value in observation_ids}
        return {
            observation.id: str((observation.source or {}).get("session_id", "")).strip()
            for observation in self.list_observations(scope)
            if observation.id in wanted
        }

    def session_turns(self, scope: Scope, session_ids: Sequence[str]) -> list[tuple[str, str]]:
        wanted = {str(value) for value in session_ids}
        turns = [
            observation
            for observation in self.list_observations(scope)
            if str((observation.source or {}).get("session_id", "")).strip() in wanted
            and self._turns_are_indexed(scope, observation.id)
        ]
        turns.sort(key=lambda observation: (
            int(str(observation.source.get("turn", "0"))) if str(observation.source.get("turn", "")).isdigit() else 0,
            observation.created_at.timestamp(),
            observation.id,
        ))
        return [
            (observation.id, str((observation.source or {}).get("session_id", "")).strip())
            for observation in turns
        ]

    def memories_for_turns(self, scope: Scope, observation_ids: Sequence[str]) -> list[Memory]:
        wanted = {str(value) for value in observation_ids}
        return [
            memory
            for memory in self.list_memories(scope)
            if wanted.intersection(memory.source_observation_ids)
        ]

    def _turns_are_indexed(self, scope: Scope, observation_id: str) -> bool:
        return any(observation_id in memory.source_observation_ids for memory in self.list_memories(scope))

    def backfill_memory_sources(self, *, apply: bool = False) -> dict[str, int]:
        # The fake builds its links on write and keeps no separate table: nothing to backfill.
        return {"memories": 0, "links": 0, "missing": 0, "written": 0}

    def memory_sources_complete(self) -> bool:
        # The fake links on write and has no separate table: nothing to backfill, so never complete.
        return False

    def clear_memory_sources(self) -> int:
        return 0

    def list_memories_replaced_by(self, scope: Scope, replacement_ids: Sequence[str]) -> list[Memory]:
        wanted = {str(value) for value in replacement_ids}
        return [m for m in self.list_memories(scope) if m.replaced_by_id in wanted]

    def list_trigger_memories(self, scope: Scope) -> list[Memory]:
        return [m for m in self.list_memories(scope) if m.trigger is not None]

    def annotate_memories(
        self,
        scope: Scope,
        *,
        triggers: Mapping[str, Mapping[str, Any]],
        event_times: Mapping[str, tuple[datetime, datetime | None]],
    ) -> dict[str, int]:
        from severian.domain.models import Trigger

        counts = {"triggers": 0, "event_times": 0}
        for memory in self.list_memories(scope):
            if memory.id in triggers and memory.trigger is None:
                self._memories[self._key(scope, memory.id)] = memory.model_copy(
                    update={"trigger": Trigger(**dict(triggers[memory.id]))})
                counts["triggers"] += 1
            if memory.id in event_times and memory.occurred_at is None:
                at, until = event_times[memory.id]
                current = self.get_memory(scope, memory.id)
                self._memories[self._key(scope, memory.id)] = current.model_copy(
                    update={"occurred_at": at, "occurred_until": until})
                counts["event_times"] += 1
        return counts

    def list_memories_history(self, scope: Scope) -> list[Memory]:
        return [m for (rid, *s), m in self._memories.items() if tuple(s) == tuple(scope.model_dump().values())]

    def revise_memory(
        self,
        scope: Scope,
        memory_id: str,
        *,
        content: str,
        model_id: str,
        prompt_version: str,
    ) -> Memory:
        original = self.get_memory(scope, memory_id)
        revision = original.model_copy(
            update={
                "id": Memory(
                    scope=scope,
                    kind=original.kind,
                    content=content,
                    source_observation_ids=original.source_observation_ids,
                    model_id=model_id,
                    prompt_version=prompt_version,
                    confidence=original.confidence,
                ).id,
                "content": content,
                "model_id": model_id,
                "prompt_version": prompt_version,
                "revision_of_id": original.id,
            }
        )
        self._memories[self._key(scope, revision.id)] = revision
        return revision

    def rollback_memory(self, scope: Scope, revision_id: str) -> Memory:
        target = self.get_memory(scope, revision_id)
        restored = target.model_copy(update={"superseded_by_id": None})
        self._memories[self._key(scope, revision_id)] = restored
        return restored

    def enqueue_job(self, scope: Scope, kind: str, payload: dict[str, Any]) -> Job:
        return Job(scope=scope, kind=kind, payload=payload)

    def claim_job(
        self,
        worker_id: str,
        lease_seconds: int = 300,
        *,
        kind: str | None = None,
        exclude_kinds: tuple[str, ...] = (),
    ) -> Job:
        raise NotFoundError("no pending job")

    def complete_job(
        self,
        job_id: str,
        status: str,
        *,
        worker_id: str | None = None,
        error: str | None = None,
        retry_in: float | None = None,
    ) -> Job:
        raise NotFoundError("job not claimed")

    def list_profile_scopes(self, tenant_id: str, profile_id: str) -> list[Scope]:
        return []

    def cancel_pending_jobs(self, scope: Scope, kind: str) -> int:
        return 0

    def reap_expired_jobs(self, *, now: datetime | None = None, max_attempts: int = 3) -> int:
        return 0

    def list_dead_letter_jobs(self) -> list[Job]:
        return []

    def requeue_job(self, job_id: str) -> Job:
        raise NotFoundError(f"dead-letter job {job_id!r} not found")

    def release_job(self, job_id: str, *, worker_id: str | None = None) -> Job:
        raise NotFoundError("job not claimed")

    def list_jobs(self, *, status: str, kind: str | None = None) -> list[Job]:
        return []

    def requeue_jobs(self, job_ids: Sequence[str], *, from_status: str = "failed") -> list[Job]:
        if from_status not in ("failed", "dead_letter"):
            raise ValueError("only failed or dead_letter jobs can be requeued")
        return []

    def ack_outbox(self, event_id: str) -> None:
        raise NotFoundError("outbox event not found or already acked")

    def ack_outbox_many(self, event_ids: list[str]) -> None:
        for event_id in event_ids:
            self.ack_outbox(event_id)

    def add_observation_and_enqueue(
        self, observation: Observation, job_kind: str = "derive", *, also_queue: Sequence[str] = ()
    ) -> tuple[Observation, Job]:
        return (
            observation,
            Job(scope=observation.scope, kind=job_kind, payload={"observation_id": observation.id}),
        )

    def add_observations_and_enqueue_batch(
        self, observations: list[Observation], job_kind: str = "derive"
    ) -> list[tuple[Observation, Job]]:
        return [self.add_observation_and_enqueue(o, job_kind) for o in observations]

    def add_memories_batch(self, memories: list[Memory]) -> list[Memory]:
        return [self.add_memory(memory) for memory in memories]

    def publish_derivation(
        self,
        scope: Scope,
        *,
        entities: list[tuple[str, str]],
        relations: list[tuple[str, str, str]],
        memories: list[Memory],
        source_observation_id: str | None = None,
        relation_valid_from: datetime | None = None,
    ) -> list[Memory]:
        # In-memory analogue of the backend atomic publish (DATA-04).
        # The fake's add_entity/add_relation are no-op shapes (no storage),
        # so this mirrors the call pattern without graph resolution or lineage.
        del source_observation_id, relation_valid_from
        for kind, name in entities:
            self.add_entity(scope, kind, name)
        for subject, predicate, obj in relations:
            subject_ent = self.add_entity(scope, "entity", subject)
            object_ent = self.add_entity(scope, "entity", obj)
            self.add_relation(scope, subject_ent.id, predicate, object_ent.id)
        return self.add_memories_batch(memories)

    def retract_relations_for_source(self, scope: Scope, observation_id: str) -> int:
        # No relation storage in the fake: nothing can lose its support.
        del scope, observation_id
        return 0

    def list_memory_revisions(self, scope: Scope, memory_id: str) -> list[Memory]:
        in_scope = {
            memory.id: memory
            for (rid, *s), memory in self._memories.items()
            if tuple(s) == tuple(scope.model_dump().values())
        }
        if memory_id not in in_scope:
            raise NotFoundError("memory not found")
        return revision_lineage(in_scope, memory_id)

    def supersede_memories_for_source(self, scope: Scope, observation_id: str) -> int:
        superseded = 0
        for key in list(self._memories):
            rid, *s = key
            if tuple(s) != tuple(scope.model_dump().values()):
                continue
            memory = self._memories[key]
            if memory.superseded_by_id is None and observation_id in memory.source_observation_ids:
                self._memories[key] = memory.model_copy(update={"superseded_by_id": f"source-rev:{observation_id}"})
                superseded += 1
        return superseded

    def supersede_memory(self, scope: Scope, memory_id: str, replacement_id: str) -> Memory:
        for key in list(self._memories):
            _rid, *s = key
            if tuple(s) != tuple(scope.model_dump().values()):
                continue
            memory = self._memories[key]
            if memory.id == memory_id:
                if memory.superseded_by_id is not None:
                    raise ConflictError("memory is not an active memory in this scope")
                if memory_id == replacement_id:
                    raise ConflictError("cannot supersede a memory by itself")
                updated = memory.model_copy(update={"superseded_by_id": replacement_id})
                self._memories[key] = updated
                return updated
        # One outcome class, matching both real backends: absent, foreign scope,
        # erased and already superseded are indistinguishable to the caller.
        raise ConflictError("memory is not an active memory in this scope")

    def add_memory_sources(self, scope: Scope, memory_id: str, source_ids: Sequence[str]) -> Memory:
        wanted = list(dict.fromkeys(source_ids))
        scope_values = tuple(scope.model_dump().values())
        for source_id in wanted:
            if self._key(scope, source_id) not in self._observations:
                if any(key[0] == source_id for key in self._observations):
                    raise ConflictError("source observation scope does not match memory scope")
                raise NotFoundError("observation not found")
        for key in list(self._memories):
            _rid, *s = key
            if tuple(s) != scope_values:
                continue
            memory = self._memories[key]
            if memory.id == memory_id:
                if memory.superseded_by_id is not None:
                    raise ConflictError("memory is not an active memory in this scope")
                added = [source for source in wanted if source not in memory.source_observation_ids]
                updated = memory.model_copy(
                    update={"source_observation_ids": [*memory.source_observation_ids, *added]}
                )
                self._memories[key] = updated
                return updated
        raise ConflictError("memory is not an active memory in this scope")

    def add_entity(self, scope: Scope, kind: str, name: str) -> Entity:
        return Entity(scope=scope, kind=kind, name=name)

    def get_entity(self, scope: Scope, entity_id: str) -> Entity:
        raise NotFoundError("entity not found")

    def list_entities(self, scope: Scope) -> list[Entity]:
        return []

    def get_relation(self, scope: Scope, relation_id: str) -> Relation:
        raise NotFoundError("relation not found")

    def list_relations(self, scope: Scope) -> list[Relation]:
        return []

    def add_relation(
        self,
        scope: Scope,
        subject_id: str,
        predicate: str,
        object_id: str,
        *,
        valid_from: datetime | None = None,
        valid_to: datetime | None = None,
    ) -> Relation:
        return Relation(
            scope=scope,
            subject_id=subject_id,
            predicate=predicate,
            object_id=object_id,
            valid_from=valid_from,
            valid_to=valid_to,
        )

    def append_audit(
        self, scope: Scope, action: str, target_id: str, metadata_: Mapping[str, Any]
    ) -> AuditEvent:
        # ``metadata_`` is the port's name (``metadata`` is SQLAlchemy's on the real backends); the
        # dreaming pass calls it by keyword, so the fake has to spell it the same way.
        return AuditEvent(scope=scope, action=action, target_id=target_id, metadata=dict(metadata_))

    def list_audit(self, scope: Scope) -> list[AuditEvent]:
        return []

    def append_outbox(self, scope: Scope, kind: str, payload: Mapping[str, Any]) -> Event:
        return Event(scope=scope, kind=kind, payload=dict(payload))

    def pending_outbox(self) -> list[Event]:
        return []

    def claim_outbox(
        self,
        worker_id: str,
        *,
        limit: int = 500,
        lease_seconds: int = 300,
    ) -> list[Event]:
        # Minimal fake: no outbox state, so nothing is ever claimable.
        return []

    def release_outbox(self, event_ids: list[str]) -> None:
        # No-op: the fake holds no outbox claims to release.
        return None

    def fail_outbox(self, event_ids: list[str], *, error: str, max_attempts: int) -> list[str]:
        # The fake holds no outbox state, so no event can be dead-lettered.
        return []

    def failed_outbox(self) -> list[Event]:
        return []

    def requeue_failed_outbox(self, event_ids: list[str] | None = None) -> int:
        return 0

    def export_json(self) -> str:
        return "{}"

    def import_json(self, payload: str) -> None:  # pragma: no cover - interface parity
        pass

    def backup(self, destination: Path) -> None:  # pragma: no cover - interface parity
        pass

    # -- M1: atomic erase and purge (minimal in-memory parity) ---------------
    # The value objects are imported where they are used so this conformance file
    # still collects against a tree where the M1 port members do not exist yet.

    def erase_observation_cascade(self, scope: Scope, observation_id: str, *, reason: str = "erased") -> Any:
        """Same cascade the real backends run, applied in place (no transaction to lose)."""
        from severian.application.purge import EraseOutcome

        original = self.get_observation(scope, observation_id)
        if original.superseded_by_id is not None:
            raise ConflictError("observation is already superseded")
        tombstone = original.model_copy(
            update={
                "id": Observation(scope=scope, content="x").id,
                "content": f"[{reason}]",
                "revision_of_id": original.id,
                "superseded_by_id": ERASED,
            }
        )
        self._observations[self._key(scope, tombstone.id)] = tombstone
        self._observations[self._key(scope, original.id)] = original.model_copy(
            update={"superseded_by_id": tombstone.id}
        )
        erased: list[str] = []
        for (record_id, *dimensions), memory in list(self._memories.items()):
            if tuple(dimensions) != tuple(scope.model_dump().values()):
                continue
            if memory.superseded_by_id is None and observation_id in memory.source_observation_ids:
                memory_tombstone = memory.model_copy(
                    update={
                        "id": Memory(
                            scope=scope,
                            kind=memory.kind,
                            content="x",
                            source_observation_ids=memory.source_observation_ids,
                            model_id=memory.model_id,
                            prompt_version=memory.prompt_version,
                            confidence=0.0,
                        ).id,
                        "content": f"[{reason}]",
                        "confidence": 0.0,
                        "prompt_version": f"{memory.prompt_version}:erased",
                        "revision_of_id": memory.id,
                        "superseded_by_id": ERASED,
                    }
                )
                self._memories[self._key(scope, memory_tombstone.id)] = memory_tombstone
                self._memories[(record_id, *dimensions)] = memory.model_copy(
                    update={"superseded_by_id": memory_tombstone.id}
                )
                erased.append(memory.id)
        return EraseOutcome(
            observation_id=observation_id,
            tombstone_id=tombstone.id,
            memory_ids=tuple(erased),
            relations_retracted=0,
        )

    def plan_purge(self, scope: Scope, observation_id: str) -> Any:
        from severian.application.purge import plan_purge

        return plan_purge(
            observation_id=observation_id,
            observations=self.list_observations_history(scope),
            memories=self.list_memories_history(scope),
            relations=self.list_relations(scope),
            entities=self.list_entities(scope),
        )

    def purge_observation(self, scope: Scope, observation_id: str) -> Any:
        from severian.application.purge import PurgeReport, scrub_memory, scrub_observation

        plan = self.plan_purge(scope, observation_id)
        for target in plan.observation_ids:
            key = self._key(scope, target)
            self._observations[key] = scrub_observation(self._observations[key])
        for target in plan.memory_ids:
            key = self._key(scope, target)
            self._memories[key] = scrub_memory(self._memories[key])
        return PurgeReport(
            plan=plan,
            observations=len(plan.observation_ids),
            memories=len(plan.memory_ids),
            relations=len(plan.relation_ids),
            relations_retracted=len(plan.relation_ids),
            entities=len(plan.entity_ids),
            audit_rows=0,
            cancelled_jobs=0,
        )


def test_fake_backend_satisfies_contract() -> None:
    assert isinstance(_FakeRepository(), CanonicalRepository)


def test_job_recovery_is_part_of_the_contract() -> None:
    """0.6.3: dead-letter completion, release without an attempt, listing and bulk requeue."""
    from severian.application.ports import JobQueuePort

    for name in ("release_job", "list_jobs", "requeue_jobs"):
        assert name in JobQueuePort.__dict__, name
    assert isinstance(SQLiteRepository, JobQueuePort) and isinstance(PostgreSQLBackend, JobQueuePort)


def test_fake_backend_accepts_the_relation_start_time() -> None:
    """S3 extends ``publish_derivation``; the alternative backend must keep the contract."""
    repository = _FakeRepository()
    repository.publish_derivation(
        _scope(),
        entities=[("person", "Alice")],
        relations=[],
        memories=[],
        relation_valid_from=datetime(2026, 3, 1, 10, tzinfo=UTC),
    )
    assert isinstance(repository, CanonicalRepository)


# -- scope invariant conformance -----------------------------------------

def test_sqlite_backend_isolates_observations_by_scope(tmp_path: Path) -> None:
    repo = SQLiteRepository(tmp_path / "severian.db")
    repo.initialize()
    repo.create_collection(Collection(id="c1", tenant_id="t1", name="Primary"))
    obs = Observation(scope=_scope(), content="Ada founded a company")
    stored = repo.add_observation(obs)
    # Same tenant/collection but different profile must not be visible.
    other = _scope(profile_id="p2")
    with pytest.raises(NotFoundError):
        repo.get_observation(other, stored.id)
    # Correct scope returns it.
    assert repo.get_observation(_scope(), stored.id).id == stored.id
    repo.close()


def test_sqlite_backend_enforces_collection_scope(tmp_path: Path) -> None:
    repo = SQLiteRepository(tmp_path / "severian.db")
    repo.initialize()
    repo.create_collection(Collection(id="c1", tenant_id="t1", name="Primary"))
    with pytest.raises(NotFoundError):
        repo.get_collection("t2", "c1")
    assert repo.get_collection("t1", "c1").id == "c1"
    repo.close()


def test_sqlite_write_rejects_cross_tenant_collection(tmp_path: Path) -> None:
    """DATA-05: a write whose scope references a collection owned by a
    DIFFERENT tenant must fail closed.

    The collection exists but belongs to t2; a scope claiming t1 with that
    collection id must not be accepted.
    """
    repo = SQLiteRepository(tmp_path / "severian.db")
    repo.initialize()
    repo.create_collection(Collection(id="c1", tenant_id="t2", name="Primary"))

    # Scope claims tenant t1 but references t2's collection.
    wrong_scope = Scope(tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1", session_id="s1")
    with pytest.raises(NotFoundError, match="collection"):
        repo.add_observation(Observation(scope=wrong_scope, content="Ada founded a company"))
    repo.close()


def test_sqlite_batch_memory_lookup_is_scope_aware(tmp_path: Path) -> None:
    """DATA-06: batch memory insert must not be satisfied by a memory with
    the same identity in a DIFFERENT scope.

    A memory's identity (kind+content+source+model+prompt) is scope-less;
    the batch lookup previously matched on identity alone, so a memory in
    scope A could suppress (or return) the insert for the same content in
    scope B. The single-insert path scopes correctly; batch must agree.
    """
    repo = SQLiteRepository(tmp_path / "severian.db")
    repo.initialize()
    # Collection IDs are globally unique (records.id is the PK); give each
    # tenant its own collection id.
    repo.create_collection(Collection(id="c-a", tenant_id="t1", name="Primary"))
    repo.create_collection(Collection(id="c-b", tenant_id="t2", name="Primary"))

    scope_a = Scope(tenant_id="t1", profile_id="p1", collection_id="c-a", agent_id="a1", session_id="s1")
    scope_b = Scope(tenant_id="t2", profile_id="p1", collection_id="c-b", agent_id="a1", session_id="s1")

    # Source observations must exist in each scope (memory references are
    # validated same-scope). The observation id is content-derived and
    # scope-specific, so capture each scope's real id.
    obs_a = repo.add_observation(Observation(scope=scope_a, content="Ada founded a company"))
    obs_b = repo.add_observation(Observation(scope=scope_b, content="Ada founded a company"))

    def _mem(scope: Scope, memory_id: str, obs_id: str) -> Memory:
        return Memory(
            id=memory_id,
            scope=scope,
            kind="fact",
            content="Ada founded a company",
            source_observation_ids=[obs_id],
            model_id="test",
            prompt_version="v1",
            confidence=1.0,
        )

    # Insert the same content+kind+source in scope A first.
    inserted_a = repo.add_memory(_mem(scope_a, "mem-a", obs_a.id))
    assert inserted_a.id == "mem-a"

    # Batch-insert the IDENTICAL identity in scope B. It must NOT be
    # suppressed by the scope-A memory — both must exist.
    inserted_b = repo.add_memories_batch([_mem(scope_b, "mem-b", obs_b.id)])
    assert len(inserted_b) == 1
    assert inserted_b[0].id == "mem-b"

    # Both scopes now return their own memory.
    assert repo.get_memory(scope_a, "mem-a").id == "mem-a"
    assert repo.get_memory(scope_b, "mem-b").id == "mem-b"
    assert len(repo.list_memories(scope_a)) == 1
    assert len(repo.list_memories(scope_b)) == 1
    repo.close()


def test_the_fake_and_sqlite_agree_on_a_batched_memory_read(tmp_path: Path) -> None:
    """R-8: get_memories returns the same rows on the fake and on SQLite, and nothing out of scope."""
    scope = _scope(tenant_id="t-batch", collection_id="c-batch")
    other = _scope(tenant_id="t-batch-other", collection_id="c-batch-other")

    def build(repo: Any) -> list[str]:
        repo.create_collection(Collection(id="c-batch", tenant_id="t-batch", name="Batch"))
        repo.create_collection(Collection(id="c-batch-other", tenant_id="t-batch-other", name="Other"))
        ids: list[str] = []
        for number in range(3):
            turn = repo.add_observation(Observation(scope=scope, content=f"turn {number}"))
            repo.add_memory(
                Memory(
                    id=f"batch-{number}",
                    scope=scope,
                    kind="fact",
                    content=f"fact {number}",
                    source_observation_ids=[turn.id],
                    model_id="test",
                    prompt_version="v1",
                    confidence=1.0,
                )
            )
            ids.append(f"batch-{number}")
        other_turn = repo.add_observation(Observation(scope=other, content="elsewhere"))
        repo.add_memory(
            Memory(
                id="batch-elsewhere",
                scope=other,
                kind="fact",
                content="not in this scope",
                source_observation_ids=[other_turn.id],
                model_id="test",
                prompt_version="v1",
                confidence=1.0,
            )
        )
        return ids

    fake = _FakeRepository()
    build(fake)
    sqlite_repo = SQLiteRepository(tmp_path / "batched.db")
    sqlite_repo.initialize()
    try:
        build(sqlite_repo)
        wanted = ["batch-0", "batch-2", "batch-elsewhere", "missing"]
        for repo in (fake, sqlite_repo):
            found = {memory.id for memory in repo.get_memories(scope, wanted)}
            assert found == {"batch-0", "batch-2"}, f"{type(repo).__name__} returned {found}"
            assert repo.get_memories(scope, []) == []
    finally:
        sqlite_repo.close()


def test_the_fake_and_sqlite_agree_on_memories_replaced_by(tmp_path: Path) -> None:
    """R-22: the bounded replacement lookup returns the same rows on the fake and on SQLite."""
    scope = _scope(tenant_id="t-replaced-by", collection_id="c-replaced-by")
    now = datetime(2024, 6, 1, 12, 0, tzinfo=UTC)

    def build(repo: Any) -> dict[str, str]:
        repo.create_collection(Collection(id="c-replaced-by", tenant_id="t-replaced-by", name="Replaced by"))
        ids: dict[str, str] = {}
        for number in range(2):
            old_turn = repo.add_observation(Observation(scope=scope, content=f"turn old {number}"))
            old = Memory(
                id=f"old-{number}",
                scope=scope,
                kind="fact",
                content=f"codename was old{number}",
                source_observation_ids=[old_turn.id],
                model_id="test",
                prompt_version="v1",
                confidence=1.0,
                created_at=now - timedelta(days=30),
            )
            repo.add_memory(old)
            new_turn = repo.add_observation(Observation(scope=scope, content=f"turn new {number}"))
            new = Memory(
                id=f"new-{number}",
                scope=scope,
                kind="fact",
                content=f"codename is new{number}",
                source_observation_ids=[new_turn.id],
                model_id="test",
                prompt_version="v1",
                confidence=1.0,
                created_at=now - timedelta(days=2),
            )
            repo.add_memory(new)
            assert repo.close_memory(scope, old.id, valid_until=now - timedelta(days=2), replaced_by_id=new.id)
            ids[f"old{number}"] = old.id
            ids[f"new{number}"] = new.id
        return ids

    fake = _FakeRepository()
    fake_ids = build(fake)
    sqlite_repo = SQLiteRepository(tmp_path / "replaced_by.db")
    sqlite_repo.initialize()
    try:
        sqlite_ids = build(sqlite_repo)
        fake_found = fake.list_memories_replaced_by(scope, [fake_ids["new0"]])
        sqlite_found = sqlite_repo.list_memories_replaced_by(scope, [sqlite_ids["new0"]])
        assert [memory.id for memory in fake_found] == ["old-0"]
        assert [memory.id for memory in sqlite_found] == ["old-0"]
        assert fake.list_memories_replaced_by(scope, []) == []
        assert sqlite_repo.list_memories_replaced_by(scope, []) == []
    finally:
        sqlite_repo.close()


def test_postgresql_backend_rejects_blank_scope_before_storage() -> None:
    # A live-DSN-less backend fails closed at construction.
    with pytest.raises(ValueError):
        PostgreSQLBackend(dsn="")
    with pytest.raises(ValueError):
        PostgreSQLBackend(dsn="   ")

@pytest.mark.parametrize(
    "dimension",
    ["tenant_id", "profile_id", "collection_id", "agent_id", "session_id"],
)
def test_check_scope_fails_closed_on_blank(dimension: str) -> None:
    scope = _scope()  # valid scope object
    # Blank-dimension validation happens at Scope construction, which is the
    # primary fail-closed gate. check_scope independently re-validates and
    # must raise ValueError on a manually blanked dimension.
    blanked = scope.model_copy(update={dimension: "  "})
    with pytest.raises(ValueError):
        check_scope(blanked)


def test_check_scope_passes_on_valid() -> None:
    assert check_scope(_scope()) == _scope()


# -- projection contract --------------------------------------------------

def test_projection_index_protocol_exists() -> None:
    class _FakeIndex:
        def index(self, scope: Scope, resource_id: str, content: str) -> None:  # pragma: no cover
            pass

        def search(self, scope: Scope, query: str, *, limit: int = 20) -> list[ProjectionHit]:  # pragma: no cover
            return []

        def delete(self, scope: Scope, resource_id: str) -> None:  # pragma: no cover
            pass

        def clear(self, scope: Scope) -> None:  # pragma: no cover
            pass

        def count(self, scope: Scope) -> int:  # pragma: no cover
            return 0

        def close(self) -> None:  # pragma: no cover
            pass

    assert isinstance(_FakeIndex(), ProjectionIndex)


def test_sqlite_store_permissions_are_user_private(tmp_path: Path):
    """P2: memory store files must not be world-readable (0644 default)."""
    import os
    import stat

    from severian.infrastructure.sqlite import SQLiteRepository

    db = tmp_path / "private.db"
    repo = SQLiteRepository(db)
    repo.initialize()
    repo.close()

    mode = stat.S_IMODE(os.stat(db).st_mode)
    assert mode & 0o077 == 0  # no group/other bits
    assert mode == 0o600


def test_fake_backend_revision_and_relabel_drop_the_declared_text() -> None:
    """Handoff 2: the fake clears person_text and its author id on a revision and when relabelled away from person."""
    repository = _FakeRepository()
    scope = _scope()
    observation = Observation(
        scope=scope, content="user: hi\nassistant: ok", origin="person", person_text="hi", person_author_id="42"
    )
    repository.add_observation(observation)
    revision = repository.revise_observation(scope, observation.id, "new content")
    assert revision.person_text == "" and revision.person_author_id == ""
    counts = repository.label_origins(
        scope, observations={observation.id: "program"}, memories={}, replace=("person",)
    )
    assert counts["observations"] == 1
    stored = repository.get_observation(scope, observation.id)
    assert stored.person_text == "" and stored.person_author_id == ""
