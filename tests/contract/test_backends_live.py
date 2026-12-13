"""Live runtime conformance for the backend-neutral contract.

The unit-level contract tests prove the *shape* of the protocol. These
tests prove the *runtime behaviour* is identical across backends: the
reference ``SQLiteRepository`` and the live ``PostgreSQLBackend`` must
produce the same observable results for the same operations.

PostgreSQL tests require a live server. They are skipped unless
``SEVERIAN_PG_DSN`` is set (see ``docs/postgresql-backend.md`` for the
one-liner to start one). The suite is still exercised fully in CI /
on the dev rig where the container is running.
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import event

from severian.application.dreaming import CurationService
from severian.application.worker import DerivationWorker
from severian.composition import build_bundle
from severian.domain.models import (
    AuditEvent,
    Collection,
    Memory,
    Observation,
    Scope,
)
from severian.infrastructure.postgresql import PostgreSQLBackend
from severian.infrastructure.sqlite import ConflictError, NotFoundError, SQLiteRepository

PG_DSN = os.environ.get("SEVERIAN_PG_DSN", "")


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


@pytest.fixture(params=["sqlite", "postgres"])
def backend(request: pytest.FixtureRequest, tmp_path: Path):
    """Parametrized backend fixture: runs every test on both backends.

    The ``postgres`` param requires a live server (skipped otherwise),
    so the whole conformance suite executes against both when the
    container is up.
    """
    if request.param == "postgres":
        if not PG_DSN:
            pytest.skip("SEVERIAN_PG_DSN not set; skipping live PostgreSQL conformance")
        repo = PostgreSQLBackend(dsn=PG_DSN)
        # Explicit acknowledgement: the shared local test server is the
        # only thing this fixture may wipe (P1-3).
        os.environ.setdefault("SEVERIAN_PG_ALLOW_RESET", "1")
        repo.reset(acknowledge=True)  # isolated shared server between tests
    else:
        repo = SQLiteRepository(tmp_path / "severian.db")
    repo.initialize()
    repo.create_collection(Collection(id="c1", tenant_id="t1", name="Primary"))
    yield repo
    repo.close()


def _unique_scope(**overrides: str) -> Scope:
    """Scope unique per test run so parametrized runs don't collide in shared Postgres.

    The collection id is also unique per test (DATA-05: collection ids are
    globally unique; a shared 'c1' would collide with the module fixture's
    'c1' owned by tenant 't1' once collection ownership is enforced).
    """
    base = {
        "tenant_id": f"t-{uuid.uuid4().hex[:8]}",
        "profile_id": "p1",
        "collection_id": f"c-{uuid.uuid4().hex[:8]}",
        "agent_id": "a1",
        "session_id": "s1",
    }
    base.update(overrides)
    return Scope(**base)


# -- canonical writes ------------------------------------------------------


def test_observation_roundtrip_and_scope_isolation(backend: Any) -> None:
    scope = _unique_scope()
    obs = Observation(scope=scope, content="Ada founded a company")
    stored = backend.add_observation(obs)

    assert backend.get_observation(scope, stored.id).id == stored.id

    other = scope.model_copy(update={"profile_id": "p2"})
    with pytest.raises(NotFoundError):
        backend.get_observation(other, stored.id)

    listed = backend.list_observations(scope)
    assert [item.id for item in listed] == [stored.id]


def test_observation_idempotency_by_content(backend: Any) -> None:
    scope = _unique_scope()
    first = backend.add_observation(Observation(scope=scope, content="same words"))
    second = backend.add_observation(Observation(scope=scope, content="same words"))
    assert first.id == second.id
    assert len(backend.list_observations(scope)) == 1


def test_blank_scope_bypassing_pydantic_is_refused_at_storage(backend: Any) -> None:
    scope = _unique_scope()
    broken = scope.model_copy(update={"agent_id": ""})
    with pytest.raises(ValueError, match="agent_id"):
        backend.add_observation(Observation(scope=broken, content="must not land"))
    with pytest.raises(ValueError, match="agent_id"):
        backend.list_observations(broken)


def test_observation_positions_follow_created_at(backend: Any) -> None:
    scope = _unique_scope()
    early = backend.add_observation(
        Observation(scope=scope, content="early turn", created_at=datetime(2026, 3, 15, 9, 0, tzinfo=UTC))
    )
    late = backend.add_observation(
        Observation(scope=scope, content="later turn", created_at=datetime(2026, 3, 15, 10, 0, tzinfo=UTC))
    )
    positions = backend.observation_positions(scope)
    assert positions[early.id] < positions[late.id]


def test_observation_revision_is_immutable_chain(backend: Any) -> None:
    scope = _unique_scope()
    original = backend.add_observation(Observation(scope=scope, content="v1"))
    revision = backend.revise_observation(scope, original.id, "v2")

    assert revision.revision_of_id == original.id
    superseded = backend.get_observation(scope, original.id)
    assert superseded.superseded_by_id == revision.id

    # Both rows remain in the scope's list; revisions are append-only.
    assert len(backend.list_observations(scope)) == 2

    with pytest.raises(ConflictError):
        backend.revise_observation(scope, original.id, "v3")  # already superseded


def test_observation_immutability(backend: Any) -> None:
    scope = _unique_scope()
    obs = backend.add_observation(Observation(scope=scope, content="frozen"))
    with pytest.raises(ConflictError):
        backend.update_observation_content(obs.id, "mutated")


def test_memory_roundtrip_and_source_scope_check(backend: Any) -> None:
    scope = _unique_scope()
    obs = backend.add_observation(Observation(scope=scope, content="source note"))
    memory = Memory(
        scope=scope,
        kind="fact",
        content="Derived memory",
        source_observation_ids=[obs.id],
        model_id="local/model",
        prompt_version="prompt-v1",
        confidence=0.9,
    )
    stored = backend.add_memory(memory)
    assert backend.get_memory(scope, stored.id).id == stored.id

    # A memory whose source observation lives in another scope is rejected.
    other_obs = backend.add_observation(
        Observation(scope=scope.model_copy(update={"profile_id": "p2"}), content="elsewhere")
    )
    with pytest.raises(ConflictError):
        backend.add_memory(
            Memory(
                scope=scope,
                kind="fact",
                content="bad source",
                source_observation_ids=[other_obs.id],
                model_id="local/model",
                prompt_version="prompt-v1",
                confidence=0.5,
            )
        )


def test_memory_idempotency_by_derivation_identity(backend: Any) -> None:
    scope = _unique_scope()
    obs = backend.add_observation(Observation(scope=scope, content="stable"))
    base = dict(
        scope=scope,
        kind="fact",
        content="same derivation",
        source_observation_ids=[obs.id],
        model_id="local/model",
        prompt_version="prompt-v1",
        confidence=0.8,
    )
    first = backend.add_memory(Memory(**base))
    second = backend.add_memory(Memory(**base))
    assert first.id == second.id
    assert len(backend.list_memories(scope)) == 1


def test_memory_revision(backend: Any) -> None:
    scope = _unique_scope()
    obs = backend.add_observation(Observation(scope=scope, content="source"))
    memory = backend.add_memory(
        Memory(
            scope=scope,
            kind="fact",
            content="old",
            source_observation_ids=[obs.id],
            model_id="local/model",
            prompt_version="prompt-v1",
            confidence=0.9,
        )
    )
    revision = backend.revise_memory(
        scope,
        memory.id,
        content="new",
        model_id="local/model",
        prompt_version="prompt-v2",
    )
    assert revision.revision_of_id == memory.id
    assert backend.get_memory(scope, memory.id).superseded_by_id == revision.id


def test_entity_and_relation_with_scope_checks(backend: Any) -> None:
    scope = _unique_scope()
    alice = backend.add_entity(scope, "person", "Alice")
    bob = backend.add_entity(scope, "person", "Bob")
    relation = backend.add_relation(
        scope,
        alice.id,
        "knows",
        bob.id,
        valid_from=datetime(2026, 1, 1),
        valid_to=datetime(2026, 12, 31),
    )
    assert relation.predicate == "knows"
    assert relation.valid_from is not None

    # Cross-scope endpoint must fail.
    other = scope.model_copy(update={"session_id": "other"})
    stranger = backend.add_entity(other, "person", "Stranger")
    with pytest.raises(ConflictError):
        backend.add_relation(scope, alice.id, "knows", stranger.id)


def test_entity_idempotency(backend: Any) -> None:
    scope = _unique_scope()
    first = backend.add_entity(scope, "person", "Alice")
    second = backend.add_entity(scope, "person", "alice")  # casefold identity
    assert first.id == second.id


# -- jobs ------------------------------------------------------------------


def test_job_enqueue_claim_complete_lifecycle(backend: Any) -> None:
    scope = _unique_scope()
    job = backend.enqueue_job(scope, "derive", {"observation_id": "abc"})
    assert job.status == "pending"

    claimed = backend.claim_job("worker-1")
    assert claimed.id == job.id
    assert claimed.status == "running"
    assert claimed.worker_id == "worker-1"

    done = backend.complete_job(job.id, "done")
    assert done.status == "done"

    with pytest.raises(NotFoundError):
        backend.claim_job("worker-2")  # queue empty


def test_job_completion_requires_claimed_state(backend: Any) -> None:
    scope = _unique_scope()
    job = backend.enqueue_job(scope, "derive", {"observation_id": "abc"})
    with pytest.raises(NotFoundError):
        backend.complete_job(job.id, "done")  # not claimed -> not found


def test_job_idempotency(backend: Any) -> None:
    scope = _unique_scope()
    first = backend.enqueue_job(scope, "derive", {"observation_id": "abc"})
    second = backend.enqueue_job(scope, "derive", {"observation_id": "abc"})
    assert first.id == second.id


def test_job_claim_can_skip_kinds(backend: Any) -> None:
    scope = _unique_scope()
    derive = backend.enqueue_job(scope, "derive", {"observation_id": "d1"})
    backend.enqueue_job(scope, "extract_facts", {"observation_id": "o1"})
    assert backend.claim_job("worker-1", exclude_kinds=("extract_facts",)).id == derive.id
    with pytest.raises(NotFoundError):
        backend.claim_job("worker-1", exclude_kinds=("extract_facts",))


def test_job_claim_by_kind_takes_only_that_kind_oldest_first(backend: Any) -> None:
    scope = _unique_scope()
    backend.enqueue_job(scope, "derive", {"observation_id": "d1"})
    queued = [backend.enqueue_job(scope, "extract_facts", {"observation_id": f"o{i}"}) for i in range(6)]
    # oldest first, whatever order the random ids sort in (the default claim orders by id)
    assert [backend.claim_job("worker-1", kind="extract_facts").id for _ in queued] == [j.id for j in queued]
    with pytest.raises(NotFoundError):
        backend.claim_job("worker-1", kind="extract_facts")
    assert backend.claim_job("worker-1").kind == "derive"


# -- outbox and audit ------------------------------------------------------


def test_outbox_and_audit_append(backend: Any) -> None:
    scope = _unique_scope()
    event = backend.append_outbox(scope, "memory.created", {"id": "m1"})
    assert event.kind == "memory.created"
    pending = backend.pending_outbox()
    assert any(item.id == event.id for item in pending)

    audit = backend.append_audit(scope, "memory.create", "m1", {"note": "x"})
    assert isinstance(audit, AuditEvent)
    if hasattr(backend, "list_audit"):
        listed = backend.list_audit(scope)
        assert any(item.id == audit.id for item in listed)


def test_batch_ingest_and_ack_many(backend: Any) -> None:
    """Live parity: batch ingest + batch ack behave like the singles."""
    scope = _unique_scope()
    observations = [
        Observation(scope=scope, content=f"batch live {i}", source={"uri": "live"})
        for i in range(15)
    ]
    pairs = backend.add_observations_and_enqueue_batch(observations)
    assert len(pairs) == 15
    assert len(backend.list_observations(scope)) == 15
    assert all(job.kind == "derive" for _, job in pairs)

    # Re-ingest idempotent: same ids returned, no dupes.
    again = backend.add_observations_and_enqueue_batch(observations)
    assert [o.id for o, _ in again] == [o.id for o, _ in pairs]
    assert len(backend.list_observations(scope)) == 15

    # Batch ack: all outbox events for the batch acked in one call.
    pending = backend.pending_outbox()
    created = [e for e in pending if e.kind == "observation.created"]
    assert len(created) == 15
    backend.ack_outbox_many([e.id for e in created])
    remaining = [e for e in backend.pending_outbox() if e.kind == "observation.created"]
    assert remaining == []


def test_batch_ingest_rolls_back_on_conflict(backend: Any) -> None:
    """Live parity: a mid-batch conflict must not half-commit (P0-4)."""
    scope = _unique_scope()
    dup = Observation(scope=scope, content="dup", id="dup-id-live")
    observations = [Observation(scope=scope, content=f"rollback {i}") for i in range(5)] + [dup, dup]
    with pytest.raises(Exception, match=r"IntegrityError|UNIQUE|conflict|duplicate key"):
        backend.add_observations_and_enqueue_batch(observations)
    assert len(backend.list_observations(scope)) == 0  # atomic rollback


# -- export / import -------------------------------------------------------


def test_export_import_roundtrip(backend: Any) -> None:
    scope = _unique_scope()
    backend.add_observation(Observation(scope=scope, content="export me"))
    payload = backend.export_json()

    # Import into a fresh instance of the same backend class.
    if isinstance(backend, PostgreSQLBackend):
        other = PostgreSQLBackend(dsn=PG_DSN)
    else:
        other = SQLiteRepository(backend.path.parent / "other.db")
    other.initialize()
    other.import_json(payload)
    assert len(other.list_observations(scope)) == 1
    other.close()


def test_export_checksum_rejects_tampering(backend: Any) -> None:
    scope = _unique_scope()
    backend.add_observation(Observation(scope=scope, content="tamper me"))
    payload = backend.export_json()

    document = json.loads(payload)
    document["records"][0]["content_hash"] = "deadbeef"
    with pytest.raises(ValueError):
        backend.import_json(json.dumps(document))


def test_import_rejects_rechecksummed_scope_metadata_forgery(backend: Any) -> None:
    scope = _unique_scope()
    backend.add_observation(Observation(scope=scope, content="private"))
    document = json.loads(backend.export_json())
    observation_record = next(item for item in document["records"] if item["record_type"] == "observation")
    observation_record["tenant_id"] = "attacker"
    document["checksum"] = backend.export_checksum(document["records"])

    with pytest.raises(ValueError, match="payload metadata"):
        backend.import_json(json.dumps(document))


def test_backup_writes_restorable_snapshot(backend: Any, tmp_path: Path) -> None:
    scope = _unique_scope()
    backend.add_observation(Observation(scope=scope, content="backup me"))
    destination = tmp_path / "severian-conformance.json"
    backend.backup(destination)
    assert destination.exists()
    assert destination.stat().st_size > 0
    if isinstance(backend, PostgreSQLBackend):
        # Postgres backup() is a portable JSON export document.
        assert "severian-v1" in destination.read_text(encoding="utf-8")
    destination.unlink(missing_ok=True)


# -- scope guard -----------------------------------------------------------


@pytest.mark.parametrize(
    "dimension",
    ["tenant_id", "profile_id", "collection_id", "agent_id", "session_id"],
)
def test_blank_scope_dimension_rejected(backend: Any, dimension: str) -> None:
    # model_copy bypasses Scope construction validation, forcing the
    # backend's own fail-closed guard to fire (contract defence-in-depth).
    scope = _scope().model_copy(update={dimension: "  "})
    with pytest.raises(ValueError):
        backend.get_observation(scope, "whatever")


# -- improvement 2: single-valued relations (both backends) ---------------


def _publish_fact(backend, scope: Scope, subject: str, predicate: str, obj: str) -> None:
    observation = backend.add_observation(
        Observation(scope=scope, content=f"{subject} {predicate} {obj}", source={"session_id": "s1"})
    )
    backend.publish_derivation(
        scope,
        entities=[("person", subject), ("organisation", obj)],
        relations=[(subject, predicate, obj)],
        memories=[],
        source_observation_id=observation.id,
    )


def _open_objects(backend, scope: Scope, predicate: str) -> set[str]:
    names = {entity.id: entity.name for entity in backend.list_entities(scope)}
    return {
        names[r.object_id] for r in backend.list_relations(scope)
        if r.predicate == predicate and r.valid_to is None and r.retracted_at is None
    }


def test_single_valued_relation_keeps_only_the_newest_value_open(backend) -> None:
    scope = _scope()
    _publish_fact(backend, scope, "Alice", "works_at", "Acme")
    _publish_fact(backend, scope, "Alice", "works_at", "Globex")
    assert _open_objects(backend, scope, "works_at") == {"Globex"}
    assert len([r for r in backend.list_relations(scope) if r.predicate == "works_at"]) == 2

    _publish_fact(backend, scope, "Alice", "works_at", "Acme")
    assert _open_objects(backend, scope, "works_at") == {"Acme"}


def test_multi_valued_relation_keeps_every_value_open(backend) -> None:
    scope = _scope()
    _publish_fact(backend, scope, "Alice", "works_with", "Bob")
    _publish_fact(backend, scope, "Alice", "works_with", "Carol")
    assert _open_objects(backend, scope, "works_with") == {"Bob", "Carol"}


# -- close_memory: a newer fact closes an older one without deleting it ------------


def _memory_for(backend, scope: Scope, text: str) -> Any:
    observation = backend.add_observation(Observation(scope=scope, content=f"obs for {text}"))
    return backend.add_memory(
        Memory(
            scope=scope,
            kind="user_fact",
            content=text,
            confidence=0.9,
            source_observation_ids=[observation.id],
            model_id="m",
            prompt_version="v",
        )
    )


_CLOSED_AT = datetime(2026, 1, 28, 4, 0, tzinfo=UTC)


def _pair(backend: Any, scope: Scope) -> tuple[Any, Any]:
    """An older home and the newer one that will replace it."""
    return (
        _memory_for(backend, scope, "The user lives in Brighton."),
        _memory_for(backend, scope, "The user lives in Bath."),
    )


def test_close_memory_sets_the_close_fields_and_keeps_the_memory(backend) -> None:
    scope = _unique_scope()
    old, new = _pair(backend, scope)
    assert old.valid_until is None and old.replaced_by_id is None

    assert backend.close_memory(scope, old.id, valid_until=_CLOSED_AT, replaced_by_id=new.id) is True

    stored = backend.get_memory(scope, old.id)
    assert stored.valid_until == _CLOSED_AT and stored.replaced_by_id == new.id
    assert stored.content == old.content and stored.superseded_by_id is None  # not superseded, not deleted
    assert stored.id in {m.id for m in backend.list_memories(scope)}  # still an active memory
    assert backend.get_memory(scope, new.id).valid_until is None  # the newer one is untouched


def test_close_memory_is_idempotent_and_never_reopens_or_rewrites(backend) -> None:
    scope = _unique_scope()
    old, new = _pair(backend, scope)
    third = _memory_for(backend, scope, "The user lives in Leeds.")
    assert backend.close_memory(scope, old.id, valid_until=_CLOSED_AT, replaced_by_id=new.id) is True
    again = backend.close_memory(scope, old.id, valid_until=_CLOSED_AT.replace(day=29), replaced_by_id=third.id)
    assert again is False  # already closed: nothing changes, so the first answer stands
    stored = backend.get_memory(scope, old.id)
    assert stored.valid_until == _CLOSED_AT and stored.replaced_by_id == new.id


def test_close_memory_respects_scope(backend) -> None:
    scope, other = _unique_scope(), _unique_scope()
    old, new = _pair(backend, scope)
    assert backend.close_memory(other, old.id, valid_until=_CLOSED_AT, replaced_by_id=new.id) is False
    assert backend.get_memory(scope, old.id).valid_until is None


def test_close_memory_unknown_id_returns_false(backend) -> None:
    scope = _unique_scope()
    assert backend.close_memory(scope, "no-such-memory", valid_until=_CLOSED_AT, replaced_by_id="x") is False


def test_close_memory_skips_a_superseded_memory(backend) -> None:
    scope = _unique_scope()
    observation = backend.add_observation(Observation(scope=scope, content="obs"))
    old = backend.add_memory(
        Memory(
            scope=scope,
            kind="fact",
            content="first",
            confidence=0.9,
            source_observation_ids=[observation.id],
            model_id="m",
            prompt_version="v",
        )
    )
    backend.supersede_memories_for_source(scope, observation.id)
    assert backend.close_memory(scope, old.id, valid_until=_CLOSED_AT, replaced_by_id="x") is False


def test_record_memory_usage_counts_each_hit_on_an_active_memory_only(backend) -> None:
    """One more hit, one more count, on both backends; a replaced memory is left alone."""
    scope = _unique_scope()
    observation = backend.add_observation(Observation(scope=scope, content="obs"))
    memory = backend.add_memory(
        Memory(
            scope=scope,
            kind="fact",
            content="used",
            confidence=0.9,
            source_observation_ids=[observation.id],
            model_id="m",
            prompt_version="v",
        )
    )
    assert backend.record_memory_usage(scope, memory.id).usage_count == 1
    assert backend.record_memory_usage(scope, memory.id).usage_count == 2
    backend.supersede_memories_for_source(scope, observation.id)
    assert backend.record_memory_usage(scope, memory.id).usage_count == 2  # a replaced memory is not counted


def test_close_memory_survives_a_usage_update(backend) -> None:
    scope = _unique_scope()
    old, new = _pair(backend, scope)
    backend.close_memory(scope, old.id, valid_until=_CLOSED_AT, replaced_by_id=new.id)
    backend.record_memory_usage(scope, old.id)  # a read-modify-write elsewhere must not drop the close
    stored = backend.get_memory(scope, old.id)
    assert stored.valid_until == _CLOSED_AT and stored.replaced_by_id == new.id
    assert stored.usage_count == 1


def test_task_notes_conform_on_both_backends(backend):
    """One current note per task, history kept in order, scoped, clearable (task progress)."""
    scope, other = _scope(), _scope(profile_id="p2")
    assert backend.get_task_note(scope, "hps") == (None, [])
    backend.set_task_note(scope, "hps", "first", {"n": 1})
    backend.set_task_note(scope, "hps", "second", {"n": 2})
    backend.set_task_note(scope, "other", "x", {})
    current, history = backend.get_task_note(scope, "hps")
    assert current is not None and (current.state, current.metadata) == ("second", {"n": 2})
    assert [n.state for n in history] == ["first"] and history[0].replaced_at is not None
    assert [n.task for n in backend.list_task_notes(scope)] == ["other", "hps"]
    assert backend.list_task_notes(other) == [] and backend.get_task_note(other, "hps") == (None, [])
    assert backend.clear_task_note(scope, "hps") is True
    assert backend.clear_task_note(scope, "hps") is False
    assert [n.task for n in backend.list_task_notes(scope)] == ["other"]
    assert [n.state for n in backend.get_task_note(scope, "hps")[1]] == ["first"]


# --- M0: snapshot round-trip parity + cross-backend restore (plan v2 M0; REV MG-1) ---

_M0_QUERIES = ("Alice works at", "deploy window", "Globex", "Acme", "Alice")


def _m0_shape(bundle: Any, scope: Scope) -> None:
    """Production-shaped store: derive relations (one ended by replacement),
    a corrected-then-erased observation, task-note history, a manual dated relation."""
    worker = DerivationWorker(bundle.repository, bundle.derivation, bundle.projection)
    service = bundle.service
    service.ingest_observation(scope, content="Alice works at Acme")
    worker.drain(gateway=bundle.gateway)
    service.ingest_observation(scope, content="Alice works at Globex")
    worker.drain(gateway=bundle.gateway)
    view = service.ingest_observation(scope, content="The deploy window is Tuesday")
    worker.drain(gateway=bundle.gateway)
    revision = service.revise_observation(scope, view.observation_id, "The deploy window is Thursday")
    worker.drain(gateway=bundle.gateway)
    service.erase_observation(scope, revision.id)
    worker.drain(gateway=bundle.gateway)
    service.set_task_note(scope, task="m0-round-trip", state="first state", metadata={"step": 1})
    service.set_task_note(scope, task="m0-round-trip", state="second state", metadata={"step": 2})
    active = [
        m for m in bundle.repository.list_memories(scope)
        if m.superseded_by_id is None and m.valid_until is None
    ]
    if len(active) >= 2:
        bundle.repository.close_memory(
            scope, active[0].id, valid_until=datetime(2026, 3, 1, tzinfo=UTC), replaced_by_id=active[1].id
        )
    alice = bundle.repository.add_entity(scope, "person", "M0 Manual Alice")
    org = bundle.repository.add_entity(scope, "org", "M0 Manual Org")
    start = datetime(2026, 1, 1, tzinfo=UTC)
    bundle.repository.add_relation(
        scope, alice.id, "visited", org.id, valid_from=start, valid_to=start + timedelta(days=1)
    )


def _m0_build(backend: str, tmp_path: Path, tag: str, *, target: bool = False) -> Any:
    if backend == "sqlite":
        return build_bundle(
            database=tmp_path / f"{tag}.db",
            fts=tmp_path / f"{tag}.fts",
            vectors=tmp_path / f"{tag}.vec",
        )
    dsn = PG_DSN.rsplit("/", 1)[0] + "/severian_dst" if target else PG_DSN
    if target:
        _ensure_pg_database(PG_DSN, "severian_dst")
    return build_bundle(backend="postgresql", dsn=dsn)


def _ensure_pg_database(admin_dsn: str, name: str) -> None:
    """Create the cross-backend target database when the server lacks it (fresh CI)."""
    import psycopg
    from psycopg import sql

    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone()
        if exists is None:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))


@pytest.mark.skipif(not PG_DSN, reason="SEVERIAN_PG_DSN not set; live PostgreSQL lane")
@pytest.mark.parametrize(
    ("source_backend", "target_backend"),
    [("sqlite", "postgresql"), ("postgresql", "sqlite"), ("postgresql", "postgresql")],
)
def test_snapshot_round_trip_cross_backend(tmp_path, source_backend, target_backend) -> None:
    unique = uuid.uuid4().hex[:10]
    tenant, collection = f"m0x{unique}", f"m0xc{unique}"
    scope = Scope(
        tenant_id=tenant, profile_id="p1", collection_id=collection, agent_id="a1", session_id="s1"
    )
    source = _m0_build(source_backend, tmp_path, "src")
    source.repository.create_collection(Collection(id=collection, tenant_id=tenant, name="M0X"))
    _m0_shape(source, scope)
    exported = source.repository.export_json()
    # Round-trip only this test's tenant: the live PG source/target databases
    # are shared across params, so foreign records must not ride along.
    doc = json.loads(exported)
    doc["records"] = [r for r in doc["records"] if r["tenant_id"] == tenant]
    doc["checksum"] = source.repository.export_checksum(doc["records"])
    exported = json.dumps(doc, sort_keys=True)
    before = [
        [hit.memory_id for hit in source.service.search(scope, query=q, limit=10)]
        for q in _M0_QUERIES
    ]
    source.close()

    target = _m0_build(target_backend, tmp_path, "dst", target=True)
    target.repository.import_json(exported)
    target.projection.rebuild(scope)
    after = [
        [hit.memory_id for hit in target.service.search(scope, query=q, limit=10)]
        for q in _M0_QUERIES
    ]
    assert after == before
    src_records = {
        r["id"]: r for r in json.loads(exported)["records"] if r["tenant_id"] == tenant
    }
    dst_records = {
        r["id"]: r
        for r in json.loads(target.repository.export_json())["records"]
        if r["tenant_id"] == tenant
    }
    assert dst_records == src_records
    target.close()


# --- M2: mutation audit coverage (plan v2 M2; REV A2, MG-4) ------------------
#
# Every payload-mutating canonical write must leave exactly one append-only
# audit row per affected target, inside the same transaction, with ids/time in
# metadata and no new outbox event. ``record_memory_usage`` is exempt (read
# path, dormant in production); task notes are out of scope (working state).
# ``supersede_memory`` must stop writing a stale read-back copy.

_M2_CLOSED_AT = datetime(2026, 2, 3, 9, 30, tzinfo=UTC)

_NEW_OPERATIONS = ("supersede", "close", "source_superseded", "retract", "unsupport", "reopen")


def _audit_rows(backend: Any, scope: Scope, action: str | None = None) -> list[AuditEvent]:
    rows = backend.list_audit(scope)
    return rows if action is None else [row for row in rows if row.action == action]


def _outbox_ids(backend: Any) -> set[str]:
    return {item.id for item in backend.pending_outbox()}


def _assert_no_new_outbox_events(backend: Any) -> None:
    """The audit-only helper never drives the projection: no outbox row carries these ops."""
    kinds = [item.kind for item in backend.pending_outbox()]
    assert [kind for kind in kinds if any(op in kind for op in _NEW_OPERATIONS)] == []


def _audit_round_trip(backend: Any, scope: Scope, tmp_path: Path, tag: str) -> None:
    """M0 rule: every newly audited path still exports and re-imports unchanged."""
    document = json.loads(backend.export_json())
    document["records"] = [row for row in document["records"] if row["tenant_id"] == scope.tenant_id]
    document["checksum"] = backend.export_checksum(document["records"])
    target = SQLiteRepository(tmp_path / f"m2-{tag}.db")
    target.initialize()
    try:
        target.import_json(json.dumps(document, sort_keys=True))
        want = [(row.action, row.target_id, row.metadata) for row in backend.list_audit(scope)]
        got = [(row.action, row.target_id, row.metadata) for row in target.list_audit(scope)]
        assert got == want
    finally:
        target.close()


def test_close_memory_writes_exactly_one_audit_row(backend, tmp_path) -> None:
    scope = _unique_scope()
    old, new = _pair(backend, scope)
    before = _outbox_ids(backend)

    assert backend.close_memory(scope, old.id, valid_until=_M2_CLOSED_AT, replaced_by_id=new.id) is True

    rows = _audit_rows(backend, scope, "memory.close")
    assert [row.target_id for row in rows] == [old.id]
    assert rows[0].metadata["replaced_by_id"] == new.id
    # New datetimes in the payload use pydantic's JSON encoding (Z), not isoformat(+00:00).
    assert rows[0].metadata["valid_until"] == "2026-02-03T09:30:00Z"
    assert _outbox_ids(backend) == before
    _assert_no_new_outbox_events(backend)
    _audit_round_trip(backend, scope, tmp_path, "close")


def test_close_memory_audits_nothing_when_it_changes_nothing(backend, tmp_path) -> None:
    scope = _unique_scope()
    old, new = _pair(backend, scope)
    assert backend.close_memory(scope, old.id, valid_until=_M2_CLOSED_AT, replaced_by_id=new.id) is True

    assert backend.close_memory(scope, old.id, valid_until=_M2_CLOSED_AT, replaced_by_id=new.id) is False
    assert backend.close_memory(scope, "no-such-memory", valid_until=_M2_CLOSED_AT, replaced_by_id="x") is False
    assert backend.close_memory(_unique_scope(), old.id, valid_until=_M2_CLOSED_AT, replaced_by_id="x") is False

    assert len(_audit_rows(backend, scope, "memory.close")) == 1
    _audit_round_trip(backend, scope, tmp_path, "close-noop")


def test_supersede_memory_writes_one_audit_row_and_refuses_a_second(backend, tmp_path) -> None:
    scope = _unique_scope()
    keeper = _memory_for(backend, scope, "The user prefers tea.")
    loser = _memory_for(backend, scope, "The user prefers coffee.")
    before = _outbox_ids(backend)

    updated = backend.supersede_memory(scope, loser.id, keeper.id)
    assert updated.superseded_by_id == keeper.id

    rows = _audit_rows(backend, scope, "memory.supersede")
    assert [row.target_id for row in rows] == [loser.id]
    assert rows[0].metadata["replacement_id"] == keeper.id

    with pytest.raises(ConflictError):
        backend.supersede_memory(scope, loser.id, keeper.id)  # already superseded
    with pytest.raises(ConflictError):
        backend.supersede_memory(scope, keeper.id, keeper.id)  # itself
    assert len(_audit_rows(backend, scope, "memory.supersede")) == 1

    # 0.6.7: the one guarded write that DOES drive the projections. The replaced memory must leave the
    # search indexes, so the write owes them exactly one event naming it; the refused calls added none.
    # (Every other guarded write below stays audit-only.)
    new_events = [item for item in backend.pending_outbox() if item.id not in before]
    assert [(item.kind, item.payload["id"]) for item in new_events] == [("memory.superseded", loser.id)]
    _audit_round_trip(backend, scope, tmp_path, "supersede")


def test_supersede_memory_refuses_a_foreign_scope_and_an_absent_id_with_conflict(backend) -> None:
    """One conditional UPDATE, so one outcome: nothing matched is ``ConflictError``.

    Owner rule 20/11 (supersedes the old "absent ⇒ ``NotFoundError``" port
    convention): the write is a single rowcount-guarded UPDATE, and ``rowcount
    == 0`` means the target is not an active memory in this scope — absent,
    foreign scope, erased or already superseded. Every one of those surfaces as
    ``ConflictError`` on BOTH backends, with no diagnostic read to classify it
    and nothing written.
    """
    scope, other = _unique_scope(), _unique_scope()
    keeper = _memory_for(backend, scope, "The user prefers tea.")
    loser = _memory_for(backend, scope, "The user prefers coffee.")

    with pytest.raises(ConflictError):
        backend.supersede_memory(other, loser.id, keeper.id)  # foreign scope
    with pytest.raises(ConflictError):
        backend.supersede_memory(scope, "no-such-memory", keeper.id)  # absent
    with pytest.raises(ConflictError):
        backend.supersede_memory(scope, loser.id, loser.id)  # itself

    assert backend.get_memory(scope, loser.id).superseded_by_id is None
    assert backend.get_memory(scope, keeper.id).superseded_by_id is None
    assert _audit_rows(backend, other) == []
    assert _audit_rows(backend, scope, "memory.supersede") == []


def _sibling_handle(backend: Any) -> Any:
    """A second, independent handle on the same store (a genuine concurrent writer)."""
    if isinstance(backend, PostgreSQLBackend):
        return PostgreSQLBackend(dsn=PG_DSN)
    return SQLiteRepository(backend.path)


def test_supersede_memory_does_not_lose_a_concurrent_close(backend, tmp_path) -> None:
    """MG-4 lost update: a close landing between the read and the write must survive.

    The close is committed on a SEPARATE connection the moment supersede_memory is
    about to issue its UPDATE — the deterministic interleaving that a stale read-back
    copy loses. The fix writes one conditional UPDATE of the CURRENT payload, so the
    close's ``valid_until``/``replaced_by_id`` survive.
    """
    scope = _unique_scope()
    keeper = _memory_for(backend, scope, "The user prefers tea.")
    loser = _memory_for(backend, scope, "The user prefers coffee.")
    closer = _sibling_handle(backend)
    interleaved: list[str] = []

    def close_first(_connection, _cursor, statement, _parameters, _context, _many):
        if interleaved or not statement.lstrip().upper().startswith("UPDATE RECORDS"):
            return
        interleaved.append(statement.split()[0])
        closer.close_memory(scope, loser.id, valid_until=_M2_CLOSED_AT, replaced_by_id=keeper.id)

    event.listen(backend.engine, "before_cursor_execute", close_first)
    try:
        backend.supersede_memory(scope, loser.id, keeper.id)
    finally:
        event.remove(backend.engine, "before_cursor_execute", close_first)
        closer.close()

    assert interleaved, "the concurrent close must interleave inside supersede_memory"
    stored = backend.get_memory(scope, loser.id)
    assert stored.superseded_by_id == keeper.id  # the supersede landed
    assert stored.valid_until == _M2_CLOSED_AT  # ... and the close was not lost
    assert stored.replaced_by_id == keeper.id
    _audit_round_trip(backend, scope, tmp_path, "race")


# --- 0.6.7: a merge's survivor takes on the merged copy's sources ------------------------
#
# ``add_memory_sources`` is audit-only like the other M2 writes (no outbox event: no index reads
# sources). It must also move the stored identity key, because a snapshot import rebuilds that key
# from the payload and rejects a memory whose sources no longer match it.


def test_add_memory_sources_extends_in_order_audits_once_and_round_trips(backend, tmp_path) -> None:
    scope = _unique_scope()
    keeper = _memory_for(backend, scope, "The user prefers tea.")
    other = _memory_for(backend, scope, "The user prefers coffee.")
    before = _outbox_ids(backend)

    updated = backend.add_memory_sources(scope, keeper.id, list(other.source_observation_ids))

    want = [*keeper.source_observation_ids, *other.source_observation_ids]
    assert updated.source_observation_ids == want
    assert backend.get_memory(scope, keeper.id).source_observation_ids == want
    rows = _audit_rows(backend, scope, "memory.sources_added")
    assert [row.target_id for row in rows] == [keeper.id]
    assert rows[0].metadata["added"] == list(other.source_observation_ids)
    assert _outbox_ids(backend) == before
    _audit_round_trip(backend, scope, tmp_path, "sources")


def test_add_memory_sources_adds_nothing_twice(backend) -> None:
    scope = _unique_scope()
    keeper = _memory_for(backend, scope, "The user prefers tea.")
    other = _memory_for(backend, scope, "The user prefers coffee.")
    backend.add_memory_sources(scope, keeper.id, list(other.source_observation_ids))

    again = backend.add_memory_sources(
        scope, keeper.id, [*other.source_observation_ids, *keeper.source_observation_ids]
    )

    assert again.source_observation_ids == [*keeper.source_observation_ids, *other.source_observation_ids]
    assert len(_audit_rows(backend, scope, "memory.sources_added")) == 1


def test_add_memory_sources_refuses_what_is_not_an_active_memory_or_a_same_scope_source(backend) -> None:
    scope = _unique_scope()
    keeper = _memory_for(backend, scope, "The user prefers tea.")
    loser = _memory_for(backend, scope, "The user prefers coffee.")
    backend.supersede_memory(scope, loser.id, keeper.id)
    elsewhere = _unique_scope()
    backend.create_collection(Collection(id=elsewhere.collection_id, tenant_id=elsewhere.tenant_id, name="Other"))
    foreign = backend.add_observation(Observation(scope=elsewhere, content="a message from another scope"))

    with pytest.raises(ConflictError):
        backend.add_memory_sources(scope, loser.id, list(keeper.source_observation_ids))  # superseded
    with pytest.raises(ConflictError):
        backend.add_memory_sources(elsewhere, keeper.id, list(loser.source_observation_ids))  # foreign scope
    with pytest.raises(ConflictError):  # absent: the same outcome as a foreign-scope memory
        backend.add_memory_sources(scope, "no-such-memory", list(loser.source_observation_ids))
    with pytest.raises(ConflictError):
        backend.add_memory_sources(scope, keeper.id, [foreign.id])  # a source from another scope
    with pytest.raises(NotFoundError):
        backend.add_memory_sources(scope, keeper.id, ["no-such-observation"])  # a source that does not exist

    assert backend.get_memory(scope, keeper.id).source_observation_ids == keeper.source_observation_ids
    assert _audit_rows(backend, scope, "memory.sources_added") == []


def test_add_memory_sources_does_not_lose_a_concurrent_close(backend, tmp_path) -> None:
    """MG-4 lost update, for the new write: a close landing between its read and its UPDATE survives."""
    scope = _unique_scope()
    keeper = _memory_for(backend, scope, "The user prefers tea.")
    other = _memory_for(backend, scope, "The user prefers coffee.")
    closer = _sibling_handle(backend)
    interleaved: list[str] = []

    def close_first(_connection, _cursor, statement, _parameters, _context, _many):
        if interleaved or not statement.lstrip().upper().startswith("UPDATE RECORDS"):
            return
        interleaved.append(statement.split()[0])
        closer.close_memory(scope, keeper.id, valid_until=_M2_CLOSED_AT, replaced_by_id=other.id)

    event.listen(backend.engine, "before_cursor_execute", close_first)
    try:
        backend.add_memory_sources(scope, keeper.id, list(other.source_observation_ids))
    finally:
        event.remove(backend.engine, "before_cursor_execute", close_first)
        closer.close()

    assert interleaved, "the concurrent close must interleave inside add_memory_sources"
    stored = backend.get_memory(scope, keeper.id)
    assert stored.source_observation_ids == [*keeper.source_observation_ids, *other.source_observation_ids]
    assert stored.valid_until == _M2_CLOSED_AT  # the close was not lost
    _audit_round_trip(backend, scope, tmp_path, "sources-race")


def test_supersede_memories_for_source_writes_one_row_per_memory(backend, tmp_path) -> None:
    scope = _unique_scope()
    observation = backend.add_observation(Observation(scope=scope, content="two facts, one source"))
    first = backend.add_memory(
        Memory(
            scope=scope,
            kind="fact",
            content="first derived fact",
            confidence=0.9,
            source_observation_ids=[observation.id],
            model_id="m",
            prompt_version="v",
        )
    )
    second = backend.add_memory(
        Memory(
            scope=scope,
            kind="fact",
            content="second derived fact",
            confidence=0.9,
            source_observation_ids=[observation.id],
            model_id="m",
            prompt_version="v",
        )
    )
    untouched = _memory_for(backend, scope, "a fact with a different source")

    assert backend.supersede_memories_for_source(scope, observation.id) == 2

    rows = _audit_rows(backend, scope, "memory.source_superseded")
    assert sorted(row.target_id for row in rows) == sorted([first.id, second.id])
    assert {row.metadata["observation_id"] for row in rows} == {observation.id}
    assert untouched.id not in {row.target_id for row in rows}

    # Idempotent: a second pass changes nothing, so it audits nothing.
    assert backend.supersede_memories_for_source(scope, observation.id) == 0
    assert len(_audit_rows(backend, scope, "memory.source_superseded")) == 2
    _assert_no_new_outbox_events(backend)
    _audit_round_trip(backend, scope, tmp_path, "source-superseded")


def test_retract_relations_for_source_audits_unsupport_then_retract(backend, tmp_path) -> None:
    scope = _unique_scope()
    first_source = backend.add_observation(Observation(scope=scope, content="Alice works at Acme"))
    second_source = backend.add_observation(Observation(scope=scope, content="Acme says Alice is here"))
    for source in (first_source, second_source):
        backend.publish_derivation(
            scope,
            entities=[("person", "Alice"), ("organisation", "Acme")],
            relations=[("Alice", "works_at", "Acme")],
            memories=[],
            source_observation_id=source.id,
        )
    relations = [rel for rel in backend.list_relations(scope) if rel.predicate == "works_at"]
    assert len(relations) == 1
    relation = relations[0]
    assert set(relation.source_observation_ids) == {first_source.id, second_source.id}

    # One support lost, another remains: unsupported, not retracted.
    backend.retract_relations_for_source(scope, first_source.id)
    unsupported = _audit_rows(backend, scope, "relation.unsupport")
    assert [row.target_id for row in unsupported] == [relation.id]
    assert unsupported[0].metadata["observation_id"] == first_source.id
    assert unsupported[0].metadata["retracted"] is False

    # Last support lost: retracted.
    backend.retract_relations_for_source(scope, second_source.id)
    retracted = _audit_rows(backend, scope, "relation.retract")
    assert [row.target_id for row in retracted] == [relation.id]
    assert retracted[0].metadata["observation_id"] == second_source.id
    assert retracted[0].metadata["retracted"] is True

    _assert_no_new_outbox_events(backend)
    _audit_round_trip(backend, scope, tmp_path, "relation-retract")


def test_publish_derivation_audits_a_supported_relation_and_its_ending(backend, tmp_path) -> None:
    scope = _unique_scope()
    first = backend.add_observation(Observation(scope=scope, content="Alice works at Acme"))
    backend.publish_derivation(
        scope,
        entities=[("person", "Alice"), ("organisation", "Acme")],
        relations=[("Alice", "works_at", "Acme")],
        memories=[],
        source_observation_id=first.id,
    )
    acme = next(rel for rel in backend.list_relations(scope) if rel.predicate == "works_at")

    second = backend.add_observation(Observation(scope=scope, content="Acme confirms Alice"))
    backend.publish_derivation(
        scope,
        entities=[("person", "Alice"), ("organisation", "Acme")],
        relations=[("Alice", "works_at", "Acme")],
        memories=[],
        source_observation_id=second.id,
    )
    supported = _audit_rows(backend, scope, "relation.support")
    assert [row.target_id for row in supported] == [acme.id]
    assert supported[0].metadata["source_observation_id"] == second.id

    # A newer single-valued statement ends the old value: its end is audited.
    third = backend.add_observation(Observation(scope=scope, content="Alice works at Globex"))
    backend.publish_derivation(
        scope,
        entities=[("person", "Alice"), ("organisation", "Globex")],
        relations=[("Alice", "works_at", "Globex")],
        memories=[],
        source_observation_id=third.id,
    )
    globex = next(
        rel
        for rel in backend.list_relations(scope)
        if rel.predicate == "works_at" and rel.object_id != acme.object_id
    )
    ended = _audit_rows(backend, scope, "relation.end")
    assert [row.target_id for row in ended] == [acme.id]
    assert ended[0].metadata["replaced_by_id"] == globex.id
    assert str(ended[0].metadata["valid_to"]).endswith("Z")

    _assert_no_new_outbox_events(backend)
    _audit_round_trip(backend, scope, tmp_path, "relation-end")


def test_publish_derivation_audits_reopening_a_restated_relation(backend, tmp_path) -> None:
    scope = _unique_scope()

    def publish(content: str, subject: str, obj: str) -> None:
        observation = backend.add_observation(Observation(scope=scope, content=content))
        backend.publish_derivation(
            scope,
            entities=[("person", subject), ("organisation", obj)],
            relations=[(subject, "works_at", obj)],
            memories=[],
            source_observation_id=observation.id,
        )

    publish("Alice works at Acme", "Alice", "Acme")
    acme = next(rel for rel in backend.list_relations(scope) if rel.predicate == "works_at")
    publish("Alice works at Globex", "Alice", "Globex")  # the Acme relation is ended
    publish("Alice is back at Acme", "Alice", "Acme")  # ... and restated: reopened

    reopened = _audit_rows(backend, scope, "relation.reopen")
    assert [row.target_id for row in reopened] == [acme.id]
    open_values = [rel for rel in backend.list_relations(scope) if rel.predicate == "works_at"]
    assert [(rel.object_id, rel.valid_to) for rel in open_values if rel.id == acme.id] == [
        (acme.object_id, None)
    ]
    _audit_round_trip(backend, scope, tmp_path, "relation-reopen")


def _payload_action(payload: Any) -> str | None:
    """The audit action inside a bound payload, whatever the driver wraps it in.

    SQLite binds the JSON column as text; psycopg binds it as a ``Jsonb`` wrapper
    whose ``repr`` is truncated, so the value must be unwrapped, never string-matched.
    """
    for candidate in (payload, getattr(payload, "obj", None), getattr(payload, "adapted", None)):
        if isinstance(candidate, dict):
            return candidate.get("action")
        if isinstance(candidate, (str, bytes)):
            try:
                parsed = json.loads(candidate)
            except (TypeError, ValueError):
                continue
            if isinstance(parsed, dict):
                return parsed.get("action")
    return None


def _is_audit_insert(statement: str, parameters: Any, action: str | None = None) -> bool:
    """True for the INSERT of an audit record (optionally of one specific action)."""
    if not statement.lstrip().upper().startswith("INSERT INTO RECORDS"):
        return False
    if isinstance(parameters, dict):
        if parameters.get("record_type") != "audit":
            return False
        return action is None or _payload_action(parameters.get("payload")) == action
    try:
        values = list(parameters)
    except TypeError:  # pragma: no cover - unexpected driver shape
        return False
    if len(values) < 2 or values[1] != "audit":
        return False
    return action is None or action in str(parameters)


def test_close_memory_and_its_audit_row_commit_together(backend) -> None:
    """Same transaction: if the audit row cannot be written, the close does not happen."""
    scope = _unique_scope()
    old, new = _pair(backend, scope)

    def reject(_connection, _cursor, statement, parameters, _context, _many):
        if _is_audit_insert(statement, parameters, "memory.close"):
            raise RuntimeError("injected audit failure")

    event.listen(backend.engine, "before_cursor_execute", reject)
    try:
        with pytest.raises(RuntimeError, match="injected audit failure"):
            backend.close_memory(scope, old.id, valid_until=_M2_CLOSED_AT, replaced_by_id=new.id)
    finally:
        event.remove(backend.engine, "before_cursor_execute", reject)

    stored = backend.get_memory(scope, old.id)
    assert stored.valid_until is None and stored.replaced_by_id is None
    assert _audit_rows(backend, scope, "memory.close") == []


def test_supersede_memory_and_its_audit_row_commit_together(backend) -> None:
    scope = _unique_scope()
    keeper = _memory_for(backend, scope, "The user prefers tea.")
    loser = _memory_for(backend, scope, "The user prefers coffee.")

    def reject(_connection, _cursor, statement, parameters, _context, _many):
        if _is_audit_insert(statement, parameters, "memory.supersede"):
            raise RuntimeError("injected audit failure")

    event.listen(backend.engine, "before_cursor_execute", reject)
    try:
        with pytest.raises(RuntimeError, match="injected audit failure"):
            backend.supersede_memory(scope, loser.id, keeper.id)
    finally:
        event.remove(backend.engine, "before_cursor_execute", reject)

    assert backend.get_memory(scope, loser.id).superseded_by_id is None
    assert _audit_rows(backend, scope, "memory.supersede") == []


def test_relation_end_and_its_audit_row_commit_with_the_publish(backend) -> None:
    scope = _unique_scope()
    backend.publish_derivation(
        scope,
        entities=[("person", "Alice"), ("organisation", "Acme")],
        relations=[("Alice", "works_at", "Acme")],
        memories=[],
        source_observation_id=backend.add_observation(
            Observation(scope=scope, content="Alice works at Acme")
        ).id,
    )

    def reject(_connection, _cursor, statement, parameters, _context, _many):
        if _is_audit_insert(statement, parameters, "relation.end"):
            raise RuntimeError("injected audit failure")

    event.listen(backend.engine, "before_cursor_execute", reject)
    try:
        with pytest.raises(RuntimeError, match="injected audit failure"):
            backend.publish_derivation(
                scope,
                entities=[("person", "Alice"), ("organisation", "Globex")],
                relations=[("Alice", "works_at", "Globex")],
                memories=[],
                source_observation_id=backend.add_observation(
                    Observation(scope=scope, content="Alice works at Globex")
                ).id,
            )
    finally:
        event.remove(backend.engine, "before_cursor_execute", reject)

    # The whole publish rolled back: the old value is still the open one.
    assert _open_objects(backend, scope, "works_at") == {"Acme"}
    assert _audit_rows(backend, scope, "relation.end") == []


def _curation_corpus(backend: Any, scope: Scope) -> tuple[Memory, Memory]:
    """A fresh memory and a stale low-confidence one, so one pass scores both."""
    fresh = _memory_for(backend, scope, "The user likes tea with breakfast.")
    stale = backend.add_memory(
        Memory(
            scope=scope,
            kind="fact",
            content="The user once mentioned a hobby.",
            confidence=0.05,
            source_observation_ids=list(fresh.source_observation_ids),
            model_id="m",
            prompt_version="v",
            created_at=datetime.now(UTC) - timedelta(days=400),
        )
    )
    return fresh, stale


def test_curation_report_reference_is_audited_on_both_backends(backend, tmp_path) -> None:
    """The marker claims "review proposals in audit"; the reference must persist."""
    scope = _unique_scope()
    fresh, stale = _curation_corpus(backend, scope)

    report = CurationService(backend).curate(scope)

    assert report.review_marker_ids
    rows = _audit_rows(backend, scope, "curation.report")
    assert [row.target_id for row in rows] == report.review_marker_ids
    metadata = rows[0].metadata
    assert metadata["report_id"] == report.report_id
    # The marker is named ONCE, by the row's target_id: a second copy of the id in
    # metadata could disagree with the row it rides on (an identical marker
    # already in the scope is reused, and the write decides which one it names).
    assert "review_marker_id" not in metadata
    assert metadata["memories_scored"] >= 2
    assert metadata["low_value_candidates"] == len(metadata["low_value_ids"])
    assert stale.id in metadata["low_value_ids"]
    assert fresh.id not in metadata["low_value_ids"]
    assert metadata["contradiction_pairs"] == len(metadata["contradiction_ids"])
    _audit_round_trip(backend, scope, tmp_path, "curation")


def test_add_memory_with_audit_writes_one_memory_and_one_audit_row(backend, tmp_path) -> None:
    """The combined write: ``add_memory``'s creation, plus ONE audit row, atomically."""
    scope = _unique_scope()
    observation = backend.add_observation(Observation(scope=scope, content="the user prefers tea"))
    memory = Memory(
        scope=scope,
        kind="curation_review",
        content="Curation review: 2 memories scored, 0 low-value candidates.",
        source_observation_ids=[observation.id],
        model_id="m",
        prompt_version="v",
        confidence=1.0,
    )
    before = _outbox_ids(backend)

    stored, row = backend.add_memory_with_audit(
        memory,
        action="curation.report",
        metadata_={"report_id": "r-1", "observed_at": datetime(2026, 2, 3, 9, 30, tzinfo=UTC)},
    )

    assert stored.id == memory.id
    assert backend.get_memory(scope, memory.id).content == memory.content
    assert (row.action, row.target_id) == ("curation.report", memory.id)
    # The RETURNED event carries the caller's own values. What is STORED goes
    # through pydantic's JSON encoding, so a datetime lands as the Z form
    # ("2026-02-03T09:30:00Z"), like every other new payload field, and the
    # export/import round-trip keeps it intact.
    assert row.metadata["observed_at"] == datetime(2026, 2, 3, 9, 30, tzinfo=UTC)
    assert [(r.action, r.target_id, r.metadata) for r in _audit_rows(backend, scope, "curation.report")] == [
        ("curation.report", memory.id, {"report_id": "r-1", "observed_at": "2026-02-03T09:30:00Z"})
    ]

    # add_memory's creation semantics are kept: exactly one memory.created outbox
    # event, which is what drives the projection.
    new_events = [item for item in backend.pending_outbox() if item.id not in before]
    assert [(item.kind, item.payload) for item in new_events] == [("memory.created", {"id": memory.id})]

    # A repeat call dedupes onto the stored marker (one memory) and still lands its
    # own reference row, naming the memory that is actually stored.
    again, second = backend.add_memory_with_audit(memory, action="curation.report", metadata_={"report_id": "r-2"})
    assert again.id == memory.id and second.target_id == memory.id
    assert len([m for m in backend.list_memories(scope) if m.kind == "curation_review"]) == 1
    assert len(_audit_rows(backend, scope, "curation.report")) == 2
    _audit_round_trip(backend, scope, tmp_path, "memory-with-audit")


def test_add_memory_with_audit_and_its_audit_row_commit_together(backend) -> None:
    """Same transaction: no memory, no outbox event and no audit row when either write fails."""
    scope = _unique_scope()
    observation = backend.add_observation(Observation(scope=scope, content="the user prefers tea"))
    memory = Memory(
        scope=scope,
        kind="curation_review",
        content="Curation review: 2 memories scored, 0 low-value candidates.",
        source_observation_ids=[observation.id],
        model_id="m",
        prompt_version="v",
        confidence=1.0,
    )
    before = _outbox_ids(backend)

    def reject(_connection, _cursor, statement, parameters, _context, _many):
        if _is_audit_insert(statement, parameters, "curation.report"):
            raise RuntimeError("injected audit failure")

    event.listen(backend.engine, "before_cursor_execute", reject)
    try:
        with pytest.raises(RuntimeError, match="injected audit failure"):
            backend.add_memory_with_audit(memory, action="curation.report", metadata_={"report_id": "r-1"})
    finally:
        event.remove(backend.engine, "before_cursor_execute", reject)

    assert [m for m in backend.list_memories(scope) if m.kind == "curation_review"] == []
    assert _audit_rows(backend, scope, "curation.report") == []
    assert _outbox_ids(backend) == before


def test_curation_marker_and_its_report_reference_commit_together(backend) -> None:
    """The marker's "review proposals in audit" claim is written in ONE transaction.

    The marker used to be ``add_memory`` (+ its ``memory.created`` outbox event)
    followed by a separate ``append_audit``. A failure on the second write left a
    marker promising evidence it does not have, so the claim was untrue exactly
    when it mattered. Injecting the failure on the reference INSERT must now undo
    the marker, its outbox event and the reference together.
    """
    scope = _unique_scope()
    _curation_corpus(backend, scope)
    before = _outbox_ids(backend)

    def reject(_connection, _cursor, statement, parameters, _context, _many):
        if _is_audit_insert(statement, parameters, "curation.report"):
            raise RuntimeError("injected audit failure")

    event.listen(backend.engine, "before_cursor_execute", reject)
    try:
        with pytest.raises(RuntimeError, match="injected audit failure"):
            CurationService(backend).curate(scope)
    finally:
        event.remove(backend.engine, "before_cursor_execute", reject)

    assert [m for m in backend.list_memories(scope) if m.kind == "curation_review"] == []
    assert _audit_rows(backend, scope, "curation.report") == []
    assert _outbox_ids(backend) == before


def test_the_curation_pass_creates_its_marker_the_normal_way(backend, tmp_path) -> None:
    """Success shape: one marker, one reference, and ``add_memory``'s outbox behaviour kept."""
    scope = _unique_scope()
    fresh, stale = _curation_corpus(backend, scope)
    before = _outbox_ids(backend)

    report = CurationService(backend).curate(scope)

    markers = [m for m in backend.list_memories(scope) if m.kind == "curation_review"]
    assert [m.id for m in markers] == report.review_marker_ids
    rows = _audit_rows(backend, scope, "curation.report")
    assert [row.target_id for row in rows] == [markers[0].id]
    assert rows[0].metadata == report.reference()
    assert rows[0].metadata["report_id"] == report.report_id
    assert stale.id in rows[0].metadata["low_value_ids"]

    # Exactly one new outbox event: the marker's own creation. The reference adds none.
    new_events = [item for item in backend.pending_outbox() if item.id not in before]
    assert [(item.kind, item.payload) for item in new_events] == [("memory.created", {"id": markers[0].id})]
    assert [item.kind for item in backend.pending_outbox() if "curation" in item.kind] == []
    _audit_round_trip(backend, scope, tmp_path, "curation-atomic")


def test_audit_rows_stay_append_only(backend) -> None:
    scope = _unique_scope()
    old, new = _pair(backend, scope)
    backend.close_memory(scope, old.id, valid_until=_M2_CLOSED_AT, replaced_by_id=new.id)
    first = {(row.id, row.action, row.target_id) for row in backend.list_audit(scope)}
    assert first

    keeper = _memory_for(backend, scope, "The user prefers tea.")
    loser = _memory_for(backend, scope, "The user prefers coffee.")
    backend.supersede_memory(scope, loser.id, keeper.id)

    after = {(row.id, row.action, row.target_id) for row in backend.list_audit(scope)}
    assert first <= after
    assert len(after) > len(first)
    assert [row.action for row in backend.list_audit(scope) if "audit." in row.action] == []


# -- M1: purge and atomic erase, on both backends -----------------------------

_M1_MARKER = "ZQX-PURGE-MARKER-9F3A"
_M1_SECRET = f"The pantry code is {_M1_MARKER} for the north shelf"


def _inject_audit_failure(monkeypatch: pytest.MonkeyPatch, backend: Any, action: str) -> None:
    """Make the audit insert for ``action`` raise inside its transaction.

    The same injection point works on both backends: every audited mutation goes
    through ``_insert_audit_in_transaction``. SQLite declares it a classmethod (the call
    arrives with ``self`` first); PostgreSQL declares it a staticmethod (the class name
    is the call site), so the replacement is installed accordingly.
    """
    cls = type(backend)
    original = cls._insert_audit_in_transaction

    if isinstance(backend, PostgreSQLBackend):

        def boom(connection, scope, action_name, target_id, metadata):  # type: ignore[no-untyped-def]
            if action_name == action:
                raise RuntimeError("injected crash")
            return original(connection, scope, action_name, target_id, metadata)

        monkeypatch.setattr(cls, "_insert_audit_in_transaction", staticmethod(boom))
        return

    def boom_method(self, connection, scope, action_name, target_id, metadata):  # type: ignore[no-untyped-def]
        if action_name == action:
            raise RuntimeError("injected crash")
        return original(connection, scope, action_name, target_id, metadata)

    monkeypatch.setattr(cls, "_insert_audit_in_transaction", boom_method)


def test_restating_after_an_erasure_is_a_new_observation(backend, tmp_path) -> None:
    """M1 owner decision (a) / MG-2: the erased head must not satisfy the content dedupe."""
    scope = _unique_scope()
    first, _job = backend.add_observation_and_enqueue(Observation(scope=scope, content=_M1_SECRET))
    backend.revise_observation(scope, first.id, "[erased]", tombstone=True)

    second, _second_job = backend.add_observation_and_enqueue(Observation(scope=scope, content=_M1_SECRET))

    assert second.id != first.id, "the re-statement was silently deduped onto the erased observation"
    assert backend.get_observation(scope, first.id).superseded_by_id is not None
    active = [row.id for row in backend.list_observations(scope) if row.superseded_by_id is None]
    assert active == [second.id]


def test_the_erasure_cascade_is_one_transaction(backend, monkeypatch: pytest.MonkeyPatch) -> None:
    """MG-3: a failure anywhere in the cascade must leave canonical state consistent."""
    scope = _unique_scope()
    observation = backend.add_observation(Observation(scope=scope, content=_M1_SECRET))
    memory = backend.add_memory(
        Memory(
            scope=scope,
            kind="fact",
            content="pantry code stored",
            source_observation_ids=[observation.id],
            model_id="m",
            prompt_version="v",
            confidence=0.9,
        )
    )

    _inject_audit_failure(monkeypatch, backend, "memory.supersede")
    with pytest.raises(RuntimeError, match="injected crash"):
        backend.erase_observation_cascade(scope, observation.id)
    monkeypatch.undo()

    stored_observation = backend.get_observation(scope, observation.id)
    stored_memory = backend.get_memory(scope, memory.id)
    assert not (stored_observation.superseded_by_id is not None and stored_memory.superseded_by_id is None), (
        "the source was erased while its derived memory stayed active"
    )
    assert [row.id for row in backend.list_memories_history(scope)] == [memory.id], (
        "a half-written tombstone was left behind"
    )


def test_purge_plan_lists_the_chain_memories_relations_and_entities(backend) -> None:
    scope = _unique_scope()
    observation = backend.add_observation(Observation(scope=scope, content=_M1_SECRET))
    memory = backend.add_memory(
        Memory(
            scope=scope,
            kind="fact",
            content="pantry code stored",
            source_observation_ids=[observation.id],
            model_id="m",
            prompt_version="v",
            confidence=0.9,
        )
    )
    backend.publish_derivation(
        scope,
        entities=[("person", "Alice"), ("org", "Acme")],
        relations=[("Alice", "works_at", "Acme")],
        memories=[],
        source_observation_id=observation.id,
    )
    relation = next(row for row in backend.list_relations(scope) if row.source_observation_ids)
    entity_ids = {row.id for row in backend.list_entities(scope)}

    plan = backend.plan_purge(scope, observation.id)

    assert plan.observation_ids == (observation.id,)
    assert plan.memory_ids == (memory.id,)
    assert plan.relation_ids == (relation.id,)
    assert set(plan.entity_ids) == entity_ids
    assert plan.counts == {"observation": 1, "memory": 1, "relation": 1, "entity": 2}


def test_purge_scrubs_the_marker_and_releases_the_identity(backend, tmp_path) -> None:
    from severian.domain.models import PURGE_MARKER

    scope = _unique_scope()
    observation = backend.add_observation(Observation(scope=scope, content=_M1_SECRET))
    backend.add_memory(
        Memory(
            scope=scope,
            kind="fact",
            content="pantry code stored",
            source_observation_ids=[observation.id],
            model_id="m",
            prompt_version="v",
            confidence=0.9,
        )
    )

    report = backend.purge_observation(scope, observation.id)

    assert report.observations == 1 and report.memories == 1
    stored = backend.get_observation(scope, observation.id)
    assert stored.content == PURGE_MARKER and stored.raw_content == PURGE_MARKER
    assert stored.purged is True and stored.superseded_by_id is not None
    assert _M1_MARKER not in backend.export_json()
    assert [row.target_id for row in backend.list_audit(scope) if row.action == "observation.purge"] == [
        observation.id
    ]

    # The identity is released: the same text ingested again is new evidence, on both backends.
    again, _job = backend.add_observation_and_enqueue(Observation(scope=scope, content=_M1_SECRET))
    assert again.id != observation.id
    assert backend.get_observation(scope, observation.id).purged is True

    _audit_round_trip(backend, scope, tmp_path, "m1-purge")


def test_purge_refuses_while_a_derivation_job_is_running(backend) -> None:
    """Fail closed: a running derive could republish from the marker, so the purge stops."""
    scope = _unique_scope()
    observation = backend.add_observation(Observation(scope=scope, content=_M1_SECRET))
    backend.enqueue_job(scope, "derive", {"observation_id": observation.id})
    claimed = backend.claim_job("m1-worker", 300, kind="derive")
    assert claimed.payload["observation_id"] == observation.id

    with pytest.raises(ConflictError):
        backend.purge_observation(scope, observation.id)
    assert backend.get_observation(scope, observation.id).purged is False
    backend.complete_job(claimed.id, "done")



# -- M1 correction: F1 provenance, F2 legacy identity release, F6 task notes ---


def _graph(backend: Any, scope: Scope, observation_id: str) -> tuple[Any, set[str]]:
    """One relation and its two entity endpoints, supported by ``observation_id``."""
    backend.publish_derivation(
        scope,
        entities=[("person", "Alice"), ("org", "Acme")],
        relations=[("Alice", "works_at", "Acme")],
        memories=[],
        source_observation_id=observation_id,
    )
    relation = next(row for row in backend.list_relations(scope) if row.retracted_at is None)
    return relation, {row.id for row in backend.list_entities(scope)}


def test_erasing_first_then_purging_reaches_the_retracted_relation_and_its_entities(backend) -> None:
    """F1: erase drops the citation, so the purge has to reach the relation by its history.

    Both backends share one planner, so this is the parity pin for the operator's most
    likely order (erase, then purge): the relation is a purge target, both unsupported
    entity names are scrubbed, and the audit says so on each backend.
    """
    from severian.domain.models import PURGE_MARKER

    scope = _unique_scope()
    observation = backend.add_observation(Observation(scope=scope, content=_M1_SECRET))
    backend.add_memory(
        Memory(
            scope=scope,
            kind="fact",
            content="pantry code stored",
            source_observation_ids=[observation.id],
            model_id="m",
            prompt_version="v",
            confidence=0.9,
        )
    )
    relation, entity_ids = _graph(backend, scope, observation.id)

    backend.erase_observation_cascade(scope, observation.id)
    erased = backend.get_relation(scope, relation.id)
    assert erased.retracted_at is not None and erased.source_observation_ids == []

    plan = backend.plan_purge(scope, observation.id)
    assert plan.relation_ids == (relation.id,), "the purge cannot see the relation the erase retracted"
    assert set(plan.entity_ids) == entity_ids

    report = backend.purge_observation(scope, observation.id)

    assert report.relations == 1 and report.entities == 2
    assert {row.name for row in backend.list_entities(scope)} == {PURGE_MARKER}
    exported = backend.export_json()
    assert "Alice" not in exported and "Acme" not in exported
    purged_entities = sorted(row.target_id for row in backend.list_audit(scope) if row.action == "entity.purge")
    assert purged_entities == sorted(entity_ids), "an entity was scrubbed without an audit row"
    assert [row.target_id for row in backend.list_audit(scope) if row.action == "relation.purge"] == [relation.id]


def _make_the_erased_row_legacy(
    backend: Any, scope: Scope, observation_id: str, content: str, source: dict[str, str]
) -> str:
    """Put a pre-M1 erased row's identity key back, as a 0.3.13 store has it.

    The M1 cascade releases the key; a store erased before M1 kept it, alongside a
    tombstoned payload. This is the exact shape the active-only dedupe cannot find and
    the unique index still enforces. The key is rebuilt with the SAME parts the ingest
    uses (content digest, plus the source identity when the source carries one), or the
    row would simply not collide and the test would prove nothing.
    """
    import hashlib

    from sqlalchemy import text

    from severian.domain.models import source_identity

    digest = hashlib.sha256(content.encode()).hexdigest()
    parts: tuple[object, ...] = (digest,)
    identity = source_identity(source)
    if identity:
        parts = (digest, identity)
    key = backend._identity(*parts)
    with backend.engine.begin() as connection:
        connection.execute(
            text("UPDATE records SET identity_key = :key WHERE id = :id AND record_type = 'observation'"),
            {"key": key, "id": observation_id},
        )
    return key


def _restate(backend: Any, path: str, scope: Scope, source: dict[str, str]) -> Any:
    """Re-state the text through one of the three supported observation ingest paths."""
    observation = Observation(scope=scope, content=_M1_SECRET, source=source)
    if path == "add_observation":
        return backend.add_observation(observation)
    if path == "add_observation_and_enqueue":
        stored, _job = backend.add_observation_and_enqueue(observation)
        return stored
    [(stored, _job)] = backend.add_observations_and_enqueue_batch([observation])
    return stored


@pytest.mark.parametrize("path", ["add_observation", "add_observation_and_enqueue", "batch"])
@pytest.mark.parametrize("source", [{}, {"uri": "note://legacy-erase"}], ids=["no-source", "source-identity"])
def test_a_legacy_erased_row_never_blocks_a_restatement(backend, path: str, source: dict[str, str], tmp_path) -> None:
    """F2: every ingest path, both backends, both identity shapes.

    A store written before M1 holds erased rows whose identity key was never released.
    Re-stating the forgotten text must store a NEW observation - not raise out of the
    ingest, and not resurrect the old row. The legacy row is otherwise untouched.
    """
    from sqlalchemy import text

    scope = _unique_scope()
    first = backend.add_observation(Observation(scope=scope, content=_M1_SECRET, source=source))
    backend.revise_observation(scope, first.id, "[erased]", tombstone=True)
    key = _make_the_erased_row_legacy(backend, scope, first.id, _M1_SECRET, source)
    assert key

    stored = _restate(backend, path, scope, source)

    assert stored.id != first.id, "the restatement was not stored as new evidence"
    legacy = backend.get_observation(scope, first.id)
    assert legacy.superseded_by_id is not None, "the legacy row was resurrected"
    assert legacy.content == _M1_SECRET, "the legacy row lost its historical text"
    assert [row.id for row in backend.list_observations(scope) if row.superseded_by_id is None] == [stored.id]
    with backend.engine.connect() as connection:
        released = connection.execute(
            text("SELECT identity_key FROM records WHERE id = :id"), {"id": first.id}
        ).scalar_one()
    assert released is None, "the blocking identity key was not released"

    if path != "batch":
        _audit_round_trip(backend, scope, tmp_path, f"legacy-release-{path}-{len(source)}")


def test_releasing_a_stale_identity_key_never_reaches_another_scope(backend) -> None:
    """F2 guard: the release is scoped. Another scope's legacy row keeps its key."""
    from sqlalchemy import text

    ours = _unique_scope()
    theirs = _unique_scope(profile_id="p-other", session_id="s-other")
    other = backend.add_observation(Observation(scope=theirs, content=_M1_SECRET))
    backend.revise_observation(theirs, other.id, "[erased]", tombstone=True)
    other_key = _make_the_erased_row_legacy(backend, theirs, other.id, _M1_SECRET, {})

    stored, _job = backend.add_observation_and_enqueue(Observation(scope=ours, content=_M1_SECRET))

    assert stored.scope.session_id == ours.session_id
    with backend.engine.connect() as connection:
        still_there = connection.execute(
            text("SELECT identity_key FROM records WHERE id = :id"), {"id": other.id}
        ).scalar_one()
    assert still_there == other_key, "a release crossed a scope boundary"


def test_a_task_note_holding_the_target_text_survives_a_purge(backend) -> None:
    """F6: task notes are out of scope by design - pin it on both backends.

    Deliberate out-of-scope data, so this is NOT evidence for an "every file is clean"
    claim (the raw-byte purge tests use stores with no task-note copy of the text). What
    it pins is that the purge cannot reach a note: the rows are identical afterwards.
    """
    scope = _unique_scope()
    observation = backend.add_observation(Observation(scope=scope, content=_M1_SECRET))
    backend.set_task_note(scope, "pantry-audit", f"check the {_M1_MARKER} shelf label", {})
    backend.set_task_note(scope, "pantry-audit", f"{_M1_MARKER} verified, next: reorder", {})
    current, history = backend.get_task_note(scope, "pantry-audit")
    assert current is not None and history, "precondition: a current note and its history"
    before = [note.model_dump(mode="json") for note in [current, *history]]

    backend.purge_observation(scope, observation.id)

    current_after, history_after = backend.get_task_note(scope, "pantry-audit")
    assert current_after is not None
    after = [note.model_dump(mode="json") for note in [current_after, *history_after]]
    assert after == before, "the purge reached a task note"


def test_a_relation_reinstated_from_the_same_source_exports_and_imports_cleanly(backend, tmp_path) -> None:
    """M1 R1: retract then republish the SAME source, then export/import round trip.

    The operator path the parent confirmed: publish a derivation, retract its source,
    republish the identical derivation from that same observation. The relation must
    come back as current support with no withdrawn copy of that id left behind, or the
    candidate's own strict validator refuses the export and the store cannot be
    re-imported (M0/M1 contract).
    """
    from severian.infrastructure.snapshot import validate_snapshot

    scope = _unique_scope()
    source = backend.add_observation(Observation(scope=scope, content="Quanco owns Zed Quanley"))
    entities = [("organisation", "Quanco"), ("person", "Zed Quanley")]
    relations = [("Quanco", "owns", "Zed Quanley")]

    def publish() -> None:
        backend.publish_derivation(
            scope,
            entities=entities,
            relations=relations,
            memories=[],
            source_observation_id=source.id,
        )

    def only_relation():
        found = [rel for rel in backend.list_relations(scope) if rel.predicate == "owns"]
        assert len(found) == 1, f"expected one derived relation, found {len(found)}"
        return found[0]

    publish()
    backend.retract_relations_for_source(scope, source.id)
    withdrawn = only_relation()
    assert withdrawn.source_observation_ids == []
    assert withdrawn.retracted_for_ids == [source.id]

    # Same observation supports the same relation again.
    publish()
    reinstated = only_relation()
    assert reinstated.source_observation_ids == [source.id]
    assert reinstated.retracted_at is None
    assert reinstated.retracted_for_ids == [], (
        "a reinstated support is still named as withdrawn history: "
        f"{reinstated.retracted_for_ids}"
    )
    assert not set(reinstated.source_observation_ids) & set(reinstated.retracted_for_ids)

    # The store must export records its own validator accepts, and import them again.
    document = json.loads(backend.export_json())
    validate_snapshot(document["records"])
    backend.import_json(json.dumps(document, sort_keys=True))
    after_import = only_relation()
    assert after_import.source_observation_ids == [source.id]
    assert after_import.retracted_for_ids == []


# -- M-1: labelling rows written before origin labels existed ---------------------------------


def test_label_origins_fills_only_unlabelled_rows_and_audits_once(backend: Any) -> None:
    scope = _unique_scope()
    backend.create_collection(Collection(id=scope.collection_id, tenant_id=scope.tenant_id, name="c"))
    old, _job = backend.add_observation_and_enqueue(Observation(scope=scope, content="user: hi\nassistant: hello"))
    labelled, _job = backend.add_observation_and_enqueue(
        Observation(scope=scope, content="user: notice\nassistant: ok", origin="program"))
    memory = backend.add_memory(Memory(scope=scope, kind="fact", content="hi", source_observation_ids=[old.id],
                                       model_id="m", prompt_version="v", confidence=1.0))
    stamp = {"origin", "origin_audit_id"}  # the label, and the audit that last changed it (audit N03)
    before = (backend.get_observation(scope, old.id).model_dump(exclude=stamp),
              backend.get_memory(scope, memory.id).model_dump(exclude=stamp))

    counts = backend.label_origins(scope, observations={old.id: "person", labelled.id: "person"},
                                   memories={memory.id: "assistant"})

    assert counts == {"observations": 1, "memories": 1}
    assert backend.get_observation(scope, old.id).origin == "person"
    assert backend.get_observation(scope, labelled.id).origin == "program"  # a label is never overwritten
    assert backend.get_memory(scope, memory.id).origin == "assistant"
    after = (backend.get_observation(scope, old.id).model_dump(exclude=stamp),
             backend.get_memory(scope, memory.id).model_dump(exclude=stamp))
    assert after == before  # nothing else about the rows changes
    labels = [(a.action, a.metadata) for a in backend.list_audit(scope) if a.action == "origin.label"]
    assert labels == [("origin.label", {
        "observations": 1, "memories": 1,
        "changes": [{"type": "observation", "id": old.id, "from": "", "to": "person", "reason": ""},
                    {"type": "memory", "id": memory.id, "from": "", "to": "assistant", "reason": ""}],
    })]  # audit F04: which rows, from what, to what
    assert backend.label_origins(scope, observations={old.id: "tool"}, memories={memory.id: "tool"}) == {
        "observations": 0, "memories": 0}  # a second run changes nothing
    assert len([a for a in backend.list_audit(scope) if a.action == "origin.label"]) == 1


def test_label_origins_stays_inside_its_scope(backend: Any) -> None:
    mine, other = _unique_scope(), _unique_scope()
    for scope in (mine, other):
        backend.create_collection(Collection(id=scope.collection_id, tenant_id=scope.tenant_id, name="c"))
    theirs, _job = backend.add_observation_and_enqueue(Observation(scope=other, content="x"))
    assert backend.label_origins(mine, observations={theirs.id: "person"}, memories={}) == {
        "observations": 0, "memories": 0}
    assert backend.get_observation(other, theirs.id).origin == ""


def test_label_origins_refuses_a_value_that_is_not_an_origin(backend: Any) -> None:
    scope = _unique_scope()
    backend.create_collection(Collection(id=scope.collection_id, tenant_id=scope.tenant_id, name="c"))
    row, _job = backend.add_observation_and_enqueue(Observation(scope=scope, content="x"))
    with pytest.raises(ValueError):
        backend.label_origins(scope, observations={row.id: "robot"}, memories={})
    assert backend.get_observation(scope, row.id).origin == ""


def test_label_origins_refines_unknown_and_corrects_only_what_it_is_told(backend: Any) -> None:
    """0.6.10: ``unknown`` may be refined by a later run; a judged label changes only through an explicit correction
    (``replace`` naming it), recorded as ``origin.correct``."""
    scope = _unique_scope()
    backend.create_collection(Collection(id=scope.collection_id, tenant_id=scope.tenant_id, name="c"))
    unknown, _job = backend.add_observation_and_enqueue(Observation(scope=scope, content="x", origin="unknown"))
    person, _job = backend.add_observation_and_enqueue(Observation(scope=scope, content="y", origin="person"))

    assert backend.label_origins(scope, observations={unknown.id: "program", person.id: "program"}, memories={},
                                 replace=("", "unknown")) == {"observations": 1, "memories": 0}
    assert backend.get_observation(scope, unknown.id).origin == "program"
    assert backend.get_observation(scope, person.id).origin == "person"  # judged: not replaceable here

    assert backend.label_origins(scope, observations={person.id: "program"}, memories={},
                                 replace=("person",), action="origin.correct") == {"observations": 1, "memories": 0}
    assert backend.get_observation(scope, person.id).origin == "program"
    actions = [a.action for a in backend.list_audit(scope) if a.action.startswith("origin.")]
    assert actions == ["origin.label", "origin.correct"]
    with pytest.raises(ValueError):
        backend.label_origins(scope, observations={}, memories={}, action="origin.rewrite")


def test_a_correction_records_each_row_and_can_be_reverted_exactly(backend: Any) -> None:
    """Audit F04: a correction's audit row names every row it changed, the label before and after, and the evidence;
    ``origin.revert`` puts a row back only while it still holds what the correction wrote, and is audited too."""
    scope = _unique_scope()
    backend.create_collection(Collection(id=scope.collection_id, tenant_id=scope.tenant_id, name="c"))
    turn, _job = backend.add_observation_and_enqueue(Observation(scope=scope, content="user: t", origin="person"))
    fact = backend.add_memory(Memory(scope=scope, kind="fact", content="t", source_observation_ids=[turn.id],
                                     model_id="m", prompt_version="v", confidence=1.0, origin="person"))
    other = backend.add_memory(Memory(scope=scope, kind="fact", content="u", source_observation_ids=[turn.id],
                                      model_id="m", prompt_version="v", confidence=1.0, origin="person"))
    backend.label_origins(scope, observations={turn.id: "program"}, memories={fact.id: "program", other.id: "program"},
                          replace=("person",), action="origin.correct",
                          reasons={turn.id: "tool session default/s1", fact.id: "sources", other.id: "sources"})
    (audit,) = [a for a in backend.list_audit(scope) if a.action == "origin.correct"]
    assert audit.metadata["changes"] == [
        {"type": "observation", "id": turn.id, "from": "person", "to": "program", "reason": "tool session default/s1"},
        {"type": "memory", "id": fact.id, "from": "person", "to": "program", "reason": "sources"},
        {"type": "memory", "id": other.id, "from": "person", "to": "program", "reason": "sources"},
    ]
    backend.label_origins(scope, observations={}, memories={other.id: "mixed"}, replace=("program",),
                          action="origin.correct")  # changed again since: a revert must leave it
    reverted = backend.label_origins(scope, observations={turn.id: "person"},
                                     memories={fact.id: "person", other.id: "person"}, replace=("program",),
                                     action="origin.revert", reasons={turn.id: f"revert {audit.id}"})
    assert reverted == {"observations": 1, "memories": 1}
    assert (backend.get_observation(scope, turn.id).origin, backend.get_memory(scope, fact.id).origin,
            backend.get_memory(scope, other.id).origin) == ("person", "person", "mixed")
    (undo,) = [a for a in backend.list_audit(scope) if a.action == "origin.revert"]
    assert [c["id"] for c in undo.metadata["changes"]] == [turn.id, fact.id]
    unlabelled, _job = backend.add_observation_and_enqueue(Observation(scope=scope, content="v"))
    backend.label_origins(scope, observations={unlabelled.id: "person"}, memories={})
    assert backend.label_origins(scope, observations={unlabelled.id: ""}, memories={}, replace=("person",),
                                 action="origin.revert") == {"observations": 1, "memories": 0}  # back to unlabelled
    with pytest.raises(ValueError):  # only a revert may write the empty label
        backend.label_origins(scope, observations={unlabelled.id: ""}, memories={}, replace=("",))


def test_a_revert_touches_only_rows_whose_last_change_is_that_audit(backend: Any) -> None:
    """Audit N03: correct (audit A), revert A, correct again (audit B): reverting A a second time must change nothing,
    though the row holds the same label A wrote. Each changed row carries the id of the audit that last changed it,
    and the caller names the audit row's id, so it knows its own audits exactly (audit N04)."""
    scope = _unique_scope()
    backend.create_collection(Collection(id=scope.collection_id, tenant_id=scope.tenant_id, name="c"))
    turn, _job = backend.add_observation_and_enqueue(Observation(scope=scope, content="user: t", origin="person"))
    first = backend.label_origins(scope, observations={turn.id: "program"}, memories={}, replace=("person",),
                                  action="origin.correct", audit_id="audit-a")
    assert first == {"observations": 1, "memories": 0}
    assert backend.get_observation(scope, turn.id).origin_audit_id == "audit-a"
    assert [a.id for a in backend.list_audit(scope) if a.action == "origin.correct"] == ["audit-a"]
    undo = {"observations": {turn.id: "person"}, "memories": {}, "replace": ("program",), "action": "origin.revert"}
    assert backend.label_origins(scope, **undo, only_from_audit="audit-a", audit_id="revert-1")["observations"] == 1
    assert backend.label_origins(scope, observations={turn.id: "program"}, memories={}, replace=("person",),
                                 action="origin.correct", audit_id="audit-b")["observations"] == 1
    assert backend.label_origins(scope, **undo, only_from_audit="audit-a", audit_id="revert-2")["observations"] == 0
    assert backend.get_observation(scope, turn.id).origin == "program"
    assert backend.label_origins(scope, **undo, only_from_audit="audit-b", audit_id="revert-3")["observations"] == 1


def test_annotate_memories_fills_only_empty_fields_of_active_memories(backend: Any) -> None:
    """0.6.10: existing memories get the reminder trigger and event time later releases derive at write time. Only an
    empty field is filled, only on an active memory of this scope, and one ``memory.annotate`` audit row records it."""
    from severian.domain.models import Trigger

    scope = _unique_scope()
    backend.create_collection(Collection(id=scope.collection_id, tenant_id=scope.tenant_id, name="c"))
    seen, _job = backend.add_observation_and_enqueue(Observation(scope=scope, content="x"))

    def memory(content: str, **extra: Any) -> Memory:
        return backend.add_memory(Memory(scope=scope, kind="fact", content=content, source_observation_ids=[seen.id],
                                         model_id="m", prompt_version="v", confidence=0.9, **extra))

    plain = memory("next time I mention the gym, remind me to book the physio")
    has = memory("already has one", trigger=Trigger(keywords=["kept"]))
    old = memory("replaced")
    newer = memory("replacement")
    backend.supersede_memory(scope, old.id, newer.id)
    trigger = {"keywords": ["gym"]}
    span = (datetime(2026, 5, 3, tzinfo=UTC), datetime(2026, 5, 4, tzinfo=UTC))

    counts = backend.annotate_memories(scope, triggers={plain.id: trigger, has.id: trigger, old.id: trigger},
                                       event_times={plain.id: span, has.id: span})
    assert counts == {"triggers": 1, "event_times": 2}
    got = backend.get_memory(scope, plain.id)
    assert got.trigger == Trigger(keywords=["gym"]) and got.occurred_at == span[0] and got.occurred_until == span[1]
    assert backend.get_memory(scope, has.id).trigger == Trigger(keywords=["kept"])  # never overwritten
    assert backend.get_memory(scope, old.id).trigger is None  # replaced: not active
    assert [a.action for a in backend.list_audit(scope) if a.action == "memory.annotate"] == ["memory.annotate"]

    again = backend.annotate_memories(scope, triggers={plain.id: {"keywords": ["other"]}},
                                      event_times={plain.id: span})
    assert again == {"triggers": 0, "event_times": 0}
    # Audit F19: an end date already set is never overwritten, even with no start date beside it.
    ends = memory("it ended on 4 May", occurred_until=datetime(2026, 5, 4, tzinfo=UTC))
    assert backend.annotate_memories(scope, triggers={}, event_times={ends.id: (datetime(2026, 4, 21, tzinfo=UTC),
                                                                                None)})["event_times"] == 0
    kept = backend.get_memory(scope, ends.id)
    assert (kept.occurred_at, kept.occurred_until) == (None, datetime(2026, 5, 4, tzinfo=UTC))
    other = _unique_scope()
    assert backend.annotate_memories(other, triggers={plain.id: trigger}, event_times={}) == {
        "triggers": 0, "event_times": 0}
