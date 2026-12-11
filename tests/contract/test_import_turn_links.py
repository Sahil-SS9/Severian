"""LA-K13: an import (and a revision) must write the turn links, or a certified index hides them.

`import_json` inserts records directly on both backends and never wrote `memory_sources`; with the
completeness marker already set, the fill's indexed read returned a non-empty (partial) result and so never
fell back — the imported memory was invisible to the fill. `severian import` is the restore path, so a
restore would silently thin the fill. Kensei's PoC, as a test, on both backends.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import text

from severian.domain.models import Collection, Memory, Observation, Scope
from severian.infrastructure.postgresql import PostgreSQLBackend
from severian.infrastructure.sqlite import SQLiteRepository

PG_DSN = os.environ.get("SEVERIAN_PG_DSN", "")


def _sqlite(tmp_path: Path, name: str) -> SQLiteRepository:
    repository = SQLiteRepository(tmp_path / name)
    repository.initialize()
    return repository


def _postgres(database: str | None = None) -> PostgreSQLBackend:
    dsn = PG_DSN
    if database is not None:
        _ensure_pg_database(PG_DSN, database)
        dsn = PG_DSN.rsplit("/", 1)[0] + f"/{database}"
    repository = PostgreSQLBackend(dsn=dsn)
    repository.initialize()
    return repository


def _ensure_pg_database(admin_dsn: str, name: str) -> None:
    """A second database on the test server, created on demand (CI's service starts with one)."""
    import psycopg
    from psycopg import sql

    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        if conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone() is None:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))


@pytest.fixture(params=["sqlite", "postgres"])
def backends(request: pytest.FixtureRequest, tmp_path: Path):
    """A source store and a target store of the same kind."""
    suffix = uuid4().hex[:8]
    tenant = f"t-k13-{suffix}"
    collection = f"c-k13-{suffix}"
    if request.param == "postgres":
        if not PG_DSN:
            pytest.skip("SEVERIAN_PG_DSN not set; skipping the live PostgreSQL import test")
        # Two databases: with one, the "target" already held everything the source wrote, so the import added
        # nothing and the PostgreSQL half proved nothing (found 11/12). The target is reset for every test: the source
        # is the shared test database, whose export carries other tests' records, and a target kept between tests or
        # runs then conflicts with them ("import conflict for record c1"). Its name contains "test", which is what
        # lets reset() run without SEVERIAN_PG_ALLOW_RESET.
        source, target = _postgres(), _postgres("severian_test_import_target")
        target.reset(acknowledge=True)
    else:
        source = _sqlite(tmp_path, "source.db")
        target = _sqlite(tmp_path, "target.db")
    scope = Scope(
        tenant_id=tenant, profile_id="p1", collection_id=collection, agent_id="a1", session_id="s1"
    )
    yield source, target, scope
    source.close()
    target.close()


def _conversation(repository, scope: Scope, text: str) -> tuple[Observation, Memory]:
    turn = repository.add_observation(
        Observation(scope=scope, content=f"{text} turn", source={"session_id": "conv-1", "turn": 0})
    )
    memory = repository.add_memory(
        Memory(
            scope=scope,
            kind="fact",
            content=f"{text} fact",
            source_observation_ids=[turn.id],
            model_id="local/test-model",
            prompt_version="prompt-v1",
            confidence=0.9,
        )
    )
    return turn, memory


def test_an_imported_memory_is_visible_to_the_turn_index(backends) -> None:
    """Import into a store whose index is already certified: the imported turns must be indexed too."""
    source, target, scope = backends
    # The import brings the collection with it: the target is an empty store being restored into.
    source.create_collection(Collection(id=scope.collection_id, tenant_id=scope.tenant_id, name="restored"))
    turn, memory = _conversation(source, scope, "imported")
    snapshot = source.export_json()

    # The target's index is certified BEFORE the import, exactly the state the finding describes.
    target.backfill_memory_sources(apply=True)  # certifies whatever is already there
    assert target.memory_sources_complete()

    target.import_json(snapshot)

    found = {item.id for item in target.memories_for_turns(scope, [turn.id])}
    assert memory.id in found, "the imported memory is invisible to the turn index (FILL-MISSES-IMPORTED-MEMORY)"


def test_a_revision_is_visible_to_the_turn_index(backends) -> None:
    """A revision is a new active memory: it needs its own links or the index hides it."""
    _source, target, scope = backends
    target.create_collection(Collection(id=scope.collection_id, tenant_id=scope.tenant_id, name="revised"))
    turn, _memory = _conversation(target, scope, "revised")
    revision = target.revise_memory(
        scope,
        _memory.id,
        content="revised fact",
        model_id="local/test-model",
        prompt_version="prompt-v1",
    )
    found = {item.id for item in target.memories_for_turns(scope, [turn.id])}
    assert revision.id in found, "the revision is invisible to the turn index"



def _snapshot_of(store, document: dict, keep) -> str:
    """The export document with only the records ``keep`` accepts, re-checksummed as an export would be."""
    records = [record for record in document["records"] if keep(record)]
    return json.dumps({**document, "records": records, "checksum": store.export_checksum(records)}, sort_keys=True)


def test_a_snapshot_whose_memory_lacks_its_turn_is_refused_and_writes_no_link(backends) -> None:
    """Every turn a restored memory names must be in the snapshot, even when the target already holds it.

    That invariant is why the import links take each turn's conversation from the snapshot alone (the store-record
    fallback LA-K13 added could never run and was removed on 11/12). Pinned here so a looser validator has to change
    the link code with it.
    """
    source, target, scope = backends
    source.create_collection(Collection(id=scope.collection_id, tenant_id=scope.tenant_id, name="restored"))
    turn, memory = _conversation(source, scope, "restored")
    document = json.loads(source.export_json())
    target.import_json(_snapshot_of(target, document, lambda record: record["record_type"] != "memory"))

    with pytest.raises(ValueError, match="source_observation_ids references a non-observation"):
        target.import_json(_snapshot_of(target, document, lambda record: record["record_type"] == "memory"))

    with target.engine.connect() as connection:
        links = connection.execute(
            text("SELECT COUNT(*) FROM memory_sources WHERE memory_id = :memory"), {"memory": memory.id}
        ).scalar()
    assert links == 0
    assert memory.id not in {item.id for item in target.memories_for_turns(scope, [turn.id])}
