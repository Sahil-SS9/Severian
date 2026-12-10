"""R-8 on PostgreSQL: one embedding per recall, both scopes, output preserved.

The review found the gap: `LocalVectorIndex.search` used the per-recall query-vector cache and
`PGVectorIndex.search` did not, so on PostgreSQL a recall with a non-empty bootstrap scope embedded the
question twice. This is the regression test for that path — and it is the only place the PostgreSQL
index's encoder is counted, so the two backends' counters stay separate.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import text as sa_text
from sqlalchemy.exc import IntegrityError

from severian.application.derivation import DerivationService
from severian.application.ingestion import IngestionService
from severian.application.projections import ProjectionCoordinator
from severian.application.retrieval import ContextAssembler, RetrievalService
from severian.application.service import BuildMemoryService
from severian.domain.errors import ConflictError
from severian.domain.models import Collection, Memory, Observation, Scope
from severian.infrastructure.fts import FTS5Index
from severian.infrastructure.pgvector_index import PGVectorIndex
from severian.infrastructure.postgresql import PostgreSQLBackend
from severian.infrastructure.vector import HashEmbedding

PG_DSN = os.environ.get("SEVERIAN_PG_DSN", "")

pytestmark = pytest.mark.skipif(
    not PG_DSN, reason="SEVERIAN_PG_DSN not set; skipping the live PostgreSQL recall-cost test"
)


class CountingEmbedding(HashEmbedding):
    """HashEmbedding that counts the query-side encodes."""

    def __init__(self, dimension: int = 32) -> None:
        super().__init__(dimension=dimension)
        self.query_encodes = 0

    def encode_query(self, text: str) -> list[float]:
        self.query_encodes += 1
        return self.encode(text)


def _bootstrap_tenant(repository: PostgreSQLBackend, fallback: str) -> str:
    """The tenant that owns the fixed "bootstrap" collection: reuse it, or create it for ``fallback``.

    The collection id is global and the provider always asks for "bootstrap", so a lane database that
    already has one belongs to some earlier run's tenant; this test adopts that tenant rather than
    fighting it.
    """
    with repository.engine.connect() as connection:
        row = connection.execute(
            sa_text("SELECT tenant_id FROM records WHERE id = 'bootstrap' AND record_type = 'collection'")
        ).first()
    if row is not None:
        return str(row[0])
    repository.create_collection(Collection(id="bootstrap", tenant_id=fallback, name="bootstrap"))
    return fallback


def _ensure_collection(repository: PostgreSQLBackend, collection_id: str, tenant_id: str) -> None:
    try:
        repository.create_collection(Collection(id=collection_id, tenant_id=tenant_id, name=collection_id))
    except (ConflictError, IntegrityError):
        # The shared lane database keeps collections between runs. This test always uses the same
        # tenant so the fixed "bootstrap" collection stays its own.
        pass


def _seed(repository, fts, vector, scope: Scope, prefix: str, rows: int = 3) -> None:
    for number in range(rows):
        turn = repository.add_observation(
            Observation(scope=scope, content=f"{prefix} turn {number}", source={"platform": "cli"})
        )
        record = Memory(
            scope=scope,
            kind="fact",
            content=f"{prefix} memory {number} alpha beta gamma {prefix}",
            source_observation_ids=[turn.id],
            model_id="local/test-model",
            prompt_version="prompt-v1",
            confidence=0.9,
        )
        stored = repository.add_memory(record)  # the store decides the id; use what it returns
        fts.upsert(stored)
        vector.upsert(stored)


def test_postgres_embeds_the_query_once_across_both_scopes() -> None:
    """Session scope and a non-empty bootstrap scope: one encode, and both are still assembled."""
    from severian.integrations.hermes import SeverianMemoryProvider

    suffix = uuid4().hex[:8]
    collection_id = f"c-r8-{suffix}"
    embedding = CountingEmbedding()
    repository = PostgreSQLBackend(dsn=PG_DSN)
    repository.initialize()
    tenant = _bootstrap_tenant(repository, "t-r8-pg")
    # Its own vector table: the lane's shared one belongs to another embedding space.
    vector = PGVectorIndex(PG_DSN, embedding, table_name=f"r8_vectors_{suffix}")
    vector.initialize()
    lexical = FTS5Index(Path(tempfile.mkdtemp(prefix="r8-pg-")) / "severian.fts")
    service = BuildMemoryService(
        repository=repository,
        ingestion=IngestionService(repository),
        retrieval=RetrievalService(repository, lexical, vector),
        projection=ProjectionCoordinator(repository, lexical, vector),
        derivation=DerivationService(repository),
        context=ContextAssembler(),
    )
    _ensure_collection(repository, collection_id, tenant)
    session_scope = Scope(
        tenant_id=tenant, profile_id="p1", collection_id=collection_id, agent_id="a1", session_id="shared"
    )
    bootstrap_scope = Scope(
        tenant_id=tenant, profile_id="p1", collection_id="bootstrap", agent_id="a1", session_id="shared"
    )
    _seed(repository, lexical, vector, session_scope, "SESSION")
    _seed(repository, lexical, vector, bootstrap_scope, "BOOTSTRAP")
    provider = SeverianMemoryProvider(service=service)
    try:
        provider.initialize(
            "shared", tenant_id=tenant, profile_id="p1", collection_id=collection_id, agent_id="a1"
        )
        text = provider.prefetch("alpha beta gamma", session_id="shared")
        assert "SESSION" in text, "the session scope must still be recalled"
        assert "BOOTSTRAP" in text, "the bootstrap scope must still be recalled: the fixture needs both"
        assert embedding.query_encodes == 1, (
            f"the PostgreSQL recall embedded the query {embedding.query_encodes} times"
        )
    finally:
        provider.shutdown()
        vector.reset()
        lexical.close()
