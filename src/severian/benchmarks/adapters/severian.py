"""Severian adapter for the provider benchmark harness.

Wraps the canonical composition root so the adapter exercises the same
wiring a production user gets (repository + ingestion + derivation +
projection + retrieval). Document IDs are carried in the observation's
``source`` dict so returned memories can be mapped back to corpus
documents deterministically.
"""
from __future__ import annotations

import re
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from severian.benchmarks.adapters.scope import parse_scope
from severian.benchmarks.runner import ProviderQueryResponse
from severian.domain.models import Scope

# Optional; imported lazily so the module can be imported without a backend.
_SEVERIAN_COMPOSE_CACHE: dict[str, Any] = {}


class SeverianAdapter:
    """Benchmark adapter backed by the Severian service bundle."""

    model_id = "severian/hash+fts"
    prompt_version = "prompt-v1"
    is_cloud = False

    def __init__(
        self,
        *,
        provider_id: str,
        backend: str = "sqlite",
        dsn: str | None = None,
        workdir: str | None = None,
        dimension: int = 256,
        embedding: Any | None = None,
        min_vector_score: float | None = 0.15,
        min_fused_score: float | None = None,
        min_coverage: float | None = None,
        reset_db: bool = False,
    ) -> None:
        from severian.composition import build_bundle

        self.provider_id = provider_id
        self.backend = backend
        self.dsn = dsn
        self._min_vector_score = min_vector_score
        self._min_fused_score = min_fused_score
        self._min_coverage = min_coverage
        self._embedding = embedding
        # A folder the adapter makes for itself is removed on close() or when the adapter
        # is dropped; one the caller supplies is the caller's and is never touched.
        self._own_dir: tempfile.TemporaryDirectory[str] | None = None
        if workdir:
            self._root = Path(workdir)
        else:
            self._own_dir = tempfile.TemporaryDirectory(prefix="severian-bench-", ignore_cleanup_errors=True)
            self._root = Path(self._own_dir.name)
        self._root.mkdir(parents=True, exist_ok=True)
        database = self._root / "severian.db"
        fts = self._root / "severian.fts"
        vectors = self._root / "severian.vec"
        if backend == "postgresql":
            if not dsn:
                raise ValueError("postgresql backend requires a DSN")
            self._bundle = build_bundle(
                backend="postgresql",
                dsn=dsn,
                database=database,
                fts=fts,
                vectors=vectors,
                embedding=self._embedding,
            )
        else:
            self._bundle = build_bundle(
                backend="sqlite",
                database=database,
                fts=fts,
                vectors=vectors,
                embedding=self._embedding,
            )
        # A local, deterministic derivation gateway (never cloud).
        self._gateway = _LocalHashGateway()
        # Benchmark runs must start from a clean database: a PG lane that
        # inherits leftover rows from an earlier run re-derives them on
        # every query and the numbers stop measuring this corpus. reset()
        # requires the test-owned-db guard; the benchmark scripts set
        # SEVERIAN_PG_ALLOW_RESET for their dedicated benchmark DSNs.
        if reset_db:
            if backend != "postgresql":
                raise ValueError("reset_db only applies to the postgresql backend")
            self._bundle.repository.reset(acknowledge=True)
            # reset() drops the pgvector projection table (owned by the
            # index, dimension derived from the embedding provider).
            # Re-initialize so the table exists at the correct dimension
            # (256 hash / 384 Granite) before any insert.
            self._bundle.vector.initialize()
        # observation_id -> document_id map for trace resolution.
        self._obs_to_doc: dict[str, str] = {}
        # Every benchmark scope seen by this adapter. Index evidence must
        # inspect all actual scoped vector projections, not ingestion state.
        self._scopes: dict[str, Scope] = {}
        # scope -> collection created
        self._collections: set[str] = set()

    # -- provider protocol -------------------------------------------------

    def ingest(self, document_id: str, content: str, *, scope: str, supersedes: Iterable[str] = ()) -> None:
        # see _supersede below for the correction path
        self._ingest_observation(document_id, content, scope, supersedes)

    def ingest_batch(
        self,
        documents: Iterable[tuple[str, str]],
        *,
        scope: str,
    ) -> None:
        """Vectorized batch ingest through the canonical batch contract.

        zero-debt 3.3: ``add_observations_and_enqueue_batch`` commits
        every observation, outbox event, audit row and derive job in
        ONE transaction (never per row). Identity dedupe, provenance
        validation and P0-4 atomicity are the repository contract's,
        not re-implemented here.
        """
        from severian.domain.models import Collection, Observation, Scope

        parts = parse_scope(scope)
        scoped = Scope(
            tenant_id=parts[0],
            profile_id=parts[1],
            collection_id=parts[2],
            agent_id=parts[3],
            session_id=parts[4],
        )
        self._scopes[scope] = scoped
        collection_key = f"{scoped.tenant_id}/{scoped.collection_id}"
        if collection_key not in self._collections:
            try:
                self._bundle.repository.create_collection(
                    Collection(id=scoped.collection_id, tenant_id=scoped.tenant_id, name="bench")
                )
            except Exception:
                pass  # already exists
            self._collections.add(collection_key)

        docs = list(documents)
        observations = [
            Observation(
                scope=scoped,
                content=content,
                raw_content=content,
                source={"bench_document_id": doc_id, "uri": f"bench://{doc_id}"},
            )
            for doc_id, content in docs
        ]
        pairs = self._bundle.repository.add_observations_and_enqueue_batch(observations)
        assert len(pairs) == len(docs), "batch ingest must return one pair per document"
        for (doc_id, _content), (observation, _job) in zip(docs, pairs, strict=True):
            self._obs_to_doc[observation.id] = doc_id

    def _ingest_observation(
        self, document_id: str, content: str, scope: str, supersedes: Iterable[str]
    ) -> None:
        from severian.domain.models import Collection, Scope

        parts = parse_scope(scope)
        scoped = Scope(
            tenant_id=parts[0],
            profile_id=parts[1],
            collection_id=parts[2],
            agent_id=parts[3],
            session_id=parts[4],
        )
        self._scopes[scope] = scoped
        collection_key = f"{scoped.tenant_id}/{scoped.collection_id}"
        if collection_key not in self._collections:
            try:
                self._bundle.repository.create_collection(
                    Collection(id=scoped.collection_id, tenant_id=scoped.tenant_id, name="bench")
                )
            except Exception:
                pass  # already exists
            self._collections.add(collection_key)
        view = self._bundle.service.ingest_observation(
            scoped,
            content=content,
            source={"bench_document_id": document_id, "uri": f"bench://{document_id}"},
        )
        self._obs_to_doc[view.observation_id] = document_id
        # Exercise the platform's correction machinery: every doc that a
        # new observation supersedes is routed through the canonical
        # revise path so its observation is marked superseded (derive
        # skips it) and its memories are tombstoned.
        for superseded_document_id in supersedes:
            self._supersede(scoped, superseded_document_id, document_id, content)

    def _supersede(
        self,
        scope: Any,
        superseded_document_id: str,
        replacement_document_id: str,
        replacement_content: str,
    ) -> None:
        """Mark a corpus document superseded and map its revision to the replacement.

        ``revise_observation`` creates a new canonical observation whose source
        metadata remains attached to the old document. Benchmark evidence must
        instead cite the replacement document whose content that revision holds.
        """
        from severian.domain.errors import ConflictError

        for obs_id, doc_id in list(self._obs_to_doc.items()):
            if doc_id != superseded_document_id:
                continue
            try:
                revision = self._bundle.service.revise_observation(scope, obs_id, replacement_content)
                self._obs_to_doc[revision.id] = replacement_document_id
            except ConflictError:
                # Already superseded by an earlier ingest; idempotent.
                continue

    def warmup(self, *, scope: str, max_seconds: float | None = None) -> int:
        """Derive the scope by looping until stable or a time budget is spent.

        A single ``search(derive=True)`` is capped at 50 new memories per
        call, so one cold query does NOT warm a large index. The scale
        lane must warm BEFORE timing hot queries, otherwise hot p95
        measures a ~50-row index instead of the real bucket (empty-index
        trap in disguise).

        zero-debt P0.3: this loop uses ``derive_pending`` — the derive
        step only, no retrieval, cheap COUNT progress — so 10k/100k
        warmup is linear in the bucket instead of super-linear (the old
        path re-ran the full query + full memory list per 50-doc pass).

        Returns the derived memory count — whether that equals the full
        bucket is recorded by the caller as evidence (a partial warmup
        is honest if reported; pretending a ~50-row index is the bucket
        is not). ``max_seconds`` bounds the warmup so even a huge bucket
        produces a verifiable partial-warm number instead of dying in a
        timeout.
        """
        import time

        from severian.domain.models import Scope as ModelScope

        parts = parse_scope(scope)
        scoped = ModelScope(
            tenant_id=parts[0], profile_id=parts[1], collection_id=parts[2],
            agent_id=parts[3], session_id=parts[4],
        )
        deadline = time.monotonic() + max_seconds if max_seconds else None
        prev = -1
        cur = 0
        for _ in range(5000):
            if deadline is not None and time.monotonic() >= deadline:
                return cur
            self._bundle.service.derive_pending(
                scoped, gateway=self._gateway, max_observations=500,
            )
            cur = int(self._bundle.repository.count_memories(scoped))
            if cur == prev:
                return cur
            prev = cur
        return cur

    def list_document_ids(self) -> set[str]:
        """Return document IDs from the actual active vector projections.

        The check is deliberately fail-closed: a projection missing an active
        canonical memory, carrying an extra memory, or lacking an observation
        to corpus-document mapping invalidates benchmark evidence.
        """
        document_ids: set[str] = set()
        for scope_text, scope in self._scopes.items():
            projected_ids = self._bundle.vector.list_memory_ids(scope)
            active_memories = self._bundle.repository.list_memories(scope)
            active_by_id = {memory.id: memory for memory in active_memories}
            active_ids = set(active_by_id)
            if projected_ids != active_ids:
                missing = sorted(active_ids - projected_ids)
                extra = sorted(projected_ids - active_ids)
                raise RuntimeError(
                    "vector projection differs from canonical active memories "
                    f"for scope {scope_text!r}: missing={missing}, extra={extra}"
                )
            for memory in active_memories:
                unknown_sources = [
                    source_id
                    for source_id in memory.source_observation_ids
                    if source_id not in self._obs_to_doc
                ]
                if unknown_sources:
                    raise RuntimeError(
                        "active vector memory has no corpus-document provenance "
                        f"for scope {scope_text!r}: memory_id={memory.id!r}, "
                        f"observation_ids={sorted(unknown_sources)!r}"
                    )
                document_ids.update(
                    self._obs_to_doc[source_id] for source_id in memory.source_observation_ids
                )
        return document_ids

    def query(
        self,
        query: str,
        *,
        limit: int,
        scope: str,
        query_kind: str | None = None,
        derive: bool = True,
    ) -> ProviderQueryResponse:
        from severian.domain.models import Scope

        parts = parse_scope(scope)
        scoped = Scope(
            tenant_id=parts[0],
            profile_id=parts[1],
            collection_id=parts[2],
            agent_id=parts[3],
            session_id=parts[4],
        )
        hits = self._bundle.service.search(
            scoped,
            query=query,
            limit=limit,
            derive=derive,
            gateway=self._gateway,
            min_vector_score=self._min_vector_score,
            min_fused_score=self._min_fused_score,
            min_coverage=self._min_coverage,
        )
        items: list[dict[str, Any]] = []
        for hit in hits:
            # Resolve each hit to corpus document ids via its source
            # observations. Every corpus doc was ingested through this
            # adapter, so the map is complete for real hits.
            doc_ids = [
                self._obs_to_doc[obs_id]
                for obs_id in hit.source_observation_ids
                if obs_id in self._obs_to_doc
            ]
            for document_id in doc_ids:
                items.append(
                    {
                        "document_id": document_id,
                        "citation": document_id,
                        "score": hit.fused_score,
                        "memory_id": hit.memory_id,
                    }
                )
        # Temporal probes ("what WAS the old X?") ask for historical
        # facts. Active-head search suppresses superseded memories by
        # design (P0-5) — the old fact's derived memory is tombstoned
        # when a revision lands. But the canonical store RETAINS the
        # original observation as immutable raw evidence (P0-1), so the
        # historical fact is still queryable at the observation layer.
        # Fall back to a lexical match over ALL observations in scope
        # (including superseded ones) so temporal probes are answered
        # from the evidence the platform actually keeps.
        if query_kind == "temporal":
            observations = self._bundle.repository.list_observations_history(scoped)
            history_items: list[dict[str, Any]] = []
            query_tokens = {tok.casefold() for tok in re.findall(r"[\w]+", query)}
            for observation in observations:
                doc_id = self._obs_to_doc.get(observation.id)
                if doc_id is None:
                    continue
                obs_tokens = {tok.casefold() for tok in re.findall(r"[\w]+", observation.content)}
                overlap = query_tokens & obs_tokens
                # Require at least two overlapping content tokens (stop
                # words like "was"/"the" alone are not a match).
                if len(overlap) >= 2:
                    history_items.append(
                        {
                            "document_id": doc_id,
                            "citation": doc_id,
                            "score": float(len(overlap)),
                            "observation_id": observation.id,
                        }
                    )
            if history_items:
                # Past-oriented temporal queries ("what WAS the old X?",
                # "previously", "before", "used to") ask for the historical
                # fact, which lives at the observation layer (the active
                # head is tombstoned by the revision, P0-5). Present- or
                # state-oriented temporal queries ("current", "today",
                # "now", "how are X stored today") ask for the ACTIVE head
                # — history should only break ties, never outrank it.
                past_markers = ("old", "was", "were", "before", "previously", "used to", "past", "earlier")
                present_oriented = not any(marker in query.casefold() for marker in past_markers)
                if present_oriented:
                    # Rank active-head items first; append history items
                    # only after, so current state wins when it matches.
                    history_items.sort(key=lambda item: (-item["score"], item["document_id"]))
                    # Only append history docs NOT already in the active list.
                    active_doc_ids = {item["document_id"] for item in items}
                    items = items + [
                        item for item in history_items if item["document_id"] not in active_doc_ids
                    ]
                else:
                    items = sorted(history_items, key=lambda item: (-item["score"], item["document_id"])) + items
        # De-duplicate by document_id preserving order.
        seen: set[str] = set()
        deduped: list[dict[str, Any]] = []
        for item in items:
            if item["document_id"] not in seen:
                seen.add(item["document_id"])
                deduped.append(item)
        # Cost: fully local, no per-query API charge.
        return ProviderQueryResponse(items=deduped[:limit], cost_usd=0.0)

    def close(self) -> None:
        self._bundle.close()
        if self._own_dir is not None:
            self._own_dir.cleanup()

    # -- metadata ----------------------------------------------------------

    def describe(self) -> dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "backend": self.backend,
            "model": self.model_id,
            "prompt_version": self.prompt_version,
            "dsn_set": bool(self.dsn),
        }


class _LocalHashGateway:
    """Deterministic local derivation (never cloud, policy-respecting)."""

    model_id = "severian/hash+fts"
    prompt_version = "prompt-v1"
    is_cloud = False

    def derive(self, content: str, *, policy: dict[str, object]) -> list[dict[str, object]]:
        return [{"kind": "fact", "content": content.strip(), "confidence": 0.5}]
