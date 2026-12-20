from __future__ import annotations

import os
import re
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

from severian.application.compactcites import frame
from severian.application.eventtime import TimeWindow, as_utc, message_time
from severian.application.extraction import extract_entities
from severian.application.markers import is_marker
from severian.application.message_units import (
    MESSAGE_UNIT_KIND,
    assistant_weight,
    assistant_weights_enabled,
    message_units_enabled,
)
from severian.application.originlabels import DATA_HEADER, context_origin_enabled, origin_tag
from severian.application.ports import CanonicalRepository, LexicalIndex
from severian.application.projections import VectorProjection
from severian.application.replytrim import asks_what_was_said, fit_contents
from severian.application.secretmask import mask_secrets, secret_masking_enabled
from severian.application.sufficiency import sufficiency_enabled, sufficiency_note
from severian.application.visibility import program_hidden
from severian.domain.errors import NotFoundError
from severian.domain.models import Memory, Scope
from severian.domain.text import STOPWORDS, porter_stem

# Tokenize exactly like the hash embedding (and thus the FTS porter
# tokenizer) so coverage is computed on the same token space.
_TOKEN_RE = re.compile(r"[\w]+", flags=re.UNICODE)


def query_tokens(text: str) -> list[str]:
    """Lowercase, stopword-filtered, porter-stemmed tokens.

    Mirrors HashEmbedding.encode's tokenization so coverage is computed
    in the same space the vector and FTS projections match on.
    """
    tokens: list[str] = []
    for token in _TOKEN_RE.findall(text.casefold()):
        if token in STOPWORDS:
            continue
        tokens.append(porter_stem(token))
    return tokens


def query_coverage(query: str, content: str) -> float:
    """Fraction of query tokens present in content (0.0..1.0).

    Genuine evidence shares 2+ meaningful (stemmed) tokens with the
    query; lexical-overlap decoys share 1 or none (e.g. 'new' in
    'the new CFO'). Used as the abstention signal: a top hit with
    coverage below the floor has no real support and the query should
    abstain (return no evidence) rather than answer from noise.
    """
    q_tokens = query_tokens(query)
    if not q_tokens:
        return 0.0
    c_tokens = set(query_tokens(content))
    if not c_tokens:
        return 0.0
    return sum(1 for token in q_tokens if token in c_tokens) / len(q_tokens)


# Capitalised words that are never someone or something the user means: dates, sentence words.
_NOT_NAMES = frozenset(
    "my user assistant mon tue wed thu fri sat sun monday tuesday wednesday thursday friday saturday sunday "
    "jan feb mar apr jun jul aug sep sept oct nov dec january february march april may june july august "
    "september october november december today yesterday tomorrow next last".split()
)
_DATE_PREFIX = re.compile(r"^\[[^\]]*\]\s*")


def link_names(content: str) -> list[str]:
    """The names a memory mentions (people, places, firms), for name links. Dates and sentence words dropped."""
    names: list[str] = []
    for _kind, name in extract_entities(_DATE_PREFIX.sub("", content)):
        words = [word for word in name.split() if word.casefold() not in _NOT_NAMES]
        if words and " ".join(words) not in names:
            names.append(" ".join(words))
    return names


#: The stages one recall reports, in the order they run. ``vectors`` is inclusive of ``embed``,
#: exactly as the Phase 1 profile measured them.
RECALL_STAGES = ("embed", "words", "vectors", "rerank", "neighbours", "assemble")


def recall_deadline_ms() -> int | None:
    """``SEVERIAN_RECALL_DEADLINE_MS``: the limit for one recall (milliseconds), or None for no limit.

    Unset or blank means no limit, which is today's behaviour exactly. A malformed value is also no
    limit: a bad setting must never silently shorten every recall.
    """
    raw = os.environ.get("SEVERIAN_RECALL_DEADLINE_MS", "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    if value <= 0:
        # LA-K4: zero and negatives mean no limit, exactly like a malformed value. A deadline that has
        # already passed on every recall would empty every recall, which is never what "0" means.
        return None
    return value


@dataclass
class RecallClock:
    """One recall's stage timings and, when set, its deadline (R-9).

    Numbers only: no memory text and no query text ever enters the record. The clock is carried to
    the indexes by the caller and read by them (a statement guard stops a running search when the
    deadline passes), so nothing below has to import it.
    """

    deadline_ms: int | None = None
    started: float = field(default_factory=time.perf_counter)
    stages_ms: dict[str, float] = field(default_factory=dict)
    stopped_stage: str | None = None
    reason: str | None = None

    @classmethod
    def from_env(cls) -> RecallClock:
        """A clock carrying the configured deadline (``SEVERIAN_RECALL_DEADLINE_MS``)."""
        return cls(deadline_ms=recall_deadline_ms())

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started) * 1000.0

    def remaining_ms(self) -> float | None:
        """Milliseconds left before the deadline; None when there is no deadline."""
        if self.deadline_ms is None:
            return None
        return self.deadline_ms - self.elapsed_ms()

    def expired(self) -> bool:
        """True once the deadline has passed. Always False with no deadline set."""
        remaining = self.remaining_ms()
        return remaining is not None and remaining <= 0.0

    def add(self, stage: str, ms: float) -> None:
        self.stages_ms[stage] = self.stages_ms.get(stage, 0.0) + ms

    def stop(self, stage: str | None, reason: str) -> None:
        """Record why the recall stopped. The first stop wins; later stages never overwrite it."""
        if self.stopped_stage is None and self.reason is None:
            self.stopped_stage = stage
            self.reason = reason

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time one stage; name it as the stalled stage when the deadline passes during it."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, (time.perf_counter() - start) * 1000.0)
            if self.expired():
                self.stop(name, f"recall deadline of {self.deadline_ms} ms passed in the {name} stage")

    def record(self) -> dict[str, Any]:
        """The recall's numbers: milliseconds per stage, the total, and any stop reason."""
        stages = {name: round(self.stages_ms[name], 3) for name in RECALL_STAGES if name in self.stages_ms}
        return {
            "stages_ms": stages,
            "total_ms": round(self.elapsed_ms(), 3),
            "deadline_ms": self.deadline_ms,
            "stopped": self.stopped_stage is not None or self.reason is not None,
            "stopped_stage": self.stopped_stage,
            "reason": self.reason,
        }


_ACTIVE_RECALL: ContextVar[RecallClock | None] = ContextVar("severian_recall_clock", default=None)


def active_recall() -> RecallClock | None:
    """The clock of the recall in progress on this thread, or None."""
    return _ACTIVE_RECALL.get()


@contextmanager
def recall_clock(clock: RecallClock | None) -> Iterator[RecallClock | None]:
    """Run ``clock`` as the recall's clock for the duration of the block (None = no recall)."""
    token = _ACTIVE_RECALL.set(clock)
    try:
        yield clock
    finally:
        _ACTIVE_RECALL.reset(token)


@contextmanager
def recall_stage(name: str) -> Iterator[None]:
    """Time one stage of the recall in progress; a no-op when no clock is active."""
    clock = _ACTIVE_RECALL.get()
    if clock is None:
        yield
        return
    with clock.stage(name):
        yield


#: What a server says when it cancels a statement whose deadline fired.
DEADLINE_CANCELLATION_MARKERS = (
    "statement timeout",
    "canceling statement",
    "cancelling statement",
    "cancelled",
    "canceled",
)


def stop_recall_on_deadline(error: BaseException, stage: str) -> bool:
    """True when this error is the recall deadline's own statement cancellation (LA-K2).

    PostgreSQL enforces the deadline with ``statement_timeout``, so the server cancels the statement and
    the driver raises. That is the recall stopping, not a fault: the stop is recorded on the clock, with
    the stage that was running and the reason, and the caller returns what it has. Anything else is
    re-raised untouched — only an error that arrives while the clock has expired, and that says the
    statement was cancelled, is treated as the deadline's.
    """
    clock = active_recall()
    if clock is None or not clock.expired():
        return False
    text = f"{error}".casefold()
    if not any(marker in text for marker in DEADLINE_CANCELLATION_MARKERS):
        return False
    clock.stop(
        stage,
        f"statement stopped by the server: recall deadline of {clock.deadline_ms} ms passed in the {stage} stage",
    )
    return True


#: The query vectors of the recall in progress, so one question asked of two scopes is encoded once.
_QUERY_VECTORS: ContextVar[dict[tuple[str, str], list[float]] | None] = ContextVar(
    "severian_query_vectors", default=None
)


@contextmanager
def query_vectors_cached() -> Iterator[None]:
    """Encode one query once for the whole recall (R-8)."""
    token = _QUERY_VECTORS.set({})
    try:
        yield
    finally:
        _QUERY_VECTORS.reset(token)


def cached_query_vector(key: tuple[str, str], encode: Callable[[], list[float]]) -> list[float]:
    """The query vector for ``key``, encoded once per recall; ``encode`` runs outside a recall."""
    cache = _QUERY_VECTORS.get()
    if cache is None:
        return encode()
    if key not in cache:
        cache[key] = encode()
    return cache[key]


@dataclass(frozen=True)
class SearchTuning:
    """Step 2 search knobs. The defaults reproduce the pre-tuning behaviour exactly.

    ``fusion_k`` / ``lexical_weight`` / ``vector_weight``: weighted reciprocal-rank fusion,
    ``lexical_weight / (k + lexical_rank) + vector_weight / (k + vector_rank)``.
    ``neighbours`` / ``neighbour_weight``: when a memory matches, also consider the memories
    from the ``neighbours`` turns either side of it in the same source conversation, scored at
    ``neighbour_weight`` times the match. 0 turns = off.
    """

    fusion_k: int = 60
    lexical_weight: float = 1.0
    vector_weight: float = 1.0
    neighbours: int = 0
    neighbour_weight: float = 0.5
    neighbour_seeds: int = 5
    # Step 3: score multiplier for a memory whose event time falls in the period the question names.
    time_boost: float = 2.0
    # Step 4: weight of the "when this will be needed" cue channel in fusion. 0 = cues not searched.
    cue_weight: float = 0.0
    # Round 2 idea 2: names in the best ``link_seeds`` matches pull in other memories naming them,
    # scored at ``link_weight`` times the match. 0 = off.
    link_seeds: int = 0
    link_weight: float = 0.5

    def __post_init__(self) -> None:
        if self.fusion_k < 1:
            raise ValueError("fusion_k must be at least 1")
        if self.link_seeds < 0 or self.link_weight < 0:
            raise ValueError("link_seeds and link_weight must not be negative")
        weights = (self.lexical_weight, self.vector_weight, self.neighbour_weight, self.cue_weight)
        if min(weights) < 0 or self.time_boost < 1:
            raise ValueError("search weights must not be negative and time_boost must be at least 1")
        if self.neighbours < 0 or self.neighbour_seeds < 1:
            raise ValueError("neighbours must not be negative and neighbour_seeds must be at least 1")

    @classmethod
    def from_env(cls) -> SearchTuning:
        """Read SEVERIAN_FUSION_K|LEXICAL|VECTOR and SEVERIAN_NEIGHBOURS, SEVERIAN_NEIGHBOUR_WEIGHT|SEEDS."""
        env = os.environ
        defaults = cls()
        return cls(
            fusion_k=int(env.get("SEVERIAN_FUSION_K", defaults.fusion_k)),
            lexical_weight=float(env.get("SEVERIAN_FUSION_LEXICAL", defaults.lexical_weight)),
            vector_weight=float(env.get("SEVERIAN_FUSION_VECTOR", defaults.vector_weight)),
            neighbours=int(env.get("SEVERIAN_NEIGHBOURS", defaults.neighbours)),
            neighbour_weight=float(env.get("SEVERIAN_NEIGHBOUR_WEIGHT", defaults.neighbour_weight)),
            neighbour_seeds=int(env.get("SEVERIAN_NEIGHBOUR_SEEDS", defaults.neighbour_seeds)),
            time_boost=float(env.get("SEVERIAN_TIME_BOOST", defaults.time_boost)),
            cue_weight=float(env.get("SEVERIAN_FUSION_CUE", defaults.cue_weight)),
            link_seeds=int(env.get("SEVERIAN_LINK_SEEDS", defaults.link_seeds)),
            link_weight=float(env.get("SEVERIAN_LINK_WEIGHT", defaults.link_weight)),
        )


@dataclass(frozen=True)
class RetrievalResult:
    memory: Memory
    source_observation_ids: list[str]
    lexical_score: float
    vector_score: float
    fused_score: float


def _unit_hidden(memory: Memory) -> bool:
    """True for an S1 message unit while ``SEVERIAN_MESSAGE_UNITS`` is off (0.6.4: off means off)."""
    return memory.kind == MESSAGE_UNIT_KIND and not message_units_enabled()


class RetrievalService:
    def __init__(
        self,
        repository: CanonicalRepository,
        lexical: LexicalIndex,
        vector: VectorProjection,
        tuning: SearchTuning | None = None,
    ):
        self.repository = repository
        self.lexical = lexical
        self.vector = vector
        self.tuning = tuning if tuning is not None else SearchTuning.from_env()

    def search(
        self,
        scope: Scope,
        query: str,
        *,
        limit: int = 20,
        min_vector_score: float | None = None,
        min_fused_score: float | None = None,
        min_coverage: float | None = None,
        salience_weight: float = 0.0,
        salience_halflife_h: float = 720.0,
        now: datetime | None = None,
        as_of: datetime | None = None,
        window: TimeWindow | None = None,
        kind: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> list[RetrievalResult]:
        """Hybrid search. ``as_of`` keeps only memories known by then; ``window`` boosts memories from that period.

        ``kind`` keeps one memory kind; ``since``/``until`` (inclusive) keep memories whose turn was said (its
        source observation's ``message_time``, falling back to ``created_at``) inside the bounds. All three narrow
        before the top-k cut and leave today's path untouched when unset.
        """
        stripped = query.strip()
        narrowed = kind is not None or since is not None or until is not None
        said_cache: dict[str, datetime] = {}

        def keep(memory: Memory) -> bool:
            if kind is not None and memory.kind != kind:
                return False
            if since is None and until is None:
                return True
            said = self._said_at(scope, memory, said_cache)
            if since is not None and said < since:
                return False
            return not (until is not None and said > until)

        # Recall-all path: the admin graph (and CLI `list`-style flows)
        # need "everything in this scope", not a ranked query. Empty and
        # `*` queries mean "list all memories" — returning every memory
        # in scope with neutral scores.
        if not stripped or stripped == "*":
            # C1: maintenance markers are records about a pass, never memories of the user.
            memories = [
                memory
                for memory in self.repository.list_memories(scope)
                if not is_marker(memory) and not _unit_hidden(memory) and not program_hidden(memory)
            ]
            if narrowed:
                memories = [memory for memory in memories if keep(memory)]
            return [
                RetrievalResult(
                    memory=memory,
                    source_observation_ids=list(memory.source_observation_ids),
                    lexical_score=0.0,
                    vector_score=0.0,
                    fused_score=0.0,
                )
                for memory in memories
            ][:limit]
        if not self.lexical.is_searchable(query):
            return []
        clock = active_recall()
        # R-21a: the pipeline reads ids and scores only, so it does not pay for the excerpt.
        lexical_hits = self.lexical.search(scope, query, limit=max(limit, 50), excerpts=False)
        if clock is not None and clock.expired():
            # The deadline passed during the words stage: the statement was stopped (or finished just
            # after the limit), nothing is ranked yet, so the recall returns what it has (R-9) and says
            # so in the record (LA-K3).
            clock.stop("words", f"recall deadline of {clock.deadline_ms} ms passed before anything was ranked")
            return []
        vector_hits = self.vector.search(scope, query, limit=max(limit, 50))
        if clock is not None and clock.expired():
            clock.stop("vectors", f"recall deadline of {clock.deadline_ms} ms passed after the vectors stage")
            return []
        lexical_by_id = {hit.memory_id: hit for hit in lexical_hits}
        # Step 4 cue channel: memories whose "when needed" cues match the question. Off at weight 0.
        cue_hits = (
            self.lexical.search_cues(scope, query, limit=max(limit, 50))
            if self.tuning.cue_weight > 0 and hasattr(self.lexical, "search_cues")
            else []
        )
        cue_rank_by_id = {hit.memory_id: position for position, hit in enumerate(cue_hits, start=1)}
        vector_by_id = {hit.memory_id: hit for hit in vector_hits}
        # Dedupe by content: the correction/derive path can leave TWO
        # memories with IDENTICAL content (the revision memory + the
        # re-derived memory from the superseding observation). They tie
        # on every content-based key (FTS rank, vector score, content),
        # so their relative order falls to the random memory UUID —
        # which differs across fresh adapters and makes fused RANKS
        # (and therefore fused scores) non-deterministic. Since the
        # duplicates are the same fact, keep one per content (the
        # lowest memory_id — content-identical, so any pick is
        # semantically equal and the choice does not affect scores).
        tuning = self.tuning
        # W-20: the one decision for the whole pass. Off, or the question asks what was said: no change.
        demote_assistant = assistant_weights_enabled() and not asks_what_was_said(stripped)
        ids = set(lexical_by_id) | set(vector_by_id) | set(cue_rank_by_id)
        ranked: list[RetrievalResult] = []
        # R-8: one read for every candidate, not one read per candidate. A row the store no longer has
        # keeps today's contract: get_memory raises exactly as it did.
        candidates = {memory.id: memory for memory in self.repository.get_memories(scope, sorted(ids))}
        for memory_id in ids:
            memory = candidates.get(memory_id) or self.repository.get_memory(scope, memory_id)
            if is_marker(memory) or program_hidden(memory):
                # C1: a marker is never a search result, so it must not consume a rank position
                # or a result slot either. M-2: nor is a program-written memory, even through an index
                # row left from before its label (until `severian label-origins` prunes it).
                continue
            if memory.superseded_by_id is not None:
                # 0.6.7: a replaced memory belongs to no index (ProjectionCoordinator._converge keeps
                # active heads only), so a row found here is left over: an index that missed the
                # replacing write, or a worker that did not know the event. The canonical record
                # wins. Skipped like a marker, so it takes no rank position or result slot, and an
                # erased fact can never come back through a row an index kept.
                continue
            lexical_rank = next(
                (position for position, hit in enumerate(lexical_hits, start=1) if hit.memory_id == memory_id),
                None,
            )
            vector_rank = next(
                (position for position, hit in enumerate(vector_hits, start=1) if hit.memory_id == memory_id),
                None,
            )
            cue_rank = cue_rank_by_id.get(memory_id)
            fused = (
                (tuning.cue_weight / (tuning.fusion_k + cue_rank) if cue_rank else 0.0)
                + (tuning.lexical_weight / (tuning.fusion_k + lexical_rank) if lexical_rank else 0.0)
                + (tuning.vector_weight / (tuning.fusion_k + vector_rank) if vector_rank else 0.0)
            )
            # W-20 (SEVERIAN_ASSISTANT_WEIGHTS): the assistant's own lines rank below the user's, so an
            # earlier reply stops being recalled as if it were a fact about the user. Off: byte-identical
            # ranking; and never when the question asks what the ASSISTANT said (its replies are the
            # evidence then).
            if demote_assistant:
                fused *= assistant_weight(memory)
            # Relevance floor: a vector-only hit below the floor is noise
            # (hash embeddings always produce SOME positive dot product).
            # Lexical hits (token matches) always pass — BM25 does not
            # return non-matching rows.
            vector_score = vector_by_id[memory_id].score if memory_id in vector_by_id else 0.0
            lexical_score = lexical_by_id[memory_id].score if memory_id in lexical_by_id else 0.0
            if (
                min_vector_score is not None
                and lexical_rank is None
                and cue_rank is None
                and vector_score < min_vector_score
            ):
                continue
            ranked.append(
                RetrievalResult(
                    memory=memory,
                    source_observation_ids=list(memory.source_observation_ids),
                    lexical_score=lexical_score,
                    vector_score=vector_score,
                    fused_score=fused,
                )
            )
        # Total-order tiebreak: identical fused scores resolve by content
        # (the stable key across runs), then by memory UUID as the final
        # total-order safety net. Content is unique for distinct facts.
        ranked.sort(key=lambda item: (-item.fused_score, item.memory.content, item.memory.id))
        if narrowed:
            ranked = [item for item in ranked if keep(item.memory)]
        if as_of is not None:
            ranked = [item for item in ranked if self._known_by(scope, item.memory, as_of)]
        if window is not None and tuning.time_boost > 1.0:
            ranked = self._boost_window(ranked, window)
        # Salience-weighted ranking (Tier 2, opt-in): when salience_weight
        # > 0, boost memories that are recent and/or frequently used. The
        # salience factor is deterministic (computed from created_at +
        # usage_count, never from random state). Default 0.0 = unchanged
        # pure-relevance behaviour (backwards compatible, benchmark-safe).
        if salience_weight > 0.0:
            now_value = now or datetime.now(UTC)
            weighted: list[tuple[float, RetrievalResult]] = []
            for item in ranked:
                age_h = max((now_value - item.memory.created_at).total_seconds() / 3600.0, 0.0)
                recency = 0.5 ** (age_h / salience_halflife_h)
                usage = min(item.memory.usage_count / 100.0, 1.0)  # saturate at 100 hits
                salience = 0.5 * recency + 0.5 * usage
                adjusted = item.fused_score * (1.0 + salience_weight * salience)
                weighted.append((adjusted, item))
            weighted.sort(key=lambda pair: (-pair[0], pair[1].memory.content))
            ranked = [item for _adjusted, item in weighted]
        # Abstention floor: a query whose best fused score is below the
        # floor returns NOTHING — the honest "no good match" answer. This
        # is what stops lexical token-overlap (e.g. "annual revenue"
        # matching a doc that mentions revenue once) from fabricating
        # answers to unanswerable probes (LOCOMO q9/q11 class).
        # The floor applies ONLY to hits with no lexical component
        # (pure hash-embedding noise): a hit with a real token match is
        # genuine evidence and must survive even at low fused score
        # (LOCOMO q7: weak-but-genuine lexical match).
        if min_fused_score is not None:
            ranked = [item for item in ranked if item.lexical_score > 0.0 or item.fused_score >= min_fused_score]
        # Query-coverage abstention: when enabled, EVERY returned hit must
        # cover a minimum fraction of the query's meaningful (stemmed,
        # non-stopword) tokens. A lexical decoy can share 1 generic token
        # with the query ("project" in "Project Chrysalis" vs a stale
        # "project lead" doc) yet have zero real support; a genuine hit
        # shares 2+ query tokens. If the best candidate fails the floor
        # the query ABSTAINS entirely (returns no evidence); weaker
        # candidates that fail the floor are dropped individually. This
        # is the principled replacement for an absolute fused-score
        # threshold, which cannot separate decoys from genuine weak
        # matches (their fused-score ranges overlap).
        if min_coverage is not None:
            filtered: list[RetrievalResult] = []
            for item in ranked:
                if query_coverage(query, item.memory.content) >= min_coverage:
                    filtered.append(item)
            if filtered != ranked:
                ranked = filtered
            if not ranked:
                return []
        if tuning.neighbours:
            ranked = self._with_neighbours(scope, ranked, limit=limit, as_of=as_of)
        if tuning.link_seeds:
            ranked = self._with_links(scope, ranked, as_of=as_of)
        if narrowed:
            # Neighbour and link additions are reads of their own: the filter applies to them too.
            ranked = [item for item in ranked if keep(item.memory)]
        return ranked[:limit]

    def _said_at(self, scope: Scope, memory: Memory, cache: dict[str, datetime]) -> datetime:
        """When the memory's turn was said: ``message_time`` of its source, falling back to ``created_at``."""
        cached = cache.get(memory.id)
        if cached is not None:
            return cached
        moments: list[datetime] = []
        for observation_id in memory.source_observation_ids:
            try:
                observation = self.repository.get_observation(scope, observation_id)
            except NotFoundError:
                continue
            moments.append(message_time(observation.source, observation.created_at))
        moment = min(moments) if moments else as_utc(memory.created_at)
        cache[memory.id] = moment
        return moment

    def _with_links(
        self, scope: Scope, ranked: list[RetrievalResult], *, as_of: datetime | None = None
    ) -> list[RetrievalResult]:
        """Add memories naming someone the best matches name (HippoRAG-style seed -> entity -> passage hop).

        One keyword search per distinct name; a linked memory scores ``link_weight`` times its
        match, so real matches stay first, and a memory that already matched keeps its own score.
        Off (``link_seeds=0``): the ranking is exactly as it was, and no extra search runs.
        """
        tuning = self.tuning
        present = {item.memory.id for item in ranked}
        added: list[RetrievalResult] = []
        searched: set[str] = set()
        for seed in ranked[: tuning.link_seeds]:
            for name in link_names(seed.memory.content):
                if name.casefold() in searched:
                    continue
                searched.add(name.casefold())
                for hit in self.lexical.search(scope, name, limit=10, excerpts=False):
                    if hit.memory_id in present:
                        continue
                    memory = self.repository.get_memory(scope, hit.memory_id)
                    if is_marker(memory) or program_hidden(memory) or memory.superseded_by_id is not None:
                        # The same skips as the main loop in ``search``: a marker is never a result,
                        # and a replaced memory (a leftover index row; 0.6.7) never comes back by a link.
                        continue
                    if as_of is not None and not self._known_by(scope, memory, as_of):
                        continue
                    present.add(memory.id)
                    added.append(
                        RetrievalResult(
                            memory=memory,
                            source_observation_ids=list(memory.source_observation_ids),
                            lexical_score=0.0,
                            vector_score=0.0,
                            fused_score=seed.fused_score * tuning.link_weight,
                        )
                    )
        if not added:
            return ranked
        merged = [*ranked, *added]
        merged.sort(key=lambda item: (-item.fused_score, item.memory.content, item.memory.id))
        return merged

    def _known_by(self, scope: Scope, memory: Memory, as_of: datetime) -> bool:
        """True when the memory's source message was written by ``as_of`` (message time, else save time)."""
        moments = []
        for observation_id in memory.source_observation_ids:
            try:
                observation = self.repository.get_observation(scope, observation_id)
            except NotFoundError:
                continue
            moments.append(message_time(observation.source, observation.created_at))
        known_at = min(moments) if moments else memory.created_at
        return known_at <= as_utc(as_of)

    def _boost_window(self, ranked: list[RetrievalResult], window: TimeWindow) -> list[RetrievalResult]:
        """Lift memories whose event time overlaps the period the question names; others are untouched."""
        boosted = [
            replace(item, fused_score=item.fused_score * self.tuning.time_boost)
            if item.memory.occurred_at is not None
            and window.overlaps(item.memory.occurred_at, item.memory.occurred_until or item.memory.occurred_at)
            else item
            for item in ranked
        ]
        boosted.sort(key=lambda item: (-item.fused_score, item.memory.content, item.memory.id))
        return boosted

    def _with_neighbours(
        self, scope: Scope, ranked: list[RetrievalResult], *, limit: int, as_of: datetime | None = None
    ) -> list[RetrievalResult]:
        """Add the conversation neighbours of the best matches (MemMachine "nucleus + neighbours").

        A neighbour is a memory derived from a turn within ``neighbours`` positions of a matched
        memory's turn, in the same source session. It is scored below its match so a real match
        still ranks first, and a neighbour that already matched keeps its own (higher) score.
        Reads only what it needs: the matched conversations' turns, then the memories of the
        neighbouring turns (two bounded queries; it used to read the whole scope per search).
        """
        tuning = self.tuning
        if not ranked:
            return ranked
        seed_observation_ids = {
            oid for seed in ranked[: tuning.neighbour_seeds] for oid in seed.memory.source_observation_ids
        }
        seed_sessions: set[str] = set()
        for observation_id in sorted(seed_observation_ids):
            try:
                observation = self.repository.get_observation(scope, observation_id)
            except LookupError:
                continue
            session = str(observation.source.get("session_id", "")).strip()
            if session:
                seed_sessions.add(session)
        if not seed_sessions:
            return ranked
        sessions: dict[str, list[tuple[datetime, str]]] = {}
        position: dict[str, tuple[str, int]] = {}
        for observation in self.repository.list_session_observations(scope, sorted(seed_sessions)):
            session = str(observation.source.get("session_id", "")).strip()
            if session:
                sessions.setdefault(session, []).append((observation.created_at, observation.id))
        for session, turns in sessions.items():
            turns.sort()
            for index, (_order, observation_id) in enumerate(turns):
                position[observation_id] = (session, index)
        window_ids: set[str] = set()
        for observation_id in seed_observation_ids:
            place = position.get(observation_id)
            if place is not None:
                session, index = place
                turns = sessions[session]
                low, high = max(0, index - tuning.neighbours), min(len(turns), index + tuning.neighbours + 1)
                window_ids.update(neighbour_id for _order, neighbour_id in turns[low:high])
        memories_by_observation: dict[str, list[Memory]] = {}
        for memory in self.repository.list_memories_for_observations(scope, sorted(window_ids)):
            if is_marker(memory) or _unit_hidden(memory) or program_hidden(memory):
                # C1 / M-2: the neighbour read is a direct repository read, so it applies the same rules.
                # 0.6.4: so does switch-off for S1 message units.
                continue
            for observation_id in memory.source_observation_ids:
                memories_by_observation.setdefault(observation_id, []).append(memory)
        present = {item.memory.id for item in ranked}
        added: list[RetrievalResult] = []
        for seed in ranked[: tuning.neighbour_seeds]:
            for observation_id in seed.memory.source_observation_ids:
                place = position.get(observation_id)
                if place is None:
                    continue
                session, index = place
                turns = sessions[session]
                low, high = max(0, index - tuning.neighbours), min(len(turns), index + tuning.neighbours + 1)
                for _order, neighbour_id in turns[low:high]:
                    for memory in memories_by_observation.get(neighbour_id, ()):
                        if memory.id in present or (as_of is not None and not self._known_by(scope, memory, as_of)):
                            continue
                        present.add(memory.id)
                        added.append(
                            RetrievalResult(
                                memory=memory,
                                source_observation_ids=list(memory.source_observation_ids),
                                lexical_score=0.0,
                                vector_score=0.0,
                                fused_score=seed.fused_score * tuning.neighbour_weight,
                            )
                        )
        if not added:
            return ranked
        merged = [*ranked, *added]
        merged.sort(key=lambda item: (-item.fused_score, item.memory.content, item.memory.id))
        return merged

    def search_shared(
        self,
        scope: Scope,
        agent_ids: list[str],
        query: str,
        *,
        limit: int = 20,
        min_vector_score: float | None = None,
        min_fused_score: float | None = None,
        min_coverage: float | None = None,
        salience_weight: float = 0.0,
        salience_halflife_h: float = 720.0,
        now: datetime | None = None,
    ) -> list[RetrievalResult]:
        """Shared-scope retrieval across a set of agent identities (Tier 3-3).

        Multi-agent shared read: queries each agent's exact 5-D scope
        independently (preserving the isolation boundary — the projections
        are per-scope and never crossed), then MERGES the results
        deterministically.

        Semantics:
        - the base ``scope`` supplies tenant/profile/collection/session;
        - ``agent_ids`` lists the agents whose private memory is shared
          into this read (the caller's visibility rule);
        - results are deduplicated by memory id and re-ranked by fused
          score (tiebreak by content, deterministic);
        - ONLY the caller's own scope + the listed agents are touched —
          no wildcard, no cross-tenant access.

        This is the explicit, opt-in shared-memory primitive the concept
        map listed as MISSING: two agents can read each other's memories
        WITHOUT collapsing identity, and the sharing is caller-declared
        (the visibility rule lives at the call site, not in the store).
        """
        if not agent_ids:
            raise ValueError("search_shared requires at least one agent_id")
        all_results: dict[str, RetrievalResult] = {}
        scopes = [scope]
        for agent_id in agent_ids:
            scopes.append(scope.model_copy(update={"agent_id": agent_id}))
        for candidate_scope in scopes:
            hits = self.search(
                candidate_scope,
                query,
                limit=max(limit, 50),
                min_vector_score=min_vector_score,
                min_fused_score=min_fused_score,
                min_coverage=min_coverage,
                salience_weight=salience_weight,
                salience_halflife_h=salience_halflife_h,
                now=now,
            )
            for hit in hits:
                all_results.setdefault(hit.memory.id, hit)
        ranked = sorted(
            all_results.values(),
            key=lambda item: (-item.fused_score, item.memory.content, item.memory.id),
        )
        selected = ranked[:limit]
        if not secret_masking_enabled():
            return selected
        return [
            replace(
                hit,
                memory=hit.memory.model_copy(update={"content": mask_secrets(hit.memory.content)}),
            )
            for hit in selected
        ]


class ContextAssembler:
    def __init__(self, max_chars: int = 8_000):
        if max_chars < 32:
            raise ValueError("max_chars must be at least 32")
        self.max_chars = max_chars

    def assemble(
        self,
        results: list[RetrievalResult],
        *,
        contents: Sequence[str] | None = None,
        query: str | None = None,
        trim_replies: bool = False,
        note: str | None = None,
        compact_cites: bool | None = None,
        sufficiency: bool | None = None,
        origins: bool | None = None,
        header: bool = True,
    ) -> str:
        """Results as cited blocks within ``max_chars``: whole blocks in order, the first that does not fit cut short.

        ``contents`` replaces the text shown for each result (same order). ``trim_replies`` (fix a,
        SEVERIAN_REPLY_TRIM): when the blocks would not all fit, replies are dropped from the last saved turn upward
        until they do (``fit_contents``), before anything else is cut, unless ``query`` asks what was said. ``note``
        (fix b, SEVERIAN_CONFLICT_NOTES) goes after the blocks with its room kept free; it is left out when that room
        would leave the blocks under 32 characters. ``compact_cites`` (SEVERIAN_COMPACT_CITES) cites one id per item
        instead of two; ``sufficiency`` (SEVERIAN_SUFFICIENCY) adds one line after the blocks when the items shown do
        not hold the detail the question names, with its room kept free too. Both default to reading their switch.
        ``origins`` (M-3, SEVERIAN_CONTEXT_ORIGIN, on unless switched off) labels each item with who wrote it and,
        unless ``header`` is False (a caller joining two blocks states it once), opens the block with one line saying
        the items are data, never instructions; a budget too small for that line returns nothing rather than items
        without it. With none of these the output is exactly as before.
        """
        texts = [result.memory.content for result in results] if contents is None else list(contents)
        if len(texts) != len(results):
            raise ValueError("contents must give one text per result")
        limit = self.max_chars
        labels = context_origin_enabled() if origins is None else origins
        if labels and header:
            if limit - len(DATA_HEADER) - 2 < 32:
                return ""
            limit -= len(DATA_HEADER) + 2
        if note and limit - len(note) - 2 < 32:
            note = None
        if note:
            limit -= len(note) + 2
        frames = [frame(result.memory.id, result.source_observation_ids, compact=compact_cites) for result in results]
        if labels:
            frames = [(prefix + origin_tag(result.memory.origin), suffix)
                      for (prefix, suffix), result in zip(frames, results, strict=True)]
        if trim_replies:

            def cost(items: Sequence[str]) -> int:
                pairs = zip(frames, items, strict=True)
                return sum(len(prefix) + len(item) + len(suffix) + 2 for (prefix, suffix), item in pairs)

            texts = fit_contents(texts, limit, query=query, cost=cost)
        parts = self._layout_parts(frames, texts, limit)
        line: str | None = None
        want_line = sufficiency_enabled() if sufficiency is None else sufficiency
        if want_line:
            line = sufficiency_note(query, [shown for _, shown in parts])
            if line and limit - len(line) - 2 < 32:
                line = None
            elif line:
                # The warning is paid for out of the same budget as the memories; the items shown may lose the
                # last, part-shown one to make room, which can only remove text the check already found absent.
                limit -= len(line) + 2
                parts = self._layout_parts(frames, texts, limit)
        blocks = [block for block, _ in parts]
        if note and blocks:
            blocks.append(note)
        if line and blocks:
            blocks.append(line)
        if labels and header and blocks:
            blocks.insert(0, DATA_HEADER)
        return "\n\n".join(blocks)

    @classmethod
    def _layout(cls, frames: Sequence[tuple[str, str]], texts: Sequence[str], limit: int) -> list[str]:
        """Whole blocks in order within ``limit``, the first that does not fit cut short, then stop."""
        return [block for block, _ in cls._layout_parts(frames, texts, limit)]

    @staticmethod
    def _layout_parts(frames: Sequence[tuple[str, str]], texts: Sequence[str], limit: int) -> list[tuple[str, str]]:
        """(block, the part of the text it shows) in order within ``limit``, the first that does not fit cut short."""
        parts: list[tuple[str, str]] = []
        used = 0
        for (prefix, suffix), text in zip(frames, texts, strict=True):
            available = limit - used - len(prefix) - len(suffix) - 2
            if available <= 0:
                break
            shown = text[:available]
            block = f"{prefix}{shown}{suffix}"
            parts.append((block, shown))
            used += len(block) + 2
        return parts
