from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol, cast

from severian.application.anticipation import anticipation_enabled, extract_trigger, person_wrote, persons_part
from severian.application.datestamps import date_stamps_enabled, dated
from severian.application.eventtime import (
    event_time_enabled,
    extract_event_span,
    message_time,
    relation_event_time_enabled,
)
from severian.application.extraction import EntityExtractionService
from severian.application.factanchors import grounded
from severian.application.message_units import message_unit_memories
from severian.application.ports import (
    CanonicalRepository,
)
from severian.application.ports import (
    DerivationGateway as DerivationGateway,
)
from severian.application.secretmask import mask_secrets
from severian.application.truthresolution import TruthResolver
from severian.application.userfacts import (
    FACT_KIND,
    PROMPT_VERSION,
    EndpointStatus,
    Extraction,
    facts_skip_profiles,
    time_label,
    user_text,
)
from severian.domain.errors import NotFoundError
from severian.domain.models import PROGRAM, Memory, Observation, Scope, Trigger, normalize_origin

# ``DerivationGateway`` lives in application.ports (single source of
# truth); re-export here so existing imports keep working while
# consumers migrate to the canonical home.

__all__ = ["CloudPolicyError", "DerivationGateway", "DerivationService"]

logger = logging.getLogger(__name__)


class FactSource(Protocol):
    """Round 2 idea 1: turns user messages into facts (``userfacts.FactExtractor`` in production)."""

    model: str

    def extract(self, messages: list[str]) -> Extraction: ...


@dataclass(frozen=True)
class UserFacts:
    """What one fact batch gave: the facts published, and the turns given up on (observation id -> why).

    ``retryable`` names the given-up turns whose only problem was a busy or unreachable model server;
    ``endpoint_down`` (0.6.3) says that server was away (refused, timed out, 502/503/504), not busy.
    """

    published: list[Memory] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    retryable: frozenset[str] = frozenset()
    endpoint_down: bool = False


class CloudPolicyError(PermissionError):
    pass


class DerivationService:
    def __init__(
        self,
        repository: CanonicalRepository,
        *,
        extraction: EntityExtractionService | None = None,
        event_time: bool | None = None,
        date_stamps: bool | None = None,
        anticipation: bool | None = None,
        relation_event_time: bool | None = None,
        cue_generator: Callable[[str], list[str]] | None = None,
        fact_extractor: FactSource | None = None,
        truth_resolver: TruthResolver | None = None,
    ) -> None:
        self.repository = repository
        # Handoff 1 (SEVERIAN_TRUTH_RESOLUTION; off by default): after memories are saved, close the ones a
        # newer fact replaces. Only the worker's derivation gets one; it never deletes and never raises.
        self._truth_resolver = truth_resolver
        # Step 3: find "when it happened" in each derived memory (SEVERIAN_EVENT_TIME; off by default).
        self._event_time = event_time_enabled() if event_time is None else event_time
        # Round 2 improvement 2 (SEVERIAN_DATE_STAMPS; off by default): each memory's text carries its date and
        # weekday, and relative dates get the real date in brackets. Event time, cues and dedupe still read
        # the text as derived, so turning this on changes only what is stored and shown.
        self._date_stamps = date_stamps_enabled() if date_stamps is None else date_stamps
        # S3 (SEVERIAN_RELATION_EVENT_TIME; off by default): a derived relation starts at its source
        # message's event time, and a value it replaces ends at the newer statement's event time
        # instead of the wall clock. Off, relations keep the old shape, so stores stay comparable.
        self._relation_event_time = (
            relation_event_time_enabled() if relation_event_time is None else relation_event_time
        )
        # Step 4: triggers for instructions-for-later (rules) and cues (one background model call per
        # memory). SEVERIAN_ANTICIPATION, off by default. A cue failure never fails the derive.
        self._anticipation = anticipation_enabled() if anticipation is None else anticipation
        self._cue_generator = cue_generator
        # Round 2 idea 1 (SEVERIAN_USER_FACTS): the background fact pass's model. Only the worker's
        # derivation gets one; derive_user_facts does nothing without it.
        self._fact_extractor = fact_extractor
        self._facts_skip_profiles = facts_skip_profiles()
        # Optional deterministic graph extractor (P1c). When provided,
        # every derive pass also upserts entities/relations so the
        # graph store stays populated without manual seeding.
        self._extraction = extraction

    @property
    def truth_resolver(self) -> TruthResolver | None:
        return self._truth_resolver

    def _resolve(self, scope: Scope, published: Sequence[Memory]) -> None:
        if self._truth_resolver is not None and published:
            self._truth_resolver.resolve(scope, published)

    @property
    def fact_extractor(self) -> FactSource | None:
        """The background fact pass's model (Round 2 idea 1); its call and token counters are the cost record."""
        return self._fact_extractor

    def facts_endpoint(self) -> EndpointStatus:
        """The fact model's endpoint check before a pass (0.6.3); ``unchecked`` when it has none.

        An extractor without ``probe`` (test fakes, custom sources) is never checked, and a check that
        raises counts as ``unknown`` so the pass still runs: facts are optional, the check is a saving.
        """
        probe = getattr(self._fact_extractor, "probe", None)
        if probe is None:
            return EndpointStatus("unchecked")
        try:
            status = probe()
        except Exception as exc:  # the production check never raises; a custom one must not stop the pass
            logger.warning("fact endpoint check raised; running the pass anyway", exc_info=True)
            return EndpointStatus("unknown", f"check raised {type(exc).__name__}")
        return status if isinstance(status, EndpointStatus) else EndpointStatus("unchecked")

    def _effective_policy(self, scope: Scope, caller_policy: dict[str, object]) -> dict[str, object]:
        """Merge canonical collection policy with caller hints (deny-dominant).

        The stored collection policy is the source of truth. A caller
        may only TIGHTEN it, never loosen it: security-sensitive keys
        (``cloud_allowed``) are forced to their most restrictive value.

        A missing collection fails closed: there is no stored policy to
        prove cloud is permitted, so ``cloud_allowed`` stays unset
        (cloud derivation is denied). Local derivation is unaffected.
        """
        stored: dict[str, object] = {}
        try:
            collection = self.repository.get_collection(scope.tenant_id, scope.collection_id)
            stored = dict(collection.policy or {})
        except NotFoundError:
            # No stored collection: fail closed. There is no policy to
            # prove cloud is permitted, so ``cloud_allowed`` stays unset
            # (cloud derivation is denied). Local derivation proceeds
            # with an empty effective policy.
            stored = {}
        merged = dict(stored)
        for key, value in caller_policy.items():
            if key == "cloud_allowed":
                # Deny-dominant: False anywhere means False overall.
                if value is False:
                    merged[key] = False
                continue
            if key not in merged:
                merged[key] = value
        return merged

    def derive_observation(
        self,
        scope: Scope,
        observation_id: str,
        gateway: DerivationGateway,
        *,
        policy: dict[str, object] | None = None,
    ) -> list[Memory]:
        observation = self.repository.get_observation(scope, observation_id)
        # A superseded observation must never produce a NEW active memory
        # (P0-5 correction propagation). The correction path tombstones
        # memories already derived from it; the guard here prevents the
        # queued derive job for the old head from resurrecting it after
        # the revision lands (a stale-fact gate failure otherwise).
        if observation.superseded_by_id is not None:
            return []
        effective = self._effective_policy(scope, dict(policy or {}))
        if getattr(gateway, "is_cloud", False) and effective.get("cloud_allowed") is not True:
            raise CloudPolicyError("cloud derivation is forbidden by collection policy")

        candidates = gateway.derive(observation.content, policy=effective)
        # Deterministic graph extraction (P1c): every derived observation
        # also populates the Entity/Relation store so the graph retrieval
        # service has data without manual seeding. Extraction is
        # rule-based and reproducible — no LLM, no randomness.
        # DATA-04: extraction and memory publication are ONE atomic
        # transaction via ``publish_derivation`` — the graph can never be
        # orphaned from the memory it produced (or vice versa).
        extraction_service = getattr(self, "_extraction", None)
        extracted_entities: list[tuple[str, str]] = []
        extracted_relations: list[tuple[str, str, str]] = []
        if extraction_service is not None:
            result = extraction_service.extract(scope, observation.content)
            extracted_entities = result.entities
            extracted_relations = result.relations
        # Strict candidate validation BEFORE any write: a malformed
        # candidate aborts the whole batch — no partial publication
        # (P0-4). Provenance comes from the TRUSTED gateway adapter,
        # never from model-produced candidates (P0-2): a candidate
        # cannot forge model_id / prompt_version.
        model_id = str(getattr(gateway, "model_id", "unknown"))
        prompt_version = str(getattr(gateway, "prompt_version", "unknown"))
        validated: list[Memory] = []
        seen: set[tuple[str, str]] = set()
        # Revision-observation guard (C-08): a revision observation
        # (created by the correction path) carries the SAME content as
        # the superseding observation's own memory. Deriving it creates
        # a duplicate memory with identical content that ties on every
        # stable ranking key and falls through to the random memory
        # UUID — non-deterministic across fresh adapters. The
        # superseding observation (active, non-revision) already
        # produces this content's memory; skip the redundant revision
        # derivation so exactly ONE memory exists per fact.
        if observation.revision_of_id is not None:
            revision_content_covered: set[str] = {
                obs.content
                for obs in self.repository.list_observations(scope)
                if obs.superseded_by_id is None and obs.revision_of_id is None
            }
        else:
            revision_content_covered = set()
        for candidate in candidates:
            if not isinstance(candidate, dict):
                raise ValueError(f"malformed derivation candidate: {candidate!r}")
            kind = str(candidate.get("kind", "fact"))
            content = str(candidate.get("content", "")).strip()
            if not content:
                raise ValueError("derivation candidate content must not be empty")
            if observation.revision_of_id is not None and content in revision_content_covered:
                continue
            identity = (kind, content)
            if identity in seen:
                continue
            seen.add(identity)
            span = (
                extract_event_span(content, message_time(observation.source, observation.created_at))
                if self._event_time
                else None
            )
            validated.append(
                Memory(
                    occurred_at=span[0] if span else None,
                    occurred_until=span[1] if span else None,
                    cues=self._cues_for(content),
                    trigger=self._trigger_for(content, observation),
                    scope=scope,
                    kind=kind,
                    content=self._dated(content, observation),
                    source_observation_ids=[observation.id],
                    model_id=model_id,
                    prompt_version=prompt_version,
                    confidence=float(candidate.get("confidence", 0.5)),
                    origin=observation.origin,  # M-1: from the stored turn, never from model output
                )
            )
        published = self.repository.publish_derivation(
            scope,
            entities=extracted_entities,
            relations=extracted_relations,
            memories=[
                *validated,
                *message_unit_memories(
                    observation,
                    scope,
                    order_position=self._observation_position(scope, observation.id),
                ),
            ],
            source_observation_id=observation.id,
            # S3: the graph is dated on the same clock as the memory path — when the source
            # message was written — so a replaced value's window ends where the new one starts.
            relation_valid_from=(
                message_time(observation.source, observation.created_at) if self._relation_event_time else None
            ),
        )
        self._resolve(scope, published)
        return published

    def _observation_position(self, scope: Scope, observation_id: str) -> int | None:
        positions_fn = getattr(self.repository, "observation_positions", None)
        if not callable(positions_fn):
            return None
        positions = cast(dict[str, int], positions_fn(scope))
        return int(positions[observation_id]) if observation_id in positions else None

    def _trigger_for(self, content: str, observation: Observation) -> Trigger | None:
        """The reminder trigger of an instruction for later, read from the person's own words only.

        ``None`` when anticipation is off, when the turn was not a person's (an assistant's reply, a tool's output and
        an unlabelled row can all say "next time you use git, ..."), or when the instruction is in the reply and not
        in what the person said. A reminder is shown as an instruction, so nothing else may become one.
        """
        if not self._anticipation or not person_wrote(observation.origin) or extract_trigger(content) is None:
            return None
        said = user_text(observation.content, observation.source) or persons_part(observation.content)
        return extract_trigger(said)

    def _cues_for(self, content: str) -> list[str]:
        """Cues for one memory: ``[]`` when anticipation is off, no generator is set, or it fails."""
        if not self._anticipation or self._cue_generator is None:
            return []
        try:
            return list(self._cue_generator(mask_secrets(content)))
        except Exception:  # cues are an extra; the memory must still be written
            return []

    def _dated(self, content: str, observation: Observation) -> str:
        if not self._date_stamps:
            return content
        return dated(content, message_time(observation.source, observation.created_at))

    def derive_user_facts(self, scope: Scope, observation_ids: Sequence[str]) -> UserFacts:
        """Facts the user stated in these turns, from ONE batch to the model (Round 2 idea 1).

        Turns that are gone, superseded or hold nothing from the user are skipped. Each fact is a
        ``user_fact`` memory with the same source turn and time label as the turn's own memory, so
        the raw turn stays linked. Turns the model could not serve come back in ``failed`` with the
        reason; their raw turns are already saved and searchable.
        """
        if self._fact_extractor is None or scope.profile_id in self._facts_skip_profiles:
            return UserFacts()
        turns: list[tuple[str, Observation, str]] = []
        for observation_id in observation_ids:
            try:
                observation = self.repository.get_observation(scope, observation_id)
            except NotFoundError:
                continue
            said = None if observation.superseded_by_id is not None else user_text(
                observation.content, observation.source
            )
            if normalize_origin(observation.origin) == PROGRAM:
                said = None  # audit F17: a program's turn (labelled after its job was queued) never reaches the model
            if said:
                turns.append((mask_secrets(said), observation, time_label(observation.content)))
        if not turns:
            return UserFacts()
        try:
            found = self._fact_extractor.extract([said for said, _, _ in turns])
        except Exception as exc:  # the production extractor never raises; facts stay optional either way
            logger.warning("fact extraction raised; no facts for %d turns", len(turns), exc_info=True)
            reason = f"fact extraction raised {type(exc).__name__}: {exc}"
            return UserFacts(failed={observation.id: reason for _, observation, _ in turns})
        model_id = str(getattr(self._fact_extractor, "model", "unknown"))
        served_by: dict[int, str] = getattr(found, "models", None) or {}  # R-3: the model that served each message
        published: list[Memory] = []
        for number, (said, observation, label) in enumerate(turns, 1):
            memories = []
            for fact in found.facts.get(number, []):
                fact = mask_secrets(fact)
                if not grounded(fact, said):  # misattached specifics or pasted text: never stored
                    continue
                content = f"{label} {fact}" if label else fact
                span = (
                    extract_event_span(content, message_time(observation.source, observation.created_at))
                    if self._event_time
                    else None
                )
                memories.append(
                    Memory(
                        occurred_at=span[0] if span else None,
                        occurred_until=span[1] if span else None,
                        scope=scope,
                        kind=FACT_KIND,
                        content=self._dated(content, observation),
                        source_observation_ids=[observation.id],
                        model_id=served_by.get(number) or model_id,
                        prompt_version=PROMPT_VERSION,
                        confidence=0.5,
                        origin=observation.origin,  # M-1: the turn's, never the model's
                    )
                )
            if memories:
                saved = self.repository.publish_derivation(
                    scope, entities=[], relations=[], memories=memories, source_observation_id=observation.id
                )
                published += saved
                self._resolve(scope, saved)
        failed = {turns[number - 1][1].id: why for number, why in found.failed.items() if 1 <= number <= len(turns)}
        retryable = frozenset(turns[n - 1][1].id for n in found.retryable if 1 <= n <= len(turns))
        return UserFacts(
            published=published,
            failed=failed,
            retryable=retryable,
            endpoint_down=bool(getattr(found, "endpoint_down", False)) and bool(retryable),
        )
