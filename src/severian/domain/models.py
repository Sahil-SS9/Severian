from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Protocol, TypeVar
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


def now() -> datetime:
    return datetime.now(UTC)


def instant(value: datetime) -> datetime:
    """``value`` as a UTC instant, so naive and mixed-zone times can be compared.

    A naive time is taken to be UTC already: a store written by hand or by an older
    release may hold one, and comparing it with an aware instant raises TypeError.
    """
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


# ``superseded_by_id`` of an erasure tombstone (memory or observation): the
# marker is itself superseded, so it is never an active head, never pending
# derivation and never projected, while history keeps it for audit.
ERASED = ":erased"
# The fixed text a purge writes over every scrubbed field (M1). Fixed on purpose:
# the content/raw digests are recomputed over it, so they are fixed too and carry
# no residue of the removed text — not its length, not its shape. ``Observation``,
# ``Memory`` and ``Entity`` carry ``purged=True`` and ``identity_key = NULL`` once a
# purge has scrubbed them.
PURGE_MARKER = "[purged]"
# Predicates that hold one current value per subject: a newer value ends the
# older one (kept in history with valid_to). Everything else accumulates.
SINGLE_VALUED_PREDICATES = frozenset({"works_at", "located_in", "based_in"})

# M-1: who wrote a record. Declared at the write boundary and inherited by everything derived from it.
PERSON = "person"
ASSISTANT = "assistant"
TOOL = "tool"
PROGRAM = "program"
MIXED = "mixed"
UNKNOWN_ORIGIN = "unknown"
ORIGINS = frozenset({PERSON, ASSISTANT, TOOL, PROGRAM, MIXED, UNKNOWN_ORIGIN})




def normalize_origin(value: object) -> str:
    """``value`` as one of :data:`ORIGINS`; anything else (unlabelled, a typo, a later release's value) is unknown."""
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ORIGINS:
            return text
    return UNKNOWN_ORIGIN


def derived_origin(origins: Iterable[object]) -> str:
    """The origin of a record derived from records with ``origins``: the one value they share, else ``mixed``.

    An unlabelled source counts as unknown, and unknown is a value of its own: a merge of a person's turn with an
    unlabelled one is mixed, never person. No sources at all is unknown.
    """
    values = {normalize_origin(origin) for origin in origins}
    if not values:
        return UNKNOWN_ORIGIN
    return values.pop() if len(values) == 1 else MIXED


def inherited_origin(origins: Iterable[str]) -> str:
    """``derived_origin`` for a record written now, except that sources none of which is labelled leave it unlabelled.

    Unlabelled rows predate M-1; their derivatives stay unlabelled too, so one backfill labels both the same way.
    """
    values = list(origins)
    return "" if values and all(value == "" for value in values) else derived_origin(values)


def unit_origin(turn: str, speaker: str) -> str:
    """The origin of one message taken out of a turn: its speaker, except that a program's run stays a program's.

    The assistant's reply to a scheduler's or a board's prompt is part of that automated run, so it is labelled with
    the turn; in a person's (or an unlabelled) turn the assistant's line is the assistant's.
    """
    origin = normalize_origin(turn)
    if origin == PROGRAM:
        return PROGRAM
    return ASSISTANT if speaker == ASSISTANT else origin


class TruthState(StrEnum):
    """Where a stored statement stands in time (Step 1 of the next-improvements plan).

    ``current``     the latest word on the subject.
    ``historical``  was true, then replaced by a newer, certain statement; kept, never deleted.
    ``transition``  the change itself: a newer statement that replaced an older one.
    ``concurrent``  several values are true together (\"open Mondays\" and \"open Fridays\").
    """

    CURRENT = "current"
    HISTORICAL = "historical"
    TRANSITION = "transition"
    CONCURRENT = "concurrent"


# Source-identity keys probed (in order) when building the idempotency
# identity for an observation. The identity must be STABLE across
# re-ingests of the same evidence, and DIFFERENT for evidence from
# different sources even when the normalised content collides (P0-1).
_SOURCE_IDENTITY_KEYS = ("uri", "source_id", "idempotency_key")


def source_identity(source: dict[str, Any]) -> str:
    """Stable identity of an evidence source.

    Returns the first non-empty value among the source-identity keys,
    or ``""`` when the source carries no identity. The empty string is
    treated as "no source identity" so legacy ingests (no source) keep
    deduping on content alone.
    """
    for key in _SOURCE_IDENTITY_KEYS:
        value = source.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


class Scope(BaseModel, frozen=True):
    tenant_id: str
    profile_id: str
    collection_id: str
    agent_id: str
    session_id: str

    @field_validator("tenant_id", "profile_id", "collection_id", "agent_id", "session_id")
    @classmethod
    def nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("scope dimensions must not be empty")
        return value


class Collection(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    tenant_id: str
    name: str
    policy: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=now)


class Attachment(BaseModel):
    """Structured metadata for a multi-modal attachment (Tier 3-2).

    The canonical store holds only the reference + digest, never the
    binary payload. ``kind`` is image|audio|video|file|transcript;
    ``uri`` points at the original evidence (file path, URL, or object
    key); ``media_type`` is the MIME type when known; ``digest`` is a
    SHA-256 of the attachment bytes (deterministic, verifiable);
    ``alt_text`` or ``transcript`` carries the text description that
    feeds derivation/retrieval.
    """

    kind: str = Field(pattern=r"^(image|audio|video|file|transcript)$")
    uri: str = Field(min_length=1)
    media_type: str = ""
    digest: str = ""
    alt_text: str = ""
    transcript: str = ""
    size_bytes: int = 0

    @field_validator("digest")
    @classmethod
    def _digest_is_sha256_or_empty(cls, value: str) -> str:
        if value == "":
            return value
        if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise ValueError("digest must be a 64-char lowercase hex SHA-256 digest")
        return value


class Observation(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    scope: Scope
    # ``content`` is the DERIVED, normalised form used for search and
    # derivation. ``raw_content`` preserves the immutable evidence as it
    # was received; ``raw_hash`` is the SHA-256 of the raw bytes. The
    # raw pair is never rewritten by ingestion or revision.
    content: str = Field(min_length=1)
    content_hash: str = ""
    raw_content: str = ""
    raw_hash: str = ""
    source: dict[str, Any] = Field(default_factory=dict)
    # Multi-modal attachments (Tier 3-2): structured metadata for
    # non-text evidence (image/audio/video/file). The attachment content
    # itself is NOT stored in the canonical store — only its reference
    # and a content digest, so the store stays text-first and
    # deterministic. Derivation/retrieval operate on ``content`` (the
    # text description or transcript), while ``attachments`` preserves
    # the pointer to the original evidence.
    attachments: list[Attachment] = Field(default_factory=list)
    revision_of_id: str | None = None
    superseded_by_id: str | None = None
    # M1: set by a purge once every text field of this row has been replaced by
    # ``PURGE_MARKER`` and its identity key released. A purged row is never an
    # active head; the flag (not the sentinel) is what distinguishes "purged" from
    # merely "erased", and the snapshot validator relaxes its text/identity checks
    # only when it is true.
    purged: bool = False
    created_at: datetime = Field(default_factory=now)
    # M-1: who wrote this evidence (``ORIGINS``), declared by the caller at the write boundary, never read from
    # ``source`` or from model output. ``""`` = written before labels existed; read as unknown.
    origin: str = ""
    # The id of the ``origin.*`` audit row that last changed ``origin`` (audit N03): a revert acts only on rows whose
    # last change is the audit it reverses. ``""`` = never relabelled.
    origin_audit_id: str = ""
    # Handoff 2: the person's own message for this turn, as the host declared it and normalised the way the saved turn
    # is (NFKC, LF line endings, trimmed). Declared by the host at the write boundary
    # (``SeverianMemoryProvider.sync_turn``), only on a ``person`` turn and only when sound for the saved turn (see
    # ``reminderwords.declared_person_text``); a reminder is made from this text and nothing else. Never read from
    # ``source`` or model output. ``""`` = not declared (older rows, or a turn the host did not declare): never reminds.
    person_text: str = ""
    # Handoff 2 addendum 1: the host's ``turn_author`` id, stored beside a kept ``person_text`` (who wrote the user
    # side). Declared at the host boundary only (``SeverianMemoryProvider.sync_turn(..., turn_author=...)``), only
    # on a ``person`` turn and only beside a kept declared text, never read from ``source``; scrubbed on purge.
    # ``""`` = none (older rows, a host that sent no id, or a bot author).
    person_author_id: str = ""

    @field_validator("origin", mode="before")
    @classmethod
    def _origin_is_known_or_unlabelled(cls, value: object) -> str:
        return "" if value in ("", None) else normalize_origin(value)

    @field_validator("content_hash", "raw_hash")
    @classmethod
    def _hash_is_sha256_or_empty(cls, value: str) -> str:
        # A hash field is either empty (not yet computed/verified) or a
        # 64-char lowercase hex SHA-256 digest. Rejecting malformed
        # hashes at the boundary keeps forged or truncated hashes from
        # ever entering the canonical store.
        if value == "":
            return value
        if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise ValueError("hash must be a 64-char lowercase hex SHA-256 digest")
        return value


class Trigger(BaseModel):
    """When an instruction-for-later should come back (Step 4): the situations that match it.

    ``tools`` / ``paths`` / ``repos`` match the current tool, file path or repository exactly;
    ``keywords`` are stemmed words that must mostly appear in the current message.
    """

    tools: list[str] = Field(default_factory=list)
    paths: list[str] = Field(default_factory=list)
    repos: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not (self.tools or self.paths or self.repos or self.keywords)


class Memory(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    scope: Scope
    kind: str
    content: str = Field(min_length=1)
    source_observation_ids: list[str] = Field(min_length=1)
    model_id: str
    prompt_version: str
    # Written at write time and never measured: ordinary derivation (and the fact pass) stores 0.5, message units
    # and maintenance markers 1.0, a dream merge its group similarity. Nothing corroborates or decays it, and only
    # the dreaming curation score reads it; it is not a truth score and search results do not carry it.
    confidence: float = Field(ge=0, le=1)
    revision_of_id: str | None = None
    superseded_by_id: str | None = None
    created_at: datetime = Field(default_factory=now)
    # Event time (Step 3): the period ``[occurred_at, occurred_until)`` the memory says the thing
    # happened in (UTC), found by rules from the text. ``created_at`` stays "when it was saved".
    # Both None when the text names no clear time.
    occurred_at: datetime | None = None
    occurred_until: datetime | None = None
    # Anticipation (Step 4). ``cues``: short phrases saying when this memory will be needed (likely
    # future questions, situations), indexed for search but never shown as facts. ``trigger``: set on
    # instructions for later ("next time X, do Y"). Both stay empty unless anticipation is switched on.
    cues: list[str] = Field(default_factory=list)
    trigger: Trigger | None = None
    # Truth resolution (handoff 1, SEVERIAN_TRUTH_RESOLUTION): set when a newer fact replaced this one.
    # ``valid_until`` is when the newer message was written; ``replaced_by_id`` is the newer memory.
    # The memory stays in the store as history and is never deleted; both stay None unless switched on.
    valid_until: datetime | None = None
    replaced_by_id: str | None = None
    # Usage tracking (Tier 2 salience): number of retrieval-time hits
    # recorded for this memory. Feeds the salience blend in curation and
    # the optional retrieval decay. Deterministic; incremented via
    # ``record_memory_usage``.
    usage_count: int = 0
    # M1: scrubbed by a purge (see ``Observation.purged``). A purged memory is never
    # active, carries ``PURGE_MARKER`` as its text, and has no cues or trigger.
    purged: bool = False
    # M-1: who wrote what this memory was derived from (see ``derived_origin`` and ``unit_origin``). ``""`` =
    # written before labels existed; read as unknown.
    origin: str = ""
    # The id of the ``origin.*`` audit row that last changed ``origin`` (audit N03); ``""`` = never relabelled.
    origin_audit_id: str = ""

    @field_validator("origin", mode="before")
    @classmethod
    def _origin_is_known_or_unlabelled(cls, value: object) -> str:
        return "" if value in ("", None) else normalize_origin(value)


class RevisionedRecord(Protocol):
    """What :func:`revision_family` needs: an id, its parent and when it was written.

    Both canonical revision chains use this shape — observations (root → revisions →
    erasure tombstone) and memories (root → corrections → tombstones) — so one walk
    serves both and neither backend reimplements it.
    """

    id: str
    revision_of_id: str | None
    created_at: datetime


RevisionedT = TypeVar("RevisionedT", bound=RevisionedRecord)


def revision_family(items: Mapping[str, RevisionedT], record_id: str) -> list[RevisionedT]:
    """Every record in ``record_id``'s revision family, oldest first.

    The family is everything linked by ``revision_of_id``: walk back to the root, then
    collect all descendants. Following ``superseded_by_id`` instead loses any head that
    rollback demoted (its forward pointer is cleared), and an erasure tombstone stays
    listed for audit. Cycle-safe. Raises ``KeyError`` when ``record_id`` is not in
    ``items``.
    """
    root = items[record_id]
    visited: set[str] = set()
    while root.revision_of_id is not None and root.revision_of_id in items and root.id not in visited:
        visited.add(root.id)
        root = items[root.revision_of_id]
    children: dict[str, list[RevisionedT]] = {}
    for record in items.values():
        if record.revision_of_id is not None:
            children.setdefault(record.revision_of_id, []).append(record)
    family: dict[str, RevisionedT] = {}
    stack = [root]
    while stack:
        record = stack.pop()
        if record.id in family:
            continue
        family[record.id] = record
        stack.extend(children.get(record.id, []))
    return sorted(family.values(), key=lambda record: (record.created_at, record.id))


def revision_lineage(memories: dict[str, Memory], memory_id: str) -> list[Memory]:
    """Every memory in ``memory_id``'s revision family, oldest first (see :func:`revision_family`)."""
    return revision_family(memories, memory_id)


class Entity(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    scope: Scope
    kind: str
    name: str
    # M1: set by a purge when nothing else supports the entity any more; ``name``
    # becomes ``PURGE_MARKER`` and the identity key is released.
    purged: bool = False
    created_at: datetime = Field(default_factory=now)


class TaskNote(BaseModel):
    """Where an agent left off on one task ("task progress"). One current note per task key per scope.

    Setting a task again replaces its note; the old one stays as history (``replaced_at`` set). Notes
    are working state, not facts about the user: they are never derived, projected or searched.
    """

    id: str = Field(default_factory=lambda: str(uuid4()))
    scope: Scope
    task: str = Field(min_length=1, max_length=200)
    state: str = Field(min_length=1, max_length=20000)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=now)
    replaced_at: datetime | None = None


class Relation(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    scope: Scope
    subject_id: str
    predicate: str
    object_id: str
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    # Belief lineage, kept apart from world-time validity: the observations
    # a derived relation was extracted from. When the last of them is
    # revised or erased, ``retracted_at`` is set and the relation leaves the
    # current graph; history keeps it. Manually added relations have no
    # lineage and are never retracted by source corrections.
    source_observation_ids: list[str] = Field(default_factory=list)
    # M1 correction (F1): the supports this relation has LOST - an erasure or a revision
    # withdrew them. NOT support: ``source_observation_ids`` alone answers "what supports
    # this now", and ``retracted_at`` alone says whether it is in the graph. This is
    # attributable history, so a purge of one of those observations can still reach the
    # relation and the entity names it alone carried - which it could not if the withdrawn
    # id simply vanished when the relation was retracted.
    retracted_for_ids: list[str] = Field(default_factory=list)
    retracted_at: datetime | None = None
    created_at: datetime = Field(default_factory=now)

    def supported_by(self, observation_id: str | None) -> Relation | None:
        """This relation with ``observation_id`` added to its lineage; None when unchanged.

        A retracted relation is reinstated with that single support. A
        relation without lineage (legacy or manual) is left as it is: its
        support is unknown, so one source's correction must never retract it.
        """
        if observation_id is None:
            return None
        # M1 R1: reinstating a support must also drop it from the withdrawn history.
        # Leaving it in both lists names one observation as current AND withdrawn
        # support, which the strict snapshot validator refuses - the store would then
        # export records it cannot import again. The filter only removes this id, so
        # every other support and every other history entry keeps its order.
        remaining_history = [source for source in self.retracted_for_ids if source != observation_id]
        if self.retracted_at is not None:
            return self.model_copy(
                update={
                    "source_observation_ids": [observation_id],
                    "retracted_for_ids": remaining_history,
                    "retracted_at": None,
                }
            )
        if not self.source_observation_ids or observation_id in self.source_observation_ids:
            return None
        return self.model_copy(
            update={
                "source_observation_ids": [*self.source_observation_ids, observation_id],
                "retracted_for_ids": remaining_history,
            }
        )

    def unsupported_by(self, observation_id: str, *, at: datetime) -> Relation | None:
        """This relation without ``observation_id`` in its lineage; None when it never cited it.

        Losing its last support retracts it as of ``at``. The withdrawn id moves to
        ``retracted_for_ids``: it stops being support immediately (so support counting and
        retraction are unchanged), but the relation keeps an attributable record that this
        observation once supported it, which is what a later purge of that observation needs
        to reach the relation and its otherwise unsupported entity names (M1 F1).
        """
        if observation_id not in self.source_observation_ids:
            return None
        lineage = [source for source in self.source_observation_ids if source != observation_id]
        retracted_at = self.retracted_at if lineage else (self.retracted_at or at)
        history = (
            self.retracted_for_ids
            if observation_id in self.retracted_for_ids
            else [*self.retracted_for_ids, observation_id]
        )
        return self.model_copy(
            update={
                "source_observation_ids": lineage,
                "retracted_for_ids": history,
                "retracted_at": retracted_at,
            }
        )

    def replaced_by(self, newer: Relation, *, at: datetime, from_event_time: bool = False) -> Relation | None:
        """This relation ended as of ``at`` because ``newer`` gives a new value; None when unaffected.

        Only single-valued predicates (one current value per subject) are
        replaced: same subject and predicate, different object, still open.

        ``from_event_time`` says ``at`` is the newer statement's event instant, not the wall
        clock. Then a statement dated BEFORE this fact began is history arriving late, not a
        replacement: nothing is ended, because hiding a current value on the strength of an
        older statement would assert a replacement nobody made.
        """
        if (
            self.predicate not in SINGLE_VALUED_PREDICATES
            or self.id == newer.id
            or self.subject_id != newer.subject_id
            or self.predicate != newer.predicate
            or self.object_id == newer.object_id
            or self.valid_to is not None
        ):
            return None
        if from_event_time and self.valid_from is not None and instant(at) < instant(self.valid_from):
            return None
        valid_to = at if self.valid_from is None or instant(at) >= instant(self.valid_from) else self.valid_from
        return self.model_copy(update={"valid_to": valid_to})

    @property
    def truth_state(self) -> TruthState:
        """``historical`` once a newer value ended it (``valid_to`` set), else ``current``."""
        return TruthState.HISTORICAL if self.valid_to is not None else TruthState.CURRENT

    def reopened(self) -> Relation | None:
        """This relation made current again when restated after being replaced; None when already open."""
        return None if self.valid_to is None else self.model_copy(update={"valid_to": None})

    @model_validator(mode="after")
    def valid_interval(self) -> Relation:
        if self.valid_from is not None and self.valid_to is not None and self.valid_to < self.valid_from:
            raise ValueError("valid_to must be greater than or equal to valid_from")
        return self


class Job(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    scope: Scope
    kind: str
    payload: dict[str, Any]
    status: str = "pending"
    worker_id: str | None = None
    attempts: int = 0
    lease_until: datetime | None = None
    last_error: str | None = None
    retry_after: datetime | None = None
    dead_letter: bool = False
    created_at: datetime = Field(default_factory=now)


class Event(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    scope: Scope
    kind: str
    payload: dict[str, Any]
    acked: bool = False
    created_at: datetime = Field(default_factory=now)


class AuditEvent(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    scope: Scope
    action: str
    target_id: str
    metadata: dict[str, Any]
    created_at: datetime = Field(default_factory=now)
