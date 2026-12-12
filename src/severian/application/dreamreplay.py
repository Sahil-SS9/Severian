"""Replay check: hold each memory up against the turns it came from and what was said after.

Memories are written greedily, in the hot path, one task at a time. A wrong one is then trusted on
every later recall, because the other dream passes only compare memories with each other. This pass
goes back to the evidence instead. For every active memory in a scope it reads the saved turns the
memory names as its sources, and the turns the user wrote later, and reports four kinds of problem:

- ``orphaned``: none of the memory's sources is a live turn any more (all corrected or erased), yet
  the memory is still active. A correction is re-derived on the next pass; a memory that outlives
  every one of its sources is the lock-in this check exists to catch.
- ``unsupported``: a fact's names, places and numbers (``factanchors``) appear nowhere in the turns
  it came from, so it was most likely filed under the wrong message.
- ``assistant_said``: those anchors appear in the source turn only in the assistant's reply, never in
  what the user said, so the "fact about the user" is the assistant's own words.
- ``outdated``: a turn the user wrote later ends or replaces what the memory says, by the same rules
  truth resolution uses (``truthresolution.decide``, rules only, no model), and nothing closed it.

Like curation, the pass proposes and never changes a memory: removal and correction stay with the
owner (``correct`` / ``forget``). It is deterministic and calls no model. With ``dry_run`` off it writes
one ``replay_review`` marker and one audit row holding ids, verdicts and counts, never content.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import uuid4

from severian.application.datestamps import undated
from severian.application.dreaming import _dream_input
from severian.application.eventtime import as_utc, message_time
from severian.application.factanchors import anchors, holds
from severian.application.factslots import read_fact
from severian.application.ports import CanonicalRepository
from severian.application.truthresolution import Candidate, decide
from severian.application.userfacts import FACT_KIND, user_text
from severian.domain.models import PROGRAM, Memory, Observation, Scope

#: Kind of the marker the pass writes about itself (listed in ``markers.MARKER_KINDS``).
REPLAY_MARKER_KIND = "replay_review"
#: Verdicts, in the order a memory is checked; a memory gets at most one.
VERDICTS = ("orphaned", "unsupported", "assistant_said", "outdated")


@dataclass(frozen=True)
class ReplayFinding:
    """One memory the evidence does not back, and why."""

    memory_id: str
    verdict: str
    #: For ``outdated``: the later turn that ends or replaces the memory.
    observation_id: str | None = None
    slot: str = ""
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "verdict": self.verdict,
            "observation_id": self.observation_id,
            "slot": self.slot,
            "reason": self.reason,
        }


@dataclass
class ReplayReport:
    """Replay-check result: findings only, never a change to a memory."""

    scope: Scope
    checked: int = 0
    findings: list[ReplayFinding] = field(default_factory=list)
    review_marker_ids: list[str] = field(default_factory=list)
    dry_run: bool = False
    report_id: str = field(default_factory=lambda: str(uuid4()))

    def counts(self) -> dict[str, int]:
        return {verdict: sum(1 for f in self.findings if f.verdict == verdict) for verdict in VERDICTS}

    def summary(self) -> dict[str, Any]:
        return {
            "scope": self.scope.model_dump(),
            "report_id": self.report_id,
            "dry_run": self.dry_run,
            "memories_checked": self.checked,
            "findings": len(self.findings),
            "verdicts": self.counts(),
            "review_markers": len(self.review_marker_ids),
        }

    def reference(self) -> dict[str, Any]:
        """What the audit row carries: ids, verdicts and counts, never memory or turn content."""
        return {
            "report_id": self.report_id,
            "memories_checked": self.checked,
            "verdicts": self.counts(),
            "findings": [
                {"memory_id": f.memory_id, "verdict": f.verdict, "observation_id": f.observation_id, "slot": f.slot}
                for f in self.findings
            ],
        }


@dataclass(frozen=True)
class _Statement:
    """A live turn in which the user claims or ends something the slot rules can read."""

    observation_id: str
    when: datetime
    said: str
    slots: frozenset[str]


def _slots(text: str) -> frozenset[str]:
    reading = read_fact(text)
    return frozenset({c.slot for c in reading.claims} | {s for e in reading.endings for s in e.slots})


def _live(observation: Observation) -> bool:
    return not observation.purged and observation.superseded_by_id is None


class ReplayCheckService:
    """Checks memories against their source turns and the user's later turns. Proposes, never changes."""

    def __init__(
        self,
        repository: CanonicalRepository,
        *,
        claim_kinds: Collection[str] = (FACT_KIND,),
        model_id: str = "severian-replay-v1",
        prompt_version: str = "deterministic-replay-v1",
    ) -> None:
        self._repository = repository
        # The anchor checks apply to memories that state a fact about the user. Other kinds (episode
        # summaries, gateway notes) legitimately carry words the user never typed.
        self._claim_kinds = frozenset(claim_kinds)
        self._model_id = model_id
        self._prompt_version = prompt_version

    def check(
        self,
        scope: Scope,
        *,
        exclude_kinds: Collection[str] = (),
        dry_run: bool = False,
        write_marker: bool = True,
    ) -> ReplayReport:
        """Check every active memory in ``scope`` and report the ones the evidence does not back.

        ``exclude_kinds`` keeps kinds out of the input; the dream pass passes the marker kinds so the
        pass never checks its own ``replay_review`` marker. ``dry_run`` reports without writing.
        ``write_marker=False`` writes NOTHING (the report is the caller's, e.g. the nightly's
        ``last-replay.json``): use it while installations still serve searches with a build whose
        ``MARKER_KINDS`` predates ``replay_review``, because their search would otherwise surface
        the marker as a memory.
        """
        memories = _dream_input(self._repository, scope, exclude_kinds)
        report = ReplayReport(scope=scope, dry_run=dry_run, checked=len(memories))
        if not memories:
            return report
        turns = {o.id: o for o in self._repository.list_observations_history(scope)}
        statements = self._statements(turns.values())
        for memory in memories:
            finding = self._judge(memory, turns, statements)
            if finding is not None:
                report.findings.append(finding)
        if not dry_run and write_marker:
            self._write_marker(scope, memories, report)
        return report

    # -- the checks -------------------------------------------------------------------------

    def _judge(
        self, memory: Memory, turns: dict[str, Observation], statements: Sequence[_Statement]
    ) -> ReplayFinding | None:
        sources = [turns[i] for i in memory.source_observation_ids if i in turns]
        live = [o for o in sources if _live(o)]
        if not live:
            return ReplayFinding(memory.id, "orphaned", reason="no live source turn")
        # Dates the store added when saving (``datestamps``) were never in the turn: compare without them.
        fact = undated(memory.content)
        if memory.kind in self._claim_kinds and anchors(fact):
            said = "\n".join(text for o in live if (text := user_text(o.content, o.source)))
            if not holds(fact, said):
                if any(holds(fact, o.content) for o in live):
                    return ReplayFinding(memory.id, "assistant_said", reason="anchors only in the assistant reply")
                return ReplayFinding(memory.id, "unsupported", reason="anchors absent from the source turns")
        if memory.valid_until is None:
            return self._outdated(memory, live, statements)
        return None

    def _outdated(
        self, memory: Memory, live: Sequence[Observation], statements: Sequence[_Statement]
    ) -> ReplayFinding | None:
        slots = _slots(memory.content)
        if not slots:
            return None
        written = min(as_utc(message_time(o.source, o.created_at)) for o in live)
        own = {o.id for o in live}
        candidate = [Candidate(memory.id, memory.content, askable=False)]
        for statement in statements:  # oldest first: the earliest turn that ends it is the one to name
            if statement.when <= written or statement.observation_id in own or not slots & statement.slots:
                continue
            for verdict in decide(statement.said, candidate, model=None):
                if verdict.replaces:
                    return ReplayFinding(memory.id, "outdated", statement.observation_id, verdict.slot, verdict.reason)
        return None

    @staticmethod
    def _statements(turns: Collection[Observation]) -> list[_Statement]:
        found: list[_Statement] = []
        for turn in turns:
            if not _live(turn):
                continue
            said = user_text(turn.content, turn.source)
            if not said:
                continue
            slots = _slots(said)
            if slots:
                found.append(_Statement(turn.id, as_utc(message_time(turn.source, turn.created_at)), said, slots))
        found.sort(key=lambda s: (s.when, s.observation_id))
        return found

    # -- the record of the pass -------------------------------------------------------------

    def _write_marker(self, scope: Scope, memories: Sequence[Memory], report: ReplayReport) -> None:
        """One review marker plus its audit row, in one transaction (report ids only)."""
        counts = report.counts()
        marker, _row = self._repository.add_memory_with_audit(
            Memory(
                scope=scope,
                kind=REPLAY_MARKER_KIND,
                content=(
                    f"Replay review: {report.checked} memories checked against their source turns; "
                    + ", ".join(f"{counts[v]} {v}" for v in VERDICTS)
                    + ". No memory was changed; review findings in audit."
                ),
                source_observation_ids=[memories[0].source_observation_ids[0]],
                model_id=self._model_id,
                prompt_version=self._prompt_version,
                confidence=1.0,
                origin=PROGRAM,  # M-1: Severian's own bookkeeping note
            ),
            action="replay.report",
            metadata_=report.reference(),
        )
        report.review_marker_ids.append(marker.id)
