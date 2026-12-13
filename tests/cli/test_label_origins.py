"""``severian label-origins`` (M-1): label rows written before origin labels existed. Dry run by default."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from severian.cli.app import cli
from severian.domain.models import Collection, Memory, Observation, Scope
from severian.infrastructure.sqlite import SQLiteRepository

SCOPE = Scope(tenant_id="kensei", profile_id="default", collection_id="profile", agent_id="default",
              session_id="shared")
HERMES = {"provider": "severian", "provider_version": "0.6.8", "session_id": "20261201_101010_ab"}


def _store(folder: Path) -> dict[str, str]:
    """A store as 0.6.8 left it: nothing labelled. A person's turn, a Hermes notice, a delegation, an import."""
    folder.mkdir(parents=True, exist_ok=True)
    repo = SQLiteRepository(folder / "severian.db")
    repo.initialize()
    repo.create_collection(Collection(id="profile", tenant_id="kensei", name="profile"))
    rows = {
        "person": ("user: I moved to Leeds.\nassistant: Noted.", HERMES),
        "notice": ("user: [IMPORTANT: Background process proc_1 completed]\nassistant: ok", HERMES),
        "delegation": ("delegated task: t\ndelegated result: r", {**HERMES, "event": "delegation"}),
        "import": ("[USER] I like tea", {"import": "mnemosyne", "mnemosyne_id": "9"}),
    }
    ids = {}
    for name, (content, source) in rows.items():
        stored, _job = repo.add_observation_and_enqueue(Observation(scope=SCOPE, content=content, source=source))
        repo.add_memory(Memory(scope=SCOPE, kind="fact", content=content, source_observation_ids=[stored.id],
                               model_id="m", prompt_version="v", confidence=1.0))
        ids[name] = stored.id
    repo.close()
    return ids


def _digest(folder: Path) -> str:
    return hashlib.sha256((folder / "severian.db").read_bytes()).hexdigest()


def _run(*args: str) -> tuple[int, dict]:
    result = CliRunner().invoke(cli, ["label-origins", *args])
    body = json.loads(result.output.strip().splitlines()[-1]) if result.exit_code == 0 else {}
    return result.exit_code, body


def test_dry_run_counts_and_writes_nothing(tmp_path: Path) -> None:
    _store(tmp_path / "store")
    (tmp_path / "scratch").mkdir()  # an explicit scratch folder must exist (as for index-turns)
    before = _digest(tmp_path / "store")
    code, body = _run("--storage", str(tmp_path / "store"), "--scratch", str(tmp_path / "scratch"))
    assert code == 0
    assert body["mode"] == "dry-run"
    assert body["observations_to_label"] == {"person": 1, "program": 1, "tool": 1, "unknown": 1}
    assert body["active_memories_by_origin"] == {"person": 1, "program": 1, "tool": 1, "unknown": 1}
    assert _digest(tmp_path / "store") == before
    assert not list((tmp_path / "store").glob("severian.db-*"))  # no -wal/-shm created beside a cold store


def test_apply_labels_once(tmp_path: Path) -> None:
    ids = _store(tmp_path / "store")
    code, body = _run("--storage", str(tmp_path / "store"), "--apply")
    assert code == 0 and body["labelled"] == {"observations": 4, "memories": 4}
    repo = SQLiteRepository(tmp_path / "store" / "severian.db")
    try:
        assert {name: repo.get_observation(SCOPE, i).origin for name, i in ids.items()} == {
            "person": "person", "notice": "program", "delegation": "tool", "import": "unknown"}
    finally:
        repo.close()
    code, again = _run("--storage", str(tmp_path / "store"), "--apply")
    assert code == 0 and again["labelled"] == {"observations": 0, "memories": 0}


def test_a_store_must_be_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("SEVERIAN_STORAGE", "SEVERIAN_DSN"):
        monkeypatch.delenv(name, raising=False)
    result = CliRunner().invoke(cli, ["label-origins"])
    assert result.exit_code == 2


def test_postgresql_store(tmp_path: Path) -> None:
    dsn = os.environ.get("SEVERIAN_PG_DSN", "")
    if not dsn:
        pytest.skip("SEVERIAN_PG_DSN not set")
    import uuid

    from severian.infrastructure.postgresql import PostgreSQLBackend

    tag = uuid.uuid4().hex[:8]
    scope = SCOPE.model_copy(update={"tenant_id": f"t{tag}", "collection_id": f"c{tag}"})
    repo = PostgreSQLBackend(dsn=dsn)
    repo.initialize()
    repo.create_collection(Collection(id=scope.collection_id, tenant_id=scope.tenant_id, name="c"))
    stored, _job = repo.add_observation_and_enqueue(Observation(scope=scope, content="user: hi\nassistant: hello",
                                                                source=HERMES))
    repo.close()
    code, body = _run("--dsn", dsn, "--apply")
    assert code == 0 and body["labelled"]["observations"] >= 1
    repo = PostgreSQLBackend(dsn=dsn)
    try:
        assert repo.get_observation(scope, stored.id).origin == "person"
    finally:
        repo.close()


def test_apply_labels_in_short_batches_each_audited(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P3-R2: one transaction for a whole scope held the live store's write lock for 46.8 s (112,799 rows)."""
    from severian.infrastructure import label_origins as runner

    monkeypatch.setattr(runner, "BATCH_ROWS", 3)
    calls: list[int] = []
    real = SQLiteRepository.label_origins

    def counting(self, scope, *, observations, memories, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(len(observations) + len(memories))
        return real(self, scope, observations=observations, memories=memories, **kwargs)

    monkeypatch.setattr(SQLiteRepository, "label_origins", counting)
    _store(tmp_path / "store")
    code, body = _run("--storage", str(tmp_path / "store"), "--apply")
    assert code == 0 and body["labelled"] == {"observations": 4, "memories": 4}
    assert calls and max(calls) <= 3 and sum(calls) == 8
    repo = SQLiteRepository(tmp_path / "store" / "severian.db")
    try:
        audits = [a for a in repo.list_audit(SCOPE) if a.action == "origin.label"]
    finally:
        repo.close()
    assert len(audits) == len(calls)
    assert sum(a.metadata["observations"] + a.metadata["memories"] for a in audits) == 8


# -- 0.6.10: refine what 0.6.9 could not judge; correct a tool's sessions on evidence --------------------------------

TOOL_SESSION = "20261120_093000_cs"


def _labelled_store(folder: Path) -> dict[str, str]:
    """A store as 0.6.9 left it: every row labelled. An imported Hermes notice and an imported user message (both
    ``unknown`` then), a code-review tool's prompt and a person's turn from an ordinary session (both ``person``)."""
    folder.mkdir(parents=True, exist_ok=True)
    repo = SQLiteRepository(folder / "severian.db")
    repo.initialize()
    repo.create_collection(Collection(id="profile", tenant_id="kensei", name="profile"))
    mnemosyne = {"import": "mnemosyne", "table": "working_memory", "mnemosyne_id": "9"}
    rows = {
        "imported notice": ("[Mnemosyne working 2026-09-13] [USER] [IMPORTANT: Background process proc_1 completed]",
                            mnemosyne, "unknown"),
        "imported words": ("[Mnemosyne working 2026-07-18] [USER] I moved to Leeds.", mnemosyne, "unknown"),
        "tool prompt": ("user: You are reviewing a pull request.\nassistant: No findings.",
                        {**HERMES, "session_id": TOOL_SESSION}, "person"),
        "person": ("user: I like tea.\nassistant: Noted.", HERMES, "person"),
    }
    ids = {}
    for name, (content, source, origin) in rows.items():
        stored, _job = repo.add_observation_and_enqueue(
            Observation(scope=SCOPE, content=content, source=source, origin=origin))
        repo.add_memory(Memory(scope=SCOPE, kind="fact", content=content, source_observation_ids=[stored.id],
                               model_id="m", prompt_version="v", confidence=1.0, origin=origin))
        ids[name] = stored.id
    repo.close()
    return ids


def _origins(folder: Path, ids: dict[str, str]) -> tuple[dict[str, str], dict[str, str], list[str]]:
    repo = SQLiteRepository(folder / "severian.db")
    try:
        observations = {name: repo.get_observation(SCOPE, i).origin for name, i in ids.items()}
        by_source = {m.source_observation_ids[0]: m.origin for m in repo.list_memories(SCOPE)}
        memories = {name: by_source[i] for name, i in ids.items()}
        actions = [a.action for a in repo.list_audit(SCOPE) if a.action.startswith("origin.")]
    finally:
        repo.close()
    return observations, memories, actions


def test_apply_refines_unknown_imported_rows(tmp_path: Path) -> None:
    ids = _labelled_store(tmp_path / "store")
    code, body = _run("--storage", str(tmp_path / "store"), "--apply")
    assert code == 0 and body["labelled"] == {"observations": 2, "memories": 2}
    assert body["corrected"] == {"observations": 0, "memories": 0}
    observations, memories, actions = _origins(tmp_path / "store", ids)
    assert observations == {"imported notice": "program", "imported words": "person",
                            "tool prompt": "person", "person": "person"}  # no evidence given: not corrected
    assert memories == observations
    assert actions == ["origin.label"]
    code, again = _run("--storage", str(tmp_path / "store"), "--apply")
    assert again["labelled"] == {"observations": 0, "memories": 0}


def test_program_sessions_correct_a_tools_turns(tmp_path: Path) -> None:
    ids = _labelled_store(tmp_path / "store")
    sessions = tmp_path / "tool-sessions.txt"
    sessions.write_text(f"# source=tool sessions: tenant, profile, session\nkensei\tdefault\t{TOOL_SESSION}\n\n")
    (tmp_path / "scratch").mkdir()
    before = _digest(tmp_path / "store")
    code, dry = _run("--storage", str(tmp_path / "store"), "--program-sessions", str(sessions),
                     "--scratch", str(tmp_path / "scratch"))
    assert code == 0 and dry["observations_to_correct"] == {"program": 1} and _digest(tmp_path / "store") == before
    code, body = _run("--storage", str(tmp_path / "store"), "--program-sessions", str(sessions), "--apply")
    assert code == 0 and body["corrected"] == {"observations": 1, "memories": 1}
    observations, memories, actions = _origins(tmp_path / "store", ids)
    assert observations["tool prompt"] == "program" and memories["tool prompt"] == "program"
    assert observations["person"] == "person" and memories["person"] == "person"
    assert sorted(set(actions)) == ["origin.correct", "origin.label"]
    code, again = _run("--storage", str(tmp_path / "store"), "--program-sessions", str(sessions), "--apply")
    assert again["corrected"] == {"observations": 0, "memories": 0}


def _person_turn(
    repo: SQLiteRepository, scope: Scope, session: str, *, platform: str = "discord", said: str = "I live in Leeds."
) -> tuple[str, str]:
    """A ``person`` turn (as 0.6.9 labels it) and the fact drawn from it; returns (observation id, memory id)."""
    stored, _job = repo.add_observation_and_enqueue(Observation(
        scope=scope, content=f"user: {said}\nassistant: Noted.", origin="person",
        source={**HERMES, "platform": platform, "session_id": session}))
    memory = Memory(scope=scope, kind="fact", content=said, source_observation_ids=[stored.id],
                    model_id="m", prompt_version="v", confidence=1.0, origin="person")
    repo.add_memory(memory)
    return stored.id, memory.id


def _bare_store(folder: Path) -> SQLiteRepository:
    folder.mkdir(parents=True, exist_ok=True)
    repo = SQLiteRepository(folder / "severian.db")
    repo.initialize()
    repo.create_collection(Collection(id="profile", tenant_id="kensei", name="profile"))
    return repo


def test_a_person_row_is_corrected_only_on_tool_session_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audit F03: a ``person`` row is never relabelled by the general rules alone (here: a platform the facts
    worker skips), only because its own session is named as a tool's, in its own profile."""
    monkeypatch.setenv("SEVERIAN_FACTS_SKIP_PLATFORMS", "api_server")
    repo = _bare_store(tmp_path / "store")
    observation, memory = _person_turn(repo, SCOPE, "20261201_080000_hu", platform="api_server")
    repo.close()
    unrelated = tmp_path / "tool-sessions.txt"
    unrelated.write_text(f"kensei\tdefault\t{TOOL_SESSION}\n")
    for extra in ((), ("--program-sessions", str(unrelated))):
        code, body = _run("--storage", str(tmp_path / "store"), "--apply", *extra)
        assert code == 0 and body["corrected"] == {"observations": 0, "memories": 0}, body
    repo = SQLiteRepository(tmp_path / "store" / "severian.db")
    try:
        assert (repo.get_observation(SCOPE, observation).origin, repo.get_memory(SCOPE, memory).origin) == (
            "person", "person")
    finally:
        repo.close()


def test_program_sessions_are_scoped_to_their_tenant_too(tmp_path: Path) -> None:
    """Audit N01: the same profile and session id in another tenant is a different session."""
    other = SCOPE.model_copy(update={"tenant_id": "guest", "collection_id": "guest-profile"})
    repo = _bare_store(tmp_path / "store")
    repo.create_collection(Collection(id="guest-profile", tenant_id="guest", name="guest-profile"))
    tool_turn, _ = _person_turn(repo, SCOPE, TOOL_SESSION)
    namesake, namesake_fact = _person_turn(repo, other, TOOL_SESSION)
    repo.close()
    sessions = tmp_path / "tool-sessions.txt"
    sessions.write_text(f"kensei\tdefault\t{TOOL_SESSION}\n")
    code, body = _run("--storage", str(tmp_path / "store"), "--program-sessions", str(sessions), "--apply")
    assert code == 0 and body["corrected"] == {"observations": 1, "memories": 1}, body
    repo = SQLiteRepository(tmp_path / "store" / "severian.db")
    try:
        assert repo.get_observation(SCOPE, tool_turn).origin == "program"
        assert (repo.get_observation(other, namesake).origin, repo.get_memory(other, namesake_fact).origin) == (
            "person", "person")
    finally:
        repo.close()


def test_program_sessions_are_scoped_to_their_profile(tmp_path: Path) -> None:
    """Audit F03: the same session id in another profile is a different session; only the one named is corrected."""
    other = SCOPE.model_copy(update={"profile_id": "octacon", "agent_id": "octacon"})
    repo = _bare_store(tmp_path / "store")
    tool_turn, _ = _person_turn(repo, SCOPE, TOOL_SESSION)
    namesake, _ = _person_turn(repo, other, TOOL_SESSION)
    repo.close()
    sessions = tmp_path / "tool-sessions.txt"
    sessions.write_text(f"kensei\tdefault\t{TOOL_SESSION}\n")
    code, body = _run("--storage", str(tmp_path / "store"), "--program-sessions", str(sessions), "--apply")
    assert code == 0 and body["corrected"] == {"observations": 1, "memories": 1}
    repo = SQLiteRepository(tmp_path / "store" / "severian.db")
    try:
        assert repo.get_observation(SCOPE, tool_turn).origin == "program"
        assert repo.get_observation(other, namesake).origin == "person"
    finally:
        repo.close()


def test_a_revised_memory_is_never_corrected_from_its_source(tmp_path: Path) -> None:
    """Audit N02: a memory someone revised by hand holds their words now, not the tool's: following the source turn
    must not hide it. The turn itself is still corrected; an unrevised fact from the same turn still follows it."""
    repo = _bare_store(tmp_path / "store")
    turn, fact = _person_turn(repo, SCOPE, TOOL_SESSION)
    sibling = Memory(scope=SCOPE, kind="fact", content="The tool asked for JSON.", source_observation_ids=[turn],
                     model_id="m", prompt_version="v", confidence=1.0, origin="person")
    repo.add_memory(sibling)
    edited = repo.revise_memory(SCOPE, fact, content="I never asked for that.", model_id="manual",
                                prompt_version="edit")
    assert edited.revision_of_id == fact and edited.origin == "person"
    repo.close()
    sessions = tmp_path / "tool-sessions.txt"
    sessions.write_text(f"kensei\tdefault\t{TOOL_SESSION}\n")
    code, body = _run("--storage", str(tmp_path / "store"), "--program-sessions", str(sessions), "--apply")
    assert code == 0 and body["corrected"] == {"observations": 1, "memories": 1}, body
    repo = SQLiteRepository(tmp_path / "store" / "severian.db")
    try:
        assert repo.get_observation(SCOPE, turn).origin == "program"
        assert repo.get_memory(SCOPE, sibling.id).origin == "program"
        assert repo.get_memory(SCOPE, edited.id).origin == "person"
    finally:
        repo.close()


def test_a_run_lists_only_its_own_audits_with_another_writer_in_between(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audit N04: a run's audit ids are the ids it gave its own writes, never the difference between two listings, so
    another writer's correction landing in between is not taken for (and later reverted as) this run's."""
    from severian.infrastructure import label_origins as lo

    repo = _bare_store(tmp_path / "store")
    _person_turn(repo, SCOPE, TOOL_SESSION)
    stranger, _ = _person_turn(repo, SCOPE, "20261201_080000_hu", said="Someone else wrote this.")
    original = SQLiteRepository.label_origins

    def with_another_writer(self, scope, **kwargs):  # type: ignore[no-untyped-def]
        counts = original(self, scope, **kwargs)
        if kwargs.get("action") == "origin.correct" and not getattr(self, "_other_done", False):
            self._other_done = True
            original(self, scope, observations={stranger: "program"}, memories={}, replace=("person",),
                     action="origin.correct", audit_id="the-other-writer")
        return counts

    monkeypatch.setattr(SQLiteRepository, "label_origins", with_another_writer)
    result = lo._walk(repo, apply=True, program_sessions=frozenset({("kensei", "default", TOOL_SESSION)}))
    repo.close()
    assert "the-other-writer" not in result["audits"] and len(result["audits"]) == 1, result["audits"]


def test_a_run_stopped_after_its_write_is_still_undone_from_its_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audit N05: --record writes each transaction's audit id to the file (flushed) BEFORE the transaction, so a run
    killed right after a correction commits still names it; --revert-record reverts the corrections it names (labels
    stay), counts ids whose transaction never landed as absent, and refuses a malformed file."""
    from severian.infrastructure import label_origins as lo

    ids = _labelled_store(tmp_path / "store")
    sessions = tmp_path / "tool-sessions.txt"
    sessions.write_text(f"kensei\tdefault\t{TOOL_SESSION}\n")
    record = tmp_path / "go-audits.txt"
    original = SQLiteRepository.label_origins

    def dies_after_the_correction(self, scope, **kwargs):  # type: ignore[no-untyped-def]
        counts = original(self, scope, **kwargs)
        if kwargs.get("action") == "origin.correct":
            raise KeyboardInterrupt  # the process is killed after the commit, before anything else is written
        return counts

    monkeypatch.setattr(SQLiteRepository, "label_origins", dies_after_the_correction)
    with pytest.raises(KeyboardInterrupt):
        lo.run("sqlite", str(tmp_path / "store"), mode="apply", record=record,
               program_sessions=lo.read_program_sessions(sessions))
    monkeypatch.setattr(SQLiteRepository, "label_origins", original)
    assert _origins(tmp_path / "store", ids)[0]["tool prompt"] == "program"
    recorded = record.read_text().split()
    assert len(recorded) == 2  # the label batch and the correction batch, each named before it ran
    record.write_text(record.read_text() + "00000000-0000-4000-8000-000000000000\n")  # named, never committed
    (tmp_path / "scratch").mkdir()
    code, dry = _run("--storage", str(tmp_path / "store"), "--revert-record", str(record),
                     "--scratch", str(tmp_path / "scratch"))
    assert code == 0 and dry["to_revert"] == {"observations": 1, "memories": 1} and dry["absent"] == 1, dry
    code, done = _run("--storage", str(tmp_path / "store"), "--revert-record", str(record), "--apply")
    assert code == 0 and done["reverted"] == {"observations": 1, "memories": 1}, done
    assert done["labels_kept"] == 1 and done["absent"] == 1
    observations, memories, _actions = _origins(tmp_path / "store", ids)
    assert observations["tool prompt"] == "person" and memories["tool prompt"] == "person"
    assert observations["imported notice"] == "program"  # a label (a row never judged before) stays
    record.write_text("not-an-audit-id\n")
    assert _run("--storage", str(tmp_path / "store"), "--revert-record", str(record))[0] == 2


def test_the_dry_run_counts_the_memories_it_would_change(tmp_path: Path) -> None:
    """Audit round 2: an operator sees how many memories would be relabelled, not only how many turns."""
    _labelled_store(tmp_path / "store")
    sessions = tmp_path / "tool-sessions.txt"
    sessions.write_text(f"kensei\tdefault\t{TOOL_SESSION}\n")
    (tmp_path / "scratch").mkdir()
    code, dry = _run("--storage", str(tmp_path / "store"), "--program-sessions", str(sessions),
                     "--scratch", str(tmp_path / "scratch"))
    assert code == 0 and dry["memories_to_correct"] == {"program": 1} and dry["memories_to_label"] == {
        "person": 1, "program": 1}, dry


def test_an_interrupted_correction_finishes_on_the_next_run(tmp_path: Path) -> None:
    """Audit F01: a run stopped after the observation batch left the turn ``program`` and its fact ``person``; the
    next run must still correct the fact, from the turn's label as it is now."""
    from severian.infrastructure.label_origins import plan_scope

    repo = _bare_store(tmp_path / "store")
    observation, memory = _person_turn(repo, SCOPE, TOOL_SESSION)
    plan = plan_scope(repo, SCOPE, frozenset({("kensei", "default", TOOL_SESSION)}))
    assert plan.correct_observations == {observation: "program"} and plan.correct_memories == {memory: "program"}
    repo.label_origins(SCOPE, observations=plan.correct_observations, memories={}, replace=("person",),
                       action="origin.correct")  # the run stops here
    repo.close()
    sessions = tmp_path / "tool-sessions.txt"
    sessions.write_text(f"kensei\tdefault\t{TOOL_SESSION}\n")
    code, body = _run("--storage", str(tmp_path / "store"), "--program-sessions", str(sessions), "--apply")
    assert code == 0 and body["corrected"] == {"observations": 0, "memories": 1}, body
    repo = SQLiteRepository(tmp_path / "store" / "severian.db")
    try:
        assert repo.get_memory(SCOPE, memory).origin == "program"
    finally:
        repo.close()
    code, again = _run("--storage", str(tmp_path / "store"), "--program-sessions", str(sessions), "--apply")
    assert again["corrected"] == {"observations": 0, "memories": 0}


def test_the_assistants_lines_in_a_tools_session_become_a_programs(tmp_path: Path) -> None:
    """Audit F02: in a program's run the assistant's reply is part of that run (``unit_origin``), so a corrected
    tool turn's assistant message unit leaves search too; a person's session keeps its assistant unit."""
    from severian.application.message_units import MESSAGE_UNIT_KIND

    repo = _bare_store(tmp_path / "store")
    units = {}
    for name, session in (("tool", TOOL_SESSION), ("person", "20261201_080000_hu")):
        observation, _ = _person_turn(repo, SCOPE, session, said=f"I wrote the {name} turn.")
        unit = Memory(scope=SCOPE, kind=MESSAGE_UNIT_KIND, content=f"assistant message 2: Noted for the {name} turn.",
                      origin="assistant", source_observation_ids=[observation], model_id="m", prompt_version="v",
                      confidence=1.0)
        repo.add_memory(unit)
        units[name] = unit.id
    repo.close()
    sessions = tmp_path / "tool-sessions.txt"
    sessions.write_text(f"kensei\tdefault\t{TOOL_SESSION}\n")
    code, body = _run("--storage", str(tmp_path / "store"), "--program-sessions", str(sessions), "--apply")
    assert code == 0 and body["corrected"] == {"observations": 1, "memories": 2}, body
    repo = SQLiteRepository(tmp_path / "store" / "severian.db")
    try:
        assert repo.get_memory(SCOPE, units["tool"]).origin == "program"
        assert repo.get_memory(SCOPE, units["person"]).origin == "assistant"
    finally:
        repo.close()


def test_a_correction_can_be_reverted_from_its_audit_row(tmp_path: Path) -> None:
    """Audit F04: each correction's audit row says why (the tool session), and ``--revert AUDIT_ID`` puts back exactly
    the rows it changed: a dry run first, then ``--apply``; a second revert changes nothing; an unknown id refuses."""
    ids = _labelled_store(tmp_path / "store")
    sessions = tmp_path / "tool-sessions.txt"
    sessions.write_text(f"kensei\tdefault\t{TOOL_SESSION}\n")
    code, body = _run("--storage", str(tmp_path / "store"), "--program-sessions", str(sessions), "--apply")
    assert code == 0 and body["corrected"] == {"observations": 1, "memories": 1}
    repo = SQLiteRepository(tmp_path / "store" / "severian.db")
    try:
        (audit,) = [a for a in repo.list_audit(SCOPE) if a.action == "origin.correct"]
    finally:
        repo.close()
    reasons = {c["type"]: c["reason"] for c in audit.metadata["changes"]}
    assert reasons == {"observation": f"tool session default/{TOOL_SESSION}", "memory": "its sources are a program's"}
    assert body["audits"] == sorted(body["audits"]) and audit.id in body["audits"]
    before = _digest(tmp_path / "store")
    (tmp_path / "scratch").mkdir()
    code, dry = _run("--storage", str(tmp_path / "store"), "--revert", audit.id, "--scratch", str(tmp_path / "scratch"))
    assert code == 0 and dry["mode"] == "dry-run" and dry["to_revert"] == {"observations": 1, "memories": 1}
    assert _digest(tmp_path / "store") == before
    code, done = _run("--storage", str(tmp_path / "store"), "--revert", audit.id, "--apply")
    assert code == 0 and done["reverted"] == {"observations": 1, "memories": 1} and done["skipped"] == 0
    observations, memories, actions = _origins(tmp_path / "store", ids)
    assert observations["tool prompt"] == "person" and memories["tool prompt"] == "person"
    assert actions[-1] == "origin.revert"
    code, again = _run("--storage", str(tmp_path / "store"), "--revert", audit.id, "--apply")
    assert code == 0 and again["reverted"] == {"observations": 0, "memories": 0} and again["skipped"] == 2
    assert _run("--storage", str(tmp_path / "store"), "--revert", "no-such-audit")[0] == 2
    assert _run("--storage", str(tmp_path / "store"), "--revert", audit.id, "--program-sessions", str(sessions))[0] == 2


@pytest.mark.parametrize(
    "body",
    [
        f"{TOOL_SESSION}\n",  # no tenant, no profile
        f"default\t{TOOL_SESSION}\n",  # no tenant
        f"kensei\tdefault\t{TOOL_SESSION}\textra\n",  # a fourth field
        "kensei\tdefault\ttool\rnormal\n",  # a control character inside an id
        "kensei\tdefault\tsession with spaces\n",
        "kensei\tde fault\tabc\n",
    ],
)
def test_a_malformed_program_sessions_file_is_refused(tmp_path: Path, body: str) -> None:
    """Audits F03/N01: a line that is not exactly ``tenant<TAB>profile<TAB>session`` of plain id characters refuses
    the whole file, so a newline or stray character inside an id can never name some other session."""
    _labelled_store(tmp_path / "store")
    before = _digest(tmp_path / "store")
    sessions = tmp_path / "tool-sessions.txt"
    sessions.write_bytes(body.encode())
    result = CliRunner().invoke(cli, ["label-origins", "--storage", str(tmp_path / "store"),
                                      "--program-sessions", str(sessions), "--apply"])
    assert result.exit_code == 2 and "refusing" in result.output
    assert _digest(tmp_path / "store") == before


def test_program_sessions_file_must_exist(tmp_path: Path) -> None:
    _labelled_store(tmp_path / "store")
    result = CliRunner().invoke(cli, ["label-origins", "--storage", str(tmp_path / "store"),
                                      "--program-sessions", str(tmp_path / "missing.txt")])
    assert result.exit_code == 2
