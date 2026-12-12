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
    sessions.write_text(f"# sessions Hermes recorded with source=tool\n{TOOL_SESSION}\n\n")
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


def test_program_sessions_file_must_exist(tmp_path: Path) -> None:
    _labelled_store(tmp_path / "store")
    result = CliRunner().invoke(cli, ["label-origins", "--storage", str(tmp_path / "store"),
                                      "--program-sessions", str(tmp_path / "missing.txt")])
    assert result.exit_code == 2
