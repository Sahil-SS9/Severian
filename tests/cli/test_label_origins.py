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

    def counting(self, scope, *, observations, memories):  # type: ignore[no-untyped-def]
        calls.append(len(observations) + len(memories))
        return real(self, scope, observations=observations, memories=memories)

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
