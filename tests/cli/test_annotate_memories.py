"""``severian annotate-memories`` (0.6.10): give existing memories the reminder triggers and event times that
``SEVERIAN_ANTICIPATION`` and ``SEVERIAN_EVENT_TIME`` derive for new ones. Rules only, no model. Dry run by default."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from severian.cli.app import cli
from severian.domain.models import Collection, Memory, Observation, Scope
from severian.infrastructure.sqlite import SQLiteRepository

SCOPE = Scope(tenant_id="kensei", profile_id="default", collection_id="profile", agent_id="default",
              session_id="shared")
SAID = "2026-05-04T10:00:00+00:00"


@pytest.fixture(autouse=True)
def _text_rule_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """Handoff 2: the text rule is an explicit opt-in now; these tests pin that rule, not the declared field."""
    monkeypatch.setenv("SEVERIAN_REMINDERS_FROM_TEXT", "1")


def _store(folder: Path) -> dict[str, str]:
    folder.mkdir(parents=True, exist_ok=True)
    repo = SQLiteRepository(folder / "severian.db")
    repo.initialize()
    repo.create_collection(Collection(id="profile", tenant_id="kensei", name="profile"))
    rows = {
        "instruction": ("[2026/05/04 (Mon) 10:00] user: Next time I mention the gym, remind me to book the physio "
                        "first.\nassistant: Will do.", "person", "fact"),
        "dated": ("[2026/05/04 (Mon) 10:00] user: I moved to Leeds yesterday.\nassistant: Noted.", "person", "fact"),
        "program": ("[2026/05/04 (Mon) 10:00] user: Next time I mention the gym, remind me to stretch.\n"
                    "assistant: ok", "program", "fact"),
        "unit": ("user: Next time I mention the gym, remind me to book the physio first.", "person", "message_unit"),
        "imported": ("[Mnemosyne working 2026-04-20] [USER] fixed the login bug", "person", "fact"),
    }
    ids = {}
    stamp = "[2026/05/04 (Mon) 10:00] "  # date stamps label the memory; the turn is saved as it was said
    for name, (content, origin, kind) in rows.items():
        seen, _job = repo.add_observation_and_enqueue(Observation(
            scope=SCOPE, content=content.removeprefix(stamp), origin=origin,
            source={"timestamp": SAID, "session_id": "s1", "turn": 1}))
        memory = repo.add_memory(Memory(scope=SCOPE, kind=kind, content=content, source_observation_ids=[seen.id],
                                        model_id="m", prompt_version="v", confidence=0.9, origin=origin))
        ids[name] = memory.id
    repo.close()
    return ids


def _run(*args: str) -> tuple[int, dict]:
    result = CliRunner().invoke(cli, ["annotate-memories", *args])
    body = json.loads(result.output.strip().splitlines()[-1]) if result.exit_code == 0 else {}
    return result.exit_code, body


def _digest(folder: Path) -> str:
    return hashlib.sha256((folder / "severian.db").read_bytes()).hexdigest()


def test_dry_run_counts_and_writes_nothing(tmp_path: Path) -> None:
    _store(tmp_path / "store")
    (tmp_path / "scratch").mkdir()
    before = _digest(tmp_path / "store")
    code, body = _run("--storage", str(tmp_path / "store"), "--triggers", "--event-time",
                      "--scratch", str(tmp_path / "scratch"))
    assert code == 0 and body["mode"] == "dry-run"
    assert body["to_fill"] == {"triggers": 1, "event_times": 1}  # not the program's, not the message unit
    assert _digest(tmp_path / "store") == before


def test_apply_fills_triggers_and_event_times_once(tmp_path: Path) -> None:
    ids = _store(tmp_path / "store")
    code, body = _run("--storage", str(tmp_path / "store"), "--triggers", "--event-time", "--apply")
    assert code == 0 and body["filled"] == {"triggers": 1, "event_times": 1}
    repo = SQLiteRepository(tmp_path / "store" / "severian.db")
    try:
        instruction = repo.get_memory(SCOPE, ids["instruction"])
        assert instruction.trigger is not None and "gym" in instruction.trigger.keywords
        dated = repo.get_memory(SCOPE, ids["dated"])
        assert dated.occurred_at is not None and dated.occurred_at.date().isoformat() == "2026-05-03"  # "yesterday"
        assert repo.get_memory(SCOPE, ids["program"]).trigger is None
        assert repo.get_memory(SCOPE, ids["unit"]).trigger is None
        assert repo.get_memory(SCOPE, ids["imported"]).occurred_at is None  # its label's date is not the event
    finally:
        repo.close()
    code, again = _run("--storage", str(tmp_path / "store"), "--triggers", "--event-time", "--apply")
    assert again["filled"] == {"triggers": 0, "event_times": 0}


def test_only_the_asked_for_annotation_is_filled(tmp_path: Path) -> None:
    ids = _store(tmp_path / "store")
    code, body = _run("--storage", str(tmp_path / "store"), "--triggers", "--apply")
    assert code == 0 and body["filled"] == {"triggers": 1, "event_times": 0}
    repo = SQLiteRepository(tmp_path / "store" / "severian.db")
    try:
        assert repo.get_memory(SCOPE, ids["dated"]).occurred_at is None
    finally:
        repo.close()


def test_nothing_asked_for_is_a_refusal(tmp_path: Path) -> None:
    _store(tmp_path / "store")
    result = CliRunner().invoke(cli, ["annotate-memories", "--storage", str(tmp_path / "store")])
    assert result.exit_code == 2
