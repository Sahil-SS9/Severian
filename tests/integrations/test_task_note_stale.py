"""SEVERIAN_TASK_NOTE_STALE_DAYS: stale task notes leave ``list`` pages and stay readable.

With the switch unset, ``list`` is exactly what it was (R-12 pages). When set to N days, a current note not set
again for N days is left out of ``list`` pages on every surface (the Hermes tool and the MCP server), and the page
says how many were left out and how to see them (``include_stale: true``). ``get`` still returns a hidden note with
its history and setting the task again brings it back. Nothing is deleted, replaced or rewritten: a read-time
filter on the note's own time.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from severian.application.note_listing import note_listing, stale_days
from severian.composition import ServiceBundle, build_bundle
from severian.domain.models import Scope, TaskNote
from severian.integrations.hermes import SeverianMemoryProvider
from severian.mcp.server import SeverianMCPServer

SCOPE_ARGS = {"tenant_id": "kensei", "profile_id": "octacon", "collection_id": "profile",
              "agent_id": "octacon", "session_id": "shared"}
SCOPE = Scope(**SCOPE_ARGS)
NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)


def notes_at(ages: list[timedelta], *, now: datetime = NOW) -> list[TaskNote]:
    """One note per age (note n set ``ages[n]`` before ``now``), named task-000, task-001, ..."""
    return [
        TaskNote(scope=SCOPE, task=f"task-{index:03d}", state=f"state {index}", created_at=now - age)
        for index, age in enumerate(ages)
    ]


def page(notes: list[TaskNote], *, days: int | None = 7, include_stale: bool = False,
         now: datetime = NOW, cursor: str | None = None) -> dict[str, Any]:
    return note_listing(notes, cursor=cursor, stale_days=days, include_stale=include_stale, now=now)


# -- the listing, in memory -----------------------------------------------------------------------


def test_unset_is_off_and_the_page_is_exactly_todays() -> None:
    notes = notes_at([timedelta(days=400), timedelta(days=1)])
    assert page(notes, days=None) == note_listing(notes)
    assert "stale_hidden" not in page(notes, days=None) and "stale_note" not in page(notes, days=None)


def test_exactly_n_days_is_stale_and_one_second_younger_is_kept() -> None:
    notes = notes_at([timedelta(days=7), timedelta(days=7) - timedelta(seconds=1), timedelta(days=8)])
    result = page(notes)
    assert [entry["task"] for entry in result["tasks"]] == ["task-001"]  # exactly 7 days is left out
    assert result["total"] == 1 and result["stale_hidden"] == 2


def test_the_page_says_how_many_were_left_out_and_how_to_see_them() -> None:
    notes = notes_at([timedelta(days=30), timedelta(days=40), timedelta(days=1)])
    result = page(notes)
    assert result["stale_hidden"] == 2
    assert "2" in result["stale_note"] and "include_stale" in result["stale_note"]
    assert "not set again for 7 day" in result["stale_note"]


def test_include_stale_shows_everything_with_the_off_shape() -> None:
    notes = notes_at([timedelta(days=30), timedelta(days=40), timedelta(days=1)])
    everything = page(notes, include_stale=True)
    assert everything == note_listing(notes)
    assert "stale_hidden" not in everything and "stale_note" not in everything


def test_a_page_with_nothing_stale_is_the_off_shape() -> None:
    notes = notes_at([timedelta(days=1), timedelta(0)])
    assert page(notes) == note_listing(notes)


def test_a_cursor_walks_only_the_visible_notes_and_the_count_survives_paging() -> None:
    fresh = [timedelta(minutes=n) for n in range(60)]
    stale = [timedelta(days=30 + n) for n in range(25)]
    ages = [age for pair in zip(stale, fresh[:25], strict=True) for age in pair] + fresh[25:]
    notes = notes_at(ages)
    seen: list[str] = []
    cursor: str | None = None
    pages = 0
    while True:
        result = page(notes, cursor=cursor)
        pages += 1
        seen.extend(entry["task"] for entry in result["tasks"])
        assert result["stale_hidden"] == 25 and "include_stale" in result["stale_note"]
        cursor = result["next_cursor"]
        if cursor is None:
            break
        assert pages < 10, "the cursor never ends"
    assert len(seen) == 60 and len(set(seen)) == 60
    assert not set(seen) & {note.task for note in notes if note.created_at <= NOW - timedelta(days=7)}


# -- the invalid value ----------------------------------------------------------------------------


@pytest.mark.parametrize("raw", ["0", "-5", "abc", "1.5"])
def test_an_invalid_value_is_off_with_one_warning(raw: str, monkeypatch: pytest.MonkeyPatch,
                                                  caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setenv("SEVERIAN_TASK_NOTE_STALE_DAYS", raw)
    with caplog.at_level(logging.WARNING, logger="severian.application.note_listing"):
        assert stale_days() is None
        assert stale_days() is None  # the warning is not repeated
    warnings = [r for r in caplog.records if "SEVERIAN_TASK_NOTE_STALE_DAYS" in r.getMessage()]
    assert len(warnings) == 1


def test_unset_and_a_valid_value_warn_nothing(monkeypatch: pytest.MonkeyPatch,
                                              caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.delenv("SEVERIAN_TASK_NOTE_STALE_DAYS", raising=False)
    with caplog.at_level(logging.WARNING, logger="severian.application.note_listing"):
        assert stale_days() is None
        monkeypatch.setenv("SEVERIAN_TASK_NOTE_STALE_DAYS", "30")
        assert stale_days() == 30
        assert stale_days({"SEVERIAN_TASK_NOTE_STALE_DAYS": "14"}) == 14
    assert not [r for r in caplog.records if "SEVERIAN_TASK_NOTE_STALE_DAYS" in r.getMessage()]


# -- the store, both backends ---------------------------------------------------------------------


@pytest.fixture
def bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    for name in [n for n in os.environ if n.startswith("SEVERIAN_")]:
        monkeypatch.delenv(name, raising=False)
    built = build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")
    yield built
    built.close()


def _store_bundle(backend: str, tmp_path: Path) -> ServiceBundle:
    if backend == "postgres":
        dsn = os.environ.get("SEVERIAN_PG_DSN", "")
        if not dsn:
            pytest.skip("SEVERIAN_PG_DSN not set")
        return build_bundle(backend="postgresql", dsn=dsn)
    return build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")


def _fresh_scope() -> Scope:
    return Scope(**{**SCOPE_ARGS, "tenant_id": f"t-stale-{uuid4().hex[:8]}"})


def _set_created_at(built: ServiceBundle, scope: Scope, task: str, stamp: datetime) -> None:
    """Pin a current note's time (the store stamps notes with the clock)."""
    from sqlalchemy import update

    repository = built.service._repository  # noqa: SLF001 - the test seeds exact timestamps
    table = repository._records  # noqa: SLF001
    with repository.engine.begin() as connection:
        row = repository._current_note_row(connection, scope, task)  # noqa: SLF001
        payload = dict(row.payload)
        payload["created_at"] = stamp.isoformat()
        connection.execute(update(table).where(table.c.id == row.id).values(payload=payload))


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_the_store_page_hides_stale_notes_get_reads_them_and_setting_again_brings_them_back(
    backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _store_bundle(backend, tmp_path)
    try:
        scope = _fresh_scope()
        moment = datetime.now(UTC)
        built.service.set_task_note(scope, "old", "old state")
        built.service.set_task_note(scope, "fresh", "fresh state")
        _set_created_at(built, scope, "old", moment - timedelta(days=31))
        _set_created_at(built, scope, "fresh", moment - timedelta(days=29, hours=23))
        monkeypatch.setenv("SEVERIAN_TASK_NOTE_STALE_DAYS", "30")
        result = built.service.task_note_page(scope, now=moment)
        assert [entry["task"] for entry in result["tasks"]] == ["fresh"]
        assert result["stale_hidden"] == 1 and "include_stale" in result["stale_note"]
        everything = built.service.task_note_page(scope, include_stale=True, now=moment)
        assert [entry["task"] for entry in everything["tasks"]] == ["fresh", "old"]
        # get still returns the hidden note, with its history
        current, history = built.service.get_task_note(scope, "old")
        assert current is not None and current.state == "old state" and history == []
        # nothing is deleted or rewritten by listing
        assert {note.task for note in built.service.list_task_notes(scope)} == {"old", "fresh"}
        assert built.service.get_task_note(scope, "old")[0].state == "old state"
        # setting the task again brings it back, with the old version as history
        built.service.set_task_note(scope, "old", "old state again")
        back = built.service.task_note_page(scope, now=datetime.now(UTC))
        assert {"fresh", "old"} <= {entry["task"] for entry in back["tasks"]}
        current, history = built.service.get_task_note(scope, "old")
        assert current is not None and current.state == "old state again"
        assert [note.state for note in history] == ["old state"]
    finally:
        built.close()


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_the_store_page_matches_the_in_memory_page_with_the_stale_filter(
    backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _store_bundle(backend, tmp_path)
    try:
        scope = _fresh_scope()
        moment = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
        for n in range(70):
            stamp = moment - timedelta(hours=n * 13)
            built.service.set_task_note(scope, f"t-{n:03d}", f"state {n}")
            _set_created_at(built, scope, f"t-{n:03d}", stamp)
        monkeypatch.setenv("SEVERIAN_TASK_NOTE_STALE_DAYS", "14")
        notes = built.service.list_task_notes(scope)
        cursor_mem: str | None = None
        cursor_store: str | None = None
        for _ in range(10):
            in_memory = note_listing(notes, cursor=cursor_mem, stale_days=14, now=moment)
            from_store = built.service.task_note_page(scope, cursor=cursor_store, now=moment)
            assert from_store == in_memory
            cursor_mem, cursor_store = in_memory["next_cursor"], from_store["next_cursor"]
            if cursor_mem is None:
                break
        assert cursor_mem is None and cursor_store is None
    finally:
        built.close()


def test_an_invalid_value_makes_the_service_page_identical_to_off(
    bundle: ServiceBundle, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    scope = _fresh_scope()
    for task in ("old", "fresh"):
        bundle.service.set_task_note(scope, task, f"state {task}")
    _set_created_at(bundle, scope, "old", datetime.now(UTC) - timedelta(days=90))
    before = bundle.service.task_note_page(scope)
    monkeypatch.setenv("SEVERIAN_TASK_NOTE_STALE_DAYS", "zero")
    with caplog.at_level(logging.WARNING, logger="severian.application.note_listing"):
        after = bundle.service.task_note_page(scope)
    assert after == before
    assert len([r for r in caplog.records if "SEVERIAN_TASK_NOTE_STALE_DAYS" in r.getMessage()]) == 1


# -- the Hermes tool ------------------------------------------------------------------------------


def provider(built: ServiceBundle, context: str = "primary") -> SeverianMemoryProvider:
    instance = SeverianMemoryProvider(service=built.service, gateway=built.gateway)
    instance.initialize("chat-1", platform="discord", hermes_home="/hermes/profiles/octacon",
                        agent_context=context, agent_identity="octacon", agent_workspace="hermes")
    return instance


def tp(instance: SeverianMemoryProvider, **args: Any) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(instance.handle_tool_call("severian_task_progress", {**SCOPE_ARGS, **args}))
    return result


def test_the_hermes_tool_hides_stale_notes_and_offers_include_stale(
    bundle: ServiceBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance = provider(bundle)
    tp(instance, action="set", task="old", state="old state")
    tp(instance, action="set", task="fresh", state="fresh state")
    _set_created_at(bundle, SCOPE, "old", datetime.now(UTC) - timedelta(days=40))
    monkeypatch.setenv("SEVERIAN_TASK_NOTE_STALE_DAYS", "30")
    listed = tp(instance, action="list")
    assert [entry["task"] for entry in listed["tasks"]] == ["fresh"]
    assert listed["stale_hidden"] == 1 and "include_stale" in listed["stale_note"]
    everything = tp(instance, action="list", include_stale=True)
    assert {"fresh", "old"} <= {entry["task"] for entry in everything["tasks"]}
    assert "stale_hidden" not in everything
    whole = tp(instance, action="get", task="old")
    assert whole["state"] == "old state"
    assert tp(instance, action="get", task="old", include_stale=True) == {"error": "invalid arguments"}
    assert tp(instance, action="list", include_stale="yes") == {"error": "invalid arguments"}
    (schema,) = [s for s in SeverianMemoryProvider().get_tool_schemas() if s["name"] == "severian_task_progress"]
    assert schema["parameters"]["properties"]["include_stale"]["type"] == "boolean"
    assert "include_stale" in schema["description"]


# -- the MCP server -------------------------------------------------------------------------------


class _Mcp:
    def __init__(self, built: ServiceBundle) -> None:
        self.server = SeverianMCPServer(service=built.service, gateway=built.gateway)
        self.server.handle_message(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
        self.server.handle_message(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        self.next_id = 10

    def call(self, **arguments: Any) -> tuple[bool, dict[str, Any]]:
        self.next_id += 1
        response = self.server.handle_message(
            json.dumps({"jsonrpc": "2.0", "id": self.next_id, "method": "tools/call",
                        "params": {"name": "severian_task_progress", "arguments": {**SCOPE_ARGS, **arguments}}})
        )
        assert response is not None
        content = response["result"]["content"][0]["text"]
        return bool(response["result"].get("isError")), json.loads(content)


def test_the_mcp_server_hides_stale_notes_and_offers_include_stale(
    bundle: ServiceBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    mcp = _Mcp(bundle)
    mcp.call(action="set", task="old", state="old state")
    mcp.call(action="set", task="fresh", state="fresh state")
    _set_created_at(bundle, SCOPE, "old", datetime.now(UTC) - timedelta(days=40))
    monkeypatch.setenv("SEVERIAN_TASK_NOTE_STALE_DAYS", "30")
    is_error, listed = mcp.call(action="list")
    assert not is_error and [entry["task"] for entry in listed["tasks"]] == ["fresh"]
    assert listed["stale_hidden"] == 1 and "include_stale" in listed["stale_note"]
    is_error, everything = mcp.call(action="list", include_stale=True)
    assert not is_error and {"fresh", "old"} <= {entry["task"] for entry in everything["tasks"]}
    is_error, whole = mcp.call(action="get", task="old")
    assert not is_error and whole["state"] == "old state"
    is_error, refused = mcp.call(action="get", task="old", include_stale=True)
    assert is_error and refused == {"error": "invalid arguments"}
    tools = mcp.server.handle_message(json.dumps({"jsonrpc": "2.0", "id": 99, "method": "tools/list"}))
    assert tools is not None
    (schema,) = [t for t in tools["result"]["tools"] if t["name"] == "severian_task_progress"]
    assert "include_stale" in schema["inputSchema"]["properties"]
