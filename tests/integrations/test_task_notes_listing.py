"""R-12: ``severian_task_progress`` ``list`` returns a short page, not every note in full.

On the live store ``list`` returned 272 notes with their whole text (about 350 KB), which no model can read in one tool
result. Now ``list`` returns each note's name, update time and the first 200 characters, newest first, 50 per page (and
never more than a fixed character budget per page), with a cursor for the next page. The full text comes only from
``get``. The same behaviour holds in the Hermes provider and in the MCP server. No note is changed or cleared.
"""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from severian.application.note_listing import (
    LIST_PAGE_CHAR_BUDGET,
    LIST_PAGE_SIZE,
    LIST_PREVIEW_CHARS,
    InvalidCursorError,
    note_listing,
)
from severian.composition import ServiceBundle, build_bundle
from severian.domain.models import Scope, TaskNote
from severian.integrations.hermes import SeverianMemoryProvider
from severian.mcp.server import SeverianMCPServer

SCOPE_ARGS = {"tenant_id": "kensei", "profile_id": "octacon", "collection_id": "profile",
              "agent_id": "octacon", "session_id": "shared"}
SCOPE = Scope(**SCOPE_ARGS)
START = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


def make_notes(count: int, *, state_chars: int = 20000, name: str = "task") -> list[TaskNote]:
    """``count`` notes, note n set n minutes after the first."""
    return [
        TaskNote(scope=SCOPE, task=f"{name}-{n:03d}", state=("x" * (state_chars - 1)) + str(n % 10),
                 created_at=START + timedelta(minutes=n))
        for n in range(count)
    ]


# -- the page --------------------------------------------------------------------------------


def test_the_limits_are_the_documented_ones() -> None:
    assert (LIST_PAGE_SIZE, LIST_PREVIEW_CHARS) == (50, 200)
    assert LIST_PAGE_CHAR_BUDGET < 20000


def test_three_hundred_long_notes_list_in_under_twenty_thousand_characters() -> None:
    page = note_listing(make_notes(300))
    assert len(json.dumps(page)) < 20000
    assert len(page["tasks"]) == LIST_PAGE_SIZE and page["total"] == 300 and page["next_cursor"]


def test_each_entry_carries_the_name_the_time_and_the_first_200_characters_only() -> None:
    [entry] = note_listing(make_notes(1))["tasks"]
    assert set(entry) == {"task", "updated_at", "preview", "truncated"}
    assert entry["task"] == "task-000" and entry["preview"] == "x" * 200 and entry["truncated"] is True
    assert entry["updated_at"] == START.isoformat()


def test_a_short_note_is_whole_and_not_marked_truncated() -> None:
    notes = [TaskNote(scope=SCOPE, task="short", state="batch 3 merged", created_at=START)]
    [entry] = note_listing(notes)["tasks"]
    assert entry["preview"] == "batch 3 merged" and entry["truncated"] is False


def test_a_note_of_exactly_200_characters_is_not_truncated() -> None:
    notes = [TaskNote(scope=SCOPE, task="edge", state="y" * 200, created_at=START)]
    assert note_listing(notes)["tasks"][0]["truncated"] is False
    notes = [TaskNote(scope=SCOPE, task="edge", state="y" * 201, created_at=START)]
    assert note_listing(notes)["tasks"][0]["truncated"] is True


def test_newest_first_with_the_name_breaking_a_tie() -> None:
    same = START
    notes = [
        TaskNote(scope=SCOPE, task="b", state="1", created_at=same),
        TaskNote(scope=SCOPE, task="a", state="2", created_at=same),
        TaskNote(scope=SCOPE, task="z", state="3", created_at=same + timedelta(seconds=1)),
    ]
    assert [e["task"] for e in note_listing(notes)["tasks"]] == ["z", "a", "b"]


def test_no_notes_is_an_empty_page_without_a_cursor() -> None:
    assert note_listing([]) == {"tasks": [], "next_cursor": None, "total": 0}


def walk(notes: list[TaskNote]) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    cursor: str | None = None
    while True:
        page = note_listing(notes, cursor=cursor)
        pages.append(page)
        cursor = page["next_cursor"]
        if cursor is None:
            return pages
        assert len(pages) < 100, "the cursor never ends"


def test_following_the_cursor_visits_every_note_once_newest_first() -> None:
    notes = make_notes(300)
    pages = walk(notes)
    names = [e["task"] for page in pages for e in page["tasks"]]
    assert names == [n.task for n in sorted(notes, key=lambda n: n.created_at, reverse=True)]
    assert all(len(json.dumps(page)) < 20000 for page in pages)
    assert all(page["tasks"] for page in pages), "an empty page was handed out"
    assert pages[-1]["next_cursor"] is None
    sizes = [len(page["tasks"]) for page in pages]
    assert sizes == [LIST_PAGE_SIZE] * 6  # 300 notes: six full pages, no seventh


def test_the_character_budget_holds_even_with_names_at_the_200_character_limit() -> None:
    long_name = "n" * 190
    notes = [
        TaskNote(scope=SCOPE, task=f"{long_name}{n:03d}", state="s" * 5000, created_at=START + timedelta(minutes=n))
        for n in range(120)
    ]
    pages = walk(notes)
    assert all(len(json.dumps(page)) < 20000 for page in pages)
    assert sum(len(page["tasks"]) for page in pages) == 120
    assert any(len(page["tasks"]) < LIST_PAGE_SIZE for page in pages[:-1])  # the budget, not the count, ended a page


def test_a_note_set_while_paging_does_not_make_the_next_page_repeat_or_skip() -> None:
    notes = make_notes(120)
    first = note_listing(notes)
    newer = TaskNote(scope=SCOPE, task="brand-new", state="n", created_at=START + timedelta(days=1))
    second = note_listing([*notes, newer], cursor=first["next_cursor"])
    seen = [e["task"] for e in first["tasks"]] + [e["task"] for e in second["tasks"]]
    assert len(seen) == len(set(seen)) and "brand-new" not in [e["task"] for e in second["tasks"]]
    assert seen[:100] == [n.task for n in sorted(notes, key=lambda n: n.created_at, reverse=True)][:100]


def _cursor_of(value: object) -> str:
    return base64.urlsafe_b64encode(json.dumps(value).encode("utf-8")).decode("ascii").rstrip("=")


@pytest.mark.parametrize(
    "cursor",
    [
        "",
        "not-a-cursor",
        "e30=",
        "WzEsIDJd",
        "bm90IGpzb24=",
        "x" * 500,
        _cursor_of([1.0, "task", "extra"]),  # a list of three
        _cursor_of([1.0]),  # a list of one
        _cursor_of({"a": 1}),  # not a list
        _cursor_of([True, "task"]),  # a flag where a time belongs
        _cursor_of(["1.0", "task"]),  # text where a time belongs
        _cursor_of([1.0, ""]),  # an empty name
        _cursor_of([1.0, "n" * 600]),  # well formed, but longer than any cursor this listing hands out
    ],
)
def test_a_bad_cursor_is_refused(cursor: str) -> None:
    with pytest.raises(InvalidCursorError):
        note_listing(make_notes(3), cursor=cursor)


# -- the Hermes provider -----------------------------------------------------------------------


@pytest.fixture
def bundle(tmp_path: Path) -> Any:
    built = build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")
    yield built
    built.close()


def provider(bundle: ServiceBundle, context: str = "primary") -> SeverianMemoryProvider:
    instance = SeverianMemoryProvider(service=bundle.service, gateway=bundle.gateway)
    instance.initialize("chat-1", platform="discord", hermes_home="/hermes/profiles/octacon",
                        agent_context=context, agent_identity="octacon", agent_workspace="hermes")
    return instance


def tp(instance: SeverianMemoryProvider, **args: Any) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(instance.handle_tool_call("severian_task_progress", {**SCOPE_ARGS, **args}))
    return result


def fill(instance: SeverianMemoryProvider, count: int) -> None:
    for n in range(count):
        tp(instance, action="set", task=f"task-{n:03d}", state=("x" * 19990) + f"{n:010d}")


def test_the_provider_lists_a_short_first_page_and_get_still_returns_the_whole_note(bundle: ServiceBundle) -> None:
    p = provider(bundle)
    fill(p, 60)
    raw = p.handle_tool_call("severian_task_progress", {**SCOPE_ARGS, "action": "list"})
    page = json.loads(raw)
    assert len(raw) < 20000 and len(page["tasks"]) == 50 and page["total"] == 60 and page["next_cursor"]
    assert page["tasks"][0]["task"] == "task-059"  # newest first
    whole = tp(p, action="get", task="task-059")
    assert len(whole["state"]) == 20000 and whole["state"].endswith("0000000059")


def test_the_provider_cursor_reaches_the_rest_and_ends(bundle: ServiceBundle) -> None:
    p = provider(bundle)
    fill(p, 60)
    first = tp(p, action="list")
    rest = tp(p, action="list", cursor=first["next_cursor"])
    assert [e["task"] for e in rest["tasks"]] == [f"task-{n:03d}" for n in range(9, -1, -1)]
    assert rest["next_cursor"] is None


def test_the_provider_refuses_a_bad_cursor_and_a_cursor_on_any_other_action(bundle: ServiceBundle) -> None:
    p = provider(bundle)
    fill(p, 2)
    assert tp(p, action="list", cursor="not-a-cursor") == {"error": "invalid cursor"}
    assert tp(p, action="list", cursor=7) == {"error": "invalid cursor"}
    assert tp(p, action="get", task="task-000", cursor="abc") == {"error": "invalid arguments"}


def test_listing_changes_no_note_and_works_in_a_read_only_context(bundle: ServiceBundle) -> None:
    writer = provider(bundle)
    fill(writer, 3)
    reader = provider(bundle, context="cron")
    assert [e["task"] for e in tp(reader, action="list")["tasks"]] == ["task-002", "task-001", "task-000"]
    assert len(tp(writer, action="get", task="task-001")["state"]) == 20000
    assert tp(writer, action="list")["total"] == 3  # nothing was cleared


def test_the_tool_offers_the_cursor() -> None:
    (schema,) = [s for s in SeverianMemoryProvider().get_tool_schemas() if s["name"] == "severian_task_progress"]
    assert schema["parameters"]["properties"]["cursor"]["type"] == "string"
    assert "cursor" not in schema["parameters"]["required"]
    assert "50" in schema["description"] and "cursor" in schema["description"]


# -- the MCP server ----------------------------------------------------------------------------


class _Mcp:
    def __init__(self, bundle: ServiceBundle) -> None:
        self.server = SeverianMCPServer(service=bundle.service, gateway=bundle.gateway)
        self.server.handle_message(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
        self.server.handle_message(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        self.next_id = 10

    def call(self, **arguments: Any) -> tuple[bool, dict[str, Any], int]:
        self.next_id += 1
        response = self.server.handle_message(
            json.dumps({"jsonrpc": "2.0", "id": self.next_id, "method": "tools/call",
                        "params": {"name": "severian_task_progress", "arguments": {**SCOPE_ARGS, **arguments}}})
        )
        assert response is not None
        content = response["result"]["content"][0]["text"]
        return bool(response["result"].get("isError")), json.loads(content), len(content)


def test_the_mcp_server_lists_pages_and_follows_the_cursor(bundle: ServiceBundle) -> None:
    mcp = _Mcp(bundle)
    for n in range(60):
        mcp.call(action="set", task=f"task-{n:03d}", state=("x" * 19990) + f"{n:010d}")
    is_error, first, size = mcp.call(action="list")
    assert not is_error and size < 20000 and len(first["tasks"]) == 50 and first["total"] == 60
    assert set(first["tasks"][0]) == {"task", "updated_at", "preview", "truncated"}
    _, rest, _ = mcp.call(action="list", cursor=first["next_cursor"])
    assert len(rest["tasks"]) == 10 and rest["next_cursor"] is None
    _, whole, _ = mcp.call(action="get", task="task-059")
    assert len(whole["state"]) == 20000


def test_the_mcp_server_refuses_a_bad_cursor_and_advertises_the_argument(bundle: ServiceBundle) -> None:
    mcp = _Mcp(bundle)
    is_error, payload, _ = mcp.call(action="list", cursor="not-a-cursor")
    assert is_error and payload == {"error": "invalid cursor"}
    tools = mcp.server.handle_message(json.dumps({"jsonrpc": "2.0", "id": 99, "method": "tools/list"}))
    assert tools is not None
    (schema,) = [t for t in tools["result"]["tools"] if t["name"] == "severian_task_progress"]
    assert "cursor" in schema["inputSchema"]["properties"]


# -- the store reads one page, not every note (B-6) --------------------------------------------


def _count_full_reads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count TaskNote.model_validate calls: one per note read in full."""
    calls = [0]
    real = TaskNote.model_validate.__func__  # type: ignore[attr-defined]

    def counting(cls: type[TaskNote], *args: Any, **kwargs: Any) -> TaskNote:
        calls[0] += 1
        return real(cls, *args, **kwargs)  # type: ignore[no-any-return]

    monkeypatch.setattr(TaskNote, "model_validate", classmethod(counting))
    return calls


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_a_page_reads_only_its_own_notes_in_full(
    backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B-6: listing 120 notes reads at most one page of them in full, whatever the store holds."""
    built = _store_bundle(backend, tmp_path)
    try:
        scope = _fresh_scope()
        for n in range(120):
            built.service.set_task_note(scope, f"task-{n:03d}", "s" * 3000)
        calls = _count_full_reads(monkeypatch)
        page = built.service.task_note_page(scope)
        assert len(page["tasks"]) == LIST_PAGE_SIZE and page["total"] == 120
        assert calls[0] <= LIST_PAGE_SIZE, f"{calls[0]} notes were read in full for one page"
    finally:
        built.close()


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_the_store_page_matches_the_in_memory_page_including_ties(backend: str, tmp_path: Path) -> None:
    """Same notes, same pages: the store's paging agrees with ``note_listing`` on every page, ties included."""
    built = _store_bundle(backend, tmp_path)
    try:
        scope = _fresh_scope()
        repository = built.service._repository  # noqa: SLF001 - the test seeds exact timestamps
        for n in range(130):
            stamp = START + timedelta(seconds=n // 3)  # three notes share each second
            repository.set_task_note(scope, f"t-{(n * 37) % 130:03d}", f"state {n}", {})
            _set_created_at(built, scope, f"t-{(n * 37) % 130:03d}", stamp)
        notes = built.service.list_task_notes(scope)
        cursor_mem: str | None = None
        cursor_store: str | None = None
        for _ in range(10):
            in_memory = note_listing(notes, cursor=cursor_mem)
            from_store = built.service.task_note_page(scope, cursor=cursor_store)
            assert from_store == in_memory
            cursor_mem, cursor_store = in_memory["next_cursor"], from_store["next_cursor"]
            if cursor_mem is None:
                break
        assert cursor_mem is None and cursor_store is None
    finally:
        built.close()


def _fresh_scope() -> Scope:
    from uuid import uuid4

    return Scope(**{**SCOPE_ARGS, "tenant_id": f"t-b6-{uuid4().hex[:8]}"})


def _store_bundle(backend: str, tmp_path: Path) -> ServiceBundle:
    import os

    if backend == "postgres":
        dsn = os.environ.get("SEVERIAN_PG_DSN", "")
        if not dsn:
            pytest.skip("SEVERIAN_PG_DSN not set")
        return build_bundle(backend="postgresql", dsn=dsn)
    return build_bundle(database=tmp_path / "s.db", fts=tmp_path / "s.fts", vectors=tmp_path / "s.vec")


def _set_created_at(built: ServiceBundle, scope: Scope, task: str, stamp: datetime) -> None:
    """Pin a current note's time (the store stamps notes with the clock)."""
    from sqlalchemy import update

    repository = built.service._repository  # noqa: SLF001
    table = repository._records  # noqa: SLF001
    with repository.engine.begin() as connection:
        row = repository._current_note_row(connection, scope, task)  # noqa: SLF001
        payload = dict(row.payload)
        payload["created_at"] = stamp.isoformat()
        connection.execute(update(table).where(table.c.id == row.id).values(payload=payload))


def test_a_note_stored_with_a_numeric_time_still_lists(tmp_path: Path) -> None:
    """``task_note_positions`` read times with ``fromisoformat``, which refuses the epoch number the TaskNote model
    accepts, so ``list`` failed on such a note (fix re-review, 11/12). It now reads the time as the model does."""
    from sqlalchemy import update

    from severian.application.note_listing import note_page
    from severian.domain.models import Collection
    from severian.infrastructure.sqlite import SQLiteRepository

    numeric_scope = Scope(tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1", session_id="s1")
    repository = SQLiteRepository(tmp_path / "s.db")
    repository.initialize()
    repository.create_collection(Collection(id="c1", tenant_id="t1", name="Primary"))
    for name in ("a", "b", "c"):
        repository.set_task_note(numeric_scope, name, f"state {name}", {})
    stamp = datetime(2026, 12, 1, 12, 0, tzinfo=UTC).timestamp()
    with repository.engine.begin() as connection:
        row = repository._current_note_row(connection, numeric_scope, "b")  # noqa: SLF001
        payload = dict(row.payload)
        payload["created_at"] = stamp  # an epoch number, which the TaskNote model accepts
        table = repository._records  # noqa: SLF001
        connection.execute(update(table).where(table.c.id == row.id).values(payload=payload))

    page = note_page(repository, numeric_scope)

    assert page == note_listing(repository.list_task_notes(numeric_scope))
    assert [entry["task"] for entry in page["tasks"]] == ["c", "a", "b"]
