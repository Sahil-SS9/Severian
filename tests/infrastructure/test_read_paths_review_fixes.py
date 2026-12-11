"""Review findings on reads that must not break (pre-push review, 11/12/2026).

- Task-notes paging reads positions, then the page's notes: a note set again or cleared in between made ``list``
  raise ``KeyError``, which the Hermes and MCP handlers do not catch, so the tool call failed. The old one-read path
  never did.
- A cold store's private copy was taken with no check that the store stayed still: a writer that opened it during the
  copy could leave a torn copy, read as if it were the store. The copy is now checked against the source's size and
  modification time, and retaken when the source moved.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from severian.application.note_listing import note_page
from severian.domain.models import Collection, Scope
from severian.infrastructure.sqlite import SQLiteRepository

SCOPE = Scope(tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1", session_id="s1")


class Racing(SQLiteRepository):
    """A second writer acts after the positions are read and before the page's notes are."""

    race: str | None = None

    def task_note_positions(self, scope: Scope) -> list[tuple[str, str, datetime]]:
        positions = super().task_note_positions(scope)
        if self.race == "set":
            self.set_task_note(scope, "b", "b again (a concurrent writer)", {})
        elif self.race == "clear":
            self.clear_task_note(scope, "b")
        self.race = None
        return positions


def test_a_note_set_or_cleared_between_the_two_reads_does_not_break_the_page(tmp_path: Path) -> None:
    repository = Racing(tmp_path / "s.db")
    repository.initialize()
    repository.create_collection(Collection(id="c1", tenant_id="t1", name="Primary"))
    for name in ("a", "b", "c"):
        repository.set_task_note(SCOPE, name, f"state {name}", {})
    for race in ("set", "clear"):
        repository.race = race
        page = note_page(repository, SCOPE)  # a replaced note moved to the top; a cleared one is gone
        assert [entry["task"] for entry in page["tasks"]] == ["c", "a"], (race, page)
        assert page["next_cursor"] is None and page["total"] == 3
        repository.set_task_note(SCOPE, "b", "state b", {})


def test_a_page_whose_every_candidate_moved_still_lists_the_next_notes(tmp_path: Path) -> None:
    """If every note picked for the page was replaced in between, the page goes on to the next ones, not empty."""
    import severian.application.note_listing as listing

    class AllMoved(SQLiteRepository):
        moved = False

        def task_notes_by_id(self, scope: Scope, note_ids: list[str]) -> list:  # type: ignore[override]
            if not self.moved:
                self.moved = True
                return []  # every candidate of the first read is gone
            return super().task_notes_by_id(scope, note_ids)

    repository = AllMoved(tmp_path / "s.db")
    repository.initialize()
    repository.create_collection(Collection(id="c1", tenant_id="t1", name="Primary"))
    for number in range(listing.LIST_PAGE_SIZE + 5):
        repository.set_task_note(SCOPE, f"task-{number:03d}", "s", {})
    page = note_page(repository, SCOPE)
    assert page["tasks"], "an empty page was handed out while notes remained"


def test_a_cold_copy_is_retaken_when_the_store_moves_during_the_copy(tmp_path: Path, monkeypatch) -> None:
    import severian.infrastructure.doctor as doctor

    store = tmp_path / "store"
    store.mkdir()
    repository = SQLiteRepository(store / "severian.db")
    repository.initialize()
    repository.close()
    real_copy = doctor._copy
    calls = [0]

    def copy_while_a_writer_appends(source: Path, target: Path) -> None:
        calls[0] += 1
        real_copy(source, target)
        if calls[0] == 1:
            with source.open("ab") as handle:  # the store moved after this copy was taken
                handle.write(b"\0" * 4096)

    monkeypatch.setattr(doctor, "_copy", copy_while_a_writer_appends)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with doctor.readable_files([store / "severian.db"], scratch=scratch) as (paths, note):
        assert note["mode"] == "private copy"
        assert note.get("attempts") == 2, note
        assert paths[0].stat().st_size == (store / "severian.db").stat().st_size
