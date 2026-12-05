"""``severian prune-index``: remove search-index rows whose memory is no longer active (0.6.7).

Rows that belong to a replaced or erased memory (or to no memory at all) are what the overnight merges
left behind before the fix. ``audit`` reports them but deletes nothing, by design; this command is the
one supported way to remove them. It is a dry run unless ``--apply`` is given, it only ever deletes index
rows (never anything in the canonical store), and it skips any row whose memory is active when it looks.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from severian.cli.app import cli
from severian.composition import ServiceBundle, build_bundle
from severian.domain.models import Memory, Observation, Scope

SCOPE = Scope(
    tenant_id="kensei", profile_id="octacon", collection_id="profile", agent_id="octacon", session_id="shared"
)
FILES = ("s.db", "s.fts", "s.vec")


def _flags(folder: Path) -> list[str]:
    return ["--database", str(folder / "s.db"), "--fts", str(folder / "s.fts"), "--vectors", str(folder / "s.vec")]


def _run(command: str, folder: Path, *extra: str) -> tuple[int, dict[str, Any]]:
    result = CliRunner().invoke(cli, [command, *_flags(folder), *extra])
    return result.exit_code, json.loads(result.output.strip().splitlines()[-1])


def _bytes(folder: Path) -> dict[str, str]:
    return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in FILES}


def _store_rows(folder: Path) -> str:
    """A hash of every memory and observation the canonical store holds: what this command must never touch."""
    with closing(sqlite3.connect(f"file:{folder / 's.db'}?mode=ro", uri=True)) as store:
        rows = store.execute(
            "SELECT id, record_type, payload FROM records WHERE record_type IN ('memory', 'observation') ORDER BY id"
        ).fetchall()
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def _index_ids(folder: Path) -> dict[str, set[str]]:
    with closing(sqlite3.connect(f"file:{folder / 's.fts'}?mode=ro", uri=True)) as fts:
        keyword = {row[0] for row in fts.execute("SELECT memory_id FROM memory_fts")}
        cues = {row[0] for row in fts.execute("SELECT memory_id FROM cue_fts")}
    with closing(sqlite3.connect(f"file:{folder / 's.vec'}?mode=ro", uri=True)) as vec:
        vectors = {row[0] for row in vec.execute("SELECT memory_id FROM memory_vectors")}
    return {"keyword": keyword, "cues": cues, "vectors": vectors}


def _remember(bundle: ServiceBundle, content: str, *, cues: list[str] | None = None) -> Memory:
    observation = bundle.repository.add_observation(
        Observation(scope=SCOPE, content=content, raw_content=content, source={"uri": f"note://{uuid.uuid4().hex}"})
    )
    memory = bundle.repository.add_memory(
        Memory(
            scope=SCOPE,
            kind="fact",
            content=content,
            source_observation_ids=[observation.id],
            model_id="test",
            prompt_version="p1",
            confidence=0.9,
            cues=cues or [],
        )
    )
    bundle.projection.index_memory(memory)
    return memory


class Built:
    """The ids of a store whose indexes disagree with it in each of the three ways found on 2026-12-05."""

    def __init__(self, folder: Path, **ids: str) -> None:
        self.folder = folder
        self.__dict__.update(ids)

    kept: str
    replaced_old: str
    replaced_new: str
    erased: str
    ghost: str

    @property
    def stale(self) -> set[str]:
        return {self.replaced_old, self.erased, self.ghost}


@pytest.fixture
def built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Built:
    monkeypatch.delenv("SEVERIAN_EMBEDDING", raising=False)
    folder = tmp_path / "store"
    folder.mkdir()
    bundle = build_bundle(database=folder / "s.db", fts=folder / "s.fts", vectors=folder / "s.vec")
    kept = _remember(bundle, "the user keeps a steel kettle")
    replaced_old = _remember(bundle, "the user drinks green tea", cues=["which tea does the user drink"])
    replaced_new = _remember(bundle, "the user drinks green tea every morning")
    erased = _remember(bundle, "the user owns a red bicycle")
    bundle.repository.supersede_memory(SCOPE, replaced_old.id, replaced_new.id)  # its removal event is NOT applied
    bundle.service.erase_memory(SCOPE, erased.id)  # erase takes the fact out of both indexes itself ...
    bundle.projection.index_memory(erased)  # ... so put its rows back: an index that missed the erase
    ghost = Memory(
        scope=SCOPE,
        kind="fact",
        content="the user keeps a ghost kettle",
        source_observation_ids=["x"],
        model_id="test",
        prompt_version="p1",
        confidence=0.9,
    )
    bundle.lexical.upsert(ghost)  # an index row for a memory the store has never held
    bundle.vector.upsert(ghost)
    bundle.close()
    return Built(
        folder,
        kept=kept.id,
        replaced_old=replaced_old.id,
        replaced_new=replaced_new.id,
        erased=erased.id,
        ghost=ghost.id,
    )


def test_the_setup_really_leaves_stale_rows_in_every_index(built: Built) -> None:
    held = _index_ids(built.folder)
    assert built.stale <= held["keyword"]
    assert built.stale <= held["vectors"]
    assert built.replaced_old in held["cues"]


def test_without_apply_it_is_a_dry_run_that_changes_not_one_byte(built: Built) -> None:
    before = _bytes(built.folder)

    code, report = _run("prune-index", built.folder)

    assert code == 0
    assert report["mode"] == "dry-run"
    assert report["orphans_total"] == {"lexical": 3, "vector": 3}
    assert "deleted" not in report
    assert _bytes(built.folder) == before


def test_apply_removes_the_stale_rows_from_every_index_and_keeps_the_current_ones(built: Built) -> None:
    store_before = _store_rows(built.folder)

    code, report = _run("prune-index", built.folder, "--apply")

    assert code == 0
    assert report["mode"] == "apply"
    assert report["deleted"] == {"lexical": 3, "vector": 3}
    assert report["skipped_active"] == 0
    assert report["remaining"] == {"lexical": 0, "vector": 0}
    held = _index_ids(built.folder)
    assert held["keyword"] == {built.kept, built.replaced_new}
    assert held["vectors"] == {built.kept, built.replaced_new}
    assert held["cues"] == set()  # the replaced memory's cue row went with it
    assert _store_rows(built.folder) == store_before  # nothing in the canonical store was touched


def test_the_store_audit_is_clean_of_orphan_rows_afterwards(built: Built) -> None:
    _run("prune-index", built.folder, "--apply")

    _code, audit = _run("audit", built.folder)

    assert not [kind for kind in audit["findings_by_kind"] if kind.startswith("orphan_")]


def test_running_it_again_finds_nothing_to_do(built: Built) -> None:
    _run("prune-index", built.folder, "--apply")

    code, report = _run("prune-index", built.folder, "--apply")

    assert code == 0
    assert report["orphans_total"] == {"lexical": 0, "vector": 0}
    assert report["deleted"] == {"lexical": 0, "vector": 0}


def test_a_clean_store_is_reported_clean_in_both_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEVERIAN_EMBEDDING", raising=False)
    folder = tmp_path / "clean"
    folder.mkdir()
    bundle = build_bundle(database=folder / "s.db", fts=folder / "s.fts", vectors=folder / "s.vec")
    _remember(bundle, "the user keeps a steel kettle")
    bundle.close()

    for extra in ((), ("--apply",)):
        code, report = _run("prune-index", folder, *extra)
        assert code == 0
        assert report["orphans_total"] == {"lexical": 0, "vector": 0}


def test_a_row_whose_memory_is_active_when_it_is_looked_at_is_never_deleted(built: Built) -> None:
    """The report can be a moment old: a memory restored since then must keep its rows."""
    from severian.infrastructure.audit import audit_store
    from severian.infrastructure.indexprune import apply_prune, plan_prune

    report = audit_store(built.folder / "s.db", built.folder / "s.fts", built.folder / "s.vec")
    plan = plan_prune(report)
    (key,) = plan
    plan[key]["lexical"].add(built.kept)  # as if the report had listed a memory that has since become active
    plan[key]["vector"].add(built.kept)
    bundle = build_bundle(database=built.folder / "s.db", fts=built.folder / "s.fts", vectors=built.folder / "s.vec")
    try:
        outcome = apply_prune(bundle, plan)
    finally:
        bundle.close()

    assert outcome["skipped_active"] == 2
    assert outcome["deleted_lexical"] == 3 and outcome["deleted_vector"] == 3
    held = _index_ids(built.folder)
    assert built.kept in held["keyword"] and built.kept in held["vectors"]


def test_a_missing_store_file_is_a_clean_error(tmp_path: Path) -> None:
    result = CliRunner().invoke(cli, ["prune-index", *_flags(tmp_path / "nowhere")])

    assert result.exit_code == 2
    assert "store file not found" in result.output
