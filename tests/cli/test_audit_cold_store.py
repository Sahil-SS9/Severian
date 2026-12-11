"""`severian audit` and `severian prune-index` (dry run) leave nothing beside a cold store (CP2B item 6).

Both opened the store files with `mode=ro` directly. On a WAL store with no `-wal`/`-shm` beside it (no service has it
open), SQLite creates those two files even on a read-only open, so a "read-only" check left files behind. They now
read a private copy in that case, as `doctor` and `index-turns` do, and say how they read in the output.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from typer.testing import CliRunner

from severian.cli.app import cli
from severian.composition import build_bundle
from severian.domain.models import Collection, Observation, Scope

SCOPE = Scope(tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1", session_id="s1")
NAMES = ("s.db", "s.fts", "s.vec")


def _cold_store(folder: Path) -> list[Path]:
    bundle = build_bundle(database=folder / "s.db", fts=folder / "s.fts", vectors=folder / "s.vec")
    try:
        bundle.repository.create_collection(Collection(id="c1", tenant_id="t1", name="Primary"))
        bundle.repository.add_observation(Observation(scope=SCOPE, content="Ada founded a company in 1843"))
    finally:
        bundle.close()
    paths = [folder / name for name in NAMES]
    assert _sidecars(folder) == [], "the fixture should be a cold store"
    return paths


def _sidecars(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir() if path.name.endswith(("-wal", "-shm")))


def _digests(paths: list[Path]) -> list[str]:
    return [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]


def _invoke(command: str, paths: list[Path]) -> dict[str, object]:
    clean = {key: value for key, value in os.environ.items() if not key.startswith("SEVERIAN_")}
    result = CliRunner().invoke(
        cli,
        [command, "--database", str(paths[0]), "--fts", str(paths[1]), "--vectors", str(paths[2])],
        env=clean,
        catch_exceptions=False,
    )
    assert result.exit_code in (0, 1), result.output  # 1 = findings; the audit itself ran
    payload: dict[str, object] = json.loads(result.stdout)
    return payload


def test_audit_on_a_cold_store_leaves_no_files_and_changes_nothing(tmp_path: Path) -> None:
    paths = _cold_store(tmp_path)
    before = _digests(paths)
    payload = _invoke("audit", paths)
    assert _sidecars(tmp_path) == [], "audit left -wal/-shm files beside a cold store"
    assert _digests(paths) == before
    assert payload["read"] == {"mode": "private copy", "files_copied": 3, "attempts": 1,
                               "why": "a WAL file with no -wal/-shm open: a direct read-only open would create them"}


def test_prune_index_dry_run_on_a_cold_store_leaves_no_files(tmp_path: Path) -> None:
    paths = _cold_store(tmp_path)
    before = _digests(paths)
    payload = _invoke("prune-index", paths)
    assert payload["mode"] == "dry-run"
    assert _sidecars(tmp_path) == [], "prune-index left -wal/-shm files beside a cold store"
    assert _digests(paths) == before


def test_audit_reads_an_open_store_in_place(tmp_path: Path) -> None:
    import sqlite3

    paths = _cold_store(tmp_path)
    holders = [sqlite3.connect(path) for path in paths]  # a service holding every file open
    try:
        for holder in holders:
            # read the store itself: "SELECT 1" touches no page, and whether SQLite then creates -wal/-shm depends on
            # its build (it did on this rig, not on GitHub's runner, CI run 48789412916)
            holder.execute("SELECT count(*) FROM sqlite_master").fetchone()
        assert len(_sidecars(tmp_path)) == 6
        assert _invoke("audit", paths)["read"]["mode"] == "in place"  # type: ignore[index]
    finally:
        for holder in holders:
            holder.close()
