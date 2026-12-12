"""Smoke tests for the Typer CLI.

The CLI is a thin wrapper that routes through the canonical
``MemoryService``. It MUST NOT write to the repository or indexes
directly; this test exercises the real wiring via a temporary
SQLite database and asserts the on-disk canonical state, plus a
dry-run of the search subcommand.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from severian.cli.app import cli


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    root.mkdir()
    return root


def test_rebuild_vectors_rebuilds_legacy_projection_without_opening_it_first(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
):
    """The repair command must reach side-by-side rebuild when the live vector file is legacy."""
    import sqlite3

    # Explicit hash selector: this test rebuilds a deliberately legacy
    # (unversioned) projection in the deterministic space. The require_explicit
    # guard blocks only the SILENT unset-env default.
    monkeypatch.setenv("SEVERIAN_EMBEDDING", "hash")
    runner = CliRunner()
    db = data_root / "severian.db"
    fts = data_root / "fts.db"
    vectors = data_root / "vectors.db"
    scope_flags = ["--tenant", "t1", "--profile", "p1", "--collection", "c1", "--agent", "a1", "--session", "s1"]
    assert runner.invoke(
        cli,
        [
            "ingest", "--database", str(db), "--fts", str(fts), "--vectors", str(vectors), *scope_flags,
            "--content", "A rebuild command must preserve canonical memories.", "--source", "{}",
        ],
    ).exit_code == 0
    assert runner.invoke(
        cli, ["work", "--database", str(db), "--fts", str(fts), "--vectors", str(vectors), "--max-jobs", "10"]
    ).exit_code == 0

    # Simulate the old unversioned vector projection.  Canonical data stays intact.
    connection = sqlite3.connect(vectors)
    connection.execute("DELETE FROM vector_space_meta")
    connection.commit()
    connection.close()

    result = runner.invoke(
        cli, ["rebuild-vectors", "--database", str(db), "--fts", str(fts), "--vectors", str(vectors), *scope_flags]
    )

    assert result.exit_code == 0, result.output
    body = json.loads(result.output.strip().splitlines()[-1])
    assert body["status"] == "swapped"


def test_rebuild_vectors_all_scopes_preserves_every_active_scope(data_root: Path, monkeypatch: pytest.MonkeyPatch):
    """A whole-file swap must rebuild every scope, including a legacy projection."""
    import sqlite3

    # This test exercises the hash-space rebuild path explicitly; without a
    # selector the fail-closed guard (require_semantic) would refuse to run.
    monkeypatch.setenv("SEVERIAN_EMBEDDING", "hash")
    from severian.domain.models import Scope
    from severian.infrastructure.vector import HashEmbedding, LocalVectorIndex

    runner = CliRunner()
    db = data_root / "severian.db"
    fts = data_root / "fts.db"
    vectors = data_root / "vectors.db"
    scope_a = ["--tenant", "t-a", "--profile", "p-a", "--collection", "c-a", "--agent", "a-a", "--session", "s-a"]
    scope_b = ["--tenant", "t-b", "--profile", "p-b", "--collection", "c-b", "--agent", "a-b", "--session", "s-b"]
    for scope, content in ((scope_a, "Memory from the first scope."), (scope_b, "Memory from the second scope.")):
        result = runner.invoke(
            cli,
            [
                "ingest", "--database", str(db), "--fts", str(fts), "--vectors", str(vectors), *scope,
                "--content", content, "--source", "{}",
            ],
        )
        assert result.exit_code == 0, result.output
    assert runner.invoke(
        cli, ["work", "--database", str(db), "--fts", str(fts), "--vectors", str(vectors), "--max-jobs", "10"]
    ).exit_code == 0

    connection = sqlite3.connect(vectors)
    connection.execute("DELETE FROM vector_space_meta")
    connection.commit()
    connection.close()

    result = runner.invoke(
        cli, ["rebuild-vectors", "--database", str(db), "--fts", str(fts), "--vectors", str(vectors), "--all-scopes"]
    )

    assert result.exit_code == 0, result.output
    body = json.loads(result.output.strip().splitlines()[-1])
    assert body["status"] == "swapped"
    scope_a_model = Scope(tenant_id="t-a", profile_id="p-a", collection_id="c-a", agent_id="a-a", session_id="s-a")
    scope_b_model = Scope(tenant_id="t-b", profile_id="p-b", collection_id="c-b", agent_id="a-b", session_id="s-b")
    index = LocalVectorIndex(vectors, HashEmbedding())
    assert index.count(scope_a_model) == 1
    assert index.count(scope_b_model) == 1
    index.close()


def test_ingest_command_writes_canonical_record_and_enqueues_job(data_root: Path):
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "ingest",
            "--database",
            str(data_root / "severian.db"),
            "--fts",
            str(data_root / "fts.db"),
            "--vectors",
            str(data_root / "vectors.db"),
            "--tenant",
            "t1",
            "--profile",
            "p1",
            "--collection",
            "c1",
            "--agent",
            "a1",
            "--session",
            "s1",
            "--content",
            "  Hello\r\nworld  ",
            "--source",
            json.dumps({"uri": "note://1"}),
        ],
    )
    assert result.exit_code == 0, result.output
    body = json.loads(result.output.strip().splitlines()[-1])
    assert body["content"] == "Hello\nworld"
    assert body["job_kind"] == "derive"

    # The canonical observation must be on disk afterwards.
    from severian.domain.models import Scope
    from severian.infrastructure.sqlite import SQLiteRepository
    repo = SQLiteRepository(data_root / "severian.db")
    repo.initialize()
    scope = Scope(tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1", session_id="s1")
    observations = repo.list_observations(scope)
    assert len(observations) == 1
    assert observations[0].content == "Hello\nworld"
    jobs = [job for job in repo.pending_outbox()]
    assert any(ev.scope == scope and ev.kind.startswith("observation.") for ev in jobs)
    repo.close()


def test_ingest_rejects_empty_content(data_root: Path):
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "ingest",
            "--database",
            str(data_root / "severian.db"),
            "--tenant",
            "t1",
            "--profile",
            "p1",
            "--collection",
            "c1",
            "--agent",
            "a1",
            "--session",
            "s1",
            "--content",
            "  \n\t  ",
            "--source",
            "{}",
        ],
    )
    assert result.exit_code != 0


def test_search_command_routes_through_service(data_root: Path):
    runner = CliRunner()
    db = data_root / "severian.db"
    fts = data_root / "fts.db"
    vectors = data_root / "vectors.db"

    # Seed
    seed_result = runner.invoke(
        cli,
        [
            "ingest",
            "--database", str(db),
            "--fts", str(fts),
            "--vectors", str(vectors),
            "--tenant", "t1", "--profile", "p1", "--collection", "c1",
            "--agent", "a1", "--session", "s1",
            "--content", "Ada founded a company",
            "--source", "{}",
        ],
    )
    assert seed_result.exit_code == 0, seed_result.output

    # Search with --derive True. CLI runs the default FakeGateway by
    # default; for hermetic tests we keep the local hash embedding.
    result = runner.invoke(
        cli,
        [
            "search",
            "--database", str(db),
            "--fts", str(fts),
            "--vectors", str(vectors),
            "--tenant", "t1", "--profile", "p1", "--collection", "c1",
            "--agent", "a1", "--session", "s1",
            "--query", "Ada",
            "--derive",
        ],
    )
    assert result.exit_code == 0, result.output
    body = json.loads(result.output.strip().splitlines()[-1])
    assert body["hits"]
    assert all(h["scope"]["profile_id"] == "p1" for h in body["hits"])


def test_cli_is_installed_as_module():
    """``python -m severian.cli --help`` must succeed."""
    repo_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-m", "severian.cli", "--help"],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    assert result.returncode == 0, result.stderr
    assert "ingest" in result.stdout
    assert "search" in result.stdout


def test_export_import_roundtrip_restores_searchable_store(data_root: Path):
    """Export a snapshot, import into a fresh store, and search the result.

    Regression for the release artifact: a restore must leave the store
    immediately searchable (projections rebuilt for imported scopes), and
    a tampered snapshot must be rejected.
    """
    runner = CliRunner()
    db = data_root / "severian.db"
    fts = data_root / "fts.db"
    vectors = data_root / "vectors.db"
    snapshot = data_root / "snapshot.json"
    restored = data_root / "restored.db"
    restored_fts = data_root / "restored-fts.db"
    restored_vectors = data_root / "restored-vectors.db"

    scope_flags = ["--tenant", "t1", "--profile", "p1", "--collection", "c1", "--agent", "a1", "--session", "s1"]

    # Seed and promote.
    assert runner.invoke(
        cli, ["ingest", "--database", str(db), "--fts", str(fts), "--vectors", str(vectors), *scope_flags,
              "--content", "Ada founded a company", "--source", "{}"]
    ).exit_code == 0
    assert runner.invoke(
        cli, ["work", "--database", str(db), "--fts", str(fts), "--vectors", str(vectors), "--max-jobs", "10"]
    ).exit_code == 0

    # Export.
    export_result = runner.invoke(
        cli, ["export", "--database", str(db), "--fts", str(fts), "--vectors", str(vectors), "--output", str(snapshot)]
    )
    assert export_result.exit_code == 0, export_result.output
    assert snapshot.exists()

    # Import into a fresh store; default rebuild makes it searchable.
    import_result = runner.invoke(
        cli, ["import", "--database", str(restored), "--fts", str(restored_fts), "--vectors", str(restored_vectors),
              "--input", str(snapshot)]
    )
    assert import_result.exit_code == 0, import_result.output
    import_body = json.loads(import_result.output.strip().splitlines()[-1])
    assert import_body["status"] == "imported"
    assert len(import_body["rebuilt_scopes"]) == 1

    search_result = runner.invoke(
        cli, ["search", "--database", str(restored), "--fts", str(restored_fts), "--vectors", str(restored_vectors),
              *scope_flags, "--query", "Ada"]
    )
    assert search_result.exit_code == 0, search_result.output
    search_body = json.loads(search_result.output.strip().splitlines()[-1])
    assert search_body["hits"], "restored store must be searchable after import"


def test_import_rejects_tampered_snapshot(data_root: Path):
    """A checksum-violating snapshot must abort the import."""
    runner = CliRunner()
    bad = data_root / "bad.json"
    bad.write_text(
        json.dumps({"format": "severian-v1", "schema_version": 1, "records": [], "checksum": "deadbeef"}),
        encoding="utf-8",
    )
    result = runner.invoke(
        cli,
        [
            "import",
            "--database", str(data_root / "bad.db"),
            "--fts", str(data_root / "bad-fts.db"),
            "--vectors", str(data_root / "bad-vectors.db"),
            "--input", str(bad),
        ],
    )
    assert result.exit_code != 0
    assert (
        "checksum" in result.output.lower()
        or "tamper" in result.output.lower()
        or "valueerror" in result.output.lower()
        or "cannot import" in result.output.lower()
    )


def test_export_refuses_symlink_destination(data_root: Path):
    """P2: export must not write through a symlink (victim-file overwrite)."""
    runner = CliRunner()
    db = data_root / "severian.db"
    fts = data_root / "fts.db"
    vectors = data_root / "vectors.db"
    victim = data_root / "victim.txt"
    victim.write_text("keep me", encoding="utf-8")
    link = data_root / "snapshot.json"
    link.symlink_to(victim)

    result = runner.invoke(
        cli, ["export", "--database", str(db), "--fts", str(fts), "--vectors", str(vectors), "--output", str(link)]
    )
    assert result.exit_code != 0
    assert result.exception is not None
    assert "symlink" in str(result.exception).lower()
    assert victim.read_text(encoding="utf-8") == "keep me"  # victim untouched
    # No stray temp files left behind.
    leftovers = [p.name for p in data_root.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


def test_export_import_records_admin_audit(data_root: Path):
    """SEC-02: export and import must be recorded in the audit trail
    under the reserved system scope."""
    runner = CliRunner()
    db = data_root / "severian.db"
    fts = data_root / "fts.db"
    vectors = data_root / "vectors.db"
    snapshot = data_root / "snapshot.json"

    scope_flags = ["--tenant", "t1", "--profile", "p1", "--collection", "c1", "--agent", "a1", "--session", "s1"]
    assert runner.invoke(
        cli, ["ingest", "--database", str(db), "--fts", str(fts), "--vectors", str(vectors), *scope_flags,
              "--content", "Ada founded a company", "--source", "{}"]
    ).exit_code == 0

    export_result = runner.invoke(
        cli, ["export", "--database", str(db), "--fts", str(fts), "--vectors", str(vectors), "--output", str(snapshot)]
    )
    assert export_result.exit_code == 0, export_result.output
    assert snapshot.exists()

    import_result = runner.invoke(
        cli, ["import", "--database", str(db), "--fts", str(fts), "--vectors", str(vectors), "--input", str(snapshot)]
    )
    assert import_result.exit_code == 0, import_result.output

    # Inspect the audit trail under the system scope directly.
    from severian.domain.models import Scope
    from severian.infrastructure.sqlite import SQLiteRepository

    repo = SQLiteRepository(db)
    repo.initialize()
    actions = [a.action for a in repo.list_audit(
        Scope(tenant_id="_system", profile_id="_", collection_id="_", agent_id="_", session_id="_")
    )]
    repo.close()
    assert "store.export" in actions
    assert "store.import" in actions


def test_import_rebuild_failure_reports_stale_projections(data_root: Path):
    """DATA-02: if projection rebuild fails after a canonical import, the
    canonical records are committed (atomic restore) but the CLI must
    explicitly report the stale projections so the operator can re-run
    with --rebuild."""
    runner = CliRunner()
    db = data_root / "severian.db"
    fts = data_root / "fts.db"
    vectors = data_root / "vectors.db"
    snapshot = data_root / "snapshot.json"

    scope_flags = ["--tenant", "t1", "--profile", "p1", "--collection", "c1", "--agent", "a1", "--session", "s1"]
    assert runner.invoke(
        cli, ["ingest", "--database", str(db), "--fts", str(fts), "--vectors", str(vectors), *scope_flags,
              "--content", "Ada founded a company", "--source", "{}"]
    ).exit_code == 0
    # Derive the memory (a memory record is required for rebuild scopes).
    assert runner.invoke(
        cli, ["work", "--database", str(db), "--fts", str(fts), "--vectors", str(vectors), "--max-jobs", "10"]
    ).exit_code == 0
    assert runner.invoke(
        cli, ["export", "--database", str(db), "--fts", str(fts), "--vectors", str(vectors), "--output", str(snapshot)]
    ).exit_code == 0

    # Poison the VECTOR path (valid DB but read-only) so rebuild's write
    # fails at rebuild time, not at bundle construction. 0.6.4: the rebuild
    # keeps vectors that are still right and writes nothing when the index
    # already matches, so empty the index first to make a write necessary.
    vec_path = data_root / "vectors.db"
    import sqlite3

    with sqlite3.connect(vec_path) as connection:
        connection.execute("DELETE FROM memory_vectors")
    os.chmod(vec_path, 0o400)

    # Import into a FRESH canonical store so records are actually new and
    # the rebuild runs (importing into the same store is idempotent-skip).
    fresh_db = data_root / "fresh.db"
    result = runner.invoke(
        cli, ["import", "--database", str(fresh_db), "--fts", str(fts), "--vectors", str(vec_path),
              "--input", str(snapshot)]
    )
    os.chmod(vec_path, 0o600)
    # Import itself succeeds (canonical committed atomically).
    assert result.exit_code == 0, result.output
    # The stale-projection warning must be visible.
    combined = result.output + (result.stderr or "")
    assert "projections are stale" in combined or "WARNING" in combined


def test_work_command_derives_graph_entities_via_canonical_composition(data_root: Path):
    """ARCH-05: the CLI work command uses the canonical composition root's
    DerivationService (WITH graph extraction). Previously it rebuilt a
    bare DerivationService without the extractor, so CLI-derived memories
    diverged from service-derived ones — no entities were ever written."""
    runner = CliRunner()
    scope_flags = ["--tenant", "t1", "--profile", "p1", "--collection", "c1", "--agent", "a1", "--session", "s1"]
    db = data_root / "severian.db"
    fts = data_root / "fts.db"
    vectors = data_root / "vectors.db"

    assert runner.invoke(
        cli, ["ingest", "--database", str(db), "--fts", str(fts), "--vectors", str(vectors), *scope_flags,
              "--content", "Alice works at Acme Corp", "--source", "{}"]
    ).exit_code == 0
    work_result = runner.invoke(
        cli, ["work", "--database", str(db), "--fts", str(fts), "--vectors", str(vectors), "--max-jobs", "10"]
    )
    assert work_result.exit_code == 0, work_result.output

    # The canonical derivation with graph extraction must have written
    # entities (the pre-ARCH-05 divergent path wrote none).
    from severian.infrastructure.sqlite import SQLiteRepository

    repo = SQLiteRepository(db)
    repo.initialize()
    from severian.domain.models import Scope

    scope = Scope(tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1", session_id="s1")
    entities = repo.list_entities(scope)
    assert entities, "CLI work must derive graph entities via canonical composition"
    repo.close()


def test_m1_cli_ingest_declares_origin(data_root: Path, monkeypatch: pytest.MonkeyPatch):
    from severian.domain.models import Scope
    from severian.infrastructure.sqlite import SQLiteRepository

    monkeypatch.setenv("SEVERIAN_EMBEDDING", "hash")
    runner = CliRunner()
    db, fts, vectors = data_root / "severian.db", data_root / "fts.db", data_root / "vectors.db"
    flags = ["--tenant", "t1", "--profile", "p1", "--collection", "c1", "--agent", "a1", "--session", "s1"]
    ids = []
    for extra in (["--origin", "program"], []):
        result = runner.invoke(cli, ["ingest", "--database", str(db), "--fts", str(fts), "--vectors", str(vectors),
                                     *flags, "--content", f"note {len(ids)}", *extra])
        assert result.exit_code == 0, result.output
        ids.append(json.loads(result.output.strip().splitlines()[-1])["observation_id"])
    repo = SQLiteRepository(db)
    scope = Scope(tenant_id="t1", profile_id="p1", collection_id="c1", agent_id="a1", session_id="s1")
    assert [repo.get_observation(scope, i).origin for i in ids] == ["program", "unknown"]
    repo.close()
