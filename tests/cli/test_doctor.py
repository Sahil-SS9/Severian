"""R-14 ``severian doctor``: a seeded fault in each area is named, an unrun check is "not run", it reads only.

The store is a small real one built through the normal path (turns ingested, memories derived, vectors and keyword rows
written); each test breaks one thing in a copy the way it breaks in life and checks the doctor names it. The sidecar is
a real ``EmbeddingSocketDaemon`` on a private socket with a fake model, or a tiny scripted server for an older sidecar.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from severian.application.worker import DerivationWorker
from severian.cli.app import cli
from severian.composition import build_bundle
from severian.domain.models import AuditEvent, Scope
from severian.infrastructure import doctor
from severian.infrastructure.doctor import FAULT, NOT_RUN, OK, WARN, DoctorReport, run_doctor
from severian.infrastructure.embedding_daemon import EmbeddingSocketDaemon
from severian.infrastructure.qwen_embedding import QWEN_DIMENSION

SCOPE = Scope(tenant_id="t1", profile_id="p1", collection_id="c", agent_id="a", session_id="s")
NOW = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)


class Store:
    def __init__(self, folder: Path) -> None:
        self.database = folder / "s.db"
        self.fts = folder / "s.fts"
        self.vectors = folder / "s.vec"

    def run(self, **options: Any) -> DoctorReport:
        return run_doctor(self.database, self.fts, self.vectors, now=NOW, **options)

    def files(self) -> dict[str, tuple[int, str]]:
        found: dict[str, tuple[int, str]] = {}
        for path in sorted(self.database.parent.iterdir()):
            if path.is_file():
                found[path.name] = (path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())
        return found


@pytest.fixture
def store(tmp_path: Path) -> Store:
    folder = tmp_path / "store"
    folder.mkdir()
    built = Store(folder)
    bundle = build_bundle(database=built.database, fts=built.fts, vectors=built.vectors)
    for number, text in enumerate(["alpha lives in York", "beta keeps bees", "gamma plays chess"], 1):
        bundle.service.ingest_observation(
            SCOPE, content=f"[2026/12/01 (Tue) 10:0{number}] user: {text}\nassistant: ok",
            source={"turn": number, "session_id": "s", "timestamp": f"2026-12-01T10:0{number}:00+00:00"})
    worker = DerivationWorker(bundle.repository, bundle.derivation, bundle.projection)
    assert worker.drain(gateway=bundle.gateway).failed == 0
    bundle.close()
    return built


def by_name(report: DoctorReport) -> dict[str, Any]:
    return {f"{check.area}/{check.name}": check for check in report.checks}


def the(report: DoctorReport, area: str, name: str | None = None) -> Any:
    matches = [c for c in report.checks if c.area == area and (name is None or c.name == name)]
    assert len(matches) == 1, [(c.area, c.name) for c in report.checks]
    return matches[0]


def edit_store(store: Store, sql: str, params: tuple[Any, ...] = ()) -> None:
    with closing(sqlite3.connect(store.database)) as connection:
        connection.execute(sql, params)
        connection.commit()


FIRST_JOB = "(SELECT min(id) FROM records WHERE record_type = 'job')"


def dead_letter_one_job(store: Store) -> None:
    edit_store(store, f"UPDATE records SET status = 'dead_letter' WHERE id = {FIRST_JOB}")


# -- a healthy store ---------------------------------------------------------------------------


def _matching_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    """The installed package agrees with the plugin code, whatever the developer's environment has installed.

    The real check reads the installed metadata, which lags the code until `uv sync` runs after a version bump; the
    health tests must not depend on that (they failed on the 0.6.8 release commit for exactly this reason).
    """
    real = doctor._package_version
    monkeypatch.setattr(
        doctor, "_package_version", lambda name: doctor._plugin_version() if name == "severian" else real(name)
    )


def test_a_healthy_store_has_no_fault_and_says_what_it_could_not_check(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    _matching_versions(monkeypatch)
    report = store.run()
    assert report.ok
    assert the(report, "jobs").status == OK and the(report, "index").status == OK and the(report, "store").status == OK
    assert the(report, "versions").status == OK
    assert the(report, "sidecar").status == NOT_RUN and "no sidecar socket" in the(report, "sidecar").detail
    assert the(report, "recall", "ledger").status == OK
    assert the(report, "recall", "timings").status == NOT_RUN
    shape = report.to_dict()
    assert shape["format"] == "severian-doctor-v1" and shape["ok"] is True
    assert shape["summary"][FAULT] == 0 and shape["summary"][NOT_RUN] == 2 and "could not run" in shape["verdict"]


def test_versions_lists_every_part_it_can_see(store: Store) -> None:
    data = the(store.run(), "versions").data["parts"]
    assert {"severian", "hermes_plugin", "python", "sqlite", "sqlalchemy"} <= set(data)
    assert data["severian"] != "not installed" and data["sqlite"]


def test_a_package_and_plugin_that_agree_are_ok(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    _matching_versions(monkeypatch)
    check = the(store.run(), "versions")
    assert check.status == OK, check.detail


def test_a_package_and_plugin_that_disagree_are_a_warning(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    real = doctor._package_version
    monkeypatch.setattr(doctor, "_package_version", lambda name: "0.0.1" if name == "severian" else real(name))
    check = the(store.run(), "versions")
    assert check.status == WARN and "0.0.1" in check.detail


# -- the index ---------------------------------------------------------------------------------


def test_a_missing_keyword_row_is_named(store: Store) -> None:
    with closing(sqlite3.connect(store.fts)) as connection:
        connection.execute("DELETE FROM memory_fts WHERE rowid = (SELECT min(rowid) FROM memory_fts)")
        connection.commit()
    check = the(store.run(), "index")
    assert check.status == FAULT and "missing_lexical_row" in check.detail
    assert check.data["findings"]["missing_lexical_row"]["findings"] == 1


def test_a_missing_vector_row_is_named(store: Store) -> None:
    with closing(sqlite3.connect(store.vectors)) as connection:
        connection.execute("DELETE FROM memory_vectors WHERE rowid = (SELECT min(rowid) FROM memory_vectors)")
        connection.commit()
    check = the(store.run(), "index")
    assert check.status == FAULT and "missing_vector_row" in check.detail


def test_an_orphan_keyword_row_is_named(store: Store) -> None:
    with closing(sqlite3.connect(store.fts)) as connection:
        connection.execute(
            "INSERT INTO memory_fts (memory_id, tenant_id, profile_id, collection_id, agent_id, session_id, content,"
            " kind, source_ids) VALUES ('no-such-memory', 't1', 'p1', 'c', 'a', 's', 'ghost', 'fact', '')"
        )
        connection.commit()
    assert "orphan_lexical_row" in the(store.run(), "index").detail


# -- jobs --------------------------------------------------------------------------------------


def test_a_dead_lettered_job_is_a_fault_and_named(store: Store) -> None:
    dead_letter_one_job(store)
    check = the(store.run(), "jobs")
    assert check.status == FAULT and "dead_letter_job" in check.detail


def test_a_stuck_lease_is_a_fault_and_named(store: Store) -> None:
    edit_store(store, "UPDATE records SET status = 'running', lease_until = '2020-01-01T00:00:00+00:00' "
                      "WHERE id = (SELECT min(id) FROM records WHERE record_type = 'job')")
    check = the(store.run(), "jobs")
    assert check.status == FAULT and "stuck_job" in check.detail


def test_the_oldest_waiting_job_is_reported_and_an_old_one_is_a_warning(store: Store) -> None:
    with closing(sqlite3.connect(store.database)) as connection:
        query = "SELECT id, payload FROM records WHERE record_type = 'job' ORDER BY id LIMIT 3"
        rows = connection.execute(query).fetchall()
        assert len(rows) == 3
        ages = [timedelta(hours=2), timedelta(days=3), timedelta(hours=30)]  # the oldest is not first, and not newest
        for (record_id, raw), age in zip(rows, ages, strict=True):
            payload = json.loads(raw)
            payload["created_at"] = (NOW - age).isoformat()
            connection.execute(
                "UPDATE records SET status = 'pending', payload = ? WHERE id = ?", (json.dumps(payload), record_id)
            )
        connection.commit()
    check = the(store.run(), "jobs")
    oldest = check.data["oldest_pending"]
    assert check.status == WARN and oldest["id"] == rows[1][0] and oldest["age_seconds"] == 3 * 24 * 3600
    assert oldest["kind"] == json.loads(rows[1][1])["kind"]
    assert sum(check.data["pending_by_kind"].values()) == 3


def test_a_recent_waiting_job_is_fine_and_counted(store: Store) -> None:
    with closing(sqlite3.connect(store.database)) as connection:
        connection.execute(f"UPDATE records SET status = 'pending' WHERE id = {FIRST_JOB}")
        connection.commit()
    soon_after_the_turns = datetime(2026, 12, 1, 10, 30, tzinfo=UTC)
    now_young = run_doctor(store.database, store.fts, store.vectors, now=soon_after_the_turns)
    check = the(now_young, "jobs")
    assert check.status == OK and sum(check.data["pending_by_kind"].values()) == 1


# -- the store's own consistency ---------------------------------------------------------------


def test_a_memory_that_lost_its_source_is_named_under_the_store(store: Store) -> None:
    with closing(sqlite3.connect(store.database)) as connection:
        connection.execute("DELETE FROM records WHERE record_type = 'observation'")
        connection.commit()
    check = the(store.run(), "store")
    assert check.status == FAULT and "memory" in check.detail.lower()


# -- could not run is not a fault ---------------------------------------------------------------


def test_a_missing_store_file_means_not_run_not_fault(store: Store) -> None:
    store.fts.unlink()
    report = store.run()
    for area in ("jobs", "index", "store"):
        assert the(report, area).status == NOT_RUN and "not found" in the(report, area).detail
    assert report.ok  # nothing was found broken: nothing could be looked at


def test_an_unreadable_store_means_not_run_not_fault(store: Store) -> None:
    store.database.write_bytes(b"this is not a database")
    report = store.run()
    assert the(report, "jobs").status == NOT_RUN and "could not be read" in the(report, "jobs").detail
    assert report.ok


# -- the sidecar -------------------------------------------------------------------------------


class _Model:
    model_name = "Qwen/Qwen3-Embedding-0.6B"
    revision = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    dimension = QWEN_DIMENSION
    device = "cuda:0"

    def __init__(self, max_tokens: int | None = None) -> None:
        self.max_tokens = max_tokens

    def encode(self, text: str) -> list[float]:
        return [1.0] + [0.0] * (QWEN_DIMENSION - 1)

    encode_query = encode


@contextmanager
def sidecar(folder: Path, model: _Model, **options: Any) -> Iterator[Path]:
    path = folder / "sc.sock"
    daemon = EmbeddingSocketDaemon(path, embedding=model, **options)
    daemon.start()
    thread = threading.Thread(target=daemon.serve_forever, daemon=True)
    thread.start()
    try:
        yield path
    finally:
        daemon.close()
        thread.join(timeout=1)


@contextmanager
def old_sidecar(folder: Path) -> Iterator[Path]:
    """A sidecar from before ``describe``: it answers health and refuses everything else."""
    path = folder / "old.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    path.chmod(0o600)  # the client refuses to talk to any other mode
    server.listen(4)
    server.settimeout(0.2)
    stop = threading.Event()

    def serve() -> None:
        while not stop.is_set():
            try:
                connection, _ = server.accept()
            except TimeoutError:
                continue
            with connection, connection.makefile("rb") as stream:
                request = json.loads(stream.readline().decode("utf-8"))
                healthy = request == {"op": "health"}
                reply = {"ok": True, "status": "ready"} if healthy else {"ok": False, "error": "invalid request"}
                connection.sendall(json.dumps(reply).encode("utf-8") + b"\n")

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield path
    finally:
        stop.set()
        thread.join(timeout=2)
        server.close()


def test_no_socket_configured_is_not_run(store: Store) -> None:
    assert the(store.run(socket_path=None), "sidecar").status == NOT_RUN
    assert the(store.run(socket_path=""), "sidecar").status == NOT_RUN


def test_a_socket_that_does_not_exist_is_a_fault(store: Store, tmp_path: Path) -> None:
    check = the(store.run(socket_path=str(tmp_path / "nope.sock")), "sidecar")
    assert check.status == FAULT and "does not exist" in check.detail


def test_a_socket_with_nothing_listening_is_a_fault(store: Store, tmp_path: Path) -> None:
    path = tmp_path / "dead.sock"
    leftover = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    leftover.bind(str(path))
    path.chmod(0o600)
    leftover.close()  # the file stays; nobody is listening
    check = the(store.run(socket_path=str(path)), "sidecar")
    assert check.status == FAULT and "nothing answers" in check.detail


def test_a_socket_that_others_could_replace_is_a_fault_that_says_so(store: Store, tmp_path: Path) -> None:
    path = tmp_path / "loose.sock"
    leftover = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    leftover.bind(str(path))
    path.chmod(0o666)
    leftover.close()
    check = the(store.run(socket_path=str(path)), "sidecar")
    assert check.status == FAULT and "permissions are insecure" in check.detail


def test_a_healthy_sidecar_is_described(store: Store, tmp_path: Path) -> None:
    with sidecar(tmp_path, _Model(), reranker_name="cross-encoder/example") as path:
        report = store.run(socket_path=str(path))
    checks = [c for c in report.checks if c.area == "sidecar"]
    assert [c.name for c in checks] == ["describe"] and checks[0].status == OK
    assert checks[0].data["model"] == "Qwen/Qwen3-Embedding-0.6B" and checks[0].data["device"] == "cuda:0"
    assert checks[0].data["max_tokens"] is None


def test_a_token_bound_is_flagged_as_needing_a_reindex_decision(store: Store, tmp_path: Path) -> None:
    with sidecar(tmp_path, _Model(max_tokens=256)) as path:
        report = store.run(socket_path=str(path))
    flagged = the(report, "sidecar", "token bound")
    assert flagged.status == WARN and flagged.data == {"max_tokens": 256, "reindex_decision_needed": True}
    assert "re-index decision" in flagged.detail
    assert report.ok  # a warning, not a fault: the bound is a decision, not breakage


def test_an_unset_token_bound_raises_no_flag(store: Store, tmp_path: Path) -> None:
    with sidecar(tmp_path, _Model(max_tokens=None)) as path:
        report = store.run(socket_path=str(path))
    assert not [c for c in report.checks if c.name == "token bound"]


def test_a_sidecar_from_before_describe_is_a_warning_not_a_fault(store: Store, tmp_path: Path) -> None:
    with old_sidecar(tmp_path) as path:
        report = store.run(socket_path=str(path))
    check = the(report, "sidecar")
    assert check.status == WARN and "predates" in check.detail
    assert report.ok


def test_a_sidecar_built_from_other_code_is_a_warning_that_points_at_its_source(
    store: Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import severian.infrastructure.embedding_daemon as daemon_module

    monkeypatch.setattr(daemon_module, "_build_version", lambda: "0.3.4")
    with sidecar(tmp_path, _Model()) as path:
        report = store.run(socket_path=str(path))
    check = the(report, "sidecar", "build")
    assert check.status == WARN and check.data["sidecar_build"] == "0.3.4" and check.data["source"]


def test_a_memory_ceiling_the_models_alone_exceed_is_a_warning(store: Store, tmp_path: Path) -> None:
    from severian.infrastructure.sidecar_guard import GpuGuard

    guard = GpuGuard(100, memory_mib=lambda: 5000.0, release=lambda: None)
    with guard.serialised():
        pass  # one settle: over the ceiling, release does not help
    with sidecar(tmp_path, _Model(), guard=guard) as path:
        report = store.run(socket_path=str(path))
    assert the(report, "sidecar", "memory ceiling").status == WARN


# -- it reads and changes nothing --------------------------------------------------------------


def snapshot(store: Store) -> dict[str, str]:
    """Every file next to the store: its name and a hash of its bytes."""
    return {name: digest for name, (_size, digest) in store.files().items()}


def check_data(report: DoctorReport, area: str, name: str | None = None) -> dict[str, Any]:
    data: dict[str, Any] = the(report, area, name).data
    return data


def test_the_fixture_store_is_in_wal_mode_so_the_cold_store_cases_below_mean_what_they_say(store: Store) -> None:
    assert all(doctor._is_wal(path) for path in (store.database, store.fts, store.vectors))
    assert not any(Path(f"{path}{suffix}").exists() for path in (store.database, store.fts, store.vectors)
                   for suffix in ("-wal", "-shm"))


def test_a_cold_store_is_read_through_a_private_copy_and_nothing_is_left_behind(
    store: Store, tmp_path: Path
) -> None:
    before = snapshot(store)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    report = store.run(scratch=scratch)
    assert snapshot(store) == before  # not a byte changed and no -wal or -shm created
    assert list(scratch.iterdir()) == []  # the copy is gone
    for area in ("jobs", "index", "store"):
        assert check_data(report, area)["read"]["mode"] == "private copy"
    assert check_data(report, "recall", "ledger")["read"]["mode"] == "private copy"
    assert the(report, "index").status == OK


def test_a_faulty_cold_store_is_still_left_exactly_as_it_was(store: Store, tmp_path: Path) -> None:
    dead_letter_one_job(store)
    with closing(sqlite3.connect(store.fts)) as connection:
        connection.execute("DELETE FROM memory_fts WHERE rowid = (SELECT min(rowid) FROM memory_fts)")
        connection.commit()
    assert not Path(f"{store.fts}-wal").exists()
    before = snapshot(store)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    report = store.run(scratch=scratch)
    assert not report.ok and snapshot(store) == before and list(scratch.iterdir()) == []


@contextmanager
def live(store: Store) -> Iterator[list[sqlite3.Connection]]:
    """Connections a running service would hold: they keep every ``-wal`` and ``-shm`` in place."""
    connections = [sqlite3.connect(path) for path in (store.database, store.fts, store.vectors)]
    for connection in connections:
        connection.execute("PRAGMA wal_autocheckpoint=0")
        connection.execute("SELECT count(*) FROM sqlite_master").fetchone()
    try:
        yield connections
    finally:
        for connection in connections:
            connection.close()


def test_a_live_store_is_read_in_place_creating_nothing_and_sees_rows_not_yet_checkpointed(
    store: Store, tmp_path: Path
) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with live(store) as (writer, _fts, _vec):
        writer.execute(f"UPDATE records SET status = 'pending' WHERE id = {FIRST_JOB}")
        writer.commit()  # lives only in the -wal: the main file is untouched
        names = {path.name for path in store.database.parent.iterdir()}
        main_files = {name: digest for name, digest in snapshot(store).items() if not name.endswith(("-wal", "-shm"))}
        report = store.run(scratch=scratch)
        assert {path.name for path in store.database.parent.iterdir()} == names  # no file created
        assert {n: d for n, d in snapshot(store).items() if not n.endswith(("-wal", "-shm"))} == main_files
    assert list(scratch.iterdir()) == []  # nothing was copied
    assert check_data(report, "jobs")["read"]["mode"] == "in place"
    assert sum(check_data(report, "jobs")["pending_by_kind"].values()) == 1  # the row only the -wal held


def test_a_crashed_store_with_a_wal_but_no_shm_is_read_with_its_wal(store: Store, tmp_path: Path) -> None:
    """A dead service leaves ``-wal`` rows nothing has checkpointed; a copy of the main file alone would miss them."""
    crashed = tmp_path / "crashed"
    crashed.mkdir()
    with live(store) as (writer, _fts, _vec):
        writer.execute(f"UPDATE records SET status = 'pending' WHERE id = {FIRST_JOB}")
        writer.commit()
        for path in (store.database, store.fts, store.vectors):
            shutil.copyfile(path, crashed / path.name)
            if Path(f"{path}-wal").exists():
                shutil.copyfile(f"{path}-wal", crashed / f"{path.name}-wal")
    assert (crashed / "s.db-wal").exists() and not (crashed / "s.db-shm").exists()
    before = {path.name: path.read_bytes() for path in crashed.iterdir()}
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    report = run_doctor(crashed / "s.db", crashed / "s.fts", crashed / "s.vec", now=NOW, scratch=scratch)
    assert check_data(report, "jobs")["read"]["mode"] == "private copy"
    assert sum(check_data(report, "jobs")["pending_by_kind"].values()) == 1  # the row only the -wal held
    assert {path.name: path.read_bytes() for path in crashed.iterdir()} == before  # and nothing was created or changed
    assert list(scratch.iterdir()) == []


def test_a_cold_and_a_live_store_give_the_same_report(store: Store, tmp_path: Path) -> None:
    cold = store.run(scratch=tmp_path)
    with live(store):
        warm = store.run(scratch=tmp_path)

    def verdicts(report: DoctorReport) -> list[tuple[str, str, str]]:
        return [(c.area, c.name, c.status) for c in report.checks]

    assert verdicts(cold) == verdicts(warm)
    assert cold.to_dict()["verdict"] == warm.to_dict()["verdict"]
    for area in ("jobs", "index", "store"):
        assert check_data(cold, area)["read"]["mode"] == "private copy"
        assert check_data(warm, area)["read"]["mode"] == "in place"


def test_when_no_copy_can_be_made_it_reads_in_place_and_says_what_that_may_leave(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(_source: Path, _target: Path) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(doctor, "_copy", refuse)
    report = store.run()
    read = check_data(report, "index")["read"]
    assert read["mode"] == "in place" and "could not be made" in read["why"] and "-wal" in read["why"]
    assert the(report, "index").status == OK  # it still answered


def test_a_scratch_folder_that_cannot_be_made_also_falls_back_in_place(store: Store, tmp_path: Path) -> None:
    missing = tmp_path / "no-such-folder"
    report = store.run(scratch=missing)
    assert check_data(report, "index")["read"]["mode"] == "in place"
    assert the(report, "index").status == OK


def test_the_private_copy_is_removed_when_the_read_fails_halfway(
    store: Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("the audit failed")

    monkeypatch.setattr(doctor, "audit_store", explode)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    report = store.run(scratch=scratch)
    assert the(report, "jobs").status == NOT_RUN and list(scratch.iterdir()) == []


def test_the_private_copy_is_removed_when_the_process_is_terminated(store: Store, tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    code = (
        "import os, signal\n"
        "from pathlib import Path\n"
        "from severian.infrastructure.doctor import readable_store\n"
        f"with readable_store(Path({str(store.database)!r}), Path({str(store.fts)!r}), Path({str(store.vectors)!r}),"
        f" scratch=Path({str(scratch)!r})) as (paths, note):\n"
        "    assert note['mode'] == 'private copy' and all(p.exists() for p in paths)\n"
        "    os.kill(os.getpid(), signal.SIGTERM)\n"
        "    raise SystemExit('the signal was not delivered')\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 143, done.stderr
    assert list(scratch.iterdir()) == []


def test_a_copy_is_private_to_the_user(store: Store, tmp_path: Path) -> None:
    seen: list[int] = []
    real = doctor._copy

    def spy(source: Path, target: Path) -> None:
        seen.append(target.parent.stat().st_mode & 0o777)
        real(source, target)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(doctor, "_copy", spy)
        store.run(scratch=tmp_path)
    assert seen and set(seen) == {0o700}


def test_the_doctor_leaves_the_sidecar_alone_too(store: Store, tmp_path: Path) -> None:
    with sidecar(tmp_path, _Model()) as path:
        before = (path.stat().st_mode, path.stat().st_ino)
        store.run(socket_path=str(path), scratch=tmp_path)
        assert (path.stat().st_mode, path.stat().st_ino) == before


# -- the command -------------------------------------------------------------------------------


def flags(store: Store) -> list[str]:
    return ["--database", str(store.database), "--fts", str(store.fts), "--vectors", str(store.vectors)]


def test_the_command_prints_the_report_and_exits_zero_when_nothing_is_broken(store: Store) -> None:
    result = CliRunner().invoke(cli, ["doctor", *flags(store)])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["format"] == "severian-doctor-v1" and payload["ok"] is True
    assert {c["area"] for c in payload["checks"]} == {"versions", "sidecar", "jobs", "index", "store", "recall"}


def test_the_command_exits_one_when_a_fault_is_found(store: Store) -> None:
    dead_letter_one_job(store)
    result = CliRunner().invoke(cli, ["doctor", *flags(store)])
    assert result.exit_code == 1
    assert json.loads(result.output)["ok"] is False


def test_the_command_takes_the_socket_from_the_flag_or_the_environment(
    store: Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with sidecar(tmp_path, _Model()) as path:
        by_flag = json.loads(CliRunner().invoke(cli, ["doctor", *flags(store), "--socket", str(path)]).output)
        monkeypatch.setenv("SEVERIAN_EMBED_SOCKET", str(path))
        by_env = json.loads(CliRunner().invoke(cli, ["doctor", *flags(store)]).output)
    for payload in (by_flag, by_env):
        assert [c["status"] for c in payload["checks"] if c["area"] == "sidecar"] == [OK]


def test_the_command_with_a_missing_store_file_exits_zero_and_says_not_run(store: Store) -> None:
    store.vectors.unlink()
    result = CliRunner().invoke(cli, ["doctor", *flags(store)])
    assert result.exit_code == 0, result.output
    statuses = {c["area"]: c["status"] for c in json.loads(result.output)["checks"]}
    assert statuses["index"] == NOT_RUN and statuses["jobs"] == NOT_RUN


def test_the_command_makes_its_private_copy_under_the_users_cache_not_tmp(
    store: Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B-5: a cold store is copied before it is read. `/tmp` is RAM on many machines and the live store is over a
    gigabyte, so the command's default is the user's cache folder (`$XDG_CACHE_HOME` or `~/.cache`)."""
    cache = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    used: list[Path | None] = []
    real_mkdtemp = doctor.tempfile.mkdtemp

    def watching_mkdtemp(*args: Any, **kwargs: Any) -> str:
        used.append(kwargs.get("dir"))
        return real_mkdtemp(*args, **kwargs)

    monkeypatch.setattr(doctor.tempfile, "mkdtemp", watching_mkdtemp)
    result = CliRunner().invoke(cli, ["doctor", *flags(store)])
    assert result.exit_code == 0, result.output
    assert used and used[0] is not None and Path(used[0]).is_relative_to(cache), used
    assert list(Path(used[0]).iterdir()) == []  # the private copy is gone


def test_the_command_takes_a_scratch_folder(store: Store, tmp_path: Path) -> None:
    scratch = tmp_path / "chosen"
    scratch.mkdir()
    result = CliRunner().invoke(cli, ["doctor", *flags(store), "--scratch", str(scratch)])
    assert result.exit_code == 0, result.output
    assert list(scratch.iterdir()) == []


# -- the turn index and the recall line (final fix batch, 11/12) --------------------------------------


def test_the_index_check_says_whether_the_turn_index_is_on(store: Store) -> None:
    off = the(store.run(), "index")
    assert off.data["turn_index"] == {"certified": False, "certified_at": None}
    assert "turn index off" in off.detail
    edit_store(store, "INSERT INTO memory_sources_state (completed_at) VALUES ('2026-12-11T11:05:02+00:00')")
    on = the(store.run(), "index")
    assert on.data["turn_index"] == {"certified": True, "certified_at": "2026-12-11T11:05:02+00:00"}
    assert "turn index on" in on.detail and on.status == OK


def test_the_recall_line_is_not_a_stale_promise(store: Store) -> None:
    detail = the(store.run(), "recall", "timings").detail
    assert "branches merge" not in detail
    assert "last_recall_timings" in detail and "SEVERIAN_RECALL_DEADLINE_MS" in detail


# -- the recall ledger section (batch 2, 20/12) -----------------------------------------------------


def add_audit(store: Store, action: str, metadata: dict[str, Any], *, at: datetime,
              recall_id: str | None = None) -> str:
    """Append one audit event the way the ledger's writer does, with a chosen time."""
    event = AuditEvent(scope=SCOPE, action=action, target_id=recall_id or str(uuid.uuid4()), metadata=metadata,
                       created_at=at)
    with closing(sqlite3.connect(store.database)) as connection:
        connection.execute(
            "INSERT INTO records (id, record_type, tenant_id, profile_id, collection_id, agent_id, session_id, payload)"
            " VALUES (?, 'audit', ?, ?, ?, ?, ?, ?)",
            (event.id, SCOPE.tenant_id, SCOPE.profile_id, SCOPE.collection_id, SCOPE.agent_id, SCOPE.session_id,
             json.dumps(event.model_dump(mode="json"))),
        )
        connection.commit()
    return event.id


def seed_recalls(store: Store) -> None:
    """In the last 7 days: r1 delivered 3 items and 1 was used; r2 delivered 0. Ten days ago: r3, outside the window."""
    add_audit(store, "recall.delivered",
              {"ids": ["m1", "m2", "m3"], "items": 3, "chars": 120, "query_sha": "a" * 16, "session": "s"},
              at=NOW - timedelta(days=1), recall_id="r1")
    add_audit(store, "recall.used", {"used": ["m1"], "delivered": 3}, at=NOW - timedelta(days=1), recall_id="r1")
    add_audit(store, "recall.delivered",
              {"ids": [], "items": 0, "chars": 0, "query_sha": "b" * 16, "session": "s"},
              at=NOW - timedelta(days=2), recall_id="r2")
    add_audit(store, "recall.used", {"used": [], "delivered": 0}, at=NOW - timedelta(days=2), recall_id="r2")
    add_audit(store, "recall.delivered",
              {"ids": ["m9"], "items": 5, "chars": 50, "query_sha": "c" * 16, "session": "s"},
              at=NOW - timedelta(days=10), recall_id="r3")
    add_audit(store, "recall.used", {"used": ["m9"], "delivered": 5}, at=NOW - timedelta(days=10), recall_id="r3")


def test_the_recall_section_counts_deliveries_uses_empties_and_per_day(store: Store) -> None:
    seed_recalls(store)
    check = the(store.run(), "recall", "ledger")
    assert check.status == OK
    data = check.data
    assert data["days"] == 7
    assert data["recalls"] == 2 and data["items_delivered"] == 3
    assert data["recalls_with_any_used"] == 1 and data["items_used"] == 1
    assert data["empty_recalls"] == 1 and data["empty_rate"] == 0.5 and data["deadline_hits"] == "not recorded"
    per_day = {entry["date"]: entry for entry in data["per_day"]}
    assert set(per_day) == {f"2026-12-{day:02d}" for day in range(3, 11)}
    assert per_day["2026-12-09"] == {"date": "2026-12-09", "recalls": 1, "items": 3, "items_used": 1}
    assert per_day["2026-12-08"] == {"date": "2026-12-08", "recalls": 1, "items": 0, "items_used": 0}
    assert per_day["2026-12-10"]["recalls"] == 0
    assert "2 recall" in check.detail and "3 item" in check.detail and "1 recall" in check.detail
    assert "undercounts" in check.detail and "not recorded" in check.detail and "2026-12-09" in check.detail


def test_the_recall_section_honours_days_and_the_window_is_inclusive(store: Store) -> None:
    seed_recalls(store)
    one = the(store.run(days=1), "recall", "ledger")
    assert one.data["days"] == 1 and one.data["recalls"] == 1 and one.data["items_delivered"] == 3
    assert one.data["recalls_with_any_used"] == 1 and one.data["items_used"] == 1
    assert one.data["empty_recalls"] == 0 and one.data["empty_rate"] == 0.0
    assert {entry["date"] for entry in one.data["per_day"]} == {"2026-12-09", "2026-12-10"}


def test_the_recall_section_says_none_when_nothing_was_recorded(store: Store) -> None:
    check = the(store.run(), "recall", "ledger")
    assert check.status == OK and check.data["recalls"] == 0 and check.data["items_delivered"] == 0
    assert check.data["empty_rate"] is None and check.data["deadline_hits"] == "not recorded"
    assert check.data["per_day"] and all(entry["recalls"] == 0 for entry in check.data["per_day"])
    assert "no recalls" in check.detail and "undercounts" in check.detail and "not recorded" in check.detail


def test_the_recall_section_leaves_a_cold_store_untouched(store: Store, tmp_path: Path) -> None:
    seed_recalls(store)
    before = snapshot(store)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    report = store.run(scratch=scratch)
    assert snapshot(store) == before and list(scratch.iterdir()) == []
    ledger = check_data(report, "recall", "ledger")
    assert ledger["read"]["mode"] == "private copy" and ledger["recalls"] == 2


def test_the_doctor_command_takes_days(store: Store) -> None:
    moment = datetime.now(UTC)
    add_audit(store, "recall.delivered",
              {"ids": ["m1"], "items": 1, "chars": 10, "query_sha": "a" * 16, "session": "s"},
              at=moment - timedelta(hours=1), recall_id="recent")
    add_audit(store, "recall.delivered",
              {"ids": ["m2"], "items": 2, "chars": 20, "query_sha": "b" * 16, "session": "s"},
              at=moment - timedelta(days=3), recall_id="older")
    result = CliRunner().invoke(cli, ["doctor", *flags(store), "--days", "1"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    ledger = next(c for c in payload["checks"] if c["area"] == "recall" and c["name"] == "ledger")
    assert ledger["data"]["days"] == 1 and ledger["data"]["recalls"] == 1
