"""LA-K1: a bounded statement never shares its connection with another caller.

The progress handler that enforces a recall deadline belongs to the CONNECTION, and the index
connections are shared by every thread in the process. Two overlapping callers — the live case: a
prefetch the host has given up on, and the next turn's prefetch or a tool search — would install,
clear and fire each other's handler: one caller's deadline aborts a statement nobody bounded, and
both threads can wedge inside sqlite3. Kensei's PoC, turned into these tests.

The contract: while a handler is installed, the statement runs on a connection of its own. With no
deadline, nothing changes — the index's own connection is used and no handler is ever installed.
"""

from __future__ import annotations

import random
import threading
from pathlib import Path
from typing import Any

from severian.application.retrieval import RecallClock, recall_clock
from severian.domain.models import Memory, Scope
from severian.infrastructure.fts import FTS5Index

SCOPE = Scope(
    tenant_id="t1",
    profile_id="p1",
    collection_id="c1",
    agent_id="a1",
    session_id="s1",
)
WORDS = [f"w{number}" for number in range(400)]


def populated(path: Path, rows: int = 400) -> FTS5Index:
    rng = random.Random(3)
    index = FTS5Index(path)
    index.upsert_many(
        [
            Memory(
                scope=SCOPE,
                kind="fact",
                content=" ".join(rng.choices(WORDS, k=60)),
                source_observation_ids=[f"o{number}"],
                model_id="local/test-model",
                prompt_version="prompt-v1",
                confidence=0.9,
            )
            for number in range(rows)
        ]
    )
    return index


def test_a_bounded_search_uses_its_own_connection(tmp_path: Path) -> None:
    """The bounded statement does not touch the index's shared connection at all."""
    index = populated(tmp_path / "x.fts", rows=20)
    used: list[str] = []

    class RecordingConnection:
        def __init__(self, connection: Any) -> None:
            self._connection = connection

        def execute(self, sql: str, parameters: Any = ()) -> Any:
            used.append(sql)
            return self._connection.execute(sql, parameters)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._connection, name)

    index.connection = RecordingConnection(index.connection)  # type: ignore[assignment]
    index.search(SCOPE, "w1 w2", limit=5)
    assert used, "with no deadline the index's own connection must still be the one used"
    used.clear()
    clock = RecallClock(deadline_ms=60_000)
    with recall_clock(clock):
        index.search(SCOPE, "w1 w2", limit=5)
    assert used == [], f"the bounded statement ran on the shared connection: {used[:2]}"
    assert clock.record()["stopped"] is False
    index.close()


def test_a_bounded_search_does_not_wedge_or_abort_another_caller(tmp_path: Path) -> None:
    """One thread searches under a deadline while another searches with no clock at all."""
    rng = random.Random(3)
    index = populated(tmp_path / "y.fts", rows=400)
    long_query = " ".join(rng.choices(WORDS, k=400))
    short_query = " ".join(rng.choices(WORDS, k=40))
    index.search(SCOPE, short_query, limit=20)  # warm the file cache so the test is about the handler

    stop = threading.Event()
    victim_ok = 0
    victim_errors: list[str] = []

    def victim() -> None:
        nonlocal victim_ok
        while not stop.is_set():
            try:
                index.search(SCOPE, short_query, limit=20)
                victim_ok += 1
            except Exception as error:  # noqa: BLE001 - the test reports whatever reaches the caller
                victim_errors.append(f"{type(error).__name__}: {error}")

    def bounded() -> None:
        for _ in range(5):
            with recall_clock(RecallClock(deadline_ms=20)):
                index.search(SCOPE, long_query, limit=20)

    victim_thread = threading.Thread(target=victim, daemon=True)
    bounded_thread = threading.Thread(target=bounded, daemon=True)
    victim_thread.start()
    bounded_thread.start()
    bounded_thread.join(timeout=45)
    bounded_alive = bounded_thread.is_alive()
    stop.set()
    victim_thread.join(timeout=15)
    victim_alive = victim_thread.is_alive()
    index.close()

    assert not victim_errors, f"another caller's statement was aborted by the deadline: {victim_errors[:3]}"
    assert victim_ok > 0, "the unaffected caller never completed a search"
    assert not bounded_alive, "the bounded caller never returned: it shared its connection"
    assert not victim_alive, "the unaffected caller never returned: it shared the bounded caller's connection"
