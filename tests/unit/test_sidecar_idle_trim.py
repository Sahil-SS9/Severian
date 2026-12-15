"""Opt-in idle-only GPU cache release for the sidecar (R-1, stage A).

``SEVERIAN_SIDECAR_IDLE_TRIM_MIB`` is the trim threshold in MiB. With it set (and only alongside
``SEVERIAN_SIDECAR_GPU_MIB``, because the trim runs inside the ceiling guard's slot), a sidecar that has been quiet
for five seconds releases its cached memory once per idle period, above that threshold, and only when no model call
is running or queued. The release is an ``empty_cache`` only: no ``gc.collect``. The ceiling guard is unchanged.
Everything here is offline: no torch, no GPU, injected clock and hooks.
"""

from __future__ import annotations

import gc
import logging
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from typing import cast

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from severian.infrastructure import sidecar_guard  # noqa: E402
from severian.infrastructure.embedding_daemon import EmbeddingSocketDaemon  # noqa: E402
from severian.infrastructure.sidecar_guard import (  # noqa: E402
    GPU_CEILING_ENV,
    IDLE_TRIM_ENV,
    GpuGuard,
    guard_from_env,
    idle_trim_mib,
)


class _FakeGpu:
    """A GPU whose cache grows and empties on release, with separate ceiling and idle release hooks."""

    def __init__(self, weights_mib: float = 1000.0) -> None:
        self.weights_mib = weights_mib
        self.cached_mib = 0.0
        self.events: list[str] = []

    def used_mib(self) -> float:
        return self.weights_mib + self.cached_mib

    def ceiling_release(self) -> None:
        self.events.append("ceiling")

    def idle_release(self) -> None:
        self.events.append("idle")
        self.cached_mib = 0.0


class _Clock:
    """A monotonic clock the test moves by hand; ``script`` feeds exact reads in order when set."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.script: list[float] | None = None

    def __call__(self) -> float:
        if self.script:
            return self.script.pop(0)
        return self.now


def _guard(gpu: _FakeGpu, clock: _Clock, *, trim_mib: int = 1500, after: float = 5.0) -> GpuGuard:
    return GpuGuard(
        7500,
        memory_mib=gpu.used_mib,
        release=gpu.ceiling_release,
        idle_trim_mib=trim_mib,
        idle_release=gpu.idle_release,
        idle_after_seconds=after,
        monotonic=clock,
    )


# --- the switch --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ("", None),
        ("1500", 1500),
        (" 2048 ", 2048),
        ("0", None),
        ("-5", None),
        ("abc", None),
        ("1.5", None),
    ],
)
def test_idle_trim_reads_a_positive_whole_number_of_mib(
    monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: int | None
) -> None:
    monkeypatch.delenv(IDLE_TRIM_ENV, raising=False)
    if raw is not None:
        monkeypatch.setenv(IDLE_TRIM_ENV, raw)
    assert idle_trim_mib() == expected


def test_idle_trim_needs_both_a_threshold_and_a_release_hook() -> None:
    gpu = _FakeGpu()
    with pytest.raises(ValueError, match="both a MiB threshold and a release hook"):
        GpuGuard(7500, memory_mib=gpu.used_mib, release=gpu.ceiling_release, idle_trim_mib=1500)
    with pytest.raises(ValueError, match="both a MiB threshold and a release hook"):
        GpuGuard(7500, memory_mib=gpu.used_mib, release=gpu.ceiling_release, idle_release=gpu.idle_release)
    with pytest.raises(ValueError, match="at least 1 MiB"):
        GpuGuard(
            7500, memory_mib=gpu.used_mib, release=gpu.ceiling_release, idle_trim_mib=0, idle_release=gpu.idle_release
        )


def test_a_trim_without_a_ceiling_is_refused_with_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv(GPU_CEILING_ENV, raising=False)
    monkeypatch.setenv(IDLE_TRIM_ENV, "1500")
    with caplog.at_level(logging.WARNING):
        assert guard_from_env("cuda:0") is None
    assert IDLE_TRIM_ENV in caplog.text and GPU_CEILING_ENV in caplog.text


def test_a_guard_is_built_with_the_idle_trim_when_both_switches_are_set(monkeypatch: pytest.MonkeyPatch) -> None:
    gpu = _FakeGpu()
    hook = gpu.idle_release  # one bound method: two accesses to gpu.idle_release are never the same object
    monkeypatch.setenv(GPU_CEILING_ENV, "7500")
    monkeypatch.setenv(IDLE_TRIM_ENV, "1500")
    monkeypatch.setattr(sidecar_guard, "torch_cuda_hooks", lambda device: (gpu.used_mib, gpu.ceiling_release))
    monkeypatch.setattr(sidecar_guard, "torch_cuda_idle_release", lambda device: hook)
    guard = guard_from_env("cuda:1")
    assert guard is not None
    assert guard._idle_trim_mib == 1500 and guard._idle_release is hook


def test_an_idle_trim_on_a_cpu_sidecar_is_ignored_with_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv(GPU_CEILING_ENV, "7500")
    monkeypatch.setenv(IDLE_TRIM_ENV, "1500")
    with caplog.at_level(logging.WARNING):
        assert guard_from_env("cpu") is None
    assert IDLE_TRIM_ENV in caplog.text


# --- the trim's own rules ----------------------------------------------------------------------


def test_no_trim_until_the_sidecar_has_been_quiet_for_five_seconds() -> None:
    gpu = _FakeGpu()
    gpu.cached_mib = 1500.0  # 2,500 MiB in use, above a 1,500 threshold
    clock = _Clock()
    guard = _guard(gpu, clock)
    guard.maybe_idle_trim()
    clock.now += 4.9
    guard.maybe_idle_trim()
    assert gpu.events == []
    clock.now += 0.2
    guard.maybe_idle_trim()
    assert gpu.events == ["idle"]


def test_one_trim_per_idle_period_and_a_model_call_starts_a_new_period() -> None:
    # 1,600 MiB of weights keeps the process above a 1,500 MiB threshold even after a trim emptied the cache,
    # so the second idle period still has something to release.
    gpu = _FakeGpu(weights_mib=1600.0)
    gpu.cached_mib = 1500.0
    clock = _Clock()
    guard = _guard(gpu, clock)
    clock.now += 6.0
    guard.maybe_idle_trim()
    assert gpu.events == ["idle"]
    clock.now += 20.0  # still quiet: the period was handled, so no second attempt
    guard.maybe_idle_trim()
    assert gpu.events == ["idle"]
    with guard.serialised():  # a model call completes: a new idle period starts
        pass
    assert gpu.events == ["idle"]  # the ceiling guard saw nothing over its 7,500 ceiling
    clock.now += 6.0
    guard.maybe_idle_trim()
    assert gpu.events == ["idle", "idle"]


def test_no_trim_while_the_process_stays_under_the_threshold() -> None:
    gpu = _FakeGpu()
    gpu.cached_mib = 400.0  # 1,400 MiB in use, under a 1,500 threshold
    clock = _Clock()
    guard = _guard(gpu, clock)
    clock.now += 6.0
    guard.maybe_idle_trim()
    assert gpu.events == []


def test_no_trim_while_a_call_holds_the_slot_or_a_call_is_queued() -> None:
    gpu = _FakeGpu()
    gpu.cached_mib = 1500.0
    clock = _Clock()
    guard = _guard(gpu, clock)
    clock.now += 6.0
    holder_inside = threading.Event()
    let_go = threading.Event()

    def _holder() -> None:
        with guard.serialised():
            holder_inside.set()
            assert let_go.wait(timeout=5)

    holder = threading.Thread(target=_holder, daemon=True)
    holder.start()
    assert holder_inside.wait(timeout=2)
    guard.maybe_idle_trim()  # the slot is held: no trim
    assert gpu.events == []
    queued = threading.Thread(target=lambda: guard.serialised().__enter__(), daemon=True)
    queued.start()
    deadline = time.monotonic() + 2
    while guard.waiting < 1 and time.monotonic() < deadline:
        time.sleep(0.005)
    guard.maybe_idle_trim()  # a waiter is queued: the sidecar is not idle
    assert gpu.events == []
    let_go.set()
    holder.join(timeout=5)
    queued.join(timeout=5)


def test_a_waiter_already_queued_ahead_blocks_the_trim_even_when_the_slot_is_free() -> None:
    """The window just after a release: nothing holds the slot, but a call is first in line and has not woken yet.

    Built directly, not raced, so it fails every time the 'nobody is queued' check is missing: the lock is free and one
    ticket is already queued ahead. The trim must neither run nor take the slot from the waiter.
    """
    gpu = _FakeGpu()
    gpu.cached_mib = 1500.0
    clock = _Clock()
    guard = _guard(gpu, clock)
    clock.now += 6.0
    lock = guard._lock
    with lock._condition:
        lock._queue.append(object())  # a call waiting for its turn; the slot itself is free
        assert not lock._held
    guard.maybe_idle_trim()
    assert gpu.events == []
    assert not lock._held, "the trim must not take the slot from the call that is first in line"
    with lock._condition:
        lock._queue.clear()
    guard.maybe_idle_trim()  # with nobody waiting, the same state trims
    assert gpu.events == ["idle"]


def test_the_lock_hands_out_the_free_slot_only_when_nobody_is_queued() -> None:
    lock = sidecar_guard._FairLock()
    with lock._condition:
        lock._queue.append(object())
    assert lock.try_acquire() is False and not lock._held
    with lock._condition:
        lock._queue.clear()
    assert lock.try_acquire() is True and lock._held
    assert lock.try_acquire() is False  # now it is held
    lock.release()
    assert lock.try_acquire() is True


def test_the_idle_time_is_rechecked_under_the_lock() -> None:
    # The pre-lock read sees 6s of quiet; by the time the slot is taken a model call has completed, so the
    # recheck under the same lock sees 0.1s and refuses.
    gpu = _FakeGpu()
    gpu.cached_mib = 1500.0
    clock = _Clock()
    clock.script = [1000.0, 1006.0, 1000.1]  # init, pre-lock check, under-lock recheck
    guard = _guard(gpu, clock)
    guard.maybe_idle_trim()
    assert gpu.events == []


def test_broken_idle_hooks_never_raise_and_never_log_exception_text(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def _cuda_gone() -> None:
        raise RuntimeError("cuda gone")

    def _no_device() -> float:
        raise RuntimeError("no device")

    clock = _Clock()
    broken_probe = GpuGuard(
        7500, memory_mib=_no_device, release=lambda: None, idle_trim_mib=1500, idle_release=_cuda_gone, monotonic=clock
    )
    broken_release = GpuGuard(
        7500,
        memory_mib=lambda: 5000.0,
        release=lambda: None,
        idle_trim_mib=1500,
        idle_release=_cuda_gone,
        monotonic=clock,
    )
    clock.now += 6.0  # both guards have now been quiet for six seconds: the idle period has run
    with caplog.at_level(logging.WARNING):
        for guard in (broken_probe, broken_release):
            guard.maybe_idle_trim()
            guard.maybe_idle_trim()  # the slot was given back: a second attempt is not stuck
    assert caplog.records
    assert "cuda gone" not in caplog.text and "no device" not in caplog.text


def test_the_idle_release_runs_no_garbage_collection(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbid_gc(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("gc.collect ran on the idle path")

    monkeypatch.setattr(gc, "collect", _forbid_gc)
    gpu = _FakeGpu()
    gpu.cached_mib = 1500.0
    clock = _Clock()
    guard = _guard(gpu, clock)
    clock.now += 6.0
    guard.maybe_idle_trim()
    assert gpu.events == ["idle"]  # the injected empty_cache-only hook ran; gc.collect did not


# --- inside the daemon ---------------------------------------------------------------------------


class _TrimCountingGuard:
    """A guard stand-in that counts the daemon's idle-trim calls on the accept-timeout path."""

    def __init__(self) -> None:
        self.trim_calls = 0

    def maybe_idle_trim(self) -> None:
        self.trim_calls += 1

    def serialised(self) -> object:
        return nullcontext()

    def stats(self) -> dict[str, int]:
        return {}


def _bindable_socket(tmp_path: Path, name: str) -> Path:
    """``tmp_path / name``, skipped when it would not fit AF_UNIX's 107-character limit.

    A deep pytest tmp dir (long scratch roots, CI sandboxes) makes the limit bite; the repo's own daemon tests
    fail the same way there. Skipping keeps the suite honest about the environment instead of blaming the code.
    """
    path = tmp_path / name
    if len(str(path)) > 100:
        pytest.skip("the test tmp dir is too deep for an AF_UNIX socket path (environment limit)")
    return path


def test_the_daemon_offers_an_idle_trim_on_every_accept_timeout(tmp_path: Path) -> None:
    sock = _bindable_socket(tmp_path, "idle.sock")
    counter = _TrimCountingGuard()
    guard = cast("GpuGuard", counter)  # duck-typed stand-in: counts the daemon's trim offers
    daemon = EmbeddingSocketDaemon(sock, embedding=object(), guard=guard)
    daemon.start()
    thread = threading.Thread(target=daemon.serve_forever, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 5
        while guard.trim_calls == 0 and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        daemon.close()
        thread.join(timeout=2)
    assert counter.trim_calls > 0


def test_a_daemon_without_a_guard_serves_unchanged(tmp_path: Path) -> None:
    class _Embedding:
        def encode(self, text: str) -> list[float]:
            return [0.0] * 1024 + [1.0]  # placeholder; not used here

    sock = _bindable_socket(tmp_path, "plain.sock")
    daemon = EmbeddingSocketDaemon(sock, embedding=_Embedding(), guard=None)
    daemon.start()
    thread = threading.Thread(target=daemon.serve_forever, daemon=True)
    thread.start()
    try:
        time.sleep(0.5)  # several accept timeouts pass with no guard
        assert daemon.describe()["guard"] is None
    finally:
        daemon.close()
        thread.join(timeout=2)
