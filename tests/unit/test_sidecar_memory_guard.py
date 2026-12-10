"""Sidecar memory guard (R-1): one model call at a time, a GPU memory ceiling, a token bound.

The shared sidecar once grew to 7,340 MiB on GPU 1 because up to 16 connections ran model calls at the same time and
the CUDA allocator kept every activation buffer it had grown. With ``SEVERIAN_SIDECAR_GPU_MIB`` set, model calls run
one at a time in arrival order, and after any call that leaves the process above the ceiling the cached memory is
released. Unset, the daemon behaves exactly as before (parallel calls, nothing released); the existing
``test_daemon_serves_parallel_clients_without_serial_timeout`` pins that.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
import types
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from severian.infrastructure import sidecar_guard  # noqa: E402
from severian.infrastructure.embedding_daemon import EmbeddingSocketDaemon, sidecar_max_tokens  # noqa: E402
from severian.infrastructure.qwen_embedding import QWEN_DIMENSION, QwenEmbedding  # noqa: E402
from severian.infrastructure.remote_qwen_embedding import RemoteQwenEmbedding, RemoteReranker  # noqa: E402
from severian.infrastructure.sidecar_guard import GpuGuard, _FairLock, gpu_ceiling_mib, guard_from_env  # noqa: E402


class _PretendGpu:
    """A GPU whose cache grows by whatever a call asks for and empties on release."""

    def __init__(self, weights_mib: float = 1000.0) -> None:
        self.weights_mib = weights_mib
        self.cached_mib = 0.0
        self.events: list[str] = []

    def used_mib(self) -> float:
        return self.weights_mib + self.cached_mib

    def release(self) -> None:
        self.events.append("release")
        self.cached_mib = 0.0

    def guard(self, ceiling_mib: int) -> GpuGuard:
        return GpuGuard(ceiling_mib, memory_mib=self.used_mib, release=self.release)


def _unit_vector() -> list[float]:
    values = [0.0] * QWEN_DIMENSION
    values[0] = 1.0
    return values


# --- the guard on its own ---------------------------------------------------------------------------------


def test_calls_run_one_at_a_time_while_the_rest_wait() -> None:
    gpu = _PretendGpu()
    guard = gpu.guard(2000)
    state = {"active": 0, "peak": 0}
    state_lock = threading.Lock()
    barrier = threading.Barrier(8)

    def _call() -> None:
        barrier.wait(timeout=2)
        with guard.serialised():
            with state_lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            time.sleep(0.02)
            with state_lock:
                state["active"] -= 1

    threads = [threading.Thread(target=_call) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert not any(thread.is_alive() for thread in threads)
    assert state["peak"] == 1


def test_waiting_calls_are_served_in_arrival_order() -> None:
    guard = _PretendGpu().guard(2000)
    served: list[int] = []
    holder_inside = threading.Event()
    let_go = threading.Event()

    def _holder() -> None:
        with guard.serialised():
            holder_inside.set()
            assert let_go.wait(timeout=5)

    def _waiter(number: int) -> None:
        with guard.serialised():
            served.append(number)

    first = threading.Thread(target=_holder)
    first.start()
    assert holder_inside.wait(timeout=2)
    waiters = []
    for number in range(1, 6):
        thread = threading.Thread(target=_waiter, args=(number,))
        thread.start()
        waiters.append(thread)
        deadline = time.monotonic() + 2
        while guard.waiting < number and time.monotonic() < deadline:
            time.sleep(0.005)
        assert guard.waiting == number
    let_go.set()
    first.join(timeout=5)
    for thread in waiters:
        thread.join(timeout=5)
    assert served == [1, 2, 3, 4, 5]
    assert guard.waiting == 0


def test_a_late_arrival_cannot_overtake_a_waiter_that_is_already_queued() -> None:
    lock = _FairLock()
    ahead = object()
    lock._queue.append(ahead)  # a waiter that arrived first and has not yet taken the free lock
    got_it = threading.Event()

    def _late() -> None:
        lock.acquire()
        got_it.set()
        lock.release()

    thread = threading.Thread(target=_late, daemon=True)
    thread.start()
    assert not got_it.wait(timeout=0.3), "a late arrival jumped the queue"
    with lock._condition:
        lock._queue.remove(ahead)
        lock._condition.notify_all()
    assert got_it.wait(timeout=2)


def test_cached_memory_is_released_after_a_call_that_pushed_the_process_over_the_ceiling() -> None:
    gpu = _PretendGpu(weights_mib=1000.0)
    guard = gpu.guard(2000)
    with guard.serialised():
        gpu.events.append("call")
        gpu.cached_mib = 1500.0  # 2,500 MiB in use, 500 over
    assert gpu.events == ["call", "release"]
    assert gpu.used_mib() == 1000.0
    assert guard.stats() == {"ceiling_mib": 2000, "releases": 1, "still_over_after_release": 0}


def test_nothing_is_released_while_the_process_stays_under_the_ceiling() -> None:
    gpu = _PretendGpu(weights_mib=1000.0)
    guard = gpu.guard(2000)
    with guard.serialised():
        gpu.cached_mib = 900.0
    assert gpu.events == []
    assert guard.stats()["releases"] == 0


def test_release_also_runs_when_the_call_itself_failed() -> None:
    gpu = _PretendGpu()
    guard = gpu.guard(2000)
    with pytest.raises(RuntimeError, match="model failed"):
        with guard.serialised():
            gpu.cached_mib = 5000.0
            raise RuntimeError("model failed")
    assert gpu.events == ["release"]


def test_a_failing_release_or_probe_never_breaks_the_call_or_the_queue(caplog: pytest.LogCaptureFixture) -> None:
    def _cuda_gone() -> None:
        raise RuntimeError("cuda gone")

    def _no_device() -> float:
        raise RuntimeError("no device")

    broken_release = GpuGuard(100, memory_mib=lambda: 500.0, release=_cuda_gone)
    broken_probe = GpuGuard(100, memory_mib=_no_device, release=lambda: None)
    with caplog.at_level(logging.WARNING):
        for guard in (broken_release, broken_probe):
            with guard.serialised():
                pass
            with guard.serialised():  # the lock was given back: a second call is not stuck
                pass
    assert caplog.records, "a failing hook is reported"
    assert "cuda gone" not in caplog.text and "no device" not in caplog.text  # exception text is never logged


def test_a_release_that_cannot_get_under_the_ceiling_is_counted_not_looped() -> None:
    gpu = _PretendGpu(weights_mib=3000.0)  # the weights alone are over the ceiling
    guard = gpu.guard(2000)
    with guard.serialised():
        pass
    with guard.serialised():
        pass
    assert gpu.events == ["release", "release"]  # one release per call, never a retry loop
    assert guard.stats() == {"ceiling_mib": 2000, "releases": 2, "still_over_after_release": 2}


def test_the_slot_is_given_back_even_if_settling_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    guard = _PretendGpu().guard(2000)

    def _broken() -> None:
        raise RuntimeError("settle failed")

    monkeypatch.setattr(guard, "_settle", _broken)
    with pytest.raises(RuntimeError, match="settle failed"):
        with guard.serialised():
            pass
    monkeypatch.undo()  # a later call must still get the slot
    finished = threading.Event()

    def _next_call() -> None:
        with guard.serialised():
            finished.set()

    thread = threading.Thread(target=_next_call, daemon=True)
    thread.start()
    assert finished.wait(timeout=2), "the slot was never given back"


# --- the switches -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ("", None),
        ("2048", 2048),
        (" 3000 ", 3000),
        ("0", None),
        ("-5", None),
        ("abc", None),
        ("1.5", None),
    ],
)
def test_gpu_ceiling_reads_a_positive_whole_number_of_mib(
    monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: int | None
) -> None:
    monkeypatch.delenv("SEVERIAN_SIDECAR_GPU_MIB", raising=False)
    if raw is not None:
        monkeypatch.setenv("SEVERIAN_SIDECAR_GPU_MIB", raw)
    assert gpu_ceiling_mib() == expected


@pytest.mark.parametrize(("raw", "expected"), [(None, None), ("512", 512), ("0", None), ("x", None)])
def test_sidecar_token_bound_is_off_unless_set(
    monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: int | None
) -> None:
    monkeypatch.delenv("SEVERIAN_SIDECAR_MAX_TOKENS", raising=False)
    if raw is not None:
        monkeypatch.setenv("SEVERIAN_SIDECAR_MAX_TOKENS", raw)
    assert sidecar_max_tokens() == expected


def test_no_guard_is_built_when_the_ceiling_is_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEVERIAN_SIDECAR_GPU_MIB", raising=False)
    assert guard_from_env("cuda:0") is None


def test_a_guard_is_built_from_the_ceiling_and_the_device_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    gpu = _PretendGpu()
    asked: list[str] = []

    def _hooks(device: str) -> tuple[Callable[[], float | None], Callable[[], None]]:
        asked.append(device)
        return gpu.used_mib, gpu.release

    monkeypatch.setenv("SEVERIAN_SIDECAR_GPU_MIB", "2500")
    monkeypatch.setattr(sidecar_guard, "torch_cuda_hooks", _hooks)
    guard = guard_from_env("cuda:1")
    assert guard is not None and guard.stats()["ceiling_mib"] == 2500
    assert asked == ["cuda:1"]


def test_a_ceiling_on_a_cpu_sidecar_is_ignored_with_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("SEVERIAN_SIDECAR_GPU_MIB", "2500")
    with caplog.at_level(logging.WARNING):
        assert guard_from_env("cpu") is None
    assert "SEVERIAN_SIDECAR_GPU_MIB" in caplog.text


@pytest.mark.parametrize(("device", "index"), [("cuda", 0), ("cuda:0", 0), ("cuda:3", 3), ("cpu", None), ("mps", None)])
def test_cuda_device_index(device: str, index: int | None) -> None:
    assert sidecar_guard.cuda_device_index(device) == index


# --- inside the daemon ------------------------------------------------------------------------------------


class _OverlapProbe:
    """Counts how many model calls are inside the model at once."""

    def __init__(self) -> None:
        self.active = 0
        self.peak = 0
        self._lock = threading.Lock()

    @contextmanager
    def busy(self) -> Iterator[None]:
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            time.sleep(0.05)
            yield
        finally:
            with self._lock:
                self.active -= 1


class _ProbedEmbedding:
    dimension = QWEN_DIMENSION

    def __init__(self, probe: _OverlapProbe, gpu: _PretendGpu | None = None) -> None:
        self.probe = probe
        self.gpu = gpu

    def encode(self, text: str) -> list[float]:
        with self.probe.busy():
            if self.gpu is not None and len(text) > 1000:
                self.gpu.cached_mib += 1500.0  # a long text grows the cache
            return _unit_vector()

    def encode_query(self, text: str) -> list[float]:
        return self.encode(text)


class _ProbedScorer:
    def __init__(self, probe: _OverlapProbe) -> None:
        self.probe = probe

    def score(self, query: str, texts: list[str]) -> list[float]:
        with self.probe.busy():
            return [0.5] * len(texts)


@contextmanager
def _daemon(path: Path, embedding: object, reranker: object | None, guard: GpuGuard | None) -> Iterator[None]:
    daemon = EmbeddingSocketDaemon(path, embedding=embedding, reranker=reranker, guard=guard)
    daemon.start()
    thread = threading.Thread(target=daemon.serve_forever, daemon=True)
    thread.start()
    try:
        yield
    finally:
        daemon.close()
        thread.join(timeout=1)


def _hammer(path: Path, callers: int) -> list[BaseException]:
    """``callers`` clients at once: three out of four encode, the rest rerank."""
    errors: list[BaseException] = []
    barrier = threading.Barrier(callers)

    def _one(number: int) -> None:
        try:
            barrier.wait(timeout=2)
            if number % 4 == 3:
                RemoteReranker(path, timeout_seconds=10).score("q", ["a", "b", "c"])
            else:
                RemoteQwenEmbedding(path, timeout_seconds=10).encode_query("hello")
        except BaseException as exc:  # noqa: BLE001 - surfaced by the assertions
            errors.append(exc)

    threads = [threading.Thread(target=_one, args=(n,)) for n in range(callers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)
    return errors


def test_without_a_guard_model_calls_overlap_as_before(tmp_path: Path) -> None:
    probe = _OverlapProbe()
    with _daemon(tmp_path / "off.sock", _ProbedEmbedding(probe), _ProbedScorer(probe), None):
        assert _hammer(tmp_path / "off.sock", 8) == []
    assert probe.peak > 1


def test_with_a_guard_the_embedding_and_the_reranker_share_one_model_call_at_a_time(tmp_path: Path) -> None:
    probe = _OverlapProbe()
    guard = _PretendGpu().guard(2000)
    with _daemon(tmp_path / "on.sock", _ProbedEmbedding(probe), _ProbedScorer(probe), guard):
        assert _hammer(tmp_path / "on.sock", 12) == []
    assert probe.peak == 1


def test_the_daemon_releases_cached_memory_after_a_request_that_grew_it(tmp_path: Path) -> None:
    probe = _OverlapProbe()
    gpu = _PretendGpu(weights_mib=1000.0)
    guard = gpu.guard(2000)
    path = tmp_path / "grow.sock"
    with _daemon(path, _ProbedEmbedding(probe, gpu), None, guard):
        remote = RemoteQwenEmbedding(path, timeout_seconds=5)
        remote.encode("short")
        assert gpu.events == []
        remote.encode("x" * 5000)
        assert gpu.events == ["release"]
        assert gpu.used_mib() == 1000.0


def test_a_daemon_built_from_the_environment_carries_the_token_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SEVERIAN_SIDECAR_MAX_TOKENS", "512")
    assert EmbeddingSocketDaemon(tmp_path / "t.sock").embedding.max_tokens == 512
    monkeypatch.delenv("SEVERIAN_SIDECAR_MAX_TOKENS")
    assert EmbeddingSocketDaemon(tmp_path / "t2.sock").embedding.max_tokens is None


def test_main_hands_the_guard_from_the_environment_to_the_daemon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from severian.infrastructure import embedding_daemon

    seen: dict[str, object] = {}
    sentinel = object()

    class _NoServe:
        def __init__(self, _path: object, **options: object) -> None:
            seen.update(options)

        def start(self) -> None:
            pass

        def serve_forever(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(embedding_daemon, "EmbeddingSocketDaemon", _NoServe)
    monkeypatch.setattr(embedding_daemon, "reranker_from_env", lambda: None)
    monkeypatch.setattr(embedding_daemon, "guard_from_env", lambda device: sentinel)
    assert embedding_daemon.main(["--socket", str(tmp_path / "main.sock")]) == 0
    assert seen["guard"] is sentinel


# --- the token bound on the model -------------------------------------------------------------------------


class _FakeSentenceTransformer:
    def __init__(self, *_args: object, **_kwargs: object) -> None:
        self.max_seq_length = 32768


def _with_fake_sentence_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = types.ModuleType("sentence_transformers")
    fake.SentenceTransformer = _FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)


def test_a_token_bound_shortens_the_models_input_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    _with_fake_sentence_transformers(monkeypatch)
    embedding = QwenEmbedding(max_tokens=256)
    assert embedding.load() is True
    assert embedding._model is not None and embedding._model.max_seq_length == 256


def test_no_token_bound_leaves_the_models_own_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    _with_fake_sentence_transformers(monkeypatch)
    embedding = QwenEmbedding()
    assert embedding.load() is True
    assert embedding._model is not None and embedding._model.max_seq_length == 32768


def test_a_token_bound_above_the_models_limit_never_raises_it(monkeypatch: pytest.MonkeyPatch) -> None:
    _with_fake_sentence_transformers(monkeypatch)
    embedding = QwenEmbedding(max_tokens=1_000_000)
    assert embedding.load() is True
    assert embedding._model is not None and embedding._model.max_seq_length == 32768
