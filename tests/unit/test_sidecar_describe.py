"""Sidecar identity (R-2): the ``describe`` request, caller labels and request counts.

``health`` answers only "is it up". After the 2026-12-04 memory growth nobody could say which model, which build, which
device, how much GPU memory, or who was calling. ``describe`` answers that without touching the model and without
taking the model slot, so it still answers while the sidecar is busy. Old clients are unaffected: their requests have
exactly the keys they always had, and a request without a label is counted as ``unlabelled``.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from severian.infrastructure.embedding_daemon import EmbeddingSocketDaemon  # noqa: E402
from severian.infrastructure.qwen_embedding import QWEN_DIMENSION  # noqa: E402
from severian.infrastructure.remote_qwen_embedding import (  # noqa: E402
    RemoteEmbeddingProtocolError,
    RemoteQwenEmbedding,
    RemoteReranker,
)
from severian.infrastructure.sidecar_guard import MAX_CALLER_LABELS, GpuGuard, valid_caller_label  # noqa: E402


def _unit_vector() -> list[float]:
    values = [0.0] * QWEN_DIMENSION
    values[0] = 1.0
    return values


class _Model:
    """Stands in for the pinned Qwen model: identity attributes plus two encode calls."""

    model_name = "Qwen/Qwen3-Embedding-0.6B"
    revision = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    dimension = QWEN_DIMENSION
    device = "cuda:0"

    def __init__(self) -> None:
        self.fail = False
        self.block = threading.Event()
        self.entered = threading.Event()
        self.block.set()

    def encode(self, text: str) -> list[float]:
        self.entered.set()
        assert self.block.wait(timeout=5)
        if self.fail:
            raise RuntimeError("model down")
        return _unit_vector()

    def encode_query(self, text: str) -> list[float]:
        return self.encode(text)


class _Scorer:
    def score(self, query: str, texts: list[str]) -> list[float]:
        return [0.25] * len(texts)


@contextmanager
def _daemon(path: Path, model: _Model, **options: object) -> Iterator[EmbeddingSocketDaemon]:
    daemon = EmbeddingSocketDaemon(path, embedding=model, **options)  # type: ignore[arg-type]
    daemon.start()
    thread = threading.Thread(target=daemon.serve_forever, daemon=True)
    thread.start()
    try:
        yield daemon
    finally:
        daemon.close()
        thread.join(timeout=1)


def _ask(path: Path, request: dict[str, object]) -> dict[str, object]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(3)
        client.connect(str(path))
        client.sendall(json.dumps(request).encode("utf-8") + b"\n")
        with client.makefile("rb") as stream:
            return json.loads(stream.readline().decode("utf-8"))  # type: ignore[no-any-return]


def test_describe_reports_model_revision_dimension_device_reranker_build_and_memory(tmp_path: Path) -> None:
    path = tmp_path / "d.sock"
    with _daemon(path, _Model(), reranker=_Scorer(), reranker_name="cross-encoder/ms-marco-MiniLM-L6-v2",
                 memory_mib=lambda: 2290.5):
        answer = _ask(path, {"op": "describe"})
    assert answer["ok"] is True
    assert answer["model"] == "Qwen/Qwen3-Embedding-0.6B"
    assert answer["revision"] == "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    assert answer["dimension"] == QWEN_DIMENSION
    assert answer["device"] == "cuda:0"
    assert answer["reranker"] == "cross-encoder/ms-marco-MiniLM-L6-v2"
    assert answer["gpu_mib"] == 2290.5
    assert isinstance(answer["build"], str) and answer["build"]
    assert isinstance(answer["source"], str) and answer["source"].endswith("severian")  # the code actually running
    assert answer["pid"] == os.getpid()
    assert isinstance(answer["started_at"], str) and answer["started_at"].endswith("Z")
    assert answer["requests"] == {}
    assert answer["guard"] is None


def test_describe_says_so_when_there_is_no_reranker_or_no_gpu_reading(tmp_path: Path) -> None:
    path = tmp_path / "n.sock"
    with _daemon(path, _Model()):
        answer = _ask(path, {"op": "describe"})
    assert answer["reranker"] is None
    assert answer["gpu_mib"] is None


def test_a_failing_memory_reading_gives_null_not_an_error(tmp_path: Path) -> None:
    def _broken() -> float:
        raise RuntimeError("no device")

    path = tmp_path / "b.sock"
    with _daemon(path, _Model(), memory_mib=_broken):
        answer = _ask(path, {"op": "describe"})
    assert answer["ok"] is True and answer["gpu_mib"] is None


def test_describe_carries_the_guard_counters_when_a_guard_is_on(tmp_path: Path) -> None:
    guard = GpuGuard(2000, memory_mib=lambda: 100.0, release=lambda: None)
    path = tmp_path / "g.sock"
    with _daemon(path, _Model(), guard=guard):
        answer = _ask(path, {"op": "describe"})
    assert answer["guard"] == {"ceiling_mib": 2000, "releases": 0, "still_over_after_release": 0}


def test_describe_takes_exactly_the_op_key_and_health_is_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "h.sock"
    with _daemon(path, _Model()):
        assert _ask(path, {"op": "describe", "extra": 1}) == {"ok": False, "error": "invalid request"}
        assert _ask(path, {"op": "describe", "caller": "a"}) == {"ok": False, "error": "invalid request"}
        assert _ask(path, {"op": "health"}) == {"ok": True, "status": "ready"}
        assert _ask(path, {"op": "health", "caller": "a"}) == {"ok": False, "error": "invalid request"}


def test_describe_still_answers_while_a_model_call_holds_the_slot(tmp_path: Path) -> None:
    model = _Model()
    model.block.clear()
    guard = GpuGuard(2000, memory_mib=lambda: 100.0, release=lambda: None)
    path = tmp_path / "busy.sock"
    with _daemon(path, model, guard=guard):
        worker = threading.Thread(target=lambda: _ask(path, {"op": "encode", "text": "slow"}), daemon=True)
        worker.start()
        assert model.entered.wait(timeout=2)
        started = time.monotonic()
        answer = _ask(path, {"op": "describe"})
        elapsed = time.monotonic() - started
        model.block.set()
        worker.join(timeout=5)
    assert answer["ok"] is True
    assert elapsed < 1.0


def test_requests_are_counted_per_caller_label_and_operation(tmp_path: Path) -> None:
    path = tmp_path / "c.sock"
    with _daemon(path, _Model(), reranker=_Scorer()):
        _ask(path, {"op": "encode", "text": "a", "caller": "gateway-a"})
        _ask(path, {"op": "encode", "text": "b", "caller": "gateway-a"})
        _ask(path, {"op": "encode_query", "text": "c", "caller": "gateway-a"})
        _ask(path, {"op": "rerank", "query": "q", "texts": ["x", "y"], "caller": "cron.facts"})
        _ask(path, {"op": "encode_query", "text": "d"})  # an old client: no label
        answer = _ask(path, {"op": "describe"})
    assert answer["requests"] == {
        "gateway-a": {"encode": 2, "encode_query": 1},
        "cron.facts": {"rerank": 1},
        "unlabelled": {"encode_query": 1},
    }


def test_a_failed_model_call_is_not_counted_as_served(tmp_path: Path) -> None:
    model = _Model()
    model.fail = True
    path = tmp_path / "f.sock"
    with _daemon(path, model):
        assert _ask(path, {"op": "encode", "text": "a", "caller": "gateway-a"}) == {
            "ok": False,
            "error": "embedding unavailable",
        }
        assert _ask(path, {"op": "describe"})["requests"] == {}


def test_requests_without_a_label_work_exactly_as_before(tmp_path: Path) -> None:
    path = tmp_path / "o.sock"
    with _daemon(path, _Model(), reranker=_Scorer()):
        assert _ask(path, {"op": "encode", "text": "a"})["ok"] is True
        assert _ask(path, {"op": "encode_query", "text": "a"})["ok"] is True
        assert _ask(path, {"op": "rerank", "query": "q", "texts": ["x"]})["ok"] is True
        assert _ask(path, {"op": "encode", "text": "a", "other": 1}) == {"ok": False, "error": "invalid request"}


@pytest.mark.parametrize("label", ["", " ", "a b", "a/b", "é", "x" * 33, 7, None, ["a"]])
def test_a_malformed_caller_label_is_refused_and_not_counted(tmp_path: Path, label: object) -> None:
    path = tmp_path / "m.sock"
    with _daemon(path, _Model()):
        assert _ask(path, {"op": "encode", "text": "a", "caller": label}) == {"ok": False, "error": "invalid request"}
        assert _ask(path, {"op": "describe"})["requests"] == {}


@pytest.mark.parametrize(("label", "ok"), [("a", True), ("Gateway_1.x-2", True), ("x" * 32, True), ("a b", False)])
def test_valid_caller_label(label: str, ok: bool) -> None:
    assert valid_caller_label(label) is ok


def test_label_cardinality_is_bounded(tmp_path: Path) -> None:
    path = tmp_path / "card.sock"
    with _daemon(path, _Model()):
        for number in range(MAX_CALLER_LABELS + 8):
            _ask(path, {"op": "encode", "text": "a", "caller": f"c{number}"})
        requests = _ask(path, {"op": "describe"})["requests"]
    assert isinstance(requests, dict)
    assert len(requests) == MAX_CALLER_LABELS + 1  # the first MAX labels, then everything else under "other"
    assert requests["other"] == {"encode": 8}
    assert "c0" in requests and f"c{MAX_CALLER_LABELS}" not in requests


def test_describe_never_returns_request_text(tmp_path: Path) -> None:
    path = tmp_path / "t.sock"
    with _daemon(path, _Model(), reranker=_Scorer()):
        _ask(path, {"op": "encode", "text": "TOPSECRET-memory-text", "caller": "a"})
        _ask(path, {"op": "rerank", "query": "TOPSECRET-query", "texts": ["TOPSECRET-doc"], "caller": "a"})
        raw = json.dumps(_ask(path, {"op": "describe"}))
    assert "TOPSECRET" not in raw


# --- the client -------------------------------------------------------------------------------------------


@contextmanager
def _recording_server(path: Path, reply: dict[str, object]) -> Iterator[list[dict[str, object]]]:
    seen: list[dict[str, object]] = []
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    os.chmod(path, 0o600)
    server.listen(4)
    server.settimeout(0.2)
    stop = threading.Event()

    def _serve() -> None:
        while not stop.is_set():
            try:
                connection, _ = server.accept()
            except TimeoutError:
                continue
            with connection, connection.makefile("rb") as stream:
                seen.append(json.loads(stream.readline().decode("utf-8")))
                connection.sendall(json.dumps(reply).encode("utf-8") + b"\n")

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    try:
        yield seen
    finally:
        stop.set()
        thread.join(timeout=2)
        server.close()


def test_the_client_describe_returns_the_answer_without_the_ok_flag(tmp_path: Path) -> None:
    path = tmp_path / "cd.sock"
    with _daemon(path, _Model()):
        described = RemoteQwenEmbedding(path).describe()
    assert "ok" not in described and described["model"] == "Qwen/Qwen3-Embedding-0.6B"


def test_the_client_describe_against_an_old_sidecar_is_a_protocol_error(tmp_path: Path) -> None:
    path = tmp_path / "old.sock"
    with _recording_server(path, {"ok": False, "error": "invalid request"}):
        with pytest.raises(RemoteEmbeddingProtocolError):
            RemoteQwenEmbedding(path).describe()


def test_the_client_sends_no_label_unless_one_is_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEVERIAN_CALLER_LABEL", raising=False)
    path = tmp_path / "nl.sock"
    with _recording_server(path, {"ok": True, "vector": _unit_vector()}) as seen:
        RemoteQwenEmbedding(path).encode_query("hello")
    assert seen == [{"op": "encode_query", "text": "hello"}]  # exactly the keys an old sidecar accepts


def test_the_client_sends_its_label(tmp_path: Path) -> None:
    path = tmp_path / "l.sock"
    with _recording_server(path, {"ok": True, "vector": _unit_vector()}) as seen:
        RemoteQwenEmbedding(path, caller="gateway-a").encode("hello")
    assert seen == [{"op": "encode", "text": "hello", "caller": "gateway-a"}]


def test_the_client_reads_its_label_from_the_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEVERIAN_CALLER_LABEL", "cron.facts")
    path = tmp_path / "e.sock"
    with _recording_server(path, {"ok": True, "vector": _unit_vector()}) as seen:
        RemoteQwenEmbedding(path).encode_query("hello")
    assert seen[0]["caller"] == "cron.facts"


def test_a_malformed_environment_label_is_ignored_with_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("SEVERIAN_CALLER_LABEL", "not a label!")
    path = tmp_path / "x.sock"
    with _recording_server(path, {"ok": True, "vector": _unit_vector()}) as seen:
        RemoteQwenEmbedding(path).encode_query("hello")
    assert "caller" not in seen[0]
    assert "SEVERIAN_CALLER_LABEL" in caplog.text and "not a label!" not in caplog.text


def test_a_malformed_label_argument_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="caller label"):
        RemoteQwenEmbedding(tmp_path / "never.sock", caller="has space")


def test_the_reranker_client_sends_the_label_too(tmp_path: Path) -> None:
    path = tmp_path / "rr.sock"
    with _recording_server(path, {"ok": True, "scores": [0.5]}) as seen:
        RemoteReranker(path, caller="gateway-a").score("q", ["a"])
    assert seen == [{"op": "rerank", "query": "q", "texts": ["a"], "caller": "gateway-a"}]


def test_main_gives_the_daemon_its_reranker_name_and_gpu_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from severian.infrastructure import embedding_daemon

    seen: dict[str, object] = {}

    class _NoServe:
        def __init__(self, _path: object, **options: object) -> None:
            seen.update(options)

        def start(self) -> None:
            pass

        def serve_forever(self) -> None:
            pass

        def close(self) -> None:
            pass

    def _reading() -> float:
        return 1.0

    monkeypatch.setenv("SEVERIAN_SIDECAR_DEVICE", "cuda:0")
    monkeypatch.setenv("SEVERIAN_RERANK", "cross-encoder/example")
    monkeypatch.setattr(embedding_daemon, "EmbeddingSocketDaemon", _NoServe)
    monkeypatch.setattr(embedding_daemon, "reranker_from_env", lambda: object())
    monkeypatch.setattr(embedding_daemon, "guard_from_env", lambda device: None)
    monkeypatch.setattr(embedding_daemon, "torch_cuda_hooks", lambda device: (_reading, lambda: None))
    assert embedding_daemon.main(["--socket", str(tmp_path / "m.sock")]) == 0
    assert seen["reranker_name"] == "cross-encoder/example"
    assert seen["memory_mib"] is _reading
