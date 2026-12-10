"""Fail-closed Unix-socket client for the pinned Qwen embedding space.

``RemoteQwenEmbedding`` deliberately subclasses :class:`QwenEmbedding` so the
embedding registry recognises it as the exact same pinned Qwen vector space.
Only the transport changes: vectors are produced by the local sidecar, not by a
second in-process model.  A transport error is never converted to another
embedding provider.
"""

from __future__ import annotations

import json
import logging
import math
import os
import socket
import stat
import time
from pathlib import Path
from typing import Any

from severian.infrastructure.qwen_embedding import QwenEmbedding
from severian.infrastructure.sidecar_guard import CALLER_LABEL_ENV, valid_caller_label

logger = logging.getLogger(__name__)

MAX_REQUEST_BYTES = 64 * 1024
# A rerank request carries up to a pool of candidate texts, so it gets its own larger budget; each text is cut to
# about what the cross-encoder reads anyway (512 tokens), then shortened further only if the request is still too big.
RERANK_REQUEST_BYTES = 256 * 1024
RERANK_TEXT_CHARS = 2000
# Encode cost scales linearly with characters (~1.3ms/char pinned CPU): texts
# beyond this cap cannot complete inside any sane socket timeout. 0.6.4: a longer
# text is CUT to its first MAX_TEXT_CHARS characters (deterministically, the same
# cut for documents and queries) instead of refused. Refusing it dropped the
# memory's vector, and a refused text inside a scope rebuild emptied the whole
# scope (20/11/2026). Texts at or under the cap are sent unchanged, so existing
# vectors and the space fingerprint stay valid.
MAX_TEXT_CHARS = 8000
# Linear backoff between transport retries: 0.25s, 0.5s, 0.75s, ...
_RETRY_BACKOFF_SECONDS = 0.25


def _encoded(payload: dict[str, Any]) -> bytes:
    try:
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
    except (TypeError, ValueError) as exc:  # defensive: payload is internal
        raise RemoteEmbeddingTransportError("remote Qwen request could not be encoded") from exc


class RemoteEmbeddingTransportError(RuntimeError):
    """The required local embedding sidecar is unavailable or invalid.

    Common base for every remote-embedding failure so existing ``except``
    handlers keep working unchanged.  Operators that need finer granularity
    catch :class:`RemoteEmbeddingConnectError`,
    :class:`RemoteEmbeddingTimeoutError` or
    :class:`RemoteEmbeddingProtocolError` instead.
    """


class RemoteEmbeddingConnectError(RemoteEmbeddingTransportError):
    """The sidecar socket could not be reached (missing, refused, not listening)."""


class RemoteEmbeddingTimeoutError(RemoteEmbeddingTransportError):
    """The sidecar did not respond within the configured socket timeout."""


class RemoteEmbeddingProtocolError(RemoteEmbeddingTransportError):
    """The sidecar returned a malformed or rejected response."""


class RemoteEmbeddingTextTooLongError(ValueError):
    """Kept for callers that still catch it; since 0.6.4 the client cuts long texts instead of raising."""


def cut_to_limit(text: str) -> str:
    """The deterministic cut applied to every text before encoding (0.6.4)."""
    return text if len(text) <= MAX_TEXT_CHARS else text[:MAX_TEXT_CHARS]


def _validated_absolute_socket_path(socket_path: str | Path) -> Path:
    path = Path(socket_path)
    if not path.is_absolute():
        raise ValueError("remote Qwen embedding socket path must be absolute")
    return path


def _caller_from_env() -> str | None:
    """``SEVERIAN_CALLER_LABEL``: the name this process gives the sidecar for its request counts; None when unset.

    A malformed value is ignored with a warning that does not repeat it. The label is sent only when set, so a
    sidecar that predates it (it rejects the extra key) keeps working until an operator sets the variable.
    """
    raw = os.environ.get(CALLER_LABEL_ENV, "").strip()
    if not raw:
        return None
    if not valid_caller_label(raw):
        logger.warning(
            "%s is not a valid caller label (1 to 32 letters, digits, '.', '_' or '-'); none is sent", CALLER_LABEL_ENV
        )
        return None
    return raw


class RemoteQwenEmbedding(QwenEmbedding):
    """The exact Qwen embedding contract served by one local sidecar.

    Metadata is inherited from :class:`QwenEmbedding`, intentionally preserving
    the existing index fingerprint.  This provider never calls the inherited
    local model loader or its explicit hash fallback.
    """

    def __init__(
        self,
        socket_path: str | Path,
        *,
        timeout_seconds: float = 5.0,
        max_attempts: int = 3,
        caller: str | None = None,
    ) -> None:
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0.0:
            raise ValueError("remote Qwen timeout_seconds must be finite and positive")
        if not isinstance(max_attempts, int) or max_attempts < 1:
            raise ValueError("remote Qwen max_attempts must be a positive integer")
        if caller is not None and not valid_caller_label(caller):
            raise ValueError("remote Qwen caller label must be 1 to 32 letters, digits, '.', '_' or '-'")
        super().__init__()
        self.socket_path = _validated_absolute_socket_path(socket_path)
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max_attempts
        # R-2: the name the sidecar counts this caller's requests under. None (the default, and what an unset
        # SEVERIAN_CALLER_LABEL gives) sends no label, exactly the requests older clients send.
        self.caller = caller if caller is not None else _caller_from_env()
        # 0.6.4: how many texts this client cut to MAX_TEXT_CHARS (each cut is also logged).
        self.truncated = 0

    def load(self) -> bool:
        """Refuse a local model load: this provider is sidecar-only."""
        raise RemoteEmbeddingTransportError("remote Qwen embedding requires its local sidecar")

    def or_hash(self) -> QwenEmbedding:
        """Reject the inherited explicit hash escape hatch for this selector."""
        raise RemoteEmbeddingTransportError("remote Qwen embedding cannot fall back to hash")

    def health(self) -> bool:
        response = self._request({"op": "health"})
        if response.get("status") != "ready":
            raise RemoteEmbeddingProtocolError("remote Qwen sidecar returned an invalid health response")
        return True

    def describe(self) -> dict[str, Any]:
        """What the sidecar is: model, revision, device, build, GPU memory, request counts (R-2).

        A sidecar older than R-2 answers ``invalid request``, which surfaces here as a protocol error.
        """
        response = self._request({"op": "describe"})
        return {key: value for key, value in response.items() if key != "ok"}

    def encode(self, text: str) -> list[float]:
        return self._encode("encode", text)

    def encode_query(self, text: str) -> list[float]:
        return self._encode("encode_query", text)

    def _encode(self, operation: str, text: str) -> list[float]:
        if not isinstance(text, str):
            raise TypeError("remote Qwen embedding text must be a string")
        if len(text) > MAX_TEXT_CHARS:
            self.truncated += 1
            logger.info(
                "embedding text of %d characters cut to %d (%s; %d cut by this client)",
                len(text), MAX_TEXT_CHARS, operation, self.truncated,
            )
            text = cut_to_limit(text)
        payload: dict[str, Any] = {"op": operation, "text": text}
        if self.caller is not None:
            payload["caller"] = self.caller
        response = self._request(payload)
        return self._validated_vector(response)

    def _request(self, payload: dict[str, Any], limit: int = MAX_REQUEST_BYTES) -> dict[str, Any]:
        encoded = _encoded(payload)
        if len(encoded) > limit:
            raise RemoteEmbeddingTransportError("remote Qwen request exceeds the sidecar limit")
        self._require_private_socket()

        last_exc: Exception | None = None
        for _attempt in range(self.max_attempts):
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                    client.settimeout(self.timeout_seconds)
                    client.connect(str(self.socket_path))
                    client.sendall(encoded)
                    client.shutdown(socket.SHUT_WR)
                    with client.makefile("rb") as stream:
                        response_line = stream.readline(MAX_REQUEST_BYTES + 1)
                break
            except TimeoutError as exc:
                last_exc = exc
                # Transient contention on the single sidecar (burst drains,
                # gateway traffic) surfaces as a timeout; a short backoff and
                # retry absorbs it instead of failing the whole pass. The
                # socket-permission guard above already ran, so retries only
                # cover genuine transport transience.
                if _attempt < self.max_attempts - 1:
                    time.sleep(_RETRY_BACKOFF_SECONDS * (_attempt + 1))
            except OSError as exc:
                last_exc = exc
                if _attempt < self.max_attempts - 1:
                    time.sleep(_RETRY_BACKOFF_SECONDS * (_attempt + 1))
        else:
            if isinstance(last_exc, TimeoutError):
                raise RemoteEmbeddingTimeoutError(
                    "remote Qwen sidecar did not respond within the timeout"
                ) from last_exc
            raise RemoteEmbeddingConnectError(
                "remote Qwen sidecar is unavailable"
            ) from last_exc

        if not response_line or len(response_line) > MAX_REQUEST_BYTES or not response_line.endswith(b"\n"):
            raise RemoteEmbeddingProtocolError("remote Qwen sidecar returned an invalid response")
        try:
            response = json.loads(response_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RemoteEmbeddingProtocolError("remote Qwen sidecar returned invalid JSON") from exc
        if not isinstance(response, dict):
            raise RemoteEmbeddingProtocolError("remote Qwen sidecar returned an invalid response")
        if response.get("ok") is not True:
            raise RemoteEmbeddingProtocolError("remote Qwen sidecar rejected the request")
        return response

    def _require_private_socket(self) -> None:
        try:
            status = os.lstat(self.socket_path)
        except FileNotFoundError:
            # Preserve the normal transport-unavailable failure for a daemon
            # that has not started or has already shut down.
            return
        if not stat.S_ISSOCK(status.st_mode):
            raise RemoteEmbeddingTransportError("remote Qwen socket path is insecure")
        if status.st_uid != os.geteuid() or stat.S_IMODE(status.st_mode) != 0o600:
            raise RemoteEmbeddingTransportError("remote Qwen socket permissions are insecure")

    def _validated_vector(self, response: dict[str, Any]) -> list[float]:
        if "vector" not in response:
            raise RemoteEmbeddingProtocolError("remote Qwen sidecar response is missing vector")
        raw_values = response["vector"]
        if not isinstance(raw_values, list) or len(raw_values) != self.dimension:
            actual = len(raw_values) if isinstance(raw_values, list) else "non-list"
            raise RemoteEmbeddingProtocolError(
                f"remote Qwen sidecar returned {actual} dims, expected {self.dimension}"
            )
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in raw_values):
            raise RemoteEmbeddingProtocolError("remote Qwen sidecar vector has non-numeric values")
        values = [float(value) for value in raw_values]
        if not all(math.isfinite(value) for value in values):
            raise RemoteEmbeddingProtocolError("remote Qwen sidecar vector contains non-finite values")
        try:
            norm = math.sqrt(math.fsum(value * value for value in values))
        except OverflowError as exc:
            raise RemoteEmbeddingProtocolError("remote Qwen sidecar vector norm overflowed") from exc
        if not math.isfinite(norm) or not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise RemoteEmbeddingProtocolError("remote Qwen sidecar vector is not normalised")
        return values


class RemoteReranker:
    """Cross-encoder scores from the sidecar's one shared CPU model (``SEVERIAN_RERANK_DEVICE=sidecar``).

    Chat-path call: one short attempt. Any failure raises, and ``reranked`` then keeps the original order.
    """

    def __init__(self, socket_path: str | Path, *, timeout_seconds: float = 2.0, caller: str | None = None) -> None:
        self.socket_path = _validated_absolute_socket_path(socket_path)
        self._transport = RemoteQwenEmbedding(
            self.socket_path, timeout_seconds=timeout_seconds, max_attempts=1, caller=caller
        )

    def _payload(self, query: str, texts: list[str], cap: int) -> dict[str, Any]:
        payload: dict[str, Any] = {"op": "rerank", "query": query[:cap], "texts": [t[:cap] for t in texts]}
        if self._transport.caller is not None:
            payload["caller"] = self._transport.caller
        return payload

    def score(self, query: str, texts: list[str]) -> list[float]:
        cap = RERANK_TEXT_CHARS
        payload = self._payload(query, texts, cap)
        while len(_encoded(payload)) > RERANK_REQUEST_BYTES and cap > 64:
            cap //= 2
            payload = self._payload(query, texts, cap)
        scores = self._transport._request(payload, RERANK_REQUEST_BYTES).get("scores")
        if not isinstance(scores, list) or len(scores) != len(texts):
            raise RemoteEmbeddingProtocolError("remote rerank returned the wrong number of scores")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in scores):
            raise RemoteEmbeddingProtocolError("remote rerank returned invalid scores")
        return [float(v) for v in scores]


__all__ = [
    "MAX_REQUEST_BYTES",
    "MAX_TEXT_CHARS",
    "RERANK_REQUEST_BYTES",
    "RERANK_TEXT_CHARS",
    "RemoteEmbeddingConnectError",
    "RemoteEmbeddingProtocolError",
    "RemoteEmbeddingTextTooLongError",
    "RemoteEmbeddingTimeoutError",
    "RemoteEmbeddingTransportError",
    "RemoteQwenEmbedding",
    "RemoteReranker",
    "cut_to_limit",
]
