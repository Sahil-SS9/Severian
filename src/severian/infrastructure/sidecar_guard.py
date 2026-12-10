"""Memory guard for the shared embedding sidecar (R-1).

The sidecar serves every Severian profile and the reranker from one process. It once grew to 7,340 MiB on GPU 1
because up to 16 connections ran model calls at the same time and the CUDA allocator kept every activation buffer it
had grown. With ``SEVERIAN_SIDECAR_GPU_MIB`` set, model calls run one at a time in arrival order and, after any call
that leaves the process above the ceiling, the cached memory is released. Unset, the daemon is unchanged: calls run in
parallel and nothing is released.

The ceiling is measured as the memory the process has reserved from the CUDA allocator
(``torch.cuda.memory_reserved``). ``nvidia-smi`` shows that plus the CUDA context, which this module cannot see.
Nothing here logs text, request contents or exception messages: the sidecar's input is memory content.
"""

from __future__ import annotations

import gc
import logging
import re
import threading
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from severian.application.rerank import positive_int_env

_LOG = logging.getLogger(__name__)
_MIB = 1024 * 1024
GPU_CEILING_ENV = "SEVERIAN_SIDECAR_GPU_MIB"
MAX_TOKENS_ENV = "SEVERIAN_SIDECAR_MAX_TOKENS"
CALLER_LABEL_ENV = "SEVERIAN_CALLER_LABEL"
# R-2: how many distinct caller labels the sidecar keeps counts for; later ones are counted under OTHER_LABEL, so
# a misbehaving client cannot grow the table without bound.
MAX_CALLER_LABELS = 32
UNLABELLED = "unlabelled"
OTHER_LABEL = "other"
_CALLER_LABEL = re.compile(r"[A-Za-z0-9._-]{1,32}")


def valid_caller_label(value: object) -> bool:
    """A caller label is 1 to 32 ASCII letters, digits, dots, underscores or hyphens (a name, never text)."""
    return isinstance(value, str) and _CALLER_LABEL.fullmatch(value) is not None


def gpu_ceiling_mib() -> int | None:
    """``SEVERIAN_SIDECAR_GPU_MIB``: the process's GPU memory ceiling in MiB; None (no guard) when unset or invalid."""
    return positive_int_env(GPU_CEILING_ENV)


def cuda_device_index(device: str | None) -> int | None:
    """The CUDA index named by ``cuda`` or ``cuda:N``; None for any other device."""
    name = (device or "").strip().lower()
    if name == "cuda":
        return 0
    if name.startswith("cuda:") and name[5:].isdigit():
        return int(name[5:])
    return None


def torch_cuda_hooks(device: str) -> tuple[Callable[[], float | None], Callable[[], None]] | None:
    """``(memory_mib, release)`` for a CUDA device, or None for any other. torch is imported only when called."""
    index = cuda_device_index(device)
    if index is None:
        return None

    def memory_mib() -> float | None:
        import torch

        if not torch.cuda.is_available():
            return None
        return float(torch.cuda.memory_reserved(index)) / _MIB

    def release() -> None:
        import torch

        gc.collect()
        torch.cuda.empty_cache()

    return memory_mib, release


class _FairLock:
    """A lock that gives itself to waiters in arrival order (``threading.Lock`` does not promise that)."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._queue: deque[object] = deque()
        self._held = False

    @property
    def waiting(self) -> int:
        with self._condition:
            return len(self._queue)

    def acquire(self) -> None:
        ticket = object()
        with self._condition:
            self._queue.append(ticket)
            try:
                while self._held or self._queue[0] is not ticket:
                    self._condition.wait()
            except BaseException:
                self._queue.remove(ticket)  # an interrupted waiter must not block the ones behind it
                self._condition.notify_all()
                raise
            self._queue.popleft()
            self._held = True

    def release(self) -> None:
        with self._condition:
            self._held = False
            self._condition.notify_all()


class GpuGuard:
    """One model call at a time, in arrival order; a call that leaves the process over the ceiling frees its cache."""

    def __init__(
        self, ceiling_mib: int, *, memory_mib: Callable[[], float | None], release: Callable[[], None]
    ) -> None:
        if ceiling_mib < 1:
            raise ValueError("the GPU memory ceiling must be at least 1 MiB")
        self.ceiling_mib = ceiling_mib
        self._memory_mib = memory_mib
        self._release = release
        self._lock = _FairLock()
        self._releases = 0
        self._still_over = 0
        self._warned: set[str] = set()

    @property
    def waiting(self) -> int:
        """How many calls are queued behind the one running."""
        return self._lock.waiting

    def stats(self) -> dict[str, int]:
        return {
            "ceiling_mib": self.ceiling_mib,
            "releases": self._releases,
            "still_over_after_release": self._still_over,
        }

    @contextmanager
    def serialised(self) -> Iterator[None]:
        """Hold the one model slot for the duration; settle the memory before giving the slot up."""
        self._lock.acquire()
        try:
            yield
        finally:
            try:
                self._settle()
            finally:
                self._lock.release()

    def _settle(self) -> None:
        # Runs inside the slot, so the next call cannot start while memory is being released.
        try:
            used = self._memory_mib()
        except Exception:  # noqa: BLE001 - the guard must never break a request
            self._warn_once("probe", "sidecar GPU memory could not be read; the ceiling is not enforced")
            return
        if used is None or used <= self.ceiling_mib:
            return
        try:
            self._release()
        except Exception:  # noqa: BLE001
            self._warn_once("release", "sidecar GPU memory could not be released")
            return
        self._releases += 1
        try:
            after = self._memory_mib()
        except Exception:  # noqa: BLE001
            return
        if after is not None and after > self.ceiling_mib:
            self._still_over += 1
            self._warn_once(
                "over", "sidecar GPU memory is still above its ceiling after a release (the loaded models exceed it)"
            )

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            _LOG.warning(message)


class RequestCounts:
    """Requests the sidecar served, by caller label and operation (R-2). Counts only: never text, never a payload."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: dict[str, dict[str, int]] = {}

    def record(self, label: str | None, operation: str) -> None:
        name = label or UNLABELLED
        with self._lock:
            if name not in self._counts:
                named = len(self._counts) - (1 if OTHER_LABEL in self._counts else 0)
                if named >= MAX_CALLER_LABELS:
                    name = OTHER_LABEL
            per_operation = self._counts.setdefault(name, {})
            per_operation[operation] = per_operation.get(operation, 0) + 1

    def snapshot(self) -> dict[str, dict[str, int]]:
        with self._lock:
            return {name: dict(per_operation) for name, per_operation in self._counts.items()}


def guard_from_env(device: str) -> GpuGuard | None:
    """The guard ``SEVERIAN_SIDECAR_GPU_MIB`` asks for on ``device``; None when unset or the device is not CUDA."""
    ceiling = gpu_ceiling_mib()
    if ceiling is None:
        return None
    hooks = torch_cuda_hooks(device)
    if hooks is None:
        _LOG.warning(
            "%s is set but the sidecar device is %r, not a CUDA device; the ceiling is ignored", GPU_CEILING_ENV, device
        )
        return None
    memory_mib, release = hooks
    return GpuGuard(ceiling, memory_mib=memory_mib, release=release)


__all__ = [
    "CALLER_LABEL_ENV",
    "GPU_CEILING_ENV",
    "MAX_CALLER_LABELS",
    "MAX_TOKENS_ENV",
    "OTHER_LABEL",
    "UNLABELLED",
    "GpuGuard",
    "RequestCounts",
    "cuda_device_index",
    "gpu_ceiling_mib",
    "guard_from_env",
    "torch_cuda_hooks",
    "valid_caller_label",
]
