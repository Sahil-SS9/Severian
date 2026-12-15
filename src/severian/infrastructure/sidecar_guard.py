"""Memory guard for the shared embedding sidecar (R-1).

The sidecar serves every Severian profile and the reranker from one process. It once grew to 7,340 MiB on GPU 1
because up to 16 connections ran model calls at the same time and the CUDA allocator kept every activation buffer it
had grown. With ``SEVERIAN_SIDECAR_GPU_MIB`` set, model calls run one at a time in arrival order and, after any call
that leaves the process above the ceiling, the cached memory is released. Unset, the daemon is unchanged: calls run in
parallel and nothing is released.

With ``SEVERIAN_SIDECAR_IDLE_TRIM_MIB`` also set — and only alongside the ceiling, because the trim runs inside the
guard's slot — an idle sidecar releases its cached memory too: once it has been quiet for five seconds, at most one
trim runs per idle period, above that threshold, and only when no model call is running or queued. The trim's release
is an ``empty_cache`` only; it never collects garbage. The ceiling guard itself is unchanged by any of it.

The ceiling is measured as the memory the process has reserved from the CUDA allocator
(``torch.cuda.memory_reserved``). ``nvidia-smi`` shows that plus the CUDA context, which this module cannot see.
Nothing here logs text, request contents or exception messages: the sidecar's input is memory content.
"""

from __future__ import annotations

import gc
import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from severian.application.rerank import positive_int_env

_LOG = logging.getLogger(__name__)
_MIB = 1024 * 1024
GPU_CEILING_ENV = "SEVERIAN_SIDECAR_GPU_MIB"
IDLE_TRIM_ENV = "SEVERIAN_SIDECAR_IDLE_TRIM_MIB"
MAX_TOKENS_ENV = "SEVERIAN_SIDECAR_MAX_TOKENS"
CALLER_LABEL_ENV = "SEVERIAN_CALLER_LABEL"
# R-2: how many distinct caller labels the sidecar keeps counts for; later ones are counted under OTHER_LABEL, so
# a misbehaving client cannot grow the table without bound.
MAX_CALLER_LABELS = 32
UNLABELLED = "unlabelled"
OTHER_LABEL = "other"
# The sidecar must be this quiet (no completed model call) before an idle trim is attempted.
IDLE_TRIM_AFTER_SECONDS = 5.0
_CALLER_LABEL = re.compile(r"[A-Za-z0-9._-]{1,32}")


def valid_caller_label(value: object) -> bool:
    """A caller label is 1 to 32 ASCII letters, digits, dots, underscores or hyphens (a name, never text)."""
    return isinstance(value, str) and _CALLER_LABEL.fullmatch(value) is not None


def gpu_ceiling_mib() -> int | None:
    """``SEVERIAN_SIDECAR_GPU_MIB``: the process's GPU memory ceiling in MiB; None (no guard) when unset or invalid."""
    return positive_int_env(GPU_CEILING_ENV)


def idle_trim_mib() -> int | None:
    """``SEVERIAN_SIDECAR_IDLE_TRIM_MIB``: the reserved-memory threshold above which a quiet sidecar releases its
    cached memory once per idle period; None (no idle trim) when unset or invalid."""
    return positive_int_env(IDLE_TRIM_ENV)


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


def torch_cuda_idle_release(device: str) -> Callable[[], None] | None:
    """An ``empty_cache``-only release for idle trims, or None for any other device. torch is imported only when called.

    Unlike the ceiling's release this runs no ``gc.collect()``: an idle trim is a best-effort nudge on a quiet
    sidecar, not worth a full collection's pause.
    """
    if cuda_device_index(device) is None:
        return None

    def idle_release() -> None:
        import torch

        torch.cuda.empty_cache()

    return idle_release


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

    def try_acquire(self) -> bool:
        """Take the free slot only when no one is waiting; False when it is held or a waiter is queued.

        The idle trim uses this so it never runs beside a model call and never jumps the queue; the slot is given
        back with the ordinary :meth:`release`.
        """
        with self._condition:
            if self._held or self._queue:
                return False
            self._held = True
            return True

    def release(self) -> None:
        with self._condition:
            self._held = False
            self._condition.notify_all()


class GpuGuard:
    """One model call at a time, in arrival order; a call that leaves the process over the ceiling frees its cache.

    With an idle trim configured (``idle_trim_mib`` plus an ``idle_release`` hook), a sidecar that has been quiet
    for ``idle_after_seconds`` also releases its cached memory once per idle period, above that threshold. The
    ceiling guard itself behaves exactly as before whichever of the two is configured.
    """

    def __init__(
        self,
        ceiling_mib: int,
        *,
        memory_mib: Callable[[], float | None],
        release: Callable[[], None],
        idle_trim_mib: int | None = None,
        idle_release: Callable[[], None] | None = None,
        idle_after_seconds: float = IDLE_TRIM_AFTER_SECONDS,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if ceiling_mib < 1:
            raise ValueError("the GPU memory ceiling must be at least 1 MiB")
        if (idle_trim_mib is None) != (idle_release is None):
            raise ValueError("an idle trim needs both a MiB threshold and a release hook")
        if idle_trim_mib is not None and idle_trim_mib < 1:
            raise ValueError("the idle trim threshold must be at least 1 MiB")
        self.ceiling_mib = ceiling_mib
        self._memory_mib = memory_mib
        self._release = release
        self._idle_trim_mib = idle_trim_mib
        self._idle_release = idle_release
        self._idle_after_seconds = idle_after_seconds
        self._monotonic = monotonic
        self._lock = _FairLock()
        self._releases = 0
        self._still_over = 0
        # The idle period runs from the last completed model call until the next one; the trim gets one attempt
        # per period, so a quiet sidecar is probed at most once per period however long it stays quiet.
        self._last_call_done = monotonic()
        self._idle_period_handled = False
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
                try:
                    self._settle()
                finally:
                    # The idle period starts when the model call ends, still inside the slot: an idle trim
                    # rechecks this timestamp under the lock it takes, so a handover is never half-seen.
                    self._last_call_done = self._monotonic()
                    self._idle_period_handled = False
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

    def maybe_idle_trim(self) -> None:
        """Best-effort release of cached GPU memory once the sidecar goes quiet; never raises.

        The daemon calls this on every accept timeout. At most one attempt per idle period (a period runs from
        the last completed model call until the next one): once the sidecar has been quiet for
        ``idle_after_seconds``, the trim takes the model slot only when it is free and nobody is queued, rechecks
        the idle time under that slot, and releases the cache when the process is above ``idle_trim_mib``. The
        release hook is injected and runs no ``gc.collect``. Nothing here logs request content or exception text.
        """
        trim_mib = self._idle_trim_mib
        idle_release = self._idle_release
        if trim_mib is None or idle_release is None or self._idle_period_handled:
            return
        if self._monotonic() - self._last_call_done < self._idle_after_seconds:
            return
        if not self._lock.try_acquire():
            return  # a call is running or one is queued: the sidecar is not idle
        try:
            # Recheck under the slot: the last completed model call is what the idle period is measured from.
            if self._monotonic() - self._last_call_done < self._idle_after_seconds:
                return
            self._idle_period_handled = True  # one attempt per idle period, however this one goes
            try:
                used = self._memory_mib()
            except Exception:  # noqa: BLE001 - the trim must never break the accept loop
                self._warn_once("idle-probe", "sidecar idle GPU memory could not be read; the idle trim is skipped")
                return
            if used is None or used <= trim_mib:
                return
            try:
                idle_release()
            except Exception:  # noqa: BLE001
                self._warn_once("idle-release", "sidecar idle GPU memory could not be released while idle")
        finally:
            self._lock.release()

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
    """The guard ``SEVERIAN_SIDECAR_GPU_MIB`` asks for on ``device``; None when unset or the device is not CUDA.

    With ``SEVERIAN_SIDECAR_IDLE_TRIM_MIB`` also set, the guard gains the opt-in idle trim. The trim runs inside
    the guard's slot, so a trim switch without a ceiling is refused with a warning rather than silently ignored.
    """
    ceiling = gpu_ceiling_mib()
    idle = idle_trim_mib()
    if ceiling is None:
        if idle is not None:
            _LOG.warning(
                "%s is set but %s is unset; the idle trim runs inside the ceiling guard and is ignored",
                IDLE_TRIM_ENV,
                GPU_CEILING_ENV,
            )
        return None
    hooks = torch_cuda_hooks(device)
    if hooks is None:
        _LOG.warning(
            "%s is set but the sidecar device is %r, not a CUDA device; the ceiling is ignored", GPU_CEILING_ENV, device
        )
        if idle is not None:
            _LOG.warning(
                "%s is set but the sidecar device is %r, not a CUDA device; the idle trim is ignored",
                IDLE_TRIM_ENV,
                device,
            )
        return None
    memory_mib, release = hooks
    if idle is None:
        return GpuGuard(ceiling, memory_mib=memory_mib, release=release)
    return GpuGuard(
        ceiling,
        memory_mib=memory_mib,
        release=release,
        idle_trim_mib=idle,
        idle_release=torch_cuda_idle_release(device),
    )


__all__ = [
    "CALLER_LABEL_ENV",
    "GPU_CEILING_ENV",
    "IDLE_TRIM_ENV",
    "MAX_CALLER_LABELS",
    "MAX_TOKENS_ENV",
    "OTHER_LABEL",
    "UNLABELLED",
    "GpuGuard",
    "RequestCounts",
    "cuda_device_index",
    "gpu_ceiling_mib",
    "guard_from_env",
    "idle_trim_mib",
    "torch_cuda_hooks",
    "torch_cuda_idle_release",
    "valid_caller_label",
]
