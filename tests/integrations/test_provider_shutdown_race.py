"""R-11: closing two providers from two threads at once closes both and raises nothing.

``SeverianMemoryProvider.shutdown`` finds its bundle in the module-level ``provider_bundles`` list by index, closes it,
and then deletes that index. Two providers closed from two threads could each find an index, close, and then delete a
position the other had already shifted: an ``IndexError`` at best, the wrong bundle forgotten at worst. These tests
widen the window with a barrier inside ``close`` so both threads are mid-close together, which made the old code fail
every time, and check the registry afterwards.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from severian.integrations.hermes import SeverianMemoryProvider, provider_bundles


def _provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> SeverianMemoryProvider:
    monkeypatch.setenv("SEVERIAN_STORAGE", str(tmp_path / name))
    monkeypatch.delenv("SEVERIAN_DSN", raising=False)
    monkeypatch.delenv("SEVERIAN_EMBEDDING", raising=False)
    return SeverianMemoryProvider()


def _bundle_of(provider: SeverianMemoryProvider) -> Any:
    return next(b for b in provider_bundles if b.service is provider._service)


@pytest.fixture
def registry() -> Any:
    """Leave ``provider_bundles`` as it was found, whatever a test does to it."""
    before = list(provider_bundles)
    yield provider_bundles
    provider_bundles[:] = before


def _slow_close(
    bundle: Any, meeting: threading.Barrier, closed: list[Any], release: list[Any], delay: float
) -> None:
    release.append(bundle.close)  # the real close: run once, in the main thread, after the test

    def close() -> None:
        meeting.wait(timeout=10)  # every thread is inside close() before any of them returns
        time.sleep(delay)  # the first-registered bundle returns first, so its position is deleted first
        closed.append(bundle)

    bundle.close = close


@pytest.mark.parametrize("count", [2, 3])
def test_providers_closed_from_several_threads_are_all_closed_with_no_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry: Any, count: int
) -> None:
    providers = [_provider(tmp_path, monkeypatch, f"p{n}") for n in range(count)]
    bundles = [_bundle_of(p) for p in providers]
    meeting = threading.Barrier(count)
    closed: list[Any] = []
    release: list[Any] = []
    for position, bundle in enumerate(bundles):
        _slow_close(bundle, meeting, closed, release, delay=0.15 * position)
    errors: list[BaseException] = []

    def shut(provider: SeverianMemoryProvider) -> None:
        try:
            provider.shutdown()
        except BaseException as exc:  # noqa: BLE001 - reported by the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=shut, args=(p,)) for p in providers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
    assert not any(t.is_alive() for t in threads)
    assert errors == []
    assert sorted(id(b) for b in closed) == sorted(id(b) for b in bundles)
    assert not any(b is mine for b in registry for mine in bundles)
    for real_close in release:
        real_close()


def test_the_bundle_of_another_provider_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry: Any
) -> None:
    first = _provider(tmp_path, monkeypatch, "a")
    second = _provider(tmp_path, monkeypatch, "b")
    third = _provider(tmp_path, monkeypatch, "c")
    kept = [_bundle_of(first), _bundle_of(third)]
    second.shutdown()
    assert all(any(b is k for b in registry) for k in kept)
    first.shutdown()
    third.shutdown()


def test_shutting_down_twice_closes_the_bundle_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry: Any
) -> None:
    provider = _provider(tmp_path, monkeypatch, "twice")
    bundle = _bundle_of(provider)
    calls: list[int] = []
    real_close = bundle.close
    bundle.close = lambda: (calls.append(1), real_close())[1]
    provider.shutdown()
    provider.shutdown()
    assert calls == [1]


def test_a_provider_given_a_service_never_closes_it_and_touches_no_registry_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry: Any
) -> None:
    owner = _provider(tmp_path, monkeypatch, "owner")
    bundle = _bundle_of(owner)
    borrower = SeverianMemoryProvider(service=owner._service)
    borrower.shutdown()
    assert any(b is bundle for b in registry)
    owner.shutdown()


class _SlowScan(list):  # type: ignore[type-arg]
    """A registry whose scan takes time per entry, so threads that scan at once really do interleave."""

    def __iter__(self) -> Iterator[Any]:
        for item in list.__iter__(self):
            time.sleep(0.02)
            yield item


def test_the_registry_scan_is_taken_one_provider_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry: Any
) -> None:
    from severian.integrations import hermes

    providers = [_provider(tmp_path, monkeypatch, f"s{n}") for n in range(4)]
    bundles = [_bundle_of(p) for p in providers]
    closed: list[Any] = []
    release: list[Any] = []
    for bundle in bundles:
        release.append(bundle.close)
        bundle.close = lambda b=bundle: closed.append(b)
    slow = _SlowScan(list(provider_bundles))
    monkeypatch.setattr(hermes, "provider_bundles", slow)
    errors: list[BaseException] = []

    def shut(provider: SeverianMemoryProvider) -> None:
        try:
            provider.shutdown()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=shut, args=(p,)) for p in providers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert errors == []
    assert sorted(id(b) for b in closed) == sorted(id(b) for b in bundles)
    assert not any(b is mine for b in list.__iter__(slow) for mine in bundles)
    for real_close in release:
        real_close()
