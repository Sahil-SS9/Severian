"""The benchmark adapter must not leave its own temp folder behind (0.6.7).

Every adapter that made its own temp folder used to leave it behind (a run of the benchmark
tests left 22 ``severian-bench-*`` folders in the temp directory), because ``close()`` never
removed the folder the adapter made for itself. A folder the caller supplies is the caller's
and must survive.
"""

from __future__ import annotations

import gc
import tempfile
from pathlib import Path

import pytest

from severian.benchmarks.adapters.severian import SeverianAdapter


@pytest.fixture
def tmp_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


def _left_behind(root: Path) -> list[str]:
    return sorted(p.name for p in root.glob("severian-bench-*"))


def test_close_removes_the_folder_the_adapter_made_for_itself(tmp_root: Path) -> None:
    adapter = SeverianAdapter(provider_id="a5-close", backend="sqlite")
    assert len(_left_behind(tmp_root)) == 1  # it exists while the adapter is open
    adapter.close()
    assert _left_behind(tmp_root) == []


def test_an_adapter_that_is_never_closed_still_cleans_up_when_dropped(tmp_root: Path) -> None:
    adapter = SeverianAdapter(provider_id="a5-drop", backend="sqlite")
    assert len(_left_behind(tmp_root)) == 1
    del adapter
    gc.collect()
    assert _left_behind(tmp_root) == []


def test_a_folder_the_caller_supplies_is_never_deleted(
    tmp_root: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    mine = tmp_path_factory.mktemp("callers-own")
    adapter = SeverianAdapter(provider_id="a5-own", backend="sqlite", workdir=str(mine))
    adapter.close()
    del adapter
    gc.collect()
    assert mine.is_dir()
    assert (mine / "severian.db").exists()  # the data the caller asked to keep is still there
    assert _left_behind(tmp_root) == []


def test_closing_twice_is_harmless(tmp_root: Path) -> None:
    adapter = SeverianAdapter(provider_id="a5-twice", backend="sqlite")
    adapter.close()
    adapter.close()
    assert _left_behind(tmp_root) == []
