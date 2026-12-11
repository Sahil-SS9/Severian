"""Both build_bundle branches must honour the embedding seam."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from severian.composition import build_bundle
from severian.infrastructure.vector import HashEmbedding


def _kwargs(backend: str, tmp_path: Path) -> dict:
    if backend == "sqlite":
        return {
            "backend": "sqlite",
            "database": tmp_path / "db.sqlite",
            "fts": tmp_path / "db.fts",
            "vectors": tmp_path / "db.vec",
        }
    return {"backend": "postgresql", "dsn": os.environ["SEVERIAN_PG_DSN"]}


@pytest.mark.parametrize("backend", ["sqlite", "postgresql"])
def test_bundle_uses_embedding_from_env(backend, tmp_path, monkeypatch) -> None:
    if backend == "postgresql" and not os.environ.get("SEVERIAN_PG_DSN"):
        pytest.skip("SEVERIAN_PG_DSN not set")
    fixed = HashEmbedding()
    monkeypatch.setattr(
        "severian.infrastructure.embedding_resolver.embedding_from_env",
        lambda: fixed,
    )
    bundle = build_bundle(**_kwargs(backend, tmp_path))
    assert bundle.vector.embedding is fixed


@pytest.mark.parametrize("backend", ["sqlite", "postgresql"])
def test_bundle_defaults_to_hash_without_env(backend, tmp_path, monkeypatch) -> None:
    if backend == "postgresql" and not os.environ.get("SEVERIAN_PG_DSN"):
        pytest.skip("SEVERIAN_PG_DSN not set")
    monkeypatch.delenv("SEVERIAN_EMBEDDING", raising=False)
    bundle = build_bundle(**_kwargs(backend, tmp_path))
    assert isinstance(bundle.vector.embedding, HashEmbedding)


@pytest.mark.parametrize("backend", ["sqlite", "postgresql"])
def test_explicit_embedding_beats_env(backend, tmp_path, monkeypatch) -> None:
    if backend == "postgresql" and not os.environ.get("SEVERIAN_PG_DSN"):
        pytest.skip("SEVERIAN_PG_DSN not set")
    monkeypatch.setenv("SEVERIAN_EMBEDDING", "qwen")
    explicit = HashEmbedding()
    bundle = build_bundle(embedding=explicit, **_kwargs(backend, tmp_path))
    assert bundle.vector.embedding is explicit
