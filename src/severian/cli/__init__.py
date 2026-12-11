"""Typer CLI for Severian.

The CLI is a thin wrapper around the canonical application service.
It accepts scope flags and a database path and routes every operation
through :class:`severian.application.service.MemoryService`. Adapters
MUST NOT bypass the service: there is no repository/index write
outside the service in this package.

``cli`` is imported lazily: an eager import made ``python -m severian.cli.app`` (the worker drain's
entry point) print a runpy RuntimeWarning on every run, because the module was already imported.
"""
from __future__ import annotations

from typing import Any

__all__ = ["cli"]


def __getattr__(name: str) -> Any:
    if name == "cli":
        from severian.cli.app import cli

        return cli
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
