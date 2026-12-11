"""`python -m severian.cli.app` runs without a RuntimeWarning (final fix batch, 11/12).

The live worker drain and the docs run the CLI as `python -m severian.cli.app`. `severian/cli/__init__.py` imported
`severian.cli.app` eagerly, so runpy found the module already imported and printed "'severian.cli.app' found in
sys.modules after import of package 'severian.cli' ... may result in unpredictable behaviour" on every run
(0.6.7 did too). The package now imports `cli` lazily.
"""

from __future__ import annotations

import subprocess
import sys


def test_the_module_entry_point_raises_no_runtime_warning() -> None:
    result = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", "-m", "severian.cli.app", "--help"],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "RuntimeWarning" not in result.stderr


def test_the_package_still_exports_cli() -> None:
    from severian.cli import cli
    from severian.cli.app import cli as app_cli

    assert cli is app_cli
