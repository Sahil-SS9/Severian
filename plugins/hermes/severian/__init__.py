"""Severian Hermes memory plugin.

Install it from the plugin catalog, or copy this folder to
``$HERMES_HOME/plugins/severian/``, and set ``memory.provider: severian`` in
config.yaml. It needs Hermes 1.1.0 or newer (the Python plugin SDK).

The plugin is a thin shim: all behaviour lives in
:mod:`severian.integrations.hermes`. Hermes PM installs the ``severian``
package version this directory's ``pyproject.toml`` pins, from PyPI.
"""

from __future__ import annotations

from hermes_sdk import Plugin

from severian.integrations.hermes import SeverianMemoryProvider

plugin = Plugin()
# One provider per memory manager, built with the default environment wiring.
plugin.memory(SeverianMemoryProvider)
