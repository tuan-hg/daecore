"""Daecore setup — connect or repair Daecore in supported AI agent hosts.

This package implements `daecore setup` (and its CLI siblings:
`--check`, `--refresh-templates`).

Setup architecture is summarised here so the package has a self-contained
map:

  - `daecore setup` is a top-level verb alongside `daecore add`
    (workspace registration + indexing) and `daecore serve` (HTTP daemon).
  - `hosts.py` is the one inventory of supported hosts and their
    user-scoped artifact rows; templates live under `templates/` as
    package data.
  - Merge engines under `merge/` handle each file format (JSON, TOML,
    Markdown sections, whole-file scripts).
  - The CLI lives in `daecore.cli`; this `__init__.py` is intentionally
    thin so the import cost of `daecore setup --help` stays low.
"""
from __future__ import annotations

from importlib import resources
from pathlib import Path

SKIPPABLE_STEPS = ('setup', 'refresh', 'doctor')
STEP_NAMES = ('models', *SKIPPABLE_STEPS)

def template_root() -> Path:
    """Return the absolute path to the bundled template directory.

    Uses `importlib.resources` so it works whether Daecore was installed
    from a wheel (templates packaged under `daecore/setup/templates/`)
    or from a source checkout (templates on disk).
    """
    return Path(resources.files(__name__).joinpath('templates'))


__all__ = ['SKIPPABLE_STEPS', 'STEP_NAMES', 'template_root']
