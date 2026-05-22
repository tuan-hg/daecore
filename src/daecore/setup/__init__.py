"""Daecore setup — wire Daecore into agent hosts.

This package implements `daecore setup` (and its CLI siblings:
`--check`, `--upgrade`, `--refresh-config`, `--emit-plan`).

Design pin: `docs/daecore/setup-architecture.md` in the upstream
sample-project checkout, summarised here:

  - `daecore setup` is the third top-level verb alongside `daecore init`
    (corpus scaffolding) and `daecore serve` (HTTP daemon).
  - Per-host adapters live under `templates/<host>/` as package data.
  - Merge engines under `merge/` handle each file format (JSON, TOML,
    Markdown sections, MDC).
  - The CLI lives in `daecore.cli`; this `__init__.py` is intentionally
    thin so the import cost of `daecore setup --help` stays low.
"""
from __future__ import annotations

from importlib import resources
from pathlib import Path


def template_root() -> Path:
    """Return the absolute path to the bundled template directory.

    Uses `importlib.resources` so it works whether Daecore was installed
    from a wheel (templates packaged under `daecore/setup/templates/`)
    or from a source checkout (templates on disk).
    """
    return Path(resources.files(__name__).joinpath('templates'))


__all__ = ['template_root']
