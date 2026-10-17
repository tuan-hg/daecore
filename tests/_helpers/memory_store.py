"""A canonical memory store location for tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace


def store_config(root: Path | str) -> SimpleNamespace:
    """A config whose canonical store lives under ``root/.daecore``."""
    root = Path(root)
    return SimpleNamespace(memory_root=root / '.daecore' / 'memory', repo_root=root)
