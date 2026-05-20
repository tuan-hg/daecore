"""Canonical home-dir resolution.

Single source for ``DAECORE_HOME`` resolution. Every consumer imports
``home()`` from here; no module re-implements the env+fallback dance.

A change to home-dir resolution (XDG support, sandbox in tests) is a
one-file edit instead of 14+.
"""
from __future__ import annotations

import os
from pathlib import Path


def home() -> Path:
    """Resolve the Daecore home directory.

    Resolution order: ``DAECORE_HOME`` environment variable wins when
    set to a non-empty, non-whitespace value; otherwise falls back to
    ``~/.daecore``.

    The directory is NOT created here — callers create on demand
    (creating in this helper would couple read-only path resolution
    to a write effect).

    Whitespace-only env values fall through to the default — the
    previous ad-hoc implementations were inconsistent on this point.
    """
    override = os.environ.get("DAECORE_HOME", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return Path.home() / ".daecore"


def paths_equal(a: Path, b: Path) -> bool:
    """Platform-aware path equality.

    Windows NTFS is case-insensitive by default — ``Path("C:/Foo") == Path("c:/foo")``
    returns False but the two paths refer to the same file. Resolve both
    via the OS before comparing so the equality matches the filesystem
    semantics, not the textual representation.

    Falls back to direct comparison if either resolve() raises (e.g.,
    path does not exist on disk).
    """
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return a == b


__all__ = ["home", "paths_equal"]
