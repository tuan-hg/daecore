"""Keep what was read from a file until the file changes."""
from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path


def stat_identity(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def _revision(path: Path):
    try:
        info = path.stat()
    except OSError:
        return None
    # Consent and registry writers can replace a file within one timestamp tick.
    return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size


class FileMemo:
    """Refresh a cached document after an edit or atomic replacement."""

    def __init__(self, path: Callable[[], Path], read: Callable[[], object]) -> None:
        self._path, self._read = path, read
        self._lock = threading.Lock()
        self._memo: tuple[tuple[int, int, int, int], object] | None = None

    def get(self):
        # Before the read, so a change made during it is seen next time.
        identity = _revision(self._path())
        if identity is not None:
            with self._lock:
                if self._memo is not None and self._memo[0] == identity:
                    return self._memo[1]
        value = self._read()
        if identity is not None:
            with self._lock:
                self._memo = identity, value
        return value
