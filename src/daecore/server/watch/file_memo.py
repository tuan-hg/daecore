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


class FileMemo:
    """A value read from one file, read again once the file's size or modified time changes."""

    def __init__(self, path: Callable[[], Path], read: Callable[[], object]) -> None:
        self._path, self._read = path, read
        self._lock = threading.Lock()
        self._memo: tuple[tuple[int, int], object] | None = None

    def get(self):
        # Before the read, so a change made during it is seen next time.
        identity = stat_identity(self._path())
        if identity is not None:
            with self._lock:
                if self._memo is not None and self._memo[0] == identity:
                    return self._memo[1]
        value = self._read()
        if identity is not None:
            with self._lock:
                self._memo = identity, value
        return value
