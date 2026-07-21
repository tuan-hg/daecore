"""Cross-platform held-handle exclusive file lock."""
from __future__ import annotations

import contextlib
import datetime
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import IO


class LockHeldError(RuntimeError):
    """Raised when another process holds an exclusive lock."""


# A past-EOF byte lets Windows diagnostic readers inspect file content while
# the lock remains authoritative for cooperating writers.
_WIN32_LOCK_BYTE = 0xFFFFFFFE


@contextlib.contextmanager
def acquire_exclusive(
    lock_path: Path,
    *,
    contention_message: str = "exclusive lock held by another process",
) -> Iterator[IO]:
    """Acquire a non-blocking OS lock and hold it through the file handle."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+")
    try:
        if sys.platform == "win32":
            import msvcrt

            try:
                fh.seek(_WIN32_LOCK_BYTE)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                fh.close()
                raise LockHeldError(contention_message) from exc
        else:
            import fcntl

            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                fh.close()
                raise LockHeldError(contention_message) from exc

        timestamp = datetime.datetime.now(datetime.UTC).isoformat()
        fh.seek(0)
        fh.truncate()
        fh.write(f"{os.getpid()}\n{timestamp}\n")
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except OSError:
            pass
        yield fh
    finally:
        with contextlib.suppress(Exception):
            fh.close()


__all__ = ["LockHeldError", "_WIN32_LOCK_BYTE", "acquire_exclusive"]
