"""Cross-platform exclusive lock for the singleton daemon.

The lock file is separate from ``daemon.pid``:

- ``daemon.lock`` is the **contention primitive** — held for the entire
  PID-check + uvicorn-bind + PID-write window. OS auto-releases on
  process exit (POSIX ``fcntl.flock``; Windows ``msvcrt.locking``). No
  clean-shutdown marker — the lock IS the truth.
- ``daemon.pid`` remains the **diagnostic surface** — doctor reads it
  to report which PID is running, and the runtime state machine
  consumes it for ``RuntimeState`` resolution.

Two-line file format:

  line 1: PID (int)
  line 2: ISO-8601 timestamp + 'Z'

``read_lock_owner`` returns ``(pid, iso_timestamp)`` or ``None``. The
``runtime.health()`` state-resolver in ``daecore/runtime.py`` consumes
this to distinguish ``STARTING`` (lock held, no pid file yet) from
``UP`` (lock held + matching pid) from ``ORPHAN`` (pid file present,
no lock — daemon crashed without cleanup).

Lifecycle invariant: a daemon holds ``daemon.lock`` for its entire
lifetime. ``mark_draining`` / ``clear_draining`` writes to ``daemon.pid``
are therefore lock-protected externally — the daemon process holds the
lock while issuing them.
"""
from __future__ import annotations

import contextlib
import datetime
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import IO


class LockHeldError(RuntimeError):
    """Raised when another process holds ``daemon.lock``."""


# Windows byte-range locks exclude OTHER handles' reads of the locked
# bytes — placing the lock byte inside the content area would block
# ``read_lock_owner`` (a separate handle) with ERROR_LOCK_VIOLATION when
# reading byte 0. Locking at 4GB-2 sidesteps this: per MS docs ("If a
# portion to be locked extends beyond the current end of file, this
# operation locks the requested bytes successfully even though the
# file may not be that long"), the lock is valid without extending the
# file.
_WIN32_LOCK_BYTE = 0xFFFFFFFE


@contextlib.contextmanager
def acquire_exclusive(lock_path: Path) -> Iterator[IO]:
    """Acquire an exclusive lock on ``lock_path``.

    Yields the open file handle. On context exit, the handle is closed
    and the lock is released by the OS.

    Raises ``LockHeldError`` if the lock is already held (non-blocking).

    Locking is platform-conditional:

    - Windows (``msvcrt.locking`` with ``LK_NBLCK``): byte-range lock at
      offset 4GB-2 (past-EOF; does not extend the file). Content writes
      happen at offset 0 and are unaffected.
    - POSIX (``fcntl.flock`` with ``LOCK_EX | LOCK_NB``): whole-file
      advisory lock. Advisory means non-locking readers still succeed —
      ``read_lock_owner`` reads freely.

    Both auto-release when the file handle closes — which happens on
    process exit even on hard kill (the OS closes inherited handles).
    """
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
                raise LockHeldError("daemon.lock held by another process") from exc
        else:
            import fcntl
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                fh.close()
                raise LockHeldError("daemon.lock held by another process") from exc

        # Write PID + ISO timestamp for diagnostic surfaces. The lock is
        # already held by this process; this stamps identity into the file body at
        # offset 0 — well outside the Windows lock byte range.
        # datetime.now(timezone.utc) — utcnow() is deprecated in 3.12+.
        ts = datetime.datetime.now(datetime.UTC).isoformat()
        fh.seek(0)
        fh.truncate()
        fh.write(f"{os.getpid()}\n{ts}\n")
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except OSError:
            # fsync can fail on non-disk handles (tmpfs etc.); the lock
            # itself is independent of durability.
            pass

        yield fh
    finally:
        # OS releases the lock when the file handle closes.
        with contextlib.suppress(Exception):
            fh.close()


def _probe_lock_held(fh) -> bool:
    """Return True if another process holds the OS lock on *fh*, False if free.

    Uses the same per-platform primitive as ``acquire_exclusive``:

    - Windows: ``msvcrt.locking`` at ``_WIN32_LOCK_BYTE`` with ``LK_NBLCK``.
      Success means the byte was not locked; the probe holds it momentarily.
      Release it immediately with ``LK_UNLCK`` before returning.
    - POSIX: ``fcntl.flock`` with ``LOCK_EX | LOCK_NB``.
      ``BlockingIOError`` means the lock is held; success means it was free.
      Release with ``LOCK_UN`` immediately.

    On unexpected OSError the exception propagates to the caller.
    """
    if sys.platform == "win32":
        import msvcrt
        fh.seek(_WIN32_LOCK_BYTE)
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            # LK_NBLCK raises OSError when locked by another process.
            return True
        # Acquired by this probe — release immediately so the next caller is not blocked.
        fh.seek(_WIN32_LOCK_BYTE)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        return False
    else:
        import fcntl
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # Another process holds the lock.
            return True
        # Acquired by this probe — release immediately.
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return False


def read_lock_owner(lock_path: Path) -> tuple[int, str] | None:
    """Return ``(pid, iso_timestamp)`` of the current lock owner, or None.

    Performs a non-blocking OS lock probe to distinguish a live lock from
    stale file content left after clean shutdown. The lock file persists on
    disk after ``acquire_exclusive`` exits; checking only file existence
    returns stale ``(pid, ts)`` from dead processes, causing
    ``runtime.health()`` to misreport STARTING/UP/ORPHAN.

    Returns None on any of:

    - lock file does not exist
    - file exists but no process holds the OS lock (stale content)
    - file has fewer than 2 lines
    - first line is not an integer
    - OSError on open or read
    """
    if not lock_path.exists():
        return None
    try:
        fh = open(lock_path, "a+")
    except OSError:
        return None
    try:
        is_held = _probe_lock_held(fh)
    except OSError:
        fh.close()
        return None
    fh.close()
    if not is_held:
        # File exists but no live lock — stale content from a prior daemon.
        return None
    # Lock IS held; read the file body for the diagnostic surface.
    try:
        lines = lock_path.read_text().splitlines()
        if len(lines) < 2:
            return None
        return (int(lines[0]), lines[1])
    except (ValueError, OSError):
        return None


__all__ = ["LockHeldError", "_probe_lock_held", "acquire_exclusive", "read_lock_owner"]
