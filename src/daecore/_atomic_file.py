"""Small stdlib-only helpers for atomic file publication."""
from __future__ import annotations

import errno
import os
import tempfile
import time
from pathlib import Path


def _fsync_parent(path: Path) -> None:
    """Best-effort directory sync on platforms that permit directory handles.

    CPython cannot normally open a Windows directory this way, so the durable
    guarantee there is limited to the fsynced file plus atomic replacement.
    """
    flags = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0)
    try:
        fd = os.open(path.parent, flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _is_transient_replace_error(exc: OSError) -> bool:
    """Return whether a Windows file observer may have briefly blocked replace."""
    if os.name != 'nt':
        return False
    return (
        exc.errno in {errno.EACCES, errno.EPERM, errno.EBUSY}
        or getattr(exc, 'winerror', None) in {5, 32, 33}
    )


def _replace_with_retry(source: Path, destination: Path) -> None:
    delays = (0.01, 0.02, 0.04, 0.08)
    for attempt in range(len(delays) + 1):
        try:
            os.replace(source, destination)
            return
        except OSError as exc:
            if attempt >= len(delays) or not _is_transient_replace_error(exc):
                raise
            time.sleep(delays[attempt])


def atomic_copy_file(source: Path, dest: Path) -> bool:
    """Copy ``source`` through a durable same-directory temp and replace.

    Any I/O failure returns ``False`` after best-effort descriptor and temp-file
    cleanup. The existing destination is left unchanged unless the fully
    written and fsynced temp file reaches the final ``os.replace``.
    """
    try:
        payload = source.read_bytes()
    except OSError:
        return False
    return atomic_write_bytes(dest, payload)


def atomic_write_bytes(dest: Path, payload: bytes) -> bool:
    """Publish already-resolved bytes through a durable atomic replace."""
    fd: int | None = None
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(
            dir=dest.parent,
            prefix=f'.{dest.name}.',
            suffix='.tmp',
        )
        tmp_path = Path(tmp_name)
        try:
            tmp_file = os.fdopen(fd, 'wb')
        except OSError:
            try:
                os.close(fd)
            except OSError:
                pass
            fd = None
            raise
        fd = None
        with tmp_file:
            tmp_file.write(payload)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        _replace_with_retry(tmp_path, dest)
        _fsync_parent(dest)
    except OSError:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        return False
    return True


__all__ = ['atomic_copy_file', 'atomic_write_bytes']
