"""Small stdlib-only helpers for atomic file publication."""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path


def atomic_copy_file(source: Path, dest: Path) -> bool:
    """Copy ``source`` through a durable same-directory temp and replace.

    Any I/O failure returns ``False`` after best-effort descriptor and temp-file
    cleanup. The existing destination is left unchanged unless the fully
    written and fsynced temp file reaches the final ``os.replace``.
    """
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
            with source.open('rb') as src_file:
                shutil.copyfileobj(src_file, tmp_file)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, dest)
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


__all__ = ['atomic_copy_file']
