"""Stable filesystem identity for immutable managed-model bytes."""
from __future__ import annotations

from pathlib import Path

FileStamp = tuple[int, int, int, int]


def file_stamp(path: Path) -> FileStamp | None:
    """Return the identity used to carry a byte proof between operations.

    ``ctime`` is deliberately excluded. Creating or removing a hard link
    changes ctime on POSIX (and on newer Windows/Python combinations) without
    changing the file's bytes. Including it made Daecore invalidate its own
    proof while publishing a verified model into the shared blob pool.

    Device, inode, size, and nanosecond mtime still detect ordinary
    replacement or content mutation. The digest remains the authority; this
    stamp only proves that the file hashed immediately beforehand is the file
    being published or reused.
    """

    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return (
        int(stat.st_dev),
        int(stat.st_ino),
        int(stat.st_size),
        int(stat.st_mtime_ns),
    )


__all__ = ["FileStamp", "file_stamp"]
