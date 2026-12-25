"""Replace, remove or check one file that other programs may be using at the same time."""
from __future__ import annotations

import errno
import functools
import hashlib
import os
import stat
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from daecore.file_read import open_checked_regular, regular_file_stamp
from daecore.private_files import control_directory

_ATTEMPTS = 10
_FIRST_PAUSE_S = 0.001
_MOVEFILE_REPLACE_EXISTING = 0x1
_MOVEFILE_WRITE_THROUGH = 0x8
_BLOCK_BYTES = 64 * 1024


def held_by_another_program(exc: OSError) -> bool:
    """Whether Windows refused a step because another program has the file open. A missing permission reads the same."""
    if os.name != 'nt':
        return False
    return (
        exc.errno in {errno.EACCES, errno.EPERM, errno.EBUSY}
        or getattr(exc, 'winerror', None) in {5, 32, 33}
    )


def _while_busy[T](operation: Callable[[], T]) -> T:
    """Try again when Windows refuses a file that another program has open. That lasts a moment, so the last of ten
    tries comes after half a second, and its error stands. Elsewhere a refusal is no matter of time."""
    for attempt in range(_ATTEMPTS):
        try:
            return operation()
        except PermissionError:
            if os.name != 'nt' or attempt == _ATTEMPTS - 1:
                raise
        time.sleep(_FIRST_PAUSE_S * 2 ** attempt)


def remove_file(path: Path, *, timeout: float) -> None:
    """Remove a file, retrying Windows sharing errors until ``timeout`` has passed."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            path.unlink()
            return
        except OSError as exc:
            if time.monotonic() >= deadline or not held_by_another_program(exc):
                raise
            time.sleep(0.05)


def sync_parent(path: Path) -> None:
    """Flush the folder entry of ``path`` where the system allows it, and never fail.

    Windows opens no folder this way, so its durable guarantee ends with the flushed file and its atomic rename.
    """
    if os.name == 'nt':
        return
    try:
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


class PreimageChanged(OSError):
    """A file no longer holds the bytes a write to it was approved against.

    ``subject`` is ``'existence'`` when the file is gone and ``'content'``
    when its bytes differ.
    """

    def __init__(self, subject: Literal['existence', 'content']):
        super().__init__(f'target {subject} changed before it was written')
        self.subject = subject


def require_preimage(path: Path, sha256: str, *, on_bytes: Callable[[int, int], None] | None = None) -> None:
    """Raise :class:`PreimageChanged` unless ``path`` holds bytes with this SHA-256."""
    path = Path(path).absolute()
    try:
        with control_directory(path.parent) as parent:
            _require_preimage(path, sha256, parent, on_bytes=on_bytes)
    except FileNotFoundError:
        raise PreimageChanged('existence') from None


@contextmanager
def _opened_entry(path: Path, parent: int | None) -> Iterator[int]:
    """Open the entry itself, never what a link at that name points to."""
    if os.name == 'nt':
        with open_checked_regular(path) as descriptor:
            yield descriptor
        return
    descriptor = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    try:
        yield descriptor
    finally:
        os.close(descriptor)


def _opened_sha256(descriptor: int, size: int, on_bytes: Callable[[int, int], None] | None) -> str | None:
    """The digest of the next ``size`` bytes, or None when the file ends before them."""
    digest, remaining = hashlib.sha256(), size
    report = on_bytes or (lambda _done, _total: None)
    report(0, size)
    while remaining:
        block = os.read(descriptor, min(remaining, _BLOCK_BYTES))
        if not block:
            return None
        digest.update(block)
        remaining -= len(block)
        report(size - remaining, size)
    return digest.hexdigest()


def _require_preimage(path: Path, sha256: str, parent: int | None, *,
                      on_bytes: Callable[[int, int], None] | None = None) -> None:
    """Compare the same parent entry that the following rename will replace."""
    try:
        with _opened_entry(path, parent) as descriptor:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode) or _opened_sha256(descriptor, before.st_size, on_bytes) != sha256:
                raise PreimageChanged('content')
            current = os.stat(path if os.name == 'nt' else path.name, dir_fd=parent, follow_symlinks=False)
            if regular_file_stamp(current) != regular_file_stamp(before):
                raise PreimageChanged('content')
    except FileNotFoundError:
        raise PreimageChanged('existence') from None


def replace_file(source: Path, destination: Path, *, replaces: str | None = None) -> None:
    """Replace a prepared file, with bounded retry of Windows sharing errors.

    ``replaces`` is the SHA-256 the destination must still hold; it is compared
    before every attempt, so neither staging nor a retry discards a concurrent
    save. No filesystem offers a compare-and-swap rename: the comparison narrows
    that window to the rename itself rather than closing it.
    """
    source, destination = Path(source).absolute(), Path(destination).absolute()
    with control_directory(source.parent, trusted=True) as source_parent, control_directory(destination.parent) as destination_parent:
        delays = (0.01, 0.02, 0.04, 0.08)
        for attempt in range(len(delays) + 1):
            if replaces is not None:
                _require_preimage(destination, replaces, destination_parent)
            try:
                if os.name == 'nt':
                    os.replace(source, destination)
                else:
                    os.replace(source.name, destination.name, src_dir_fd=source_parent, dst_dir_fd=destination_parent)
                return
            except OSError as exc:
                if attempt >= len(delays) or not held_by_another_program(exc):
                    raise
                time.sleep(delays[attempt])


def _fsync_directory(path: Path) -> None:
    # Unlike best-effort cleanup, publication cannot ignore a failed barrier.
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@functools.cache
def _kernel_move():
    import ctypes
    from ctypes import wintypes

    move = ctypes.WinDLL('kernel32', use_last_error=True).MoveFileExW
    move.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD)
    move.restype = wintypes.BOOL
    return move


def move_file_ex(src: str, dst: str, flags: int) -> None:
    """Rename *src* over *dst* via Win32 ``MoveFileExW``; raise on failure.

    A function of its own, so that a test can see the durability flags.
    """
    import ctypes

    if not _kernel_move()(src, dst, flags):
        raise ctypes.WinError(ctypes.get_last_error())


def durable_replace(src: Path, dst: Path) -> None:
    """Rename *src* over *dst* so the visible result is old-or-new, never torn.

    On Windows the rename is issued with ``MOVEFILE_WRITE_THROUGH`` so the
    directory change is flushed to disk before returning, and it waits a moment
    for a reader that has *dst* open. Elsewhere a plain ``os.replace`` plus a
    parent-directory fsync provides the ordering on filesystems that honor it.
    The caller must flush source bytes first and stage them on the destination
    filesystem. Failure can occur after replacement: callers must not assume
    the old destination remains installed.
    """
    if os.name != 'nt':
        os.replace(src, dst)
        _fsync_directory(dst.parent)
        return
    flags = _MOVEFILE_REPLACE_EXISTING | _MOVEFILE_WRITE_THROUGH
    _while_busy(lambda: move_file_ex(str(src), str(dst), flags))


def read_while_replaced(path: Path) -> bytes:
    """Read a file that :func:`durable_replace` may be replacing. Windows refuses to open it for that moment, which
    says nothing about what it holds."""
    return _while_busy(path.read_bytes)
