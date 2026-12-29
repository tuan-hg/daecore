"""Replace, rename, remove or check files that other programs may be using at the same time."""
from __future__ import annotations

import errno
import functools
import hashlib
import os
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from daecore.file_read import open_checked_regular, regular_file_stamp
from daecore.lock_wait import pauses
from daecore.private_files import control_directory

# How long a step waits for the program that has a file open. A scanner reads one file in a moment.
FILE_WAIT_S = 0.5
# A folder cannot be renamed while anything in it is open, and a new copy can hold thousands of files to scan. A step
# whose failure would cost a finished backup or index, or stop an undo, waits as long.
LONG_WAIT_S = 5.0
_ERROR_ACCESS_DENIED = 5
_MOVEFILE_REPLACE_EXISTING = 0x1
_MOVEFILE_WRITE_THROUGH = 0x8
_SHARE_ALL = 0x7
_FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
_BLOCK_BYTES = 64 * 1024


def held_by_another_program(exc: OSError) -> bool:
    """Whether Windows refused a step because another program has the file open. A missing permission reads the same."""
    return os.name == 'nt' and (isinstance(exc, PermissionError) or exc.errno == errno.EBUSY)


def while_busy[T](operation: Callable[[], T], *, seconds: float = FILE_WAIT_S) -> T:
    """``operation()``, tried again while Windows refuses it because another program has a file open.

    Every try starts from the beginning, so ``operation`` holds each check that must be true when it succeeds. After
    ``seconds`` the last refusal stands.
    """
    tries = pauses(seconds, first=0.001)
    while True:
        try:
            return operation()
        except OSError as exc:
            if not held_by_another_program(exc):
                raise
            if not next(tries, False):
                if getattr(exc, 'winerror', None) == _ERROR_ACCESS_DENIED:
                    # Windows says only "Access is denied", which reads like a missing permission.
                    exc.strerror = f"{exc.strerror.rstrip('.')}. Another program, such as a virus scanner, may have a file open"
                raise


def remove_file(path: Path, *, timeout: float = FILE_WAIT_S) -> None:
    while_busy(path.unlink, seconds=timeout)


def sync_parent(path: Path) -> None:
    """Flush the folder entry of ``path`` where the system allows it, and never fail.

    Without it a power loss can bring back the previous file after its change was reported as done.
    """
    try:
        descriptor = _open_folder(path.parent)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _open_folder(folder: Path) -> int:
    """A descriptor that ``os.fsync`` can flush."""
    if os.name != 'nt':
        return os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    import _winapi
    import msvcrt

    # Windows flushes a folder only through a handle that may write to it.
    handle = _winapi.CreateFile(str(folder), _winapi.GENERIC_WRITE, _SHARE_ALL, 0, _winapi.OPEN_EXISTING,
                                _FILE_FLAG_BACKUP_SEMANTICS, 0)
    try:
        return msvcrt.open_osfhandle(handle, os.O_RDWR)
    except OSError:
        _winapi.CloseHandle(handle)
        raise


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


def replace_file(source: Path, destination: Path, *, replaces: str | None = None, seconds: float = FILE_WAIT_S) -> None:
    """Put a prepared file in place, waiting for a program that has either one open.

    ``replaces`` is the SHA-256 the destination must still hold; it is compared
    before every attempt, so neither staging nor a retry discards a concurrent
    save. No filesystem offers a compare-and-swap rename: the comparison narrows
    that window to the rename itself rather than closing it.
    """
    source, destination = Path(source).absolute(), Path(destination).absolute()
    with control_directory(source.parent, trusted=True) as source_parent, control_directory(destination.parent) as destination_parent:
        def replace() -> None:
            if replaces is not None:
                _require_preimage(destination, replaces, destination_parent)
            if os.name == 'nt':
                os.replace(source, destination)
            else:
                os.replace(source.name, destination.name, src_dir_fd=source_parent, dst_dir_fd=destination_parent)

        while_busy(replace, seconds=seconds)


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
    directory change is flushed to disk before returning, and it waits for a
    program that has either file open. Elsewhere a plain ``os.replace`` plus a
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
    while_busy(lambda: move_file_ex(str(src), str(dst), flags), seconds=LONG_WAIT_S)


def read_while_replaced(path: Path) -> bytes:
    """Read a file that :func:`durable_replace` may be replacing. Windows refuses to open it for that moment, which
    says nothing about what it holds."""
    return while_busy(path.read_bytes)
