"""Replace a file so that readers see it whole, and read one that may be replaced right now."""
import os
import time
from collections.abc import Callable
from pathlib import Path

_ATTEMPTS = 10
_FIRST_PAUSE_S = 0.001
_MOVEFILE_REPLACE_EXISTING = 0x1
_MOVEFILE_WRITE_THROUGH = 0x8
_kernel32_move_file_ex = None


def _fsync_directory(path: Path) -> None:
    # Unlike best-effort cleanup, publication cannot ignore a failed barrier.
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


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


def _win_move_file_ex(src: str, dst: str, flags: int) -> None:
    """Rename *src* over *dst* via Win32 ``MoveFileExW``; raise on failure.

    Isolated as a single seam so the durability flags are observable and the
    kernel binding stays off the import path on non-Windows platforms.
    """
    import ctypes

    global _kernel32_move_file_ex
    move_file_ex = _kernel32_move_file_ex
    if move_file_ex is None:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        move_file_ex = kernel32.MoveFileExW
        move_file_ex.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD)
        move_file_ex.restype = wintypes.BOOL
        _kernel32_move_file_ex = move_file_ex
    if not move_file_ex(src, dst, flags):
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
    _while_busy(lambda: _win_move_file_ex(str(src), str(dst), flags))


def read_while_replaced(path: Path) -> bytes:
    """Read a file that :func:`durable_replace` may be replacing. Windows refuses to open it for that moment, which
    says nothing about what it holds."""
    return _while_busy(path.read_bytes)
