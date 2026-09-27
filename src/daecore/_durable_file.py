"""Same-filesystem publication barriers for already-flushed file contents."""
import os
import time
from pathlib import Path

_REPLACE_RETRIES = 10
_REPLACE_BACKOFF_S = 0.05
_MOVEFILE_REPLACE_EXISTING = 0x1
_MOVEFILE_WRITE_THROUGH = 0x8
_ERROR_ACCESS_DENIED = 5
_ERROR_SHARING_VIOLATION = 32
_kernel32_move_file_ex = None


def _fsync_directory(path: Path) -> None:
    # Unlike best-effort cleanup, publication cannot ignore a failed barrier.
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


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
    directory change is flushed to disk before returning, and a serving reader's
    transient sharing violation (error 32; access-denied 5 is treated the same)
    is retried on the same bounded envelope as other short publication renames.
    Elsewhere a plain ``os.replace`` plus a parent-directory fsync provides the
    ordering on filesystems that honor it. The caller must flush source bytes
    first and stage them on the destination filesystem. Failure can occur after
    replacement: callers must not assume the old destination remains installed.
    """
    if os.name != 'nt':
        os.replace(src, dst)
        _fsync_directory(dst.parent)
        return
    flags = _MOVEFILE_REPLACE_EXISTING | _MOVEFILE_WRITE_THROUGH
    for attempt in range(_REPLACE_RETRIES):
        try:
            _win_move_file_ex(str(src), str(dst), flags)
            return
        except OSError as exc:
            transient = getattr(exc, 'winerror', None) in (
                _ERROR_SHARING_VIOLATION,
                _ERROR_ACCESS_DENIED,
            )
            if transient and attempt < _REPLACE_RETRIES - 1:
                time.sleep(_REPLACE_BACKOFF_S)
                continue
            raise
