"""Cross-process shared/exclusive admission lease."""
from __future__ import annotations

import ctypes
import errno
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO


def operation_admission_lock_path() -> Path:
    from daecore.daemon.lifecycle_gate import lifecycle_control_dir

    return lifecycle_control_dir() / "operation-admission.lock"


def _is_contention(exc: OSError) -> bool:
    return exc.errno in {errno.EACCES, errno.EAGAIN, errno.EBUSY} or getattr(
        exc, "winerror", None
    ) in {32, 33}


def _lock_ops(*, exclusive: bool) -> tuple[Callable[[int], None], Callable[[int], None]]:
    if os.name != "nt":
        import fcntl

        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH

        def lock(fd: int) -> None:
            fcntl.flock(fd, mode | fcntl.LOCK_NB)

        def unlock(fd: int) -> None:
            fcntl.flock(fd, fcntl.LOCK_UN)

        return lock, unlock

    import msvcrt
    from ctypes import wintypes

    class OVERLAPPED(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_void_p),
            ("InternalHigh", ctypes.c_void_p),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    lock_file = kernel32.LockFileEx
    lock_file.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(OVERLAPPED),
    ]
    lock_file.restype = wintypes.BOOL
    unlock_file = kernel32.UnlockFileEx
    unlock_file.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(OVERLAPPED),
    ]
    unlock_file.restype = wintypes.BOOL
    flags = 0x1 | (0x2 if exclusive else 0x0)
    overlapped = OVERLAPPED()

    def lock(fd: int) -> None:
        handle = wintypes.HANDLE(msvcrt.get_osfhandle(fd))
        if not lock_file(handle, flags, 0, 1, 0, ctypes.byref(overlapped)):
            code = ctypes.get_last_error()
            raise OSError(code, "operation admission lock is held", None, code)

    def unlock(fd: int) -> None:
        handle = wintypes.HANDLE(msvcrt.get_osfhandle(fd))
        if not unlock_file(handle, 0, 1, 0, ctypes.byref(overlapped)):
            code = ctypes.get_last_error()
            raise OSError(code, "operation admission unlock failed", None, code)

    return lock, unlock


@dataclass
class OperationAdmissionLease:
    path: Path
    exclusive: bool
    _handle: BinaryIO
    _unlock: Callable[[int], None]
    _released: bool = False

    @property
    def active(self) -> bool:
        return not self._released and not self._handle.closed

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        try:
            self._unlock(self._handle.fileno())
        finally:
            self._handle.close()

    def __enter__(self) -> OperationAdmissionLease:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


def acquire_operation_admission_lease(
    *,
    exclusive: bool,
    timeout_sec: float = 0.0,
) -> OperationAdmissionLease | None:
    if timeout_sec < 0:
        raise ValueError("operation admission timeout must be non-negative")
    path = operation_admission_lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_sec
    while True:
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
        handle = os.fdopen(os.open(path, flags, 0o600), "r+b")
        lock, unlock = _lock_ops(exclusive=exclusive)
        try:
            lock(handle.fileno())
            return OperationAdmissionLease(path, exclusive, handle, unlock)
        except OSError as exc:
            handle.close()
            if not _is_contention(exc):
                raise
            if time.monotonic() >= deadline:
                return None
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))


__all__ = [
    "OperationAdmissionLease",
    "acquire_operation_admission_lease",
    "operation_admission_lock_path",
]
