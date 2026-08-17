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


def operation_admission_gate_path() -> Path:
    """The writer-priority gate in front of the shared admission lock."""
    from daecore.daemon.lifecycle_gate import lifecycle_control_dir

    return lifecycle_control_dir() / "operation-admission-gate.lock"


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
    _gate_handle: BinaryIO | None = None
    _gate_unlock: Callable[[int], None] | None = None
    _released: bool = False

    @property
    def active(self) -> bool:
        return not self._released and not self._handle.closed

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        try:
            try:
                self._unlock(self._handle.fileno())
            finally:
                self._handle.close()
        finally:
            if self._gate_handle is not None and self._gate_unlock is not None:
                try:
                    self._gate_unlock(self._gate_handle.fileno())
                finally:
                    self._gate_handle.close()

    def __enter__(self) -> OperationAdmissionLease:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


def acquire_operation_admission_lease(
    *,
    exclusive: bool,
    timeout_sec: float = 0.0,
    on_wait: Callable[[], None] | None = None,
) -> OperationAdmissionLease | None:
    """Acquire shared live admission or a writer-priority exclusive lease.

    Shared callers briefly cross a separate gate before taking the main lock.
    An exclusive caller holds that gate while existing shared holders drain,
    so newly queued watcher or foreground work cannot continually overtake it.
    ``on_wait`` runs at most once, after the first retryable contention.
    """
    if timeout_sec < 0:
        raise ValueError("operation admission timeout must be non-negative")
    path = operation_admission_lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_sec
    waiting_reported = False

    def report_waiting() -> None:
        nonlocal waiting_reported
        if waiting_reported or on_wait is None:
            return
        waiting_reported = True
        on_wait()

    def acquire_file_lock(
        lock_path: Path,
        *,
        lock_exclusive: bool,
    ) -> tuple[BinaryIO, Callable[[int], None]] | None:
        while True:
            flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
            handle = os.fdopen(os.open(lock_path, flags, 0o600), "r+b")
            lock, unlock = _lock_ops(exclusive=lock_exclusive)
            try:
                lock(handle.fileno())
                return handle, unlock
            except OSError as exc:
                handle.close()
                if not _is_contention(exc):
                    raise
                if time.monotonic() >= deadline:
                    return None
                report_waiting()
                time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))

    gate = acquire_file_lock(
        operation_admission_gate_path(),
        lock_exclusive=exclusive,
    )
    if gate is None:
        return None
    gate_handle, gate_unlock = gate
    main_handle: BinaryIO | None = None
    main_unlock: Callable[[int], None] | None = None
    handed_off = False
    try:
        main = acquire_file_lock(path, lock_exclusive=exclusive)
        if main is None:
            return None
        main_handle, main_unlock = main
        if not exclusive:
            released_gate = gate_handle
            gate_handle = None
            try:
                gate_unlock(released_gate.fileno())
            finally:
                released_gate.close()
            gate_unlock = None
        assert main_handle is not None
        assert main_unlock is not None
        lease = OperationAdmissionLease(
            path=path,
            exclusive=exclusive,
            _handle=main_handle,
            _unlock=main_unlock,
            _gate_handle=gate_handle,
            _gate_unlock=gate_unlock,
        )
        handed_off = True
        return lease
    finally:
        if not handed_off and main_handle is not None and main_unlock is not None:
            try:
                main_unlock(main_handle.fileno())
            finally:
                main_handle.close()
        # A returned exclusive lease owns the gate until its main lock is
        # released. Every other path must reopen admission immediately.
        if gate_handle is not None and not handed_off:
            try:
                gate_unlock(gate_handle.fileno())
            finally:
                gate_handle.close()


__all__ = [
    "OperationAdmissionLease",
    "acquire_operation_admission_lease",
    "operation_admission_gate_path",
    "operation_admission_lock_path",
]
