"""Cross-process shared/exclusive admission lease."""
from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from daecore._exclusive_lock import OperationAdmissionLockError, lock_contended, lock_operations
from daecore.relay_support.custody import PROBED_FILE_REPLACED, held_file_replaced


def operation_admission_lock_path() -> Path:
    from daecore.lifecycle_gate import lifecycle_control_dir

    return lifecycle_control_dir() / "operation-admission.lock"


def operation_admission_gate_path() -> Path:
    """The writer-priority gate in front of the shared admission lock."""
    from daecore.lifecycle_gate import lifecycle_control_dir

    return lifecycle_control_dir() / "operation-admission-gate.lock"


# Each admission file by the name a fault reports, never its path.
_LOCK_NAMES = {
    "operation-admission-gate.lock": "operation admission gate",
    "operation-admission.lock": "operation admission lock",
    "operation-writes-gate.lock": "operation writer gate",
    "operation-writes.lock": "operation writer lock",
    "content-publication-gate.lock": "content publication gate",
    "content-publication.lock": "content publication lock",
}


def _fault(path: Path, exc: OSError) -> OperationAdmissionLockError:
    return OperationAdmissionLockError.from_fault(_LOCK_NAMES.get(path.name, "operation lock"), exc)


@dataclass
class OperationAdmissionLease:
    path: Path
    exclusive: bool
    _handle: BinaryIO
    _unlock: Callable[[int], None]
    _gate_handle: BinaryIO | None = None
    _gate_unlock: Callable[[int], None] | None = None
    _released: bool = False
    observation: bool = False
    read_only: bool = False
    _parent: OperationAdmissionLease | None = None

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
            try:
                if self._gate_handle is not None and self._gate_unlock is not None:
                    try:
                        self._gate_unlock(self._gate_handle.fileno())
                    finally:
                        self._gate_handle.close()
            finally:
                if self._parent is not None:
                    self._parent.release()

    def __enter__(self) -> OperationAdmissionLease:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


def exclusive_admission_held(*, retry: bool = True) -> bool:
    """Observe the main lock, not a writer still waiting at its priority gate.

    This is only an exclusion proof. The frozen-read handshake separately
    proves the exact maintenance owner and its durable manifest. A file that a
    purge removed while it was probed proves nothing, so the current file is
    probed instead, once.
    """
    path = operation_admission_lock_path()
    try:
        handle = path.open('r+b')
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise _fault(path, exc) from exc
    lock, unlock = lock_operations(exclusive=False)
    with handle:
        try:
            lock(handle.fileno())
        except OSError as exc:
            if lock_contended(exc):
                return True
            # A lock that failed proves nothing about who holds it.
            raise _fault(path, exc) from exc
        if not _released_as_replaced(handle, path):
            unlock(handle.fileno())
            return False
    if retry:
        return exclusive_admission_held(retry=False)
    raise OSError(PROBED_FILE_REPLACED)


def acquire_diagnostic_log_lease() -> OperationAdmissionLease | None:
    """Take nonblocking write permission for telemetry outside an operation."""
    return acquire_operation_admission_lease(exclusive=False)



def acquire_operation_admission_lease(
    *,
    exclusive: bool,
    timeout_sec: float | None = 0.0,
    on_wait: Callable[[], None] | None = None,
    observation: bool = False,
    read_only: bool = False,
    on_poll: Callable[[], None] | None = None,
    wait_for_writes: bool = False,
) -> OperationAdmissionLease | None:
    """Keep offline exclusion global; let diagnostic readers bypass only writes.

    A read that enters before Doctor holds the writer lock through its read
    effects. A read arriving after Doctor closes the writer gate proceeds with
    effects disabled. Both keep the global shared lease, so offline maintenance
    still drains every live reader before replacing state.
    """
    if timeout_sec is not None and timeout_sec < 0:
        raise ValueError("operation admission timeout must be non-negative")
    if observation and not exclusive:
        raise ValueError('observation requires exclusive writer admission')
    deadline = None if timeout_sec is None else time.monotonic() + timeout_sec
    main = _acquire_gate(
        operation_admission_lock_path(), operation_admission_gate_path(),
        exclusive=exclusive and not observation, deadline=deadline,
        on_wait=on_wait, on_poll=on_poll,
    )
    if main is None or exclusive and not observation:
        return main
    try:
        writer = _acquire_gate(
            main.path.with_name('operation-writes.lock'),
            main.path.with_name('operation-writes-gate.lock'),
            exclusive=observation,
            deadline=time.monotonic() if read_only else (None if wait_for_writes else deadline),
            on_wait=on_wait, on_poll=on_poll,
        )
        if writer is None:
            if read_only:
                main.read_only = True
                return main
            main.release()
            return None
        writer.observation = observation
        writer._parent = main
        return writer
    except BaseException:
        main.release()
        raise


def acquire_content_publication_lease(
    *, exclusive: bool, timeout_sec: float = 5.0,
    on_poll: Callable[[], None] | None = None,
) -> OperationAdmissionLease | None:
    """Serialize content handoff with exclusions across serving processes.

    Publishers share the short handoff lease. Exclusion admission holds it
    exclusively before taking index or canonical writer locks. Keeping these
    files in the existing control directory also covers a home relocation.
    """
    if timeout_sec < 0:
        raise ValueError('content publication timeout must be non-negative')
    root = operation_admission_lock_path().parent
    return _acquire_gate(
        root / 'content-publication.lock', root / 'content-publication-gate.lock',
        exclusive=exclusive, deadline=time.monotonic() + timeout_sec,
        on_wait=None, on_poll=on_poll,
    )


def _released_as_replaced(handle: BinaryIO, lock_path: Path) -> bool:
    """Whether a purge removed the file ``handle`` holds; the handle is then closed, which releases it.

    A check that fails is a fault of the lock file, never another holder.
    """
    try:
        replaced = held_file_replaced(handle.fileno(), lock_path)
    except BaseException as exc:
        handle.close()
        if isinstance(exc, OSError):
            raise _fault(lock_path, exc) from exc
        raise
    if replaced:
        handle.close()
    return replaced


def _acquire_gate(
    path: Path,
    gate_path: Path,
    *,
    exclusive: bool,
    deadline: float | None,
    on_wait: Callable[[], None] | None,
    on_poll: Callable[[], None] | None,
) -> OperationAdmissionLease | None:
    """One writer-priority lock; the exclusive holder keeps its gate closed.

    A failure other than another holder raises :class:`OperationAdmissionLockError` at once; contention
    waits until ``deadline`` and then returns None.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise _fault(path, exc) from exc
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
        retook = False
        while True:
            flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
            try:
                fd = os.open(lock_path, flags, 0o600)
            except OSError as exc:
                raise _fault(lock_path, exc) from exc
            try:
                handle = os.fdopen(fd, "r+b")
            except BaseException:
                os.close(fd)
                raise
            try:
                lock, unlock = lock_operations(exclusive=lock_exclusive)
                lock(handle.fileno())
            except BaseException as exc:
                # Closing also releases a native lock acquired just before
                # cancellation. A traceback must never retain lock custody.
                handle.close()
                if not isinstance(exc, OSError):
                    raise
                if not lock_contended(exc):
                    raise _fault(lock_path, exc) from exc
            else:
                if not _released_as_replaced(handle, lock_path):
                    return handle, unlock
                # The current file is taken at once; a further removal waits like another holder.
                if not retook:
                    retook = True
                    continue
            if deadline is not None and time.monotonic() >= deadline:
                return None
            if on_poll is not None:
                on_poll()
            report_waiting()
            time.sleep(0.05 if deadline is None else min(0.05, max(0.0, deadline - time.monotonic())))

    gate = acquire_file_lock(
        gate_path,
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
        try:
            if not handed_off and main_handle is not None and main_unlock is not None:
                try:
                    main_unlock(main_handle.fileno())
                finally:
                    main_handle.close()
        finally:
            # An exclusive lease owns its gate; every failed acquisition must
            # reopen it even if releasing the main lock also fails.
            if gate_handle is not None and not handed_off:
                try:
                    gate_unlock(gate_handle.fileno())
                finally:
                    gate_handle.close()


__all__ = [
    "OperationAdmissionLease",
    "acquire_operation_admission_lease",
    "exclusive_admission_held",
    "operation_admission_gate_path",
    "operation_admission_lock_path",
]
