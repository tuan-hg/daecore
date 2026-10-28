"""External daemon-start versus destructive-maintenance exclusion.

The OS-held lease lives outside every removable Daecore home. JSON metadata
is diagnostic only: process exit releases the authority even when stale bytes
remain, and the next owner safely overwrites them.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, BinaryIO

from daecore import exception_text
from daecore._exclusive_lock import LifecycleLockError, LockFault, lock_contended, lock_operations
from daecore.private_files import control_descriptor, control_directory
from daecore.relay_support import protocol, startup_files

_SCHEMA_VERSION = 1
_HEARTBEAT_SECONDS = 2.0
# A heartbeat rewrites a held lease's metadata in place, so another process
# can read it half written. Such a reader rereads briefly before calling the
# owner unverified; metadata that stays unreadable is still unverified.
_TORN_METADATA_REREADS = 2
_TORN_METADATA_PAUSE_SECONDS = 0.01


class LifecycleMode(str, Enum):
    STARTUP = 'startup'
    MAINTENANCE = 'maintenance'
    HOST_CONFIG = 'host-config'


class LifecycleGateError(RuntimeError):
    """Base lifecycle-control failure."""


class UnsafeControlPathError(LifecycleGateError):
    """The external control path resolves inside a removable Daecore home."""


class MaintenanceBusyError(LifecycleGateError):
    """Destructive maintenance could not obtain exclusive installation ownership."""


@dataclass(frozen=True)
class MaintenanceDecision:
    """Structured advisory result returned to every daemon-spawn caller."""

    active: bool
    mode: LifecycleMode | None = None
    operation: str | None = None
    retryable: bool = False
    owner_pid: int | None = None
    owner_start_identity: str | None = None
    correlation_id: str | None = None
    reason: str = ''
    # A control folder other accounts can change, when that is why the
    # maintenance records could not be read; never serialized.
    cause: OSError | None = field(default=None, compare=False)
    # The failed lock that left the lease unverified, for a proof of ownership
    # to report; never serialized.
    fault: LockFault | None = field(default=None, compare=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            'active': self.active,
            'mode': self.mode.value if self.mode is not None else None,
            'operation': self.operation,
            'retryable': self.retryable,
            'owner_pid': self.owner_pid,
            'owner_start_identity': self.owner_start_identity,
            'correlation_id': self.correlation_id,
            'reason': self.reason,
        }


@dataclass(frozen=True)
class LeaseAttempt:
    lease: LifecycleLease | None
    decision: MaintenanceDecision


def _platform_lock_ops() -> tuple[Callable[[int], None], Callable[[int], None]]:
    # On Windows, LockFileEx keeps the error code that tells a denied lock from a held one, which
    # msvcrt.locking loses. It still excludes the relay's and older runtimes' msvcrt.locking on the same
    # byte, both ways; POSIX keeps a whole-file flock.
    return lock_operations(exclusive=True, offset=protocol.LIFECYCLE_LOCK_BYTE)


def _external_dir(builder) -> Path:
    """Resolve one relay-owned control directory for this installation's home."""
    from daecore.paths import home

    try:
        return builder(home())
    except startup_files.UnsafeControlPathError as exc:
        raise UnsafeControlPathError(str(exc)) from exc


def lifecycle_control_dir() -> Path:
    """Return the per-user OS-lease directory independent of Daecore homes."""
    return _external_dir(startup_files.lifecycle_control_dir)


def lifecycle_state_dir() -> Path:
    """Return durable per-user lifecycle state that survives a POSIX reboot."""
    return _external_dir(startup_files.lifecycle_state_dir)


def lifecycle_lock_path() -> Path:
    return lifecycle_control_dir() / protocol.LIFECYCLE_LOCK_NAME


def spawn_lock_path() -> Path:
    """Return the user-wide daemon spawn election lock.

    The launch race is user-wide, just like the lifecycle lease. Keeping
    this lock outside DAECORE_HOME lets a post-purge client recreate the
    home before the external uninstall tombstone refuses its child, and the
    non-removable control namespace means home overrides cannot create
    parallel spawn domains.
    """
    return _external_dir(startup_files.spawn_lock_path)


def host_config_lock_path() -> Path:
    """Return the independent user-wide host-configuration writer lease."""
    return lifecycle_control_dir() / 'host-config.lock'


def process_start_identity(pid: int) -> str | None:
    """Return a PID-reuse-resistant process-start token when observable."""
    if not isinstance(pid, int) or pid <= 0:
        return None
    try:
        import psutil

        return f'{psutil.Process(pid).create_time():.6f}'
    except Exception:  # noqa: BLE001 - inaccessible/dead processes are unverified
        return None


def _write_payload(handle: BinaryIO, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')
    handle.seek(0)
    handle.write(encoded)
    handle.truncate()
    handle.flush()
    os.fsync(handle.fileno())


def _read_payload(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _probe_held(path: Path) -> bool:
    """True only when another handle currently owns the OS lease."""
    try:
        # Only absence proves the lease free; Path.exists() would also read an unreadable file as absent.
        path.stat()
    except FileNotFoundError:
        return False
    lock, unlock = _platform_lock_ops()
    with control_descriptor(path, writable=True) as fd:
        try:
            lock(fd)
        except OSError as exc:
            if lock_contended(exc):
                return True
            raise LifecycleLockError.from_fault('lifecycle lease', exc) from exc
        unlock(fd)
        return False


def _read_lease_decision(path: Path, *, label: str) -> MaintenanceDecision:
    """Read one live OS lease and its best-effort diagnostic metadata."""
    try:
        held = _probe_held(path)
    except OSError as exc:
        # Still fail closed. Only a failed lock call is a lock fault; finding and opening the file belong
        # to the control-file checks, which report their own errors.
        return MaintenanceDecision(
            active=True,
            retryable=True,
            reason=f'cannot verify lifecycle control lease: {exception_text.reason(exc)}',
            fault=exc if isinstance(exc, LockFault) else None,
        )
    payload = _read_payload(path)
    if not held:
        reason = (
            f'stale {label} metadata; OS lease is free'
            if payload and payload.get('state') == 'active'
            else f'{label} lease is free'
        )
        return MaintenanceDecision(active=False, reason=reason)
    for _ in range(_TORN_METADATA_REREADS):
        if payload is not None:
            break
        time.sleep(_TORN_METADATA_PAUSE_SECONDS)
        payload = _read_payload(path)

    mode: LifecycleMode | None = None
    if payload is not None:
        try:
            mode = LifecycleMode(payload.get('mode'))
        except (TypeError, ValueError):
            mode = None
    owner_pid = payload.get('owner_pid') if payload else None
    if not isinstance(owner_pid, int):
        owner_pid = None
    owner_start = payload.get('owner_start_identity') if payload else None
    if not isinstance(owner_start, str):
        owner_start = None
    observed_start = process_start_identity(owner_pid) if owner_pid is not None else None
    verified = (
        payload is not None
        and payload.get('state') == 'active'
        and owner_start is not None
        and observed_start == owner_start
    )
    return MaintenanceDecision(
        active=True,
        mode=mode if verified else None,
        operation=payload.get('operation') if verified else None,
        retryable=True,
        owner_pid=owner_pid if verified else None,
        owner_start_identity=owner_start if verified else None,
        correlation_id=payload.get('correlation_id') if verified else None,
        reason=(
            (
                'lifecycle maintenance/startup lease is active'
                if label == 'lifecycle'
                else f'{label} lease is active'
            )
            if verified
            else (
                'OS lifecycle lease is active; owner identity is unverified'
                if label == 'lifecycle'
                else f'OS {label} lease is active; owner identity is unverified'
            )
        ),
    )


def read_lifecycle_decision() -> MaintenanceDecision:
    """Read the daemon-start/maintenance lease."""
    return _read_lease_decision(lifecycle_lock_path(), label='lifecycle')


def read_host_config_decision() -> MaintenanceDecision:
    """Read the independent host-configuration writer lease."""
    return _read_lease_decision(host_config_lock_path(), label='host-config writer')


@dataclass
class LifecycleLease:
    """Acquired OS lease with diagnostic heartbeat and idempotent release."""

    path: Path
    mode: LifecycleMode
    operation: str
    correlation_id: str
    _handle: BinaryIO
    _unlock: Callable[[int], None]
    _payload: dict[str, Any]
    _custody: ExitStack
    _released: bool = False
    _write_guard: threading.Lock = field(default_factory=threading.Lock)
    _stop_heartbeat: threading.Event = field(default_factory=threading.Event)
    _heartbeat_thread: threading.Thread | None = None

    def read_decision(self) -> MaintenanceDecision:
        """Read ownership without racing this lease's heartbeat or release.

        Ordinary observers use the best-effort diagnostic readers instead.
        """
        with self._write_guard:
            label = 'host-config writer' if self.mode is LifecycleMode.HOST_CONFIG else 'lifecycle'
            if self._released:
                return MaintenanceDecision(active=False, reason=f'{label} lease is released')
            return _read_lease_decision(self.path, label=label)

    def start_heartbeat(self) -> None:
        def run() -> None:
            while not self._stop_heartbeat.wait(_HEARTBEAT_SECONDS):
                with self._write_guard:
                    if self._released:
                        return
                    self._payload['heartbeat_at'] = time.time()
                    try:
                        _write_payload(self._handle, self._payload)
                    except OSError:
                        # The OS lock remains the authority. A metadata write
                        # failure cannot release or counterfeit ownership.
                        pass

        self._heartbeat_thread = threading.Thread(
            target=run,
            name='daecore-lifecycle-heartbeat',
            daemon=True,
        )
        self._heartbeat_thread.start()

    def release(self) -> None:
        if self._released:
            return
        self._stop_heartbeat.set()
        thread = self._heartbeat_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=_HEARTBEAT_SECONDS + 0.5)
        with self._write_guard:
            if self._released:
                return
            self._released = True
            try:
                idle = dict(self._payload)
                idle.update({
                    'state': 'idle',
                    'heartbeat_at': time.time(),
                    'released_at': time.time(),
                })
                _write_payload(self._handle, idle)
            except OSError:
                pass
            finally:
                try:
                    self._unlock(self._handle.fileno())
                except OSError:
                    pass
                try:
                    self._handle.close()
                finally:
                    self._custody.close()

    def __enter__(self) -> LifecycleLease:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


def _try_acquire(
    path: Path,
    mode: LifecycleMode,
    operation: str,
) -> LifecycleLease | None:
    with control_directory(path.parent, create=True):
        pass
    lock, unlock = _platform_lock_ops()
    custody = ExitStack()
    fd = custody.enter_context(control_descriptor(path, create=True, writable=True))
    try:
        handle = os.fdopen(fd, 'r+b', closefd=False)
    except BaseException:
        custody.close()
        raise
    lease = None
    try:
        try:
            lock(handle.fileno())
        except OSError as exc:
            if lock_contended(exc):
                handle.close()
                custody.close()
                return None
            raise LifecycleLockError.from_fault('lifecycle lease', exc) from exc
        now = time.time()
        correlation_id = uuid.uuid4().hex
        payload = {
            'schema_version': _SCHEMA_VERSION,
            'state': 'active',
            'mode': mode.value,
            'operation': operation,
            'owner_pid': os.getpid(),
            'owner_start_identity': process_start_identity(os.getpid()),
            'acquired_at': now,
            'heartbeat_at': now,
            'correlation_id': correlation_id,
        }
        try:
            _write_payload(handle, payload)
        except OSError:
            unlock(handle.fileno())
            raise
        lease = LifecycleLease(
            path=path,
            mode=mode,
            operation=operation,
            correlation_id=correlation_id,
            _handle=handle,
            _unlock=unlock,
            _payload=payload,
            _custody=custody,
        )
        lease.start_heartbeat()
        return lease
    except BaseException:
        # Interruption included: until the caller holds the lease, nothing else can release it, and a kept
        # traceback must not keep the lock.
        heartbeat = lease._heartbeat_thread if lease is not None else None
        if heartbeat is not None and heartbeat.is_alive():
            lease.release()
        else:
            if not handle.closed:
                handle.close()
            custody.close()
        raise


_LEASE_POLL_SEC = 0.05


def acquire_lifecycle_lease(
    mode: LifecycleMode,
    *,
    operation: str,
    timeout_sec: float = 0.0,
) -> LeaseAttempt:
    """Acquire the lifecycle lease or return the structured active decision."""
    if not operation.strip():
        raise ValueError('operation must be non-empty')
    if timeout_sec < 0:
        raise ValueError('timeout_sec must be non-negative')
    path = lifecycle_lock_path()
    deadline = time.monotonic() + timeout_sec
    while True:
        lease = _try_acquire(path, mode, operation)
        if lease is not None:
            return LeaseAttempt(
                lease=lease,
                decision=MaintenanceDecision(
                    active=False,
                    mode=mode,
                    operation=operation,
                    correlation_id=lease.correlation_id,
                    reason='lifecycle lease acquired',
                ),
            )
        decision = read_lifecycle_decision()
        if decision.fault is not None:
            raise decision.fault  # A lock call that failed is never waited out as busy.
        if time.monotonic() >= deadline:
            return LeaseAttempt(lease=None, decision=decision)
        time.sleep(_LEASE_POLL_SEC)


@contextmanager
def acquire_exclusive_maintenance(*, operation: str) -> Iterator[None]:
    """Own both gates required for destructive installation maintenance.

    The external lifecycle lease is acquired first. It prevents a new daemon
    startup from entering while the operation is preparing or mutating state.
    The installation-global ``daemon.lock`` is acquired second; because a
    running daemon holds that lock for its full lifetime, contention refuses
    maintenance instead of racing acknowledged writes. Both authorities remain
    held through the caller's entire context and release on every exit path.
    """
    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation=operation,
    )
    if attempt.lease is None:
        owner = attempt.decision.operation or 'another lifecycle operation'
        raise MaintenanceBusyError(
            f'{operation} is blocked by {owner}; retry after it completes'
        )

    lease = attempt.lease
    try:
        from daecore.daemon_lock import LockHeldError, acquire_exclusive
        from daecore.paths import home as system_home

        with ExitStack() as stack:
            try:
                stack.enter_context(
                    acquire_exclusive(system_home() / 'daemon.lock')
                )
            except LockHeldError as exc:
                raise MaintenanceBusyError(
                    f'{operation} refused because Daecore is running; '
                    'stop Daecore and retry'
                ) from exc
            yield
    finally:
        lease.release()


def acquire_host_config_lease(
    *,
    operation: str,
    timeout_sec: float = 0.0,
) -> LeaseAttempt:
    """Acquire the user-wide host-configuration writer lease.

    This namespace is intentionally independent from daemon startup. Scoped
    uninstall and setup/alignment writers serialize against one another while
    the shared daemon remains available.
    """
    if not operation.strip():
        raise ValueError('operation must be non-empty')
    if timeout_sec < 0:
        raise ValueError('timeout_sec must be non-negative')
    path = host_config_lock_path()
    deadline = time.monotonic() + timeout_sec
    while True:
        lease = _try_acquire(path, LifecycleMode.HOST_CONFIG, operation)
        if lease is not None:
            return LeaseAttempt(
                lease=lease,
                decision=MaintenanceDecision(
                    active=False,
                    mode=LifecycleMode.HOST_CONFIG,
                    operation=operation,
                    correlation_id=lease.correlation_id,
                    reason='host-config writer lease acquired',
                ),
            )
        decision = read_host_config_decision()
        if decision.fault is not None:
            raise decision.fault  # A lock call that failed is never waited out as busy.
        if time.monotonic() >= deadline:
            return LeaseAttempt(lease=None, decision=decision)
        time.sleep(_LEASE_POLL_SEC)


__all__ = [
    'LeaseAttempt',
    'LifecycleGateError',
    'LifecycleLease',
    'LifecycleMode',
    'MaintenanceBusyError',
    'MaintenanceDecision',
    'UnsafeControlPathError',
    'acquire_host_config_lease',
    'acquire_exclusive_maintenance',
    'acquire_lifecycle_lease',
    'host_config_lock_path',
    'lifecycle_control_dir',
    'lifecycle_lock_path',
    'lifecycle_state_dir',
    'process_start_identity',
    'read_host_config_decision',
    'read_lifecycle_decision',
    'spawn_lock_path',
]
