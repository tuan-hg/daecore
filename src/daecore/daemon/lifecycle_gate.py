"""External daemon-start versus destructive-maintenance exclusion.

The OS-held lease lives outside every removable Daecore home. JSON metadata
is diagnostic only: process exit releases the authority even when stale bytes
remain, and the next owner safely overwrites them.
"""
from __future__ import annotations

import errno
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

_SCHEMA_VERSION = 1
_LOCK_BYTE = 1 << 29
_HEARTBEAT_SECONDS = 2.0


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
    if os.name == 'nt':
        import msvcrt

        def lock(fd: int) -> None:
            os.lseek(fd, _LOCK_BYTE, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

        def unlock(fd: int) -> None:
            os.lseek(fd, _LOCK_BYTE, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        def lock(fd: int) -> None:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def unlock(fd: int) -> None:
            fcntl.flock(fd, fcntl.LOCK_UN)
    return lock, unlock


def _is_contention(exc: OSError) -> bool:
    return exc.errno in {errno.EACCES, errno.EAGAIN}


def _resolve(path: Path) -> Path:
    return path.expanduser().resolve(strict=False)


def _removable_homes() -> tuple[Path, ...]:
    from daecore.paths import effective_home, home

    roots: list[Path] = []
    for candidate in (home(), effective_home()):
        resolved = _resolve(candidate)
        if resolved not in roots:
            roots.append(resolved)
    return tuple(roots)


def _validate_external_control_dir(control: Path) -> Path:
    resolved = _resolve(control)
    for removable in _removable_homes():
        if resolved == removable or resolved.is_relative_to(removable):
            raise UnsafeControlPathError(
                f'lifecycle control path {resolved} is inside removable '
                f'Daecore home {removable}'
            )
    return resolved


def lifecycle_control_dir() -> Path:
    """Return the per-user OS-lease directory independent of Daecore homes."""
    if os.name == 'nt':
        base = os.environ.get('LOCALAPPDATA')
        root = Path(base) if base else Path.home() / 'AppData' / 'Local'
        control = root / 'DaecoreControl' / 'control'
    else:
        runtime = os.environ.get('XDG_RUNTIME_DIR')
        state = os.environ.get('XDG_STATE_HOME')
        if runtime:
            control = Path(runtime) / 'daecore-control' / 'control'
        else:
            root = Path(state) if state else Path.home() / '.local' / 'state'
            control = root / 'daecore-control' / 'control'
    return _validate_external_control_dir(control)


def lifecycle_state_dir() -> Path:
    """Return durable per-user lifecycle state that survives a POSIX reboot."""
    if os.name == 'nt':
        base = os.environ.get('LOCALAPPDATA')
        root = Path(base) if base else Path.home() / 'AppData' / 'Local'
        state = root / 'DaecoreControl' / 'control'
    else:
        base = os.environ.get('XDG_STATE_HOME')
        root = Path(base) if base else Path.home() / '.local' / 'state'
        state = root / 'daecore-control' / 'control'
    return _validate_external_control_dir(state)


def lifecycle_lock_path() -> Path:
    return lifecycle_control_dir() / 'lifecycle.lock'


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
    if not path.exists():
        return False
    lock, unlock = _platform_lock_ops()
    flags = os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0)
    fd = os.open(path, flags, 0o600)
    try:
        try:
            lock(fd)
        except OSError as exc:
            if _is_contention(exc):
                return True
            raise
        unlock(fd)
        return False
    finally:
        os.close(fd)


def _read_lease_decision(path: Path, *, label: str) -> MaintenanceDecision:
    """Read one live OS lease and its best-effort diagnostic metadata."""
    try:
        held = _probe_held(path)
    except OSError as exc:
        return MaintenanceDecision(
            active=True,
            retryable=True,
            reason=f'cannot verify lifecycle control lease: {type(exc).__name__}: {exc}',
        )
    payload = _read_payload(path)
    if not held:
        reason = (
            f'stale {label} metadata; OS lease is free'
            if payload and payload.get('state') == 'active'
            else f'{label} lease is free'
        )
        return MaintenanceDecision(active=False, reason=reason)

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
    verified = owner_start is not None and observed_start == owner_start
    return MaintenanceDecision(
        active=True,
        mode=mode,
        operation=(payload.get('operation') if payload else None),
        retryable=True,
        owner_pid=owner_pid,
        owner_start_identity=owner_start,
        correlation_id=(payload.get('correlation_id') if payload else None),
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
    _released: bool = False
    _write_guard: threading.Lock = field(default_factory=threading.Lock)
    _stop_heartbeat: threading.Event = field(default_factory=threading.Event)
    _heartbeat_thread: threading.Thread | None = None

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
                self._handle.close()

    def __enter__(self) -> LifecycleLease:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


def _try_acquire(
    path: Path,
    mode: LifecycleMode,
    operation: str,
) -> LifecycleLease | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock, unlock = _platform_lock_ops()
    flags = os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0)
    fd = os.open(path, flags, 0o600)
    handle = os.fdopen(fd, 'r+b')
    try:
        try:
            lock(handle.fileno())
        except OSError as exc:
            if _is_contention(exc):
                handle.close()
                return None
            raise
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
        )
        lease.start_heartbeat()
        return lease
    except Exception:
        if not handle.closed:
            handle.close()
        raise


def acquire_lifecycle_lease(
    mode: LifecycleMode,
    *,
    operation: str,
    timeout_sec: float = 0.0,
    poll_sec: float = 0.05,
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
        if time.monotonic() >= deadline:
            return LeaseAttempt(lease=None, decision=decision)
        time.sleep(max(0.001, poll_sec))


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
        from daecore.daemon.lock import LockHeldError, acquire_exclusive
        from daecore.paths import home as system_home

        with ExitStack() as stack:
            try:
                stack.enter_context(
                    acquire_exclusive(system_home() / 'daemon.lock')
                )
            except LockHeldError as exc:
                raise MaintenanceBusyError(
                    f'{operation} refused because the daemon is running; '
                    'stop the daemon and retry'
                ) from exc
            yield
    finally:
        lease.release()


def acquire_host_config_lease(
    *,
    operation: str,
    timeout_sec: float = 0.0,
    poll_sec: float = 0.05,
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
        if time.monotonic() >= deadline:
            return LeaseAttempt(lease=None, decision=decision)
        time.sleep(max(0.001, poll_sec))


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
]
