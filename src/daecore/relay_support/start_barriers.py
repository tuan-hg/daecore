"""What keeps Daecore from starting: the off switch, an update, an uninstall, maintenance or a moved home folder."""
from __future__ import annotations

import errno
import json
import os
import stat
from pathlib import Path

from daecore.relay_support import (
    custody,
    diagnostics,
    home_location,
    identity,
    processes,
    protocol,
    startup_files,
    uninstall_record,
)


def native_lifecycle_state() -> str:
    """Disable state for this relay: user scope plus the launch workspace."""
    try:
        home = home_location.daecore_home()
    except home_location.HomePointerError:
        # An open pipe cannot check either disable switch until the location is repaired.
        return "indeterminate"
    candidates = [identity.user_sentinel_path(home)]
    if identity._LAUNCH_CWD is not None:
        candidates.append(identity.project_sentinel_path(home, Path(identity._LAUNCH_CWD)))
    return identity.disable_sentinel_state(candidates)


def native_lifecycle_disabled() -> bool:
    """True when the relay must not proxy or spawn.

    Indeterminate fails CLOSED: the daemon this relay proxies serves
    mutation tools, so a fence that cannot be ruled out refuses rather
    than serves through.
    """
    return native_lifecycle_state() != "enabled"


def update_lock_path(home: Path) -> Path:
    """The persistent OS-lock file ``daecore update`` holds while it installs."""
    return home / protocol.UPDATE_LOCK_NAME


def update_in_progress(home: Path) -> bool:
    """True while ``daecore update`` records an active, live owner under ``home``.

    Held iff the lock's JSON ``state`` is ``active`` and the recorded pid is
    alive; mtime never decides. A crashed updater leaves ``active`` behind with
    a dead pid (the OS released the lock when the process died), so that reads
    False. The file is never unlinked here: the lock's own acquire/release
    protocol owns its lifecycle, and a reader that deleted it could let a
    second updater create and lock a new inode while the first is still
    installing. Passive release notices share the writer lock but never
    replace code, so they do not block readers or daemon startup.
    """
    state = identity.read_lock_state(update_lock_path(home))
    if state is None or state.get("state") != "active":
        return False
    if state.get("purpose") == protocol.RELEASE_NOTICE_LOCK_PURPOSE:
        return False
    raw_pid = state.get("pid")
    if isinstance(raw_pid, bool):
        return False
    try:
        pid = int(raw_pid)
    except (TypeError, ValueError, OverflowError):
        return False
    return processes.pid_is_alive(pid)


def _update_in_progress() -> bool:
    return update_in_progress(home_location.daecore_home())


def _maintenance_barrier(reason: str) -> dict:
    return protocol.maintenance_refusal(reason=reason, mode='maintenance')


def _native_maintenance_intent_refusal() -> dict | None:
    """Refuse a spawn while a durable maintenance intent stands or cannot be read."""
    try:
        path = startup_files.maintenance_intent_path(home_location.daecore_home())
        payload = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None
    except (startup_files.UnsafeControlPathError, OSError, ValueError) as exc:
        return _maintenance_barrier(f'maintenance intent unavailable: {diagnostics.exception_reason(exc)}')
    reason = protocol.validate_maintenance_intent(payload)
    if reason is not None:
        return _maintenance_barrier(reason)
    return protocol.maintenance_refusal(
        reason='durable maintenance intent is active',
        mode='maintenance',
        operation=payload['operation'],
        owner_pid=payload['owner_pid'],
        owner_start_identity=payload['owner_start_identity'],
        correlation_id=payload['correlation_id'],
    )


def _native_maintenance_manifest_refusal() -> dict | None:
    """Treat any independently present operation manifest as a spawn barrier."""
    try:
        path = startup_files.maintenance_manifest_path(home_location.daecore_home())
        payload = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None
    except (startup_files.UnsafeControlPathError, OSError, ValueError) as exc:
        return _maintenance_barrier(f'maintenance manifest unavailable: {diagnostics.exception_reason(exc)}')
    refusal = _maintenance_barrier('durable maintenance manifest exists without a usable intent')
    operation = payload.get('operation') if isinstance(payload, dict) else None
    if _is_operation_name(operation):
        refusal['operation'] = operation
    return refusal


def _is_operation_name(value) -> bool:
    return isinstance(value, str) and value != '' and value == value.strip()


def _native_maintenance_artifact_refusal() -> dict | None:
    """Refuse when either language-neutral maintenance artifact is present."""
    intent = _native_maintenance_intent_refusal()
    if intent is not None:
        return intent
    return _native_maintenance_manifest_refusal()


def native_home_refusal(*, missing: bool = True) -> dict | None:
    """Refuse a start where there is no Daecore home: the folder moved, is a set-aside copy, or is absent.

    A start checks this before it creates anything, so a program still pointed at an old folder
    neither writes into it nor brings it back once it is removed. ``missing=False`` asks only
    about a folder that is there and set aside.
    """
    home = home_location.daecore_home()
    if startup_files.is_set_aside(home):
        target = startup_files.moved_to(home)
        return protocol.home_refusal(status='moved' if target else 'set_aside', home=str(home), moved_to=target)
    if missing:
        try:
            absent = not stat.S_ISDIR(os.stat(home).st_mode)
        except FileNotFoundError:
            absent = True
        except OSError:
            # Unreadable is not absent: the start goes on and reports what it then cannot do.
            absent = False
        if absent:
            return protocol.home_refusal(status='missing', home=str(home))
    return None


def _native_uninstall_spawn_refusal() -> dict | None:
    """Refuse startup for an unfinished or completed uninstall, or a record that cannot be read."""
    try:
        payload = json.loads(startup_files.uninstall_journal_path(home_location.daecore_home()).read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None
    except (startup_files.UnsafeControlPathError, OSError, ValueError) as exc:
        return uninstall_record.uninstall_recovery_refusal(
            status='failed', spawn_allowed=False,
            reason=f'cannot verify uninstall journal: {diagnostics.exception_reason(exc)}',
        )
    return uninstall_record.uninstall_start_refusal(payload)


def _native_lifecycle_spawn_refusal() -> dict | None:
    """Probe the OS-held lifecycle lease.

    The JSON body is diagnostic only; stale metadata never refuses a spawn
    once the OS lease is free. Failure to verify is fail-closed and retryable.
    """
    try:
        lease = _probe_lease()
        if lease == 'replaced':
            # A purge removed the file while it was probed, which proves nothing: probe the current one, once.
            lease = _probe_lease()
    except (startup_files.UnsafeControlPathError, OSError) as exc:
        return _unverified_lease(diagnostics.exception_reason(exc))
    if lease == 'replaced':
        return _unverified_lease(custody.PROBED_FILE_REPLACED)
    if lease == 'held':
        return protocol.maintenance_refusal(
            reason='OS lifecycle lease is active; owner identity is unverified',
            owner_verified=False,
        )
    return None


def _unverified_lease(cause: str) -> dict:
    return protocol.maintenance_refusal(reason=f'cannot verify lifecycle control lease: {cause}')


def _probe_lease() -> str:
    """Take and release the lease once: ``free``, ``held``, or ``replaced`` when its path names another file by then."""
    path = startup_files.lifecycle_lock_path(home_location.daecore_home())
    try:
        # Only absence proves the lease free; Path.exists() would also read an unreadable file as absent.
        path.stat()
    except FileNotFoundError:
        return 'free'
    fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0), 0o600)
    try:
        if not _take_lease(fd):
            return 'held'
        replaced = custody.held_file_replaced(fd, path)
        _release_lease(fd)
    finally:
        os.close(fd)  # After a fault, this releases the lease.
    return 'replaced' if replaced else 'free'


def _take_lease(fd: int) -> bool:
    """Whether the lease was free. Only contention reads as held; any other fault is raised."""
    try:
        if os.name == 'nt':
            import msvcrt

            os.lseek(fd, protocol.LIFECYCLE_LOCK_BYTE, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno not in {errno.EACCES, errno.EAGAIN}:
            raise
        return False
    return True


def _release_lease(fd: int) -> None:
    if os.name == 'nt':
        import msvcrt

        os.lseek(fd, protocol.LIFECYCLE_LOCK_BYTE, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)
