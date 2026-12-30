"""Who owns an update: the OS-held update lock and the convergence handoff.

The lock file is never removed, and a child inherits the right to converge only from a live owner.
"""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path

from daecore import paths
from daecore.held_lock import HeldFileLock, acquire_held_lock
from daecore.relay_support import protocol, start_barriers
from daecore.relay_support.environment import handoff_value


def update_lock_path(home: Path | None = None) -> Path:
    """The update lock every runtime transition serializes on.

    Host launchers and relays refuse to spawn daemons while a live process
    owns this lock, so a transition never races a demand start against a
    half-moved runtime. The lock is OS-held for the owner's lifetime, which
    also makes it the liveness authority for the update transaction's record:
    a record whose lock is free was left by a dead owner, regardless of
    whether its recorded pid has been recycled.
    """
    return (home if home is not None else paths.home()) / protocol.UPDATE_LOCK_NAME


def acquire_update_lock(lock_path: Path, *, notice_only: bool = False) -> HeldFileLock | None:
    """Acquire the persistent update lock without blocking.

    The file is never removed: OS-held ownership prevents concurrent
    updates and lost notice writes. ``notice_only`` keeps this exclusion
    while telling readers that no code or runtime pointer is changing.
    Actual updates continue to block attachment through the live-owner state.
    """
    return acquire_held_lock(
        lock_path,
        purpose=protocol.RELEASE_NOTICE_LOCK_PURPOSE if notice_only else None,
    )


def lock_held_by_live_owner(path: Path) -> bool:
    """Whether a live process holds this lock now.

    The recorded owner must be alive and the OS lock taken; a crashed holder's recorded process
    ID alone proves nothing once the system gives that number to another process.
    """
    from daecore.held_lock import lock_is_held
    from daecore.relay_support import identity, processes

    state = identity.read_lock_state(path)
    if state is None or state.get('state') != 'active' or state.get('purpose') == protocol.RELEASE_NOTICE_LOCK_PURPOSE:
        return False
    pid = state.get('pid')
    if not isinstance(pid, int) or isinstance(pid, bool) or not processes.pid_is_alive(pid):
        return False
    try:
        return lock_is_held(path)
    except OSError:
        return False


def recovery_marker_path() -> Path:
    """Beside the update lock while a recovery holds it, naming that recovery's process."""
    return update_lock_path().with_name('update-recovery.json')


@contextlib.contextmanager
def recovery_marked():
    """Say, while this process holds the update lock to recover, that the holder is a recovery.

    The mark sits beside the lock, because every release's candidate accepts its parent's lock
    only when the lock's own record looks like an ordinary update's.
    """
    path = recovery_marker_path()
    path.write_text(json.dumps({'pid': os.getpid()}), encoding='utf-8')
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def recovery_holds_update_lock() -> bool:
    """Whether a live recovery holds the update lock, as it does after reopening while it finishes."""
    from daecore.relay_support.identity import read_lock_state

    try:
        marked = json.loads(recovery_marker_path().read_text(encoding='utf-8')).get('pid')
    except (OSError, ValueError, AttributeError):
        return False
    state = read_lock_state(update_lock_path()) or {}
    return marked is not None and state.get('pid') == marked and lock_held_by_live_owner(update_lock_path())


def update_in_progress() -> bool:
    """Whether a live explicit updater currently owns ``update.lock``."""
    from daecore.paths import home

    return start_barriers.update_in_progress(home())


UPDATE_CONVERGENCE_ENV_VAR = 'DAECORE_UPDATE_CONVERGENCE'


def update_owner_is_live(pid: int, start: str) -> bool:
    """Prove the original coordinator still owns this home's OS update lock."""
    from daecore.held_lock import lock_is_held
    from daecore.lifecycle_gate import process_start_identity
    from daecore.relay_support.identity import read_lock_state

    if type(pid) is not int or pid <= 0 or not isinstance(start, str) or not start:
        return False
    try:
        path = update_lock_path()
        state = read_lock_state(path) or {}
        return (state.get('pid') == pid and state.get('state') == 'active'
                and state.get('purpose') in (None, 'update')
                and process_start_identity(pid) == start and lock_is_held(path))
    except (OSError, ValueError, TypeError, RuntimeError):
        return False


def update_convergence_owner() -> tuple[int, str] | None:
    """Ignore an ambient marker unless it names this home's live coordinator."""
    from daecore.paths import home

    try:
        value = json.loads(handoff_value(UPDATE_CONVERGENCE_ENV_VAR) or 'null')
        if (not isinstance(value, dict) or set(value) != {'home', 'pid', 'start'}
                or value['home'] != str(home().resolve())
                or not update_owner_is_live(value['pid'], value['start'])):
            return None
        return value['pid'], value['start']
    except (OSError, ValueError, TypeError, RecursionError, RuntimeError):
        return None


def update_convergence_environment() -> dict[str, str]:
    """Forward the original owner through candidate checks and convergence."""
    from daecore.lifecycle_gate import process_start_identity
    from daecore.paths import home

    owner = update_convergence_owner()
    if owner is None:
        pid = os.getpid()
        start = process_start_identity(pid)
        if not update_owner_is_live(pid, start):
            return {}
        owner = pid, start
    env = {UPDATE_CONVERGENCE_ENV_VAR: json.dumps({
        'home': str(home().resolve()), 'pid': owner[0], 'start': owner[1],
    }, separators=(',', ':'))}
    from daecore.daemon.runtime import recorded_seed_venv

    if (seed := recorded_seed_venv()) is not None:
        env['DAECORE_SEED_VENV'] = str(seed)
    return env


__all__ = [
    'UPDATE_CONVERGENCE_ENV_VAR',
    'acquire_update_lock',
    'update_convergence_environment',
    'update_convergence_owner',
    'update_lock_path',
    'update_in_progress',
    'update_owner_is_live',
]
