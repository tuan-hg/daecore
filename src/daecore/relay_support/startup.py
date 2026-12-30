"""Start Daecore's service when nothing answers: elect one starter, then start it or attach to a peer's.

The relay's startup helper runs this. The package elects its starter through the same lock.
"""
from __future__ import annotations

import contextlib
import errno
import os
import time
from pathlib import Path

from daecore.relay_support import (
    custody,
    diagnostics,
    home_location,
    identity,
    protocol,
    refusals,
    runtime_selection,
    spawn_broker,
    spawn_launch,
    spawn_records,
    spawn_tracking,
    start_barriers,
    startup_files,
)

# An endless budget would let the record of an abandoned start hold every other start back for good.
_MAX_WAIT_SEC = 1e6
_DAEMON_SPAWN_POLL_SEC = 0.1
# How long a listener without a proven identity may take to prove one before
# a start treats it as occupied: the wait the relay's launch gave it before.
_OCCUPIED_GRACE_SEC = 5.0


def _open_daemon_boot_log(cmd: list[str]):
    return startup_files.open_daemon_boot_log(cmd, home_location.daecore_home())


def _wait_local_daemon_identity(
    host: str,
    port: int,
    timeout: float,
    *,
    process=None,
) -> bool:
    """Wait for health + pidfile publication, never for model readiness."""
    deadline = time.monotonic() + max(0.0, timeout)
    while time.monotonic() < deadline:
        disposition = spawn_tracking.spawn_wait_disposition(process)
        if disposition == 'stop':
            return False
        if identity._local_daemon_identity(host, port):
            return True
        if disposition == 'unknown':
            return False
        time.sleep(0.1)
    return (
        spawn_tracking.spawn_wait_disposition(process) != 'stop'
        and identity._local_daemon_identity(host, port)
    )


def take_spawn_lock(fd: int) -> bool:
    """Take the user-wide spawn lock on an open descriptor without waiting: whether it was won.

    Both spawners elect through this, the relay and ``spawning.spawn_lock``.
    On Windows it locks the past-EOF byte ``_exclusive_lock`` uses; elsewhere the
    whole file. Only contention reads as a loss; any other fault is raised.
    Closing the descriptor, including on process death, releases ownership. A
    contender never unlinks or replaces the file; only a completed purge
    removes it, so a winner re-checks that its path still names the file.
    """
    try:
        if os.name == 'nt':
            import msvcrt

            os.lseek(fd, 0xFFFFFFFE, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK}:
            raise
        return False
    return True


@contextlib.contextmanager
def daemon_spawn_election(home: Path):
    """The relay's one attempt at the spawn lock, settled once when won.

    The relay writes nothing into the file; the package's diagnostic record,
    if any, stays as it was. A lock won on a file that a purge removed
    meanwhile is dropped and taken on the current file, once.
    """
    path = startup_files.spawn_lock_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd: int | None = None
    won = False
    for _attempt in range(2):
        fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0), 0o600)
        try:
            won = take_spawn_lock(fd)
            replaced = won and custody.held_file_replaced(fd, path)
        except BaseException:
            os.close(fd)
            raise
        if not replaced:
            break
        # Closing releases the lock on the removed file.
        os.close(fd)
        fd, won = None, False
    try:
        yield won and spawn_tracking.settle_pending_spawn(home)
    finally:
        if fd is not None:
            os.close(fd)


def _spawn_turn(
    host: str,
    port: int,
    *,
    deadline: float,
) -> str:
    """Return ``ready``, ``lead``, ``occupied`` or ``refused`` for one cold-start attempt.

    The lifecycle lease is transient coordination. ``daecore enable`` can
    still own it after removing the disable sentinel, and another relay can
    own it while its daemon is starting. Neither case is a failed first call:
    wait inside this caller's existing spawn budget, adopt the peer daemon if
    it appears, or become the spawn leader after the lease clears.

    ``occupied`` is a listener that answers without a published identity and
    that the election's settlement left in place: a process no start recorded,
    or another program. A ``serve`` started into it could not bind. A daemon
    that did publish can answer ``/health`` slowly just after it starts, so a
    listener first gets ``_OCCUPIED_GRACE_SEC`` to prove its identity.
    """
    grace_ends: float | None = None
    while True:
        turn = _turn_before_asking_the_port()
        if turn is not None:
            return turn
        if identity._local_daemon_identity(host, port):
            return "ready"
        lease = start_barriers._native_lifecycle_spawn_refusal()
        if lease is not None:
            if time.monotonic() >= deadline:
                return _refused(lease)
        elif not identity.tcp_alive(host, port, timeout=identity.UNPUBLISHED_PROBE_SEC):
            return "lead"
        else:
            now = time.monotonic()
            grace_ends = now + _OCCUPIED_GRACE_SEC if grace_ends is None else grace_ends
            if now >= grace_ends:
                # The Rust relay sees an open port here, so it reports nothing itself.
                diagnostics.stderr_note(
                    f"daecore relay: Daecore cannot start, because what answers at {host}:{port} did not prove "
                    "that it is this Daecore; run `daecore restart` to see the fix.", bounded=True,
                )
            if now >= min(grace_ends, deadline):
                return "occupied"
        _pause(deadline)


def _turn_before_asking_the_port() -> str | None:
    """The turn that the records on disk decide: ``refused``, or ``lead`` to finish what was interrupted."""
    refusal = start_barriers._native_uninstall_spawn_refusal()
    if refusal is not None:
        return _refused(refusal)
    if start_barriers._native_maintenance_artifact_refusal() is not None:
        # The native-free relay cannot adjudicate encrypted operation
        # journals. Elect a leader so the package-backed ``serve`` child
        # can run the one recovery coordinator before daemon startup.
        owner = start_barriers._native_lifecycle_spawn_refusal()
        if owner is not None:
            return _refused(owner)
        diagnostics.stderr_note(
            "daecore relay: Daecore first finishes an interrupted update or restore, then starts; "
            "run `daecore restart` if its tools do not appear.", bounded=True,
        )
        return "lead"
    switch = start_barriers.native_lifecycle_state()
    if switch != "enabled":
        notice = protocol.TURNED_OFF_NOTICE if switch == "disabled" else protocol.STAYS_OFF_NOTICE
        diagnostics.stderr_note(f"daecore relay: {notice}.", bounded=True)
        return "refused"
    return "refused" if start_barriers._update_in_progress() else None


def _refused(refusal: dict) -> str:
    diagnostics.stderr_note(refusals.refusal_note(refusal), bounded=True)
    return "refused"


def _pause(deadline: float) -> None:
    time.sleep(max(0.0, min(_DAEMON_SPAWN_POLL_SEC, deadline - time.monotonic())))


def _spawn_elected_daemon(host: str, port: int, *, deadline: float) -> bool:
    """Recheck admission and keep one accepted child inside the held election."""
    turn = _spawn_turn(host, port, deadline=deadline)
    if turn != 'lead':
        return turn == 'ready'
    selection = runtime_selection.select_runtime(home_location.daecore_home())
    for index, prefix in enumerate(spawn_launch._daecore_serve_commands(selection)):
        if index and time.monotonic() < deadline:
            turn = _spawn_turn(host, port, deadline=deadline)
            if turn != 'lead':
                return turn == 'ready'
        if time.monotonic() >= deadline:
            return False
        started = _start_and_wait(prefix, host, port, deadline=deadline)
        if started is not None:
            return started
    return identity._local_daemon_identity(host, port)


def _start_and_wait(prefix: list[str], host: str, port: int, *, deadline: float) -> bool | None:
    """Whether the service this starts proves its identity in time, or None when no process could be created."""
    cmd = [*prefix, 'serve', '--host', host, '--port', str(port)]
    try:
        accepted, process = spawn_launch.spawn_daemon_process(
            cmd, env=spawn_launch._relay_spawn_env(prefix),
            boot_log=_open_daemon_boot_log(cmd),
            startup_allowance_sec=max(spawn_records.SPAWN_RECOVERY_WAIT_SEC, deadline - time.monotonic()),
        )
    except spawn_broker.SpawnRequestWithdrawn as exc:
        diagnostics.stderr_note(f'daecore relay: {diagnostics.exception_reason(exc)}', bounded=True)
        return None
    if not accepted:
        return None
    try:
        return _wait_local_daemon_identity(
            host, port, max(0.0, deadline - time.monotonic()), process=process,
        )
    finally:
        spawn_tracking.finish_spawn_attempt(process)


def maybe_spawn_daemon(host: str, port: int, timeout: float) -> bool:
    """Elect one starter across processes, then start or attach within a budget.

    Losers observe identity without taking the lifecycle lease. The elected
    relay owns spawn.lock through child refusal, failure, publication, or its
    deadline. Serve's startup and lifetime leases remain authoritative if a
    relay dies between creating a child and that child's startup acquisition.
    """
    deadline = time.monotonic() + min(max(0.0, timeout), _MAX_WAIT_SEC)
    try:
        return _start_or_attach(host, port, deadline=deadline)
    except (OSError, startup_files.UnsafeControlPathError, runtime_selection.DaemonRuntimeError) as exc:
        where = getattr(exc, 'filename', None)
        diagnostics.stderr_note(
            f'daecore relay: Daecore could not start: {diagnostics.exception_reason(exc)}'
            + (f' ({where})' if where else '') + '; run `daecore doctor`.',
            bounded=True,
        )
        return False


def _start_or_attach(host: str, port: int, *, deadline: float) -> bool:
    while True:
        # An uninstall explains a missing folder better than its absence does, so it answers first.
        refusal = start_barriers._native_uninstall_spawn_refusal() or start_barriers.native_home_refusal()
        if refusal is not None:
            _refused(refusal)
            return False
        with daemon_spawn_election(home_location.daecore_home()) as elected:
            if elected:
                return _spawn_elected_daemon(host, port, deadline=deadline)
        if _peer_is_ready(host, port):
            return True
        if time.monotonic() >= deadline:
            message = spawn_tracking.pending_spawn_message(home_location.daecore_home())
            if message:
                diagnostics.stderr_note(message, bounded=True)
            return False
        _pause(deadline)


def _peer_is_ready(host: str, port: int) -> bool:
    """Whether the service another starter began is up, while nothing on disk keeps this caller from using it."""
    barred = (
        start_barriers.native_lifecycle_state() != 'enabled'
        or start_barriers._update_in_progress()
        or start_barriers._native_maintenance_artifact_refusal() is not None
    )
    return not barred and identity._local_daemon_identity(host, port)
