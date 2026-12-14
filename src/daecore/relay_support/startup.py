"""Starting the daemon, from a relay or from package code, one start at a time.

Admission checks and the spawn election coordinate the selected runtime's launch.
Control files, process identity, tracked attempts and Windows broker dispatch
each have one shared owner for package callers and the generated relay.
"""
from __future__ import annotations

import contextlib
import errno
import json
import os
import stat
import threading
import time
from pathlib import Path

from daecore.relay_support import (
    custody,
    diagnostics,
    environment,
    home_location,
    identity,
    processes,
    protocol,
    runtime_selection,
    spawn_broker,
    spawn_records,
    spawn_tracking,
    startup_files,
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


def _open_daemon_boot_log(cmd: list[str]):
    return startup_files.open_daemon_boot_log(cmd, home_location.daecore_home())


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
# The longest wait every platform's socket and lock timeouts accept: Windows
# takes a socket timeout in 32-bit milliseconds (about 24.8 days).
_MAX_WAIT_SEC = 1e6


# --------------------------------------------------------------------------- #
# Daemon spawn (cold start) WITHOUT importing daecore.
# --------------------------------------------------------------------------- #


def _lifecycle_lock_path() -> Path:
    return startup_files.lifecycle_lock_path(home_location.daecore_home())


def _uninstall_journal_path() -> Path:
    return startup_files.uninstall_journal_path(home_location.daecore_home())


def _maintenance_intent_path() -> Path:
    return startup_files.maintenance_intent_path(home_location.daecore_home())


def _maintenance_manifest_path() -> Path:
    return startup_files.maintenance_manifest_path(home_location.daecore_home())


def refusal_note(refusal: dict) -> str:
    """A refusal record for the agent app's log: one plain sentence, then the
    record itself as one JSON line. One note keeps the pair together."""
    return f'daecore relay: {refusal_sentence(refusal)}\n{json.dumps(refusal, sort_keys=True)}'


def refusal_sentence(refusal: dict) -> str:
    """One plain sentence for a refusal record: what stops Daecore from starting and the step that clears it."""
    if refusal.get('kind') == protocol.UNINSTALL_RECOVERY_KIND:
        sentence = {
            'uninstalled': 'Daecore is uninstalled; run `daecore setup` to install it again.',
            'pending': 'Daecore is finishing an interrupted uninstall; retry when it is done.',
        }.get(refusal.get('status'), 'Daecore cannot confirm its uninstall state; run `daecore status`.')
    elif refusal.get('kind') == protocol.LIFECYCLE_DISABLED_KIND:
        sentence = f'{protocol.TURNED_OFF_NOTICE}.'
    elif refusal.get('kind') == protocol.HOME_UNAVAILABLE_KIND:
        home = refusal.get('home')
        sentence = {
            'moved': (f"Daecore moved to {refusal.get('moved_to')}. This app is still set to use {home}; "
                      'run `daecore doctor`.'),
            'set_aside': f'{home} is a set-aside copy, not a Daecore folder; run `daecore doctor`.',
        }.get(refusal.get('status'), f'There is no Daecore at {home}; run `daecore setup`.')
    elif refusal.get('operation'):
        sentence = 'Daecore is busy with maintenance, such as an update or a restore; retry when it finishes.'
    else:
        sentence = 'Daecore cannot confirm it is safe to start; run `daecore status`.'
    return sentence


def _native_maintenance_failure(reason: str) -> dict:
    return protocol.maintenance_refusal(reason=reason, mode='maintenance')


def _native_maintenance_intent_refusal() -> dict | None:
    """Refuse a spawn while a durable maintenance intent stands or cannot be read."""
    try:
        path = _maintenance_intent_path()
        payload = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None
    except (startup_files.UnsafeControlPathError, OSError, ValueError) as exc:
        return _native_maintenance_failure(
            f'maintenance intent unavailable: {diagnostics.exception_reason(exc)}',
        )
    reason = protocol.validate_maintenance_intent(payload)
    if reason is not None:
        return _native_maintenance_failure(reason)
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
        path = _maintenance_manifest_path()
        payload = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None
    except (startup_files.UnsafeControlPathError, OSError, ValueError) as exc:
        return _native_maintenance_failure(
            f'maintenance manifest unavailable: {diagnostics.exception_reason(exc)}',
        )
    operation = payload.get('operation') if isinstance(payload, dict) else None
    refusal = _native_maintenance_failure(
        'durable maintenance manifest exists without a usable intent',
    )
    if isinstance(operation, str) and operation.strip() == operation and operation:
        refusal['operation'] = operation
    return refusal


def _native_maintenance_artifact_refusal() -> dict | None:
    """Refuse when either language-neutral maintenance artifact is present."""
    intent = _native_maintenance_intent_refusal()
    if intent is not None:
        return intent
    return _native_maintenance_manifest_refusal()


def _native_uninstall_failure(reason: str) -> dict:
    return protocol.uninstall_recovery_refusal(status='failed', spawn_allowed=False, reason=reason)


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
    """Refuse startup for a committed/full or completed uninstall journal."""
    try:
        path = _uninstall_journal_path()
        payload = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None
    except (startup_files.UnsafeControlPathError, OSError, ValueError) as exc:
        return _native_uninstall_failure(
            f'cannot verify uninstall journal: {diagnostics.exception_reason(exc)}',
        )
    reason = protocol.validate_uninstall_journal(payload)
    if reason is not None:
        return _native_uninstall_failure(reason)
    phase = payload['phase']
    disposition = payload['disposition']
    if phase == 'prepared' or disposition == 'rolled_back':
        # No live mutation is authorised yet, or staging was already undone:
        # the central serve entry rolls staging back under its own leases.
        return None
    if phase in protocol.UNINSTALL_RECOVERABLE_PHASES:
        status = 'pending'
        reason = 'a committed uninstall requires automatic recovery'
    else:
        status = 'uninstalled'
        reason = 'Daecore is uninstalled; run daecore setup before startup'
    return protocol.uninstall_recovery_refusal(
        status=status,
        spawn_allowed=False,
        reason=reason,
        transaction_id=payload['transaction_id'],
        disposition=disposition,
    )


def _native_lifecycle_spawn_refusal(*, retry: bool = True) -> dict | None:
    """Probe the OS-held lifecycle lease.

    The JSON body is diagnostic only; stale metadata never refuses a spawn
    once the OS lease is free. Failure to verify is fail-closed and retryable.
    A file that a purge removed while it was probed proves nothing, so the
    current file is probed instead, once.
    """
    try:
        path = _lifecycle_lock_path()
    except startup_files.UnsafeControlPathError as exc:
        return protocol.maintenance_refusal(
            reason=f'cannot verify lifecycle control lease: {diagnostics.exception_reason(exc)}',
        )
    try:
        # Only absence proves the lease free; Path.exists() would also read an unreadable file as absent.
        path.stat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        return protocol.maintenance_refusal(
            reason=f'cannot verify lifecycle control lease: {diagnostics.exception_reason(exc)}',
        )
    fd: int | None = None
    unlock_lock = None
    acquired = False
    try:
        flags = os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0)
        fd = os.open(path, flags, 0o600)
        if os.name == 'nt':
            import msvcrt

            def lock() -> None:
                os.lseek(fd, protocol.LIFECYCLE_LOCK_BYTE, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

            def unlock_lock() -> None:
                os.lseek(fd, protocol.LIFECYCLE_LOCK_BYTE, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def lock() -> None:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def unlock_lock() -> None:
                fcntl.flock(fd, fcntl.LOCK_UN)
        try:
            lock()
            acquired = True
        except OSError as exc:
            if exc.errno not in {errno.EACCES, errno.EAGAIN}:
                raise
            return protocol.maintenance_refusal(
                reason='OS lifecycle lease is active; owner identity is unverified',
                owner_verified=False,
            )
        replaced = custody.held_file_replaced(fd, path)
        unlock_lock()
        acquired = False
        if not replaced:
            return None
    except OSError as exc:
        return protocol.maintenance_refusal(
            reason=f'cannot verify lifecycle control lease: {diagnostics.exception_reason(exc)}',
        )
    finally:
        if fd is not None:
            if acquired and unlock_lock is not None:
                try:
                    unlock_lock()
                except OSError:
                    pass
            os.close(fd)
    if retry:
        return _native_lifecycle_spawn_refusal(retry=False)
    return protocol.maintenance_refusal(
        reason=f'cannot verify lifecycle control lease: {custody.PROBED_FILE_REPLACED}',
    )


def _command_key(prefix: list[str]) -> tuple[str, ...]:
    """Return a platform-normalized identity for one spawn prefix."""
    first = os.path.normcase(os.path.abspath(os.path.expanduser(prefix[0])))
    return (first, *prefix[1:])


def _daecore_serve_commands(selection: runtime_selection.RuntimeSelection | None = None) -> list[list[str]]:
    """Select only the managed runtime, or public launchers for a seed install.

    Public launchers retain their entry stub. Fallback is permitted only when
    the previous launcher could not create a child at all.
    """
    commands: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()

    def add(prefix: list[str]) -> None:
        prefix = [os.path.abspath(os.path.expanduser(prefix[0])), *prefix[1:]]
        key = _command_key(prefix)
        if key not in seen:
            seen.add(key)
            commands.append(prefix)

    if selection is None:
        selection = runtime_selection.select_runtime(home_location.daecore_home())
    current_python = runtime_selection.runtime_python(selection)
    if current_python is not None:
        return [[str(current_python), "-I", "-m", "daecore.cli"]]

    explicit = os.environ.get("DAECORE_CLI", "").strip()
    if explicit and spawn_broker._optional_executable(Path(explicit).expanduser()):
        add([str(Path(explicit).expanduser())])

    found = spawn_broker.find_executable("daecore")
    if found:
        add([found])
    return commands


def _relay_spawn_env(prefix: list[str]) -> dict[str, str]:
    env = environment.child_environment()
    env.pop('__PYVENV_LAUNCHER__', None)
    if prefix[1:] == ['-I', '-m', 'daecore.cli']:
        env.pop('PYTHONPATH', None)
    return env


# Process control permits three waits of at most 300 seconds for one child.
# The WMI dispatch can spend 10 seconds in PowerShell and 5 awaiting its result.
# A relay with a longer explicit allowance records that allowance instead.


def _windows_process_in_job() -> bool:
    """Whether this process belongs to any Windows Job Object.

    MCP hosts commonly place stdio servers in a kill-on-close job. A child
    inherits that job unless every job in the parent chain permits explicit
    breakaway; console detachment alone does not change that ownership.
    """
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.IsProcessInJob.argtypes = [
            wintypes.HANDLE,
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.BOOL),
        ]
        kernel32.IsProcessInJob.restype = wintypes.BOOL
        in_job = wintypes.BOOL()
        queried = kernel32.IsProcessInJob(
            kernel32.GetCurrentProcess(), None, ctypes.byref(in_job),
        )
        return bool(queried and in_job.value)
    except (AttributeError, OSError, TypeError, ValueError):
        return False



def service_command(cmd: list[str], env: dict[str, str]) -> list[str]:
    """Select the managed service image before either direct or broker launch.

    Keep the original venv as the Python environment and runtime pin. The
    Windows relay normally names its redirector, while the package has
    already selected the base interpreter and supplied its venv hint.
    """
    if cmd[1:5] != ['-I', '-m', 'daecore.cli', 'serve']:
        return cmd
    python = Path(cmd[0])
    if not python.is_absolute():
        return cmd
    if os.name == 'nt' and '__PYVENV_LAUNCHER__' not in env:
        if python.name.lower() != 'python.exe' or python.parent.name.lower() != 'scripts':
            return cmd
        base = runtime_selection.venv_base_python(python.parent.parent)
        if base is None:
            return cmd
        image = processes.named_interpreter(base)
        if image == base:
            return cmd
        env['__PYVENV_LAUNCHER__'] = str(python)
    else:
        image = processes.named_interpreter(python)
    return [str(image), *cmd[1:]]


def spawn_daemon_process(
    cmd: list[str],
    *,
    env: dict[str, str] | None,
    cwd: str | None,
    boot_log,
    startup_allowance_sec: float = spawn_records.SPAWN_RECOVERY_WAIT_SEC,
) -> tuple[bool, object | None]:
    """Spawn directly when uncontained; use the WMI broker inside a job."""
    import subprocess

    child_env = environment.child_environment(env, handoff={
        name: env[name] for name in ('DAECORE_INSTALL_TRANSACTION_ID', 'DAECORE_SEED_VENV')
        if env is not None and name in env
    })
    cmd = service_command(cmd, child_env)
    attempt = spawn_tracking.DaemonSpawnAttempt(child_env)
    try:
        attempt.reserve(startup_allowance_sec)
    except OSError:
        attempt.close()
        if boot_log is not None:
            boot_log.close()
        raise
    boot_log_path = None if boot_log is None else str(Path(boot_log.name))
    if os.name == "nt" and _windows_process_in_job():
        if boot_log is not None:
            boot_log.close()
        try:
            accepted, attempt.process = spawn_broker._spawn_via_windows_broker(
                cmd,
                env=child_env,
                cwd=cwd,
                boot_log_path=boot_log_path,
            )
            if not accepted:
                attempt.close()
                return False, None
            return True, attempt
        except spawn_broker.SpawnRequestWithdrawn:
            # Nothing can start from the request any more; the caller reports why.
            attempt.close()
            raise
        except OSError as exc:
            attempt.close()
            diagnostics.stderr_note(
                f'daecore relay: the start broker failed: {diagnostics.exception_reason(exc)}', bounded=True,
            )
            return False, None
    kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": boot_log if boot_log is not None else subprocess.DEVNULL,
        "close_fds": True,
        "env": child_env,
        "cwd": cwd,
    }
    if os.name == "nt":
        kwargs["creationflags"] = (
            subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
            | subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.CREATE_BREAKAWAY_FROM_JOB
        )
    else:
        kwargs["start_new_session"] = True
    try:
        process = spawn_tracking.tracked_daemon_popen(cmd, **kwargs)
    except OSError as exc:
        attempt.close()
        diagnostics.stderr_note(
            f'daecore relay: the daemon could not be started: {diagnostics.exception_reason(exc)}', bounded=True,
        )
        return False, None
    finally:
        if boot_log is not None:
            try:
                boot_log.close()
            except OSError:
                pass
    attempt.process = process
    return True, attempt


_DAEMON_SPAWN_ELECTION = threading.Lock()
_DAEMON_SPAWN_POLL_SEC = 0.1
# How long a listener without a proven identity may take to prove one before
# a start treats it as occupied: the wait the relay's launch gave it before.
_OCCUPIED_GRACE_SEC = 5.0


def spawn_in_flight() -> bool:
    """Whether a thread of this process is starting or awaiting the daemon now."""
    return _DAEMON_SPAWN_ELECTION.locked()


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
    last_lifecycle_refusal: dict | None = None
    occupied_since: float | None = None
    while True:
        refusal = _native_uninstall_spawn_refusal()
        if refusal is not None:
            diagnostics.stderr_note(refusal_note(refusal), bounded=True)
            return "refused"
        refusal = _native_maintenance_artifact_refusal()
        if refusal is not None:
            lifecycle_refusal = _native_lifecycle_spawn_refusal()
            if lifecycle_refusal is not None:
                diagnostics.stderr_note(refusal_note(lifecycle_refusal), bounded=True)
                return "refused"
            # The native-free relay cannot adjudicate encrypted operation
            # journals. Elect a leader so the package-backed ``serve`` child
            # can run the one recovery coordinator before daemon startup.
            return "lead"
        lifecycle = native_lifecycle_state()
        if lifecycle != "enabled":
            notice = protocol.TURNED_OFF_NOTICE if lifecycle == "disabled" else protocol.STAYS_OFF_NOTICE
            diagnostics.stderr_note(f"daecore relay: {notice}.", bounded=True)
            return "refused"
        if _update_in_progress():
            return "refused"
        if identity._local_daemon_identity(host, port):
            return "ready"
        refusal = _native_lifecycle_spawn_refusal()
        if refusal is None:
            if not identity.tcp_alive(host, port, timeout=identity.UNPUBLISHED_PROBE_SEC):
                return "lead"
            now = time.monotonic()
            occupied_since = now if occupied_since is None else occupied_since
            if now - occupied_since >= _OCCUPIED_GRACE_SEC or now >= deadline:
                return "occupied"
            time.sleep(min(_DAEMON_SPAWN_POLL_SEC, deadline - now))
            continue
        last_lifecycle_refusal = refusal
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            diagnostics.stderr_note(refusal_note(last_lifecycle_refusal), bounded=True)
            return "refused"
        time.sleep(min(_DAEMON_SPAWN_POLL_SEC, remaining))


def _spawn_elected_daemon(host: str, port: int, *, deadline: float) -> bool:
    """Recheck admission and keep one accepted child inside the held election."""
    turn = _spawn_turn(host, port, deadline=deadline)
    if turn == 'ready':
        return True
    if turn != 'lead':
        return False
    selection = runtime_selection.select_runtime(home_location.daecore_home())
    for index, prefix in enumerate(_daecore_serve_commands(selection)):
        if deadline - time.monotonic() <= 0:
            return False
        if index:
            turn = _spawn_turn(host, port, deadline=deadline)
            if turn != 'lead':
                return turn == 'ready'
        if deadline - time.monotonic() <= 0:
            return False
        cmd = [*prefix, 'serve', '--host', host, '--port', str(port)]
        try:
            accepted, process = spawn_daemon_process(
                cmd, env=_relay_spawn_env(prefix), cwd=None,
                boot_log=_open_daemon_boot_log(cmd),
                startup_allowance_sec=max(spawn_records.SPAWN_RECOVERY_WAIT_SEC, deadline - time.monotonic()),
            )
        except spawn_broker.SpawnRequestWithdrawn as exc:
            diagnostics.stderr_note(f'daecore relay: {diagnostics.exception_reason(exc)}', bounded=True)
            continue
        if not accepted:
            continue
        try:
            return _wait_local_daemon_identity(
                host, port, max(0.0, deadline - time.monotonic()), process=process,
            )
        finally:
            spawn_tracking.finish_spawn_attempt(process)
    return identity._local_daemon_identity(host, port)


def maybe_spawn_daemon(host: str, port: int, timeout: float, *, wait_for_peer: bool = True) -> bool | None:
    """Elect across threads and processes, then start or attach within a budget.

    Losers observe identity without taking the lifecycle lease. The elected
    relay owns spawn.lock through child refusal, failure, publication, or its
    deadline. Serve's startup and lifetime leases remain authoritative if a
    relay dies between creating a child and that child's startup acquisition.
    Without ``wait_for_peer``, a start another thread of this process is
    running returns None at once: the caller made no attempt of its own.
    """
    deadline = time.monotonic() + min(max(0.0, timeout), _MAX_WAIT_SEC)
    if not wait_for_peer:
        if not _DAEMON_SPAWN_ELECTION.acquire(blocking=False):
            return None
    elif not _DAEMON_SPAWN_ELECTION.acquire(timeout=max(0.0, deadline - time.monotonic())):
        return identity._local_daemon_identity(host, port)
    try:
        while True:
            # An uninstall explains a missing folder better than its absence does, so it answers first.
            refusal = _native_uninstall_spawn_refusal() or native_home_refusal()
            if refusal is not None:
                diagnostics.stderr_note(refusal_note(refusal), bounded=True)
                return False
            with daemon_spawn_election(home_location.daecore_home()) as elected:
                if elected:
                    return _spawn_elected_daemon(host, port, deadline=deadline)
            if (
                native_lifecycle_state() == 'enabled'
                and not _update_in_progress()
                and _native_maintenance_artifact_refusal() is None
                and identity._local_daemon_identity(host, port)
            ):
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                message = spawn_tracking.pending_spawn_message(home_location.daecore_home())
                if message:
                    diagnostics.stderr_note(message, bounded=True)
                return False
            time.sleep(min(_DAEMON_SPAWN_POLL_SEC, remaining))
    except (OSError, startup_files.UnsafeControlPathError, runtime_selection.DaemonRuntimeError) as exc:
        where = getattr(exc, 'filename', None)
        diagnostics.stderr_note(
            f'daecore relay: Daecore could not start: {diagnostics.exception_reason(exc)}'
            + (f' ({where})' if where else '') + '; run `daecore doctor`.',
            bounded=True,
        )
        return False
    finally:
        _DAEMON_SPAWN_ELECTION.release()
