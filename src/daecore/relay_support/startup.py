"""Starting the daemon, from a relay or from package code, one start at a time.

The lifecycle, update and maintenance barriers a start must pass, the boot log, the launch command and
environment, tracked child creation and its pending record, the Windows broker that starts the daemon outside
the host's job, and the election and settlement that keep concurrent starters to one daemon.
"""
from __future__ import annotations

import base64
import contextlib
import errno
import json
import os
import stat
import sys
import threading
import time
import uuid
from pathlib import Path

from daecore import file_probe, runtime_use
from daecore.relay_support import diagnostics, environment, identity, protocol


def _optional_executable(candidate: Path, *, require_access: bool = False) -> bool:
    """An optional launcher candidate may fail without hiding later choices.

    Selected runtime validation is a different contract and never uses this
    fallback. PATH discovery also requires executable access; explicit launcher
    and interpreter candidates retain their existing file-only admission.
    """
    try:
        return file_probe.path_is_file(candidate) and (not require_access or os.access(candidate, os.X_OK))
    except OSError:
        return False


def find_executable(name: str, *, path: str | None = None) -> str | None:
    """Resolve only explicit absolute executable paths or absolute PATH entries.

    Windows' implicit working-directory search and relative PATH entries let
    repository files impersonate system probes and runtime installers.
    """
    selected = Path(name).expanduser()
    if selected.is_absolute():
        return str(selected) if _optional_executable(selected, require_access=True) else None
    if selected.name != name:
        return None
    suffixes = ['']
    if os.name == 'nt':
        extensions = os.environ.get('PATHEXT', '.COM;.EXE;.BAT;.CMD').split(os.pathsep)
        suffixes += [ext for ext in extensions if ext.startswith('.') and ext[1:].isalnum()
                     and not name.lower().endswith(ext.lower())]
    for directory in (os.environ.get('PATH', os.defpath) if path is None else path).split(os.pathsep):
        if not directory or not Path(directory).is_absolute():
            continue
        for suffix in suffixes:
            candidate = Path(directory) / (name + suffix)
            if _optional_executable(candidate, require_access=True):
                return str(candidate)
    return None


def native_lifecycle_state() -> str:
    """Disable state for this relay: user scope plus the launch workspace."""
    home = identity.daecore_home()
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


_BOOT_LOG_ROTATE_BYTES = 1_000_000


def boot_log_path(home: Path) -> Path:
    """The bounded log every daemon spawner appends the child's stderr to."""
    return home / protocol.BOOT_LOG_NAME


def open_daemon_boot_log(cmd: list[str], home: Path):
    """Open the shared daemon boot log for a spawned daemon's stderr, or None.

    A spawn whose stderr goes to DEVNULL dies invisibly (faulthandler, atexit,
    and the CLI crash handler all live inside the process and cannot record a
    death the process does not get to handle), so the relay and the launcher
    append daemon stderr to one bounded log. Best-effort: any failure returns
    None and the caller falls back to DEVNULL; a failed rotation degrades to
    appending in place.
    """
    path = boot_log_path(home)
    try:
        try:
            if path.stat().st_size > _BOOT_LOG_ROTATE_BYTES:
                os.replace(path, path.with_name(path.name + ".1"))
        except OSError:
            pass
        handle = open(path, "ab")
    except OSError:
        return None
    try:
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        handle.write(
            f"--- spawn {stamp} spawner_pid={os.getpid()} cmd={cmd}\n".encode(
                "utf-8", "replace",
            )
        )
        handle.flush()
    except OSError:
        try:
            handle.close()
        except OSError:
            pass
        return None
    return handle


def _open_daemon_boot_log(cmd: list[str]):
    return open_daemon_boot_log(cmd, identity.daecore_home())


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
    return identity.pid_is_alive(pid)


def _update_in_progress() -> bool:
    return update_in_progress(identity.daecore_home())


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
        disposition = spawn_wait_disposition(process)
        if disposition == 'stop':
            return False
        if identity._local_daemon_identity(host, port):
            return True
        if disposition == 'unknown':
            return False
        time.sleep(0.1)
    return (
        spawn_wait_disposition(process) != 'stop'
        and identity._local_daemon_identity(host, port)
    )
# The longest wait every platform's socket and lock timeouts accept: Windows
# takes a socket timeout in 32-bit milliseconds (about 24.8 days).
_MAX_WAIT_SEC = 1e6


# --------------------------------------------------------------------------- #
# Daemon spawn (cold start) WITHOUT importing daecore.
# --------------------------------------------------------------------------- #

class UnsafeControlPathError(RuntimeError):
    """The external control path cannot provide independent physical custody."""


def validate_external_control_dir(control: Path, removable_homes) -> Path:
    """Resolve ``control`` and refuse it inside any removable home.

    The lifecycle lease, the uninstall journal, and the maintenance intent must
    outlive the home they govern: a control file inside the home would vanish
    with a purge and lose the barrier that refuses the next spawn.
    """
    lexical = control.expanduser().absolute()
    directory = Path(lexical.anchor)
    for name in lexical.parts[1:]:
        directory /= name
        try:
            info = directory.lstat()
        except FileNotFoundError:
            break
        if (not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode)
                or getattr(info, 'st_file_attributes', 0) & 0x400):
            raise UnsafeControlPathError(f'lifecycle control directory is linked or nonphysical: {directory}')
    resolved = lexical.resolve(strict=False)
    for home in removable_homes:
        removable = Path(home).expanduser().resolve(strict=False)
        if resolved == removable or resolved.is_relative_to(removable):
            raise UnsafeControlPathError(
                f'lifecycle control path {resolved} is inside removable '
                f'Daecore home {removable}'
            )
    # Writers open this spelling without following links. Returning the resolved
    # path would turn a substituted directory into fresh write authority.
    return lexical


def _external_state_root() -> Path:
    if os.name == 'nt':
        base = os.environ.get('LOCALAPPDATA')
        root = Path(base) if base else Path.home() / 'AppData' / 'Local'
        return root.expanduser().resolve(strict=False) / 'DaecoreControl' / 'control'
    state = os.environ.get('XDG_STATE_HOME')
    root = Path(state) if state else Path.home() / '.local' / 'state'
    return root.expanduser().resolve(strict=False) / 'daecore-control' / 'control'


def lifecycle_control_dir(home: Path) -> Path:
    """Per-user OS-lease directory outside every removable home.

    POSIX prefers ``XDG_RUNTIME_DIR`` so a stale lease cannot outlive a
    reboot; the durable state directory is the fallback.
    """
    if os.name != 'nt':
        runtime = os.environ.get('XDG_RUNTIME_DIR')
        if runtime:
            control = Path(runtime).expanduser().resolve(strict=False) / 'daecore-control' / 'control'
            return validate_external_control_dir(control, (home,))
    return validate_external_control_dir(_external_state_root(), (home,))


def lifecycle_state_dir(home: Path) -> Path:
    """Durable per-user lifecycle state that survives a POSIX reboot."""
    return validate_external_control_dir(_external_state_root(), (home,))


def lifecycle_lock_path(home: Path) -> Path:
    return lifecycle_control_dir(home) / protocol.LIFECYCLE_LOCK_NAME


def spawn_lock_path(home: Path) -> Path:
    return lifecycle_control_dir(home) / protocol.SPAWN_LOCK_NAME


def uninstall_journal_path(home: Path) -> Path:
    return lifecycle_state_dir(home) / protocol.UNINSTALL_JOURNAL_NAME


def maintenance_intent_path(home: Path) -> Path:
    return lifecycle_state_dir(home) / protocol.MAINTENANCE_INTENT_NAME


def maintenance_manifest_path(home: Path) -> Path:
    return lifecycle_state_dir(home) / protocol.MAINTENANCE_MANIFEST_NAME


def _lifecycle_lock_path() -> Path:
    return lifecycle_lock_path(identity.daecore_home())


def _uninstall_journal_path() -> Path:
    return uninstall_journal_path(identity.daecore_home())


def _maintenance_intent_path() -> Path:
    return maintenance_intent_path(identity.daecore_home())


def _maintenance_manifest_path() -> Path:
    return maintenance_manifest_path(identity.daecore_home())


def refusal_note(refusal: dict) -> str:
    """A refusal record for the agent app's log: one plain sentence, then the
    record itself as one JSON line. One note keeps the pair together."""
    if refusal.get('kind') == protocol.UNINSTALL_RECOVERY_KIND:
        sentence = {
            'uninstalled': 'Daecore is uninstalled; run `daecore setup` to install it again.',
            'pending': 'Daecore is finishing an interrupted uninstall; retry when it is done.',
        }.get(refusal.get('status'), 'Daecore cannot confirm its uninstall state; run `daecore status`.')
    elif refusal.get('kind') == protocol.LIFECYCLE_DISABLED_KIND:
        sentence = f'{protocol.TURNED_OFF_NOTICE}.'
    elif refusal.get('operation'):
        sentence = 'Daecore is busy with maintenance, such as an update or a restore; retry when it finishes.'
    else:
        sentence = 'Daecore cannot confirm it is safe to start; run `daecore status`.'
    return f'daecore relay: {sentence}\n{json.dumps(refusal, sort_keys=True)}'


def _native_maintenance_failure(reason: str) -> dict:
    return protocol.maintenance_refusal(reason=reason, mode='maintenance')


def _native_maintenance_intent_refusal() -> dict | None:
    """Refuse a spawn while a durable maintenance intent stands or cannot be read."""
    try:
        path = _maintenance_intent_path()
        payload = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None
    except (UnsafeControlPathError, OSError, ValueError) as exc:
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
    except (UnsafeControlPathError, OSError, ValueError) as exc:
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


def _native_uninstall_spawn_refusal() -> dict | None:
    """Refuse startup for a committed/full or completed uninstall journal."""
    try:
        path = _uninstall_journal_path()
        payload = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None
    except (UnsafeControlPathError, OSError, ValueError) as exc:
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


def _native_lifecycle_spawn_refusal() -> dict | None:
    """Probe the OS-held lifecycle lease.

    The JSON body is diagnostic only; stale metadata never refuses a spawn
    once the OS lease is free. Failure to verify is fail-closed and retryable.
    """
    try:
        path = _lifecycle_lock_path()
    except UnsafeControlPathError as exc:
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
        unlock_lock()
        acquired = False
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



def _command_key(prefix: list[str]) -> tuple[str, ...]:
    """Return a platform-normalized identity for one spawn prefix."""
    first = os.path.normcase(os.path.abspath(os.path.expanduser(prefix[0])))
    return (first, *prefix[1:])


def _daecore_serve_commands(selection: identity.RuntimeSelection | None = None) -> list[list[str]]:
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
        selection = identity.select_runtime(identity.daecore_home())
    current_python = identity._current_runtime_python(selection)
    if current_python is not None:
        return [[str(current_python), "-I", "-m", "daecore.cli"]]

    explicit = os.environ.get("DAECORE_CLI", "").strip()
    if explicit and _optional_executable(Path(explicit).expanduser()):
        add([str(Path(explicit).expanduser())])

    found = find_executable("daecore")
    if found:
        add([found])
    return commands


def _relay_spawn_env(prefix: list[str]) -> dict[str, str]:
    env = environment.child_environment()
    env.pop('__PYVENV_LAUNCHER__', None)
    if prefix[1:] == ['-I', '-m', 'daecore.cli']:
        env.pop('PYTHONPATH', None)
    return env


_SPAWN_REQUEST_ARG = "--daecore-daemon-spawn-request"
_SPAWN_REQUEST_SCHEMA = 2
_SPAWN_REQUEST_MAX_BYTES = 1_048_576
_SPAWN_REQUEST_STALE_SEC = 300.0
_SPAWN_RESULT_WAIT_SEC = 5.0

SPAWN_OUTCOME_ENV = 'DAECORE_SPAWN_OUTCOME'
SPAWN_OUTCOME_SCHEMA_VERSION = 1
_SPAWN_OUTCOMES = frozenset({
    'peer-startup', 'lifecycle-busy', 'handed-off', 'disabled', 'uninstalled', 'maintenance', 'failed',
})


def _spawn_descendants(record: dict, *, stopped_root: bool = False) -> list[dict]:
    """Include Windows venv redirectors' children, with their own identities."""
    if os.name != 'nt' or not record.get('start'):
        return []
    import ctypes
    from ctypes import wintypes

    class Entry(ctypes.Structure):
        _fields_ = [
            ('size', wintypes.DWORD), ('usage', wintypes.DWORD), ('pid', wintypes.DWORD),
            ('heap', ctypes.c_size_t), ('module', wintypes.DWORD), ('threads', wintypes.DWORD),
            ('parent', wintypes.DWORD), ('priority', wintypes.LONG), ('flags', wintypes.DWORD),
            ('exe', wintypes.WCHAR * 260),
        ]

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    kernel.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    snapshot = kernel.CreateToolhelp32Snapshot(2, 0)
    if snapshot == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    parents = {}
    try:
        entry = Entry()
        entry.size = ctypes.sizeof(entry)
        present = kernel.Process32FirstW(snapshot, ctypes.byref(entry))
        while present:
            parents.setdefault(entry.parent, []).append(entry.pid)
            present = kernel.Process32NextW(snapshot, ctypes.byref(entry))
        if ctypes.get_last_error() != 18:  # ERROR_NO_MORE_FILES
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(snapshot)
    found = []
    pending = [record]
    seen = {record['pid']}
    while pending:
        parent = pending.pop()
        if not (stopped_root and parent is record) and identity.process_start_token(parent['pid']) != parent['start']:
            continue
        for pid in parents.get(parent['pid'], []):
            if pid in seen:
                continue
            seen.add(pid)
            start = identity.process_start_token(pid)
            if start is None:
                raise OSError('daemon child identity could not be verified')
            if start and int(start) >= int(parent['start']):
                child = {'pid': pid, 'start': start}
                found.append(child)
                pending.append(child)
    return found


def _spawn_child_tree(records: list[dict]) -> list[dict]:
    """Include already existing redirector descendants before deciding custody."""
    children = list(records)
    for child in records:
        if _spawn_record_status(child) != 'live':
            continue
        for descendant in _spawn_descendants(child):
            if descendant not in children:
                children.append(descendant)
    return children


def _stop_spawn_process(record: dict, owned=None, remember_children=None, *, home: Path) -> bool:
    """Stop an owned incarnation while the caller holds publication authority."""
    import subprocess

    pid, expected = record['pid'], record['start']
    stopped_parent = False
    try:
        if owned is not None and getattr(owned, 'pid', None) == pid:
            if owned.poll() is not None:
                return True
        observed = identity.process_start_token(pid)
        if observed == '' or (expected and observed and observed != expected):
            return True
        # The publication lock is held through the complete tree walk. A late
        # descendant may already have published before that lock was acquired.
        if _spawn_children_protection(home, [record]) is not False:
            return False
        if os.name == 'nt' and expected and observed == expected:
            with identity._spawn_process_handle(pid) as (kernel, handle, start):
                if start != expected or kernel.WaitForSingleObject(handle, 0) == 0:
                    return True
                if not kernel.TerminateProcess(handle, 1):
                    return False
                stopped_parent = True
                if kernel.WaitForSingleObject(handle, 5000) != 0:
                    raise OSError('daemon child termination was not confirmed')
                # Stop the parent before the final snapshot: a venv redirector
                # can create its interpreter between an earlier snapshot and
                # termination. This handle pins the terminated parent's PID
                # while its descendants are identified and settled.
                children = _spawn_descendants(record, stopped_root=True)
                if remember_children is not None:
                    remember_children(children)
                return all([
                    _stop_spawn_process(child, remember_children=remember_children, home=home)
                    for child in children
                ])
        if os.name != 'nt' and isinstance(owned, subprocess.Popen) and owned.pid == pid:
            owned.kill()
            owned.wait(timeout=5)
            return True
        if expected and observed == expected and hasattr(os, 'pidfd_open'):
            import signal

            fd = os.pidfd_open(pid)
            try:
                pinned_start = identity.process_start_token(pid)
                if pinned_start is None:
                    return False
                if pinned_start != expected:
                    return True
                signal.pidfd_send_signal(fd, signal.SIGKILL)
                import select

                return bool(select.select([fd], [], [], 5)[0])
            finally:
                os.close(fd)
        # No safe signal primitive for a process we do not own. Retain its
        # identity in the pending record rather than signal a reusable PID.
        return False
    except ProcessLookupError:
        return True
    except (OSError, subprocess.TimeoutExpired):
        if stopped_parent:
            raise
        return False


def _pending_spawn_path(home: Path) -> Path:
    return lifecycle_control_dir(home) / 'spawn-pending.json'


# Process control permits three waits of at most 300 seconds for one child.
# The WMI dispatch can spend 10 seconds in PowerShell and 5 awaiting its result.
# A relay with a longer explicit allowance records that allowance instead.
SPAWN_RECOVERY_WAIT_SEC = 3 * 300.0 + 15.0


def _read_spawn_pending(path: Path) -> dict:
    if path.stat().st_size > 4096:
        raise ValueError('oversized pending spawn record')
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict) or not protocol.is_lower_hex(payload.get('attempt'), 32):
        raise ValueError('invalid pending spawn record')
    return payload


def _write_spawn_pending(path: Path, payload: dict) -> None:
    """Replace metadata without losing the original reservation on interruption."""
    temporary = path.with_suffix('.tmp')
    try:
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _spawn_record_status(record) -> str:
    if not isinstance(record, dict) or type(record.get('pid')) is not int or not 0 < record['pid'] <= identity._PID_MAX:
        return 'unknown'
    expected = record.get('start')
    if expected is not None and not isinstance(expected, str):
        return 'unknown'
    observed = identity.process_start_token(record['pid'])
    if observed == '' or (expected and observed and expected != observed):
        return 'gone'
    return 'live' if expected and observed == expected else 'unknown'


def _spawn_children_protection(home: Path, children: list[dict]) -> bool | None:
    """Protect the pidfile's daemon; None means its ownership is unreadable.

    Compare recorded child incarnations with the OS before treating a PID as
    this attempt's child. Unobservable identity cannot authorize stopping a
    process claimed by the pidfile. Stale-daemon recovery owns that decision.
    """
    try:
        raw = identity.pidfile_path(home).read_text(encoding='utf-8')
    except FileNotFoundError:
        return False
    except (OSError, UnicodeError):
        return None
    record = protocol.parse_pidfile_document(raw)
    if record is None or record['kind'] != 'current' or record['pid'] is None:
        return None
    for child in children:
        if child['pid'] != record['pid']:
            continue
        status = _spawn_record_status(child)
        if status == 'gone':
            continue
        if status != 'live':
            return None
        published = record['fields'].get('process_start_token')
        if not identity._valid_process_start_token(published):
            return None
        # The OS token is stable across clock steps. Missing or malformed
        # tokens retain custody, including records from retained runtimes.
        return published == child['start']
    return False


PIDFILE_WRITE_RETRY_DELAYS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.4)


@contextlib.contextmanager
def pidfile_publication_lock(path: Path):
    """Serialize publication and settlement through the same held OS lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(f'.{path.name}.publish.lock').open('a+') as stream:
        for delay in PIDFILE_WRITE_RETRY_DELAYS:
            if delay:
                time.sleep(delay)
            try:
                if os.name == 'nt':
                    import msvcrt

                    stream.seek(0xFFFFFFFE)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK}:
                    raise
        else:
            raise OSError(f'timed out waiting to publish daemon pidfile: {path}')
        yield


def _spawn_recovery_snapshot(home: Path):
    """Read independently durable ownership and time even if child state is lost."""
    path = _pending_spawn_path(home)
    try:
        stamp = path.stat().st_mtime
    except FileNotFoundError:
        return None
    damaged = False
    reason = None
    try:
        payload = _read_spawn_pending(path)
    except (OSError, ValueError):
        # Older or damaged reservations have no readable recorded write time.
        # Preserve their last write time once in a repaired envelope; polling
        # and subsequent cancellation must not restart the recovery allowance.
        payload = {'attempt': uuid.uuid4().hex}
        damaged = True
        reason = 'its start record is unreadable'
    attempt = None
    state = None
    raw_state = {}
    value = payload.get('path')
    if isinstance(value, str) and Path(value).is_absolute() and Path(value).name == f".daemon-outcome-{payload['attempt']}.json":
        attempt = DaemonSpawnAttempt.__new__(DaemonSpawnAttempt)
        attempt.path = Path(value)
        attempt.identity = payload['attempt']
        attempt.process = None
        attempt.pending_path = path
        try:
            state = raw_state = attempt._read()
        except (OSError, ValueError, KeyError, TypeError):
            reason = 'its progress record is missing or unreadable'
            try:
                if attempt.state_path.stat().st_size <= 16384:
                    raw_state = json.loads(attempt.state_path.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                pass
    else:
        reason = payload.get('recovery_reason') or reason or 'its start record is incomplete'
    if not isinstance(raw_state, dict):
        raw_state = {}
    owner = payload.get('owner', raw_state.get('owner'))
    for key, default in (('written_at', min(stamp, time.time())), ('startup_allowance_sec', SPAWN_RECOVERY_WAIT_SEC)):
        value = payload.get(key)
        minimum = SPAWN_RECOVERY_WAIT_SEC if key == 'startup_allowance_sec' else 0
        maximum = threading.TIMEOUT_MAX if key == 'startup_allowance_sec' else time.time()
        if type(value) not in (int, float) or not minimum <= value <= maximum:
            payload[key] = default
            damaged = True
    if 'owner' not in payload:
        payload['owner'] = owner
        damaged = True
    if damaged and reason:
        payload['recovery_reason'] = reason
    remaining = max(0.0, payload['written_at'] + payload['startup_allowance_sec'] - time.time())
    children = raw_state.get('children', [])
    if not isinstance(children, list) or raw_state.get('attempt') != payload['attempt']:
        children = []
    children = [child for child in children[:128] if isinstance(child, dict) and set(child) == {'pid', 'start'}]
    owner_status = _spawn_record_status(owner)
    child_statuses = [_spawn_record_status(child) for child in children]
    if state is not None:
        if state.get('settling'):
            reason = 'cleanup after it failed was interrupted'
        elif state.get('launching'):
            reason = 'launching its process was interrupted'
        elif 'unknown' in child_statuses:
            reason = 'a process it launched cannot be identified'
        elif owner_status == 'unknown':
            reason = 'the process that began it cannot be identified'
    return {
        'path': path, 'payload': payload, 'attempt': attempt, 'state': state,
        'owner': owner_status, 'children': children, 'child_statuses': child_statuses,
        'remaining': remaining, 'reason': reason, 'damaged': damaged,
    }


def pending_spawn_active(home: Path) -> bool:
    """Observe a live, unsettled start without repairing or adopting anything.

    A reservation's age or mere presence proves no process is starting. Only
    a matching process incarnation can support this advisory status.
    """
    snapshot = _spawn_recovery_snapshot(home)
    if snapshot is None:
        return False
    state = snapshot['state'] or {}
    if state.get('settled') or state.get('cancelled') or snapshot['payload'].get('cancelled'):
        return False
    return snapshot['owner'] == 'live' or 'live' in snapshot['child_statuses']


def pending_spawn_message(home: Path) -> str | None:
    """One actionable line for both native relays and package-backed callers."""
    import math

    try:
        snapshot = _spawn_recovery_snapshot(home)
    except OSError:
        return (f'daecore: the record of an earlier Daecore start cannot be read '
                f'({_pending_spawn_path(home)}), so how long to wait is unknown.')
    if snapshot is None:
        return None
    reason = snapshot['reason'] or 'it has not finished'
    if snapshot['owner'] == 'live':
        reason = 'the process that began it is still running'
    elif 'live' in snapshot['child_statuses']:
        reason = 'a process it launched is still running'
    return (f"daecore: an earlier Daecore start is still in progress ({reason}); a new start "
            f"waits at least {math.ceil(snapshot['remaining'])}s more. Its record: {snapshot['path']}.")


def settle_pending_spawn(home: Path) -> bool:
    """Recover a previous unsettled attempt while holding spawn.lock.

    Proven live owners are never expired, and proven live children must be
    settled. Lost evidence after owner death or an unobservable owner has a
    bounded lifetime: startup/lifetime leases still enforce one serving daemon.
    """
    path = _pending_spawn_path(home)
    try:
        snapshot = _spawn_recovery_snapshot(home)
        if snapshot is None:
            return True
        payload, attempt, state = (snapshot[key] for key in ('payload', 'attempt', 'state'))
        if snapshot['damaged']:
            _write_spawn_pending(path, payload)
        cancelled = payload.get('cancelled') or (state or {}).get('cancelled')
        if state and (state.get('settled') or snapshot['owner'] == 'gone' or cancelled):
            interrupted = state.get('launching') or state.get('settling')
            if not interrupted or 'live' in snapshot['child_statuses']:
                if attempt.finish():
                    return True
        snapshot = _spawn_recovery_snapshot(home)
        if snapshot is None:
            return True
        if snapshot['owner'] == 'live' or snapshot['remaining'] > 0:
            return False
        # The dispatch lock proves a broker is still alive even after its
        # requester dies. Never retire its authority while it can create a child.
        with contextlib.ExitStack() as held:
            directories = [home / 'relay']
            if attempt is not None:
                directories.append(attempt.path.parent)
            locked = []
            for directory in directories:
                if file_probe.path_exists(directory) and not any(os.path.samefile(directory, other) for other in locked):
                    held.enter_context(DaemonSpawnAttempt._locked(directory))
                    locked.append(directory)
            publication_home = attempt.path.parent.parent if attempt is not None else home
            held.enter_context(pidfile_publication_lock(identity.pidfile_path(publication_home)))
            snapshot = _spawn_recovery_snapshot(home)
            if snapshot is None:
                return True
            if snapshot['owner'] == 'live' or snapshot['remaining'] > 0:
                return False
            children = _spawn_child_tree(snapshot['children'])
            statuses = [_spawn_record_status(child) for child in children]
            protection = _spawn_children_protection(publication_home, children)
            if protection is None and 'live' in statuses:
                return False
            if protection is False:
                for child, status in zip(children, statuses, strict=True):
                    if status == 'live' and not _stop_spawn_process(child, home=publication_home):
                        return False
            # Unknown publication authorizes no stop. After the bound, lost
            # evidence may retire only when no recorded child is proven live.
            # The one election serializes retirement and its audit line. No
            # later contender can repeatedly announce the same stale record.
            path.unlink()
            log_home = attempt.path.parent.parent if attempt is not None else home
            message = (f"daecore: cleared the record of an abandoned Daecore start after "
                       f"{snapshot['payload']['startup_allowance_sec']:g}s "
                       f"({snapshot['reason'] or 'no running process could be shown to own it'}): {path}")
            try:
                with boot_log_path(log_home).open('ab') as stream:
                    stream.write((message + '\n').encode('utf-8'))
            except OSError:
                diagnostics.stderr_note(message, bounded=True)
            if attempt is not None:
                for artifact in (attempt.path, attempt.state_path):
                    try:
                        artifact.unlink(missing_ok=True)
                    except OSError:
                        pass
            return True
    except FileNotFoundError:
        return not file_probe.path_exists(path)
    except (OSError, ValueError, KeyError, TypeError):
        return False


class DaemonSpawnAttempt:
    """One private result channel plus a direct or brokered child monitor."""

    def __init__(self, env: dict[str, str], *, handoff: bool = False) -> None:
        directory = identity.daecore_home() / 'relay'
        directory.mkdir(parents=True, exist_ok=True)
        self.identity = uuid.uuid4().hex
        self.path = directory / f'.daemon-outcome-{self.identity}.json'
        self.process = None
        self.pending_path = None
        with self._locked(directory):
            self._sweep_stale(directory)
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                json.dump({'schema': SPAWN_OUTCOME_SCHEMA_VERSION, 'attempt': self.identity,
                           'outcome': 'handed-off' if handoff else 'pending',
                           **({'pid': os.getpid()} if handoff else {})}, stream)
            self._write({
                'schema': SPAWN_OUTCOME_SCHEMA_VERSION, 'attempt': self.identity,
                'owner': {'pid': os.getpid(), 'start': identity.process_start_token(os.getpid())},
                'children': [],
            })
        env[SPAWN_OUTCOME_ENV] = str(self.path)

    @property
    def state_path(self) -> Path:
        # Older managed runtimes publish schema-1 outcomes by replacing the
        # entire result. Their admission receipt must not erase child custody.
        return self.path.with_name(f'.daemon-start-{self.identity}.json')

    def reserve(self, startup_allowance_sec: float = SPAWN_RECOVERY_WAIT_SEC) -> None:
        path = _pending_spawn_path(identity.daecore_home())
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._locked(self.path.parent):
            state = self._read()
            with path.open('x', encoding='utf-8') as stream:
                json.dump({
                    'attempt': self.identity, 'path': str(self.path), 'owner': state['owner'],
                    'written_at': time.time(), 'startup_allowance_sec': max(SPAWN_RECOVERY_WAIT_SEC, startup_allowance_sec),
                }, stream)
                stream.flush()
                os.fsync(stream.fileno())
            self.pending_path = path
            state['reserved'] = True
            self._write(state)

    def _read(self) -> dict:
        if self.state_path.stat().st_size > 16384:
            raise ValueError('oversized spawn reservation')
        payload = json.loads(self.state_path.read_text(encoding='utf-8'))
        if (
            not isinstance(payload, dict)
            or payload.get('schema') != SPAWN_OUTCOME_SCHEMA_VERSION
            or payload.get('attempt') != self.identity
            or not protocol.is_lower_hex(self.identity, 32)
            or self.path.name != f'.daemon-outcome-{self.identity}.json'
            or not isinstance(payload.get('children'), list)
            or len(payload['children']) > 128
            or any(not isinstance(child, dict) or set(child) != {'pid', 'start'}
                   or type(child['pid']) is not int or not 0 < child['pid'] <= identity._PID_MAX
                   or (child['start'] is not None and not isinstance(child['start'], str))
                   for child in payload['children'])
        ):
            raise ValueError('spawn reservation identity changed')
        return payload

    def _write(self, payload: dict) -> None:
        # Callers hold the result lock; a partial write fails closed on recovery.
        with self.state_path.open('w', encoding='utf-8') as stream:
            json.dump(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())

    def _release_pending(self) -> None:
        if self.pending_path is not None and file_probe.path_exists(self.pending_path):
            state = _read_spawn_pending(self.pending_path)
            if state.get('attempt') == self.identity:
                self.pending_path.unlink(missing_ok=True)

    def finish(self) -> bool:
        """Cancel dispatch, settle children, then retire the attempt's authority."""
        try:
            if not file_probe.path_exists(self.state_path):
                return self.pending_path is None or not file_probe.path_exists(self.pending_path) or (
                    _read_spawn_pending(self.pending_path).get('attempt') != self.identity
                )
            if self.pending_path is not None:
                # Cancellation must remain visible even when a paused broker
                # holds the result lock longer than this waiter's lock budget.
                pending = _read_spawn_pending(self.pending_path)
                if pending.get('attempt') != self.identity:
                    return False
                _write_spawn_pending(self.pending_path, {**pending, 'cancelled': True})
            with self._locked(self.path.parent), pidfile_publication_lock(identity.pidfile_path(self.path.parent.parent)):
                state = self._read()
                if state.get('settled'):
                    self._release_pending()
                    self.path.unlink(missing_ok=True)
                    self.state_path.unlink(missing_ok=True)
                    return True
                state['cancelled'] = True
                children = state['children'] = _spawn_child_tree(state.get('children', []))
                self._write(state)
                protection = _spawn_children_protection(self.path.parent.parent, children)
                if protection is None:
                    return False
                if not protection:
                    interrupted = bool(state.get('settling'))
                    state['settling'] = True
                    self._write(state)

                    def remember_children(found):
                        for child in found:
                            if child not in children:
                                children.append(child)
                        self._write(state)

                    log = boot_log_path(self.path.parent.parent)
                    try:
                        with log.open('ab') as stream:
                            stream.write(b'daecore: Daecore failed to start or timed out; stopping the processes this start launched\n')
                    except OSError:
                        pass
                    settled = [
                        _stop_spawn_process(child, self.process, remember_children, home=self.path.parent.parent)
                        for child in list(children)
                    ]
                    state['settling'] = interrupted
                    self._write(state)
                    if interrupted or state.get('launching') or not all(settled):
                        return False
                state['settled'] = True
                self._write(state)
                self._release_pending()
                self.path.unlink(missing_ok=True)
                self.state_path.unlink()
            poll = getattr(self.process, 'poll', None)
            if callable(poll):
                poll()  # Reap a directly owned POSIX child.
            return True
        except (OSError, ValueError, KeyError, TypeError):
            # The next elected spawner retries settlement or bounded recovery.
            return False

    @staticmethod
    @contextlib.contextmanager
    def _locked(directory: Path):
        # Publication replaces the result inode. Serialize on a separate,
        # persistent file so close and stale cleanup cannot race that replace.
        # This lock is independent of spawn.lock, held by the waiting spawner.
        fd = os.open(
            directory / '.daemon-outcomes.lock',
            os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0), 0o600,
        )
        try:
            deadline = time.monotonic() + 1.0
            while True:
                try:
                    if os.name == 'nt':
                        import msvcrt

                        os.lseek(fd, 0xFFFFFFFE, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if (
                        exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK}
                        or time.monotonic() >= deadline
                    ):
                        raise
                    time.sleep(0.01)
            yield
        finally:
            os.close(fd)

    @staticmethod
    def _sweep_stale(directory: Path) -> None:
        import re

        # reserve() shares this publication lock with the sweep. The external
        # reservation, not a state-file flag, protects both named artifacts.
        protected = set()
        try:
            pending = _read_spawn_pending(_pending_spawn_path(directory.parent))
            outcome = Path(pending['path'])
            protected = {outcome, outcome.with_name(f".daemon-start-{pending['attempt']}.json")}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError):
            return  # Cannot prove which artifacts a damaged record still owns.
        # Age out unreferenced leftovers after a day, at most 128 per attempt.
        # Include the longer temporary names used by earlier publishers.
        cutoff = time.time() - 86400
        removed = 0
        with os.scandir(directory) as entries:
            for entry in entries:
                if not re.fullmatch(
                    r'\.daemon-(?:outcome-[0-9a-f]{32}\.(?:json(?:\.[0-9a-f]{32}\.tmp)?|tmp)|start-[0-9a-f]{32}\.json)',
                    entry.name,
                ):
                    continue
                if Path(entry.path) in protected:
                    continue
                try:
                    if entry.is_file(follow_symlinks=False) and entry.stat().st_mtime < cutoff:
                        os.unlink(entry.path)
                        removed += 1
                        if removed >= 128:
                            break
                except (OSError, ValueError, AttributeError):
                    pass

    @property
    def pid(self):
        return getattr(self.process, 'pid', None)

    def poll(self):
        return self.process.poll() if self.process is not None else None

    def outcome(self) -> str | None:
        try:
            # Windows readers do not share deletion: an unlocked read can
            # reject the publisher's rename and lose the only child result.
            with self._locked(self.path.parent):
                if self.path.stat().st_size > 4096:
                    return None
                payload = json.loads(self.path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return None
        if (
            not isinstance(payload, dict)
            or set(payload) != {'schema', 'attempt', 'outcome', 'pid'}
            or type(payload.get('schema')) is not int
            or payload['schema'] != SPAWN_OUTCOME_SCHEMA_VERSION
            or payload.get('attempt') != self.identity
            or not isinstance(payload.get('outcome'), str)
            or payload.get('outcome') not in _SPAWN_OUTCOMES
            or type(payload.get('pid')) is not int
            or payload['pid'] <= 0
        ):
            return None
        return payload['outcome']

    def close(self) -> None:
        if self.pending_path is not None:
            finish_spawn_attempt(self)
            return
        try:
            with self._locked(self.path.parent):
                self.path.unlink(missing_ok=True)
                self.state_path.unlink(missing_ok=True)
                self._release_pending()
        except (OSError, ValueError):
            # Leave cleanup to the bounded sweep if serialization is
            # unavailable; never unlink underneath an active publisher.
            pass


def _channel_attempt(value: str, home: Path) -> DaemonSpawnAttempt:
    path = Path(value)
    attempt = DaemonSpawnAttempt.__new__(DaemonSpawnAttempt)
    attempt.path = path
    attempt.identity = path.stem.removeprefix('.daemon-outcome-')
    if (not path.is_absolute() or path.parent.resolve() != (home / 'relay').resolve()
            or not protocol.is_lower_hex(attempt.identity, 32)
            or path.name != f'.daemon-outcome-{attempt.identity}.json'
            or not file_probe.path_is_file(path) or not file_probe.path_is_file(attempt.state_path)
            or not file_probe.path_is_file(path.parent / '.daemon-outcomes.lock')):
        raise ValueError('invalid daemon spawn channel')
    return attempt


def _live_spawn_state(attempt, *, reservation_path=None, receiver=False):
    state = attempt._read()
    if (state.get('cancelled') or state.get('settled')
            or _spawn_record_status(state.get('owner')) != 'live'):
        raise ValueError('daemon spawn owner is no longer live')
    if state.get('reserved'):
        pending = _read_spawn_pending(reservation_path or _pending_spawn_path(attempt.path.parent.parent))
        if (pending.get('attempt') != attempt.identity or pending.get('path') != str(attempt.path)
                or pending.get('owner') != state['owner'] or pending.get('cancelled')):
            raise ValueError('daemon spawn reservation was released')
    if receiver:
        current = {'pid': os.getpid(), 'start': identity.process_start_token(os.getpid())}
        if not current['start'] or current not in _spawn_child_tree(state['children']):
            raise ValueError('process is not a child of this daemon spawn')
    return state


def relinquish_spawn_outcome() -> None:
    """End this process's publication ownership after bind or handoff."""
    environment.handoff_value(SPAWN_OUTCOME_ENV, consume=True)


def spawn_outcome_channel() -> str | None:
    """The current child's live, home-bound channel, or no handoff authority."""
    value = environment.handoff_value(SPAWN_OUTCOME_ENV)
    if not value:
        return None
    try:
        attempt = _channel_attempt(value, identity.daecore_home())
        # Child creation holds this lock until its identity is recorded.
        with attempt._locked(attempt.path.parent):
            _live_spawn_state(attempt, receiver=True)
        return value
    except (OSError, ValueError, TypeError, KeyError, RecursionError, RuntimeError):
        return None


def serve_handoff_received() -> bool:
    """A loop marker applies only to the successor in a real tracked handoff."""
    if environment.handoff_value('DAECORE_SERVE_HANDOFF') != '1':
        return False
    if (value := spawn_outcome_channel()) is None:
        return False
    try:
        attempt = _channel_attempt(value, identity.daecore_home())
        with attempt._locked(attempt.path.parent):
            state = _live_spawn_state(attempt, receiver=True)
            result = json.loads(attempt.path.read_text(encoding='utf-8'))
            return (result.get('attempt') == attempt.identity and result.get('outcome') == 'handed-off'
                    and result.get('pid') in {state['owner']['pid'], *(c['pid'] for c in state['children'])})
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, RuntimeError):
        return False


def tracked_daemon_popen(cmd, *, reservation_path: Path | None = None, **kwargs):
    """Serialize child creation/identity publication with attempt cancellation.

    The broker and serve handoff use the same reservation as the spawner.
    Removing it prevents even a broker dispatched after the caller timed out
    from creating a child. Holding its lock covers the creation-to-record gap.
    """
    import subprocess

    if os.name == 'nt':
        kwargs['creationflags'] = kwargs.get('creationflags', 0) | subprocess.CREATE_NO_WINDOW
    supplied = kwargs.get('env')
    kwargs['env'] = environment.child_environment(supplied, handoff={
        name: supplied[name] for name in (SPAWN_OUTCOME_ENV, 'DAECORE_SERVE_HANDOFF',
                                         'DAECORE_INSTALL_TRANSACTION_ID', 'DAECORE_SEED_VENV')
        if supplied is not None and name in supplied
    })
    value = supplied.get(SPAWN_OUTCOME_ENV) if supplied is not None else None
    if not value:
        return runtime_use.runtime_popen(cmd, **kwargs)
    try:
        # The broker has an explicit reservation, independent of its service environment.
        home = Path(value).parent.parent if reservation_path is not None else identity.daecore_home()
        attempt = _channel_attempt(value, home)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        raise OSError('invalid daemon spawn channel') from exc
    with attempt._locked(attempt.path.parent):
        try:
            state = _live_spawn_state(attempt, reservation_path=reservation_path)
        except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
            raise OSError('daemon spawn attempt was cancelled or released') from exc
        state['launching'] = True
        attempt._write(state)
        try:
            process = runtime_use.runtime_popen(cmd, **kwargs)
        except OSError:
            state['launching'] = False
            attempt._write(state)
            raise
        pid = getattr(process, 'pid', None)
        if type(pid) is int:
            state.setdefault('children', []).append({'pid': pid, 'start': identity.process_start_token(pid)})
        state['launching'] = False
        try:
            attempt._write(state)
        except OSError:
            # Acceptance is already certain. Return the direct handle; the
            # incomplete reservation remains fail-closed if recovery needs it.
            pass
        return process


def publish_spawn_outcome(outcome: str, *, only_if_pending: bool = False) -> None:
    """Atomically answer the spawner without changing the CLI exit contract.

    An absent or unwritable channel never changes serving admission. Its
    consumer treats missing evidence as an unclassified exit, never a peer
    startup or permission to try another launcher.
    """
    if outcome not in _SPAWN_OUTCOMES:
        raise ValueError('unknown daemon spawn outcome')
    value = spawn_outcome_channel()
    if value is None:
        return
    path = Path(value)
    # Do not append a second UUID to the reservation's full name: on Windows
    # that can exceed the path limit even when the reservation itself fits.
    temporary = path.with_name(f'.daemon-outcome-{uuid.uuid4().hex}.tmp')
    try:
        with DaemonSpawnAttempt._locked(path.parent):
            attempt = _channel_attempt(value, identity.daecore_home())
            state = _live_spawn_state(attempt, receiver=True)
            if path.stat().st_size > 4096:
                return
            reservation = json.loads(path.read_text(encoding='utf-8'))
            if (
                not isinstance(reservation, dict)
                or reservation.get('schema') != SPAWN_OUTCOME_SCHEMA_VERSION
                or not protocol.is_lower_hex(reservation.get('attempt'), 32)
                or path.name != f".daemon-outcome-{reservation['attempt']}.json"
                # Handoff is pending until the successor decides admission.
                or (only_if_pending and (not isinstance(reservation.get('outcome'), str)
                                         or reservation['outcome'] not in {'pending', 'handed-off'}))
            ):
                return
            if outcome == 'handed-off':
                publisher = {'pid': os.getpid(), 'start': identity.process_start_token(os.getpid())}
                if publisher not in state['children']:
                    state['children'].append(publisher)
                    attempt._write(state)
            payload = {
                'schema': SPAWN_OUTCOME_SCHEMA_VERSION, 'attempt': reservation['attempt'],
                'outcome': outcome, 'pid': os.getpid(),
            }
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                json.dump(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
    except (OSError, ValueError, TypeError, KeyError, RecursionError, RuntimeError):
        pass
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def report_spawn_failure(function):
    """Record unclassified early returns and exceptions from the serve entry."""
    from functools import wraps

    @wraps(function)
    def wrapped(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        finally:
            publish_spawn_outcome('failed', only_if_pending=True)
    return wrapped


def spawn_wait_disposition(process) -> str:
    """Classify typed evidence; poll is only liveness, never an exit-code policy."""
    if process is None:
        return 'wait'
    reader = getattr(process, 'outcome', None)
    outcome = reader() if callable(reader) else None
    exited = False
    if outcome is None:
        try:
            exited = process.poll() is not None
        except OSError:
            return 'wait'
        if exited and callable(reader):
            # Exit observation follows all of the child's publication work.
            # The first read may have raced its final atomic result write.
            outcome = reader()
    if outcome in {'peer-startup', 'lifecycle-busy', 'handed-off'}:
        return 'wait'
    if outcome in _SPAWN_OUTCOMES:
        return 'stop'
    return 'unknown' if exited else 'wait'


def finish_spawn_attempt(process) -> None:
    if isinstance(process, DaemonSpawnAttempt) and not process.finish():
        diagnostics.stderr_note(
            pending_spawn_message(process.path.parent.parent) or
              f'daecore: a failed Daecore start could not be fully cleaned up; the next start retries ({process.path})',
            bounded=True,
        )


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


def _spawn_request_path() -> Path:
    directory = identity.daecore_home() / "relay"
    directory.mkdir(parents=True, exist_ok=True)
    cutoff = time.time() - _SPAWN_REQUEST_STALE_SEC
    try:
        candidates = tuple(file_probe.path_glob(directory, ".daemon-spawn-*.json"))
    except OSError:
        candidates = ()
    for candidate in candidates:
        try:
            if candidate.stat().st_mtime < cutoff:
                candidate.unlink(missing_ok=True)
        except OSError:
            pass
    return directory / (
        f".daemon-spawn-{os.getpid()}-{uuid.uuid4().hex}.json"
    )


def _write_spawn_request(
    cmd: list[str],
    *,
    env: dict[str, str],
    cwd: str | None,
    boot_log_path: str | None,
) -> Path:
    path = _spawn_request_path()
    # An explicit path selected by the caller may be relative; automatic bare
    # names still use only absolute PATH entries, never an implicit cwd search.
    program = Path(cmd[0]).expanduser()
    if program.name != cmd[0]:
        program = Path(os.path.abspath(program))
    executable = find_executable(str(program), path=env.get('PATH'))
    if executable is None:
        raise OSError(f'daemon executable is not in an explicit runtime or absolute PATH: {cmd[0]}')
    payload = json.dumps({
        "schema": _SPAWN_REQUEST_SCHEMA,
        "cmd": [executable, *cmd[1:]],
        "env": dict(env),
        # WMI supplies its own working directory to the broker. Preserve the
        # caller's directory so every relative path override keeps its meaning.
        "cwd": os.path.abspath(cwd) if cwd is not None else os.getcwd(),
        "boot_log": os.path.abspath(boot_log_path) if boot_log_path is not None else None,
        "reservation": str(_pending_spawn_path(identity.daecore_home())),
    }, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    if len(payload) > _SPAWN_REQUEST_MAX_BYTES:
        raise OSError("daemon spawn environment exceeds the bounded request size")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


def _spawn_result_path(request_path: Path) -> Path:
    return request_path.with_name(f"{request_path.stem}-result.json")


def _write_spawn_result(request_path: Path, *, pid: int | None) -> None:
    """Publish whether the outside-job broker created a daemon child."""
    result = _spawn_result_path(request_path)
    temporary = result.with_name(
        f"{result.stem}-{uuid.uuid4().hex}.json"
    )
    payload = json.dumps(
        {
            "schema": _SPAWN_REQUEST_SCHEMA,
            "accepted": pid is not None,
            "pid": pid,
        },
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, result)
    except OSError:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


class _WindowsPidProcess:
    """Minimal ``Popen.poll`` equivalent for an outside-job child PID."""

    def __init__(self, pid: int) -> None:
        self.pid = pid

    def poll(self) -> int | None:
        if os.name != "nt":
            return None
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [
                wintypes.DWORD,
                wintypes.BOOL,
                wintypes.DWORD,
            ]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel32.WaitForSingleObject.restype = wintypes.DWORD
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            handle = kernel32.OpenProcess(0x00100000, False, self.pid)
            if not handle:
                # ERROR_INVALID_PARAMETER means the PID no longer exists.
                return 0 if ctypes.get_last_error() == 87 else None
            try:
                wait = kernel32.WaitForSingleObject(handle, 0)
                return 0 if wait == 0 else None
            finally:
                kernel32.CloseHandle(handle)
        except (AttributeError, OSError, TypeError, ValueError):
            # An unverifiable child is treated as running: never double-spawn.
            return None


def relay_artifact_path() -> Path:
    """The standalone relay file the Windows broker runs, resolved at each dispatch.

    From the package this is the generated ``daecore/relay.py`` beside this
    package; the generated relay returns its own file instead, so a published
    copy under ``<home>/relay/`` launches itself (``scripts/relay_bundle.py``).
    """
    return Path(__file__).resolve().parent.parent / "relay.py"


def _broker_python() -> Path:
    base = getattr(sys, "_base_executable", None)
    executable = (
        Path(base) if isinstance(base, str) and _optional_executable(Path(base))
        else Path(sys.executable)
    )
    if executable.name.lower() == "pythonw.exe":
        executable = executable.with_name("python.exe")
    return executable.absolute()


def _spawn_via_windows_broker(
    cmd: list[str],
    *,
    env: dict[str, str],
    cwd: str | None,
    boot_log_path: str | None,
) -> tuple[bool, object | None]:
    """Ask WMI to create a broker outside the host's Job Object.

    Microsoft documents ``Win32_Process.Create`` children as outside the
    caller's job. The command line carries only this script and a private
    request path; the exact daemon environment stays in that short-lived file
    rather than becoming process-list data.
    """
    import subprocess

    request = _write_spawn_request(
        cmd, env=env, cwd=cwd, boot_log_path=boot_log_path,
    )
    broker_command = subprocess.list2cmdline([
        str(_broker_python()),
        str(relay_artifact_path()),
        _SPAWN_REQUEST_ARG,
        str(request),
    ])
    powershell = find_executable("powershell.exe") or find_executable("pwsh.exe")
    if powershell is None:
        request.unlink(missing_ok=True)
        return False, None
    # The broker uses a console interpreter with explicit no-window flags;
    # it never relies on a GUI venv redirector's error behavior.
    source = (
        "$ErrorActionPreference='Stop';"
        "$s=New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly "
        # WMI's ErrorMode uses its own value map: critical=2, GP=8, open=16.
        "-Property @{CreateFlags=[uint32]134218240;ShowWindow=[uint16]0;ErrorMode=[uint16]26};"
        "$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create "
        "-Arguments @{CommandLine=$env:DAECORE_WMI_SPAWN_COMMAND;ProcessStartupInformation=$s};"
        "if([int]$r.ReturnValue -ne 0){exit 3}"
    )
    encoded = base64.b64encode(source.encode("utf-16-le")).decode("ascii")
    broker_env = environment.child_environment()
    broker_env["DAECORE_WMI_SPAWN_COMMAND"] = broker_command
    accepted = False
    try:
        completed = subprocess.run(
            [powershell, "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=10,
            env=broker_env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode == 3:
            return False, None
        accepted = True
        if completed.returncode != 0:
            return True, None
        result_path = _spawn_result_path(request)
        deadline = time.monotonic() + _SPAWN_RESULT_WAIT_SEC
        while time.monotonic() < deadline:
            try:
                raw_result = result_path.read_text(encoding="utf-8")
            except FileNotFoundError:
                time.sleep(0.05)
                continue
            except (OSError, UnicodeError):
                try:
                    result_path.unlink(missing_ok=True)
                except OSError:
                    pass
                return True, None
            try:
                result_path.unlink()
            except OSError:
                pass
            try:
                result = json.loads(raw_result)
            except ValueError:
                return True, None
            if (
                not isinstance(result, dict)
                or set(result) != {"schema", "accepted", "pid"}
                or result.get("schema") != _SPAWN_REQUEST_SCHEMA
                or type(result.get("accepted")) is not bool
            ):
                return True, None
            if not result["accepted"]:
                return False, None
            pid = result.get("pid")
            if type(pid) is not int or not 0 < pid <= identity._PID_MAX:
                return True, None
            return True, _WindowsPidProcess(pid)
        # WMI accepted the broker but its child result is unknown. Treat that
        # as a live unobservable process so the caller never double-spawns.
        return True, None
    except subprocess.TimeoutExpired:
        # The WMI request may have created a broker before its client timed
        # out. Preserve the request and wait; a second launcher is unsafe.
        accepted = True
        return True, None
    except OSError:
        return False, None
    finally:
        if not accepted:
            try:
                request.unlink(missing_ok=True)
            except OSError:
                pass


def _run_daemon_spawn_broker(request_path: Path) -> int:
    """Consume one private request and start the daemon outside the host job."""
    environment.capture_handoffs()
    import subprocess

    try:
        raw = request_path.read_bytes()
    except OSError:
        return 2
    finally:
        try:
            request_path.unlink(missing_ok=True)
        except OSError:
            pass
    if len(raw) > _SPAWN_REQUEST_MAX_BYTES:
        return 2
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError):
        return 2
    if not isinstance(data, dict) or set(data) != {
        "schema", "cmd", "env", "cwd", "boot_log", "reservation",
    }:
        return 2
    cmd = data.get("cmd")
    env = data.get("env")
    cwd = data.get("cwd")
    boot_log_path = data.get("boot_log")
    reservation = data.get("reservation")
    if (
        data.get("schema") != _SPAWN_REQUEST_SCHEMA
        or not isinstance(cmd, list)
        or not cmd
        or not all(isinstance(item, str) and item for item in cmd)
        or not isinstance(env, dict)
        or not all(isinstance(key, str) and isinstance(value, str)
                   for key, value in env.items())
        or (cwd is not None and not isinstance(cwd, str))
        or (boot_log_path is not None and not isinstance(boot_log_path, str))
        or not isinstance(reservation, str)
    ):
        return 2
    reservation_path = Path(reservation)
    if not reservation_path.is_absolute() or reservation_path.name != 'spawn-pending.json':
        return 2
    try:
        # Preserve the external-control invariant without consulting the WMI
        # service's home or control environment. This validation creates nothing.
        control = validate_external_control_dir(reservation_path.parent, (request_path.parent.parent,))
    except (OSError, RuntimeError, ValueError):
        return 2
    reservation_path = control / reservation_path.name
    try:
        attempt = _channel_attempt(env.get(SPAWN_OUTCOME_ENV, ''), request_path.parent.parent)
        state = _live_spawn_state(attempt, reservation_path=reservation_path)
        if not state.get('reserved'):
            raise ValueError('daemon spawn reservation is missing')
    except (OSError, ValueError, TypeError, KeyError, RecursionError, RuntimeError):
        _write_spawn_result(request_path, pid=None)
        return 1
    stderr = subprocess.DEVNULL
    log_handle = None
    if boot_log_path:
        try:
            log_handle = open(boot_log_path, "ab")
            stderr = log_handle
        except OSError:
            pass
    kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": stderr,
        "close_fds": True,
        "env": env,
        "cwd": cwd,
    }
    if os.name == "nt":
        kwargs["creationflags"] = (
            subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
            | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    else:
        kwargs["start_new_session"] = True
    try:
        process = tracked_daemon_popen(cmd, reservation_path=reservation_path, **kwargs)
    except OSError as exc:
        if log_handle is not None:
            try:
                log_handle.write(
                    f"daecore: could not launch the Daecore process: {diagnostics.exception_diagnostic(exc)}\n".encode(
                        "utf-8", "replace",
                    )
                )
                log_handle.flush()
            except OSError:
                pass
        _write_spawn_result(request_path, pid=None)
        return 1
    finally:
        if log_handle is not None:
            try:
                log_handle.close()
            except OSError:
                pass
    _write_spawn_result(request_path, pid=process.pid)
    return 0


def spawn_daemon_process(
    cmd: list[str],
    *,
    env: dict[str, str] | None,
    cwd: str | None,
    boot_log,
    startup_allowance_sec: float = SPAWN_RECOVERY_WAIT_SEC,
) -> tuple[bool, object | None]:
    """Spawn directly when uncontained; use the WMI broker inside a job."""
    import subprocess

    child_env = environment.child_environment(env, handoff={
        name: env[name] for name in ('DAECORE_INSTALL_TRANSACTION_ID', 'DAECORE_SEED_VENV')
        if env is not None and name in env
    })
    attempt = DaemonSpawnAttempt(child_env)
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
            accepted, attempt.process = _spawn_via_windows_broker(
                cmd,
                env=child_env,
                cwd=cwd,
                boot_log_path=boot_log_path,
            )
            if not accepted:
                attempt.close()
                return False, None
            return True, attempt
        except OSError:
            attempt.close()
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
        process = tracked_daemon_popen(cmd, **kwargs)
    except OSError:
        attempt.close()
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


def spawn_in_flight() -> bool:
    """Whether a thread of this process is starting or awaiting the daemon now."""
    return _DAEMON_SPAWN_ELECTION.locked()


def take_spawn_lock(fd: int) -> bool:
    """Take the user-wide spawn lock on an open descriptor without waiting: whether it was won.

    Both spawners elect through this, the relay and ``process_control.spawn_lock``.
    On Windows it locks the past-EOF byte ``_exclusive_lock`` uses; elsewhere the
    whole file. Only contention reads as a loss; any other fault is raised.
    Closing the descriptor, including on process death, releases ownership, and
    the persistent file must never be unlinked or replaced by a contender.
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
    if any, stays as it was.
    """
    path = spawn_lock_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0), 0o600)
    try:
        yield take_spawn_lock(fd) and settle_pending_spawn(home)
    finally:
        os.close(fd)


def _spawn_turn(
    host: str,
    port: int,
    *,
    deadline: float,
) -> str:
    """Return ``ready``, ``lead``, or ``refused`` for one cold-start attempt.

    The lifecycle lease is transient coordination. ``daecore enable`` can
    still own it after removing the disable sentinel, and another relay can
    own it while its daemon is starting. Neither case is a failed first call:
    wait inside this caller's existing spawn budget, adopt the peer daemon if
    it appears, or become the spawn leader after the lease clears.
    """
    last_lifecycle_refusal: dict | None = None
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
            return "lead"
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
    selection = identity.select_runtime(identity.daecore_home())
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
        accepted, process = spawn_daemon_process(
            cmd, env=_relay_spawn_env(prefix), cwd=None,
            boot_log=_open_daemon_boot_log(cmd),
            startup_allowance_sec=max(SPAWN_RECOVERY_WAIT_SEC, deadline - time.monotonic()),
        )
        if not accepted:
            continue
        try:
            return _wait_local_daemon_identity(
                host, port, max(0.0, deadline - time.monotonic()), process=process,
            )
        finally:
            finish_spawn_attempt(process)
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
            refusal = _native_uninstall_spawn_refusal()
            if refusal is not None:
                diagnostics.stderr_note(refusal_note(refusal), bounded=True)
                return False
            with daemon_spawn_election(identity.daecore_home()) as elected:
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
                message = pending_spawn_message(identity.daecore_home())
                if message:
                    diagnostics.stderr_note(message, bounded=True)
                return False
            time.sleep(min(_DAEMON_SPAWN_POLL_SEC, remaining))
    except (OSError, UnsafeControlPathError, identity.DaemonRuntimeError) as exc:
        where = getattr(exc, 'filename', None)
        diagnostics.stderr_note(
            f'daecore relay: Daecore could not start: {diagnostics.exception_reason(exc)}'
            + (f' ({where})' if where else '') + '; run `daecore doctor`.',
            bounded=True,
        )
        return False
    finally:
        _DAEMON_SPAWN_ELECTION.release()
