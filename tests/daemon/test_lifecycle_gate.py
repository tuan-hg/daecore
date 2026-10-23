from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from argparse import Namespace
from pathlib import Path

import pytest

from daecore._exclusive_lock import LifecycleLockError
from daecore.daemon.uninstall_transaction import uninstall_journal_path
from daecore.daemon_lock import LockHeldError, acquire_exclusive
from daecore.lifecycle_gate import (
    LifecycleMode,
    MaintenanceBusyError,
    UnsafeControlPathError,
    acquire_exclusive_maintenance,
    acquire_host_config_lease,
    acquire_lifecycle_lease,
    host_config_lock_path,
    lifecycle_control_dir,
    lifecycle_lock_path,
    lifecycle_state_dir,
    process_start_identity,
    read_host_config_decision,
    read_lifecycle_decision,
)
from tests._helpers.processes import kill_process_tree


@pytest.fixture
def isolated_control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    system_home = tmp_path / 'system-home'
    monkeypatch.setenv('DAECORE_HOME', str(system_home))
    if os.name == 'nt':
        base = tmp_path / 'local-app-data'
        monkeypatch.setenv('LOCALAPPDATA', str(base))
        expected = base / 'DaecoreControl' / 'control'
    else:
        base = tmp_path / 'xdg-state'
        monkeypatch.delenv('XDG_RUNTIME_DIR', raising=False)
        monkeypatch.setenv('XDG_STATE_HOME', str(base))
        expected = base / 'daecore-control' / 'control'
    return expected


@pytest.mark.skipif(os.name != 'nt', reason='Windows LOCALAPPDATA contract')
def test_recommended_localappdata_home_does_not_overlap_control_plane(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The documented local home must not contain the external uninstall gate."""
    base = tmp_path / 'local-app-data'
    recommended_home = base / 'daecore'
    monkeypatch.setenv('LOCALAPPDATA', str(base))
    monkeypatch.setenv('DAECORE_HOME', str(recommended_home))

    control = lifecycle_control_dir()

    assert control == base / 'DaecoreControl' / 'control'
    assert not control.is_relative_to(recommended_home)


def test_control_directory_is_external_to_the_installation_home(
    isolated_control: Path,
) -> None:
    control = lifecycle_control_dir()

    assert control == isolated_control
    assert not control.is_relative_to(Path(os.environ['DAECORE_HOME']))


def test_uninstall_journal_uses_persistent_external_state_namespace(
    isolated_control: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Durable crash recovery must not live in reboot-cleared runtime state."""
    runtime_only = tmp_path / 'runtime-only'
    monkeypatch.setenv('XDG_RUNTIME_DIR', str(runtime_only))

    assert uninstall_journal_path().parent == lifecycle_state_dir()
    assert not lifecycle_state_dir().is_relative_to(runtime_only)


def test_control_directory_inside_removable_home_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if os.name == 'nt':
        base = tmp_path / 'local-app-data'
        monkeypatch.setenv('LOCALAPPDATA', str(base))
        monkeypatch.setenv('DAECORE_HOME', str(base))
    else:
        base = tmp_path / 'xdg-state'
        monkeypatch.delenv('XDG_RUNTIME_DIR', raising=False)
        monkeypatch.setenv('XDG_STATE_HOME', str(base))
        monkeypatch.setenv('DAECORE_HOME', str(base))

    with pytest.raises(UnsafeControlPathError):
        lifecycle_control_dir()


def test_maintenance_lease_publishes_structured_owner_and_releases(
    isolated_control: Path,
) -> None:
    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation='uninstall',
    )
    assert attempt.lease is not None
    try:
        decision = read_lifecycle_decision()
        assert decision.active is True
        assert decision.mode is LifecycleMode.MAINTENANCE
        assert decision.operation == 'uninstall'
        assert decision.owner_pid == os.getpid()
        assert decision.owner_start_identity == process_start_identity(os.getpid())
        assert decision.retryable is True
        assert decision.correlation_id

        payload = json.loads(lifecycle_lock_path().read_text(encoding='utf-8'))
        assert payload['schema_version'] == 1
        assert payload['heartbeat_at'] >= payload['acquired_at']
    finally:
        attempt.lease.release()

    assert read_lifecycle_decision().active is False


@pytest.mark.parametrize('rewrite_finishes', [True, False], ids=['rewrite-finishes', 'stays-torn'])
def test_a_half_written_heartbeat_is_reread_before_the_owner_is_unverified(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
    rewrite_finishes: bool,
) -> None:
    from daecore import lifecycle_gate

    monkeypatch.setattr(lifecycle_gate, '_HEARTBEAT_SECONDS', 3600.0)
    attempt = acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation='runtime-update')
    assert attempt.lease is not None
    path = lifecycle_lock_path()
    intact = path.read_bytes()
    pauses = []

    def pause(_seconds: float) -> None:
        pauses.append(_seconds)
        if rewrite_finishes:
            path.write_bytes(intact)

    try:
        # A shorter rewrite caught midway: new bytes in front of the old tail.
        with open(path, 'r+b') as handle:
            handle.write(b'{"state":"active"}')
        with monkeypatch.context() as patched:
            patched.setattr(lifecycle_gate.time, 'sleep', pause)
            decision = read_lifecycle_decision()
    finally:
        attempt.lease.release()

    assert decision.active is True
    if rewrite_finishes:
        assert decision.mode is LifecycleMode.MAINTENANCE
        assert decision.owner_pid == os.getpid()
        assert len(pauses) == 1
    else:
        assert decision.mode is None and decision.owner_pid is None
        assert len(pauses) == 2


def test_second_entrant_gets_structured_maintenance_refusal(
    isolated_control: Path,
) -> None:
    first = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation='purge',
    )
    assert first.lease is not None
    try:
        second = acquire_lifecycle_lease(
            LifecycleMode.STARTUP,
            operation='serve',
        )
        assert second.lease is None
        assert second.decision.active is True
        assert second.decision.mode is LifecycleMode.MAINTENANCE
        assert second.decision.operation == 'purge'
        assert second.decision.retryable is True
    finally:
        first.lease.release()


def test_exclusive_maintenance_refuses_a_running_daemon_and_releases_lease(
    isolated_control: Path,
) -> None:
    """Destructive maintenance needs both the external gate and daemon lock."""
    daemon_lock = Path(os.environ['DAECORE_HOME']) / 'daemon.lock'

    with acquire_exclusive(daemon_lock):
        with pytest.raises(MaintenanceBusyError, match='Daecore is running'):
            with acquire_exclusive_maintenance(operation='memory restore'):
                raise AssertionError('maintenance entered while daemon owned the store')

    assert read_lifecycle_decision().active is False


def test_exclusive_maintenance_blocks_new_startup_for_its_full_extent(
    isolated_control: Path,
) -> None:
    with acquire_exclusive_maintenance(operation='memory restore'):
        startup = acquire_lifecycle_lease(
            LifecycleMode.STARTUP,
            operation='serve',
        )
        assert startup.lease is None
        assert startup.decision.mode is LifecycleMode.MAINTENANCE
        assert startup.decision.operation == 'memory restore'

    retry = acquire_lifecycle_lease(LifecycleMode.STARTUP, operation='serve')
    assert retry.lease is not None
    retry.lease.release()


def test_exclusive_maintenance_does_not_mislabel_body_lock_errors(
    isolated_control: Path,
) -> None:
    with pytest.raises(LockHeldError, match='different subsystem'):
        with acquire_exclusive_maintenance(operation='memory restore'):
            raise LockHeldError('different subsystem lock failed')


def test_host_config_writer_lease_is_independent_from_daemon_startup(
    isolated_control: Path,
) -> None:
    writer = acquire_host_config_lease(operation='setup')
    assert writer.lease is not None
    try:
        assert writer.lease.path == host_config_lock_path()
        assert read_host_config_decision().active is True

        competing_writer = acquire_host_config_lease(operation='uninstall-project')
        assert competing_writer.lease is None
        assert competing_writer.decision.mode is LifecycleMode.HOST_CONFIG
        assert competing_writer.decision.operation == 'setup'

        startup = acquire_lifecycle_lease(
            LifecycleMode.STARTUP,
            operation='serve',
        )
        assert startup.lease is not None
        startup.lease.release()
    finally:
        writer.lease.release()

    assert read_host_config_decision().active is False


def test_stale_metadata_with_reused_pid_identity_does_not_lock_forever(
    isolated_control: Path,
) -> None:
    path = lifecycle_lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({
            'schema_version': 1,
            'state': 'active',
            'mode': 'maintenance',
            'operation': 'purge',
            'owner_pid': os.getpid(),
            'owner_start_identity': 'different-process-start',
            'acquired_at': 1.0,
            'heartbeat_at': 1.0,
            'correlation_id': 'stale',
        }),
        encoding='utf-8',
    )

    decision = read_lifecycle_decision()
    assert decision.active is False
    assert decision.reason == 'stale lifecycle metadata; OS lease is free'

    attempt = acquire_lifecycle_lease(
        LifecycleMode.STARTUP,
        operation='serve',
    )
    assert attempt.lease is not None
    attempt.lease.release()


def test_killed_owner_releases_os_lease_and_next_process_recovers(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    env = os.environ.copy()
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[2] / 'src')
    script = (
        'import sys\n'
        'from daecore.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease\n'
        'attempt = acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation="purge")\n'
        'assert attempt.lease is not None\n'
        'print("READY", flush=True)\n'
        'sys.stdin.read()\n'
    )
    proc = subprocess.Popen(
        [sys.executable, '-c', script],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == 'READY'
        assert read_lifecycle_decision().active is True
    finally:
        kill_process_tree(proc)

    recovered = acquire_lifecycle_lease(
        LifecycleMode.STARTUP,
        operation='serve',
    )
    assert recovered.lease is not None
    recovered.lease.release()


# A process that locks the lifecycle byte as the relay and older runtimes do, with msvcrt.locking, and
# never imports Daecore. It answers one line per command: hold, release or exit.
_MSVCRT_HOLDER = '''
import msvcrt, os, sys
fd = os.open(sys.argv[1], os.O_RDWR | os.O_BINARY)
byte = int(sys.argv[2])
print('open', flush=True)
for command in sys.stdin:
    command = command.strip()
    os.lseek(fd, byte, os.SEEK_SET)
    if command == 'hold':
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            print('busy', exc.errno, flush=True)
        else:
            print('held', flush=True)
    elif command == 'release':
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        print('released', flush=True)
    else:
        break
'''


@pytest.mark.skipif(os.name != 'nt', reason='the relay locks this byte with msvcrt.locking on Windows')
def test_the_lifecycle_lease_and_an_msvcrt_holder_of_its_byte_exclude_each_other(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.relay_support import protocol

    # One acquisition creates the control file the way Daecore does.
    created = acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation='setup')
    assert created.lease is not None
    created.lease.release()
    path = lifecycle_lock_path()
    holder = subprocess.Popen(
        [sys.executable, '-I', '-c', _MSVCRT_HOLDER, str(path), str(protocol.LIFECYCLE_LOCK_BYTE)],
        cwd=tmp_path, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )

    def ask(command: str) -> str:
        assert holder.stdin is not None and holder.stdout is not None
        holder.stdin.write(command + '\n')
        holder.stdin.flush()
        return holder.stdout.readline().strip()

    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == 'open'
        # The older holder excludes the lease.
        assert ask('hold') == 'held'
        assert acquire_lifecycle_lease(LifecycleMode.STARTUP, operation='serve').lease is None
        assert ask('release') == 'released'
        # The lease excludes the older holder, and its metadata stays readable without growing the file.
        attempt = acquire_lifecycle_lease(LifecycleMode.STARTUP, operation='serve')
        assert attempt.lease is not None
        try:
            assert json.loads(path.read_text(encoding='utf-8'))['state'] == 'active'
            assert path.stat().st_size < protocol.LIFECYCLE_LOCK_BYTE
            assert ask('hold') == 'busy 13'
        finally:
            attempt.lease.release()
        assert ask('hold') == 'held'
        assert ask('release') == 'released'
    finally:
        kill_process_tree(holder)


def _failing_lifecycle_lock(monkeypatch, winerror: int | None, code: int):
    """Make every lifecycle lock attempt fail with ``code``, carrying ``winerror`` when given."""
    import daecore.lifecycle_gate as gate

    def failing(*, exclusive, offset=0, blocking=False):
        def lock(_fd):
            failure = OSError(code, os.strerror(code))
            if winerror is not None:
                failure.winerror = winerror
            raise failure

        return lock, lambda _fd: None

    monkeypatch.setattr(gate, 'lock_operations', failing)


def test_a_lifecycle_lock_fault_is_reported_at_once_and_writes_no_holder(isolated_control, monkeypatch) -> None:
    import errno
    import time

    created = acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation='setup')
    assert created.lease is not None
    created.lease.release()
    before = lifecycle_lock_path().read_bytes()
    # Windows reports a denied lock with EACCES and its own code, which names no holder.
    _failing_lifecycle_lock(monkeypatch, winerror=5, code=errno.EACCES)
    started = time.monotonic()
    with pytest.raises(LifecycleLockError) as raised:
        acquire_lifecycle_lease(LifecycleMode.STARTUP, operation='serve', timeout_sec=5)
    assert time.monotonic() - started < 1
    assert (raised.value.errno, raised.value.winerror, raised.value.code) == (errno.EACCES, 5, 'lifecycle_lock_failed')
    assert raised.value.problem == 'Daecore could not acquire its lifecycle lock (EACCES).'
    assert lifecycle_lock_path().read_bytes() == before
    # A reader that cannot verify the lease still fails closed, says so and keeps the fault for a proof of
    # ownership to report.
    decision = read_lifecycle_decision()
    assert decision.active and decision.retryable and 'cannot verify' in decision.reason
    assert isinstance(decision.fault, LifecycleLockError) and decision.fault.winerror == 5


@pytest.mark.parametrize('stage', ['before-the-lease', 'after-the-heartbeat'])
def test_an_interrupted_acquisition_releases_the_lock_though_its_traceback_is_kept(isolated_control, stage) -> None:
    import daecore.lifecycle_gate as gate

    start = gate.LifecycleLease.start_heartbeat

    def interrupted_identity(_pid):
        raise KeyboardInterrupt

    def interrupted_heartbeat(lease):
        start(lease)
        raise KeyboardInterrupt

    with pytest.MonkeyPatch.context() as patches:
        if stage == 'before-the-lease':
            patches.setattr(gate, 'process_start_identity', interrupted_identity)
        else:
            patches.setattr(gate.LifecycleLease, 'start_heartbeat', interrupted_heartbeat)
        with pytest.raises(KeyboardInterrupt) as caught:
            acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation='setup')
    # Keep the whole traceback alive: garbage collection must not be what releases the lock.
    assert caught.value.__traceback__ is not None
    assert read_lifecycle_decision().active is False
    # A started heartbeat stops with its lease rather than writing to a closed handle.
    assert not any(thread.name == 'daecore-lifecycle-heartbeat' and thread.is_alive()
                   for thread in threading.enumerate())
    retaken = acquire_lifecycle_lease(LifecycleMode.STARTUP, operation='serve')
    assert retaken.lease is not None
    retaken.lease.release()


def test_a_lifecycle_file_that_cannot_be_read_never_reads_as_free(isolated_control, monkeypatch) -> None:
    import errno
    import pathlib

    created = acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation='setup')
    assert created.lease is not None
    path = lifecycle_lock_path()
    stat, exists = pathlib.Path.stat, pathlib.Path.exists

    def denied_stat(self, *args, **kwargs):
        if self == path:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(self))
        return stat(self, *args, **kwargs)

    # Python 3.14's Path.exists() reads a file it cannot stat as absent.
    monkeypatch.setattr(pathlib.Path, 'stat', denied_stat)
    monkeypatch.setattr(pathlib.Path, 'exists', lambda self, **kwargs: self != path and exists(self, **kwargs))
    try:
        decision = read_lifecycle_decision()
    finally:
        monkeypatch.undo()
        created.lease.release()
    assert decision.active and decision.retryable and 'cannot verify' in decision.reason
    # A file the control-file checks cannot read is theirs to report, not a failed lock.
    assert decision.fault is None


@pytest.mark.parametrize('lease', ['lifecycle', 'host-config'])
def test_a_lock_call_that_fails_after_contention_is_never_waited_out(isolated_control, monkeypatch, lease) -> None:
    import errno
    import time

    import daecore.lifecycle_gate as gate

    def acquire(operation, timeout_sec=0.0):
        if lease == 'lifecycle':
            return acquire_lifecycle_lease(LifecycleMode.STARTUP, operation=operation, timeout_sec=timeout_sec)
        return acquire_host_config_lease(operation=operation, timeout_sec=timeout_sec)

    acquire('setup').lease.release()
    calls = []

    def contended_then_denied(*, exclusive, offset=0, blocking=False):
        def lock(_fd):
            # Another holder at first; then Windows denies the reader's own lock call.
            calls.append(True)
            failure = OSError(errno.EACCES, os.strerror(errno.EACCES))
            failure.winerror = 33 if len(calls) == 1 else 5
            raise failure

        return lock, lambda _fd: None

    monkeypatch.setattr(gate, 'lock_operations', contended_then_denied)
    started = time.monotonic()
    with pytest.raises(LifecycleLockError):
        acquire('serve', timeout_sec=5)
    assert time.monotonic() - started < 1 and len(calls) == 2


@pytest.mark.parametrize('winerror, code', [(33, 13), (None, 11)], ids=['lock-violation', 'errno-only'])
def test_a_contended_lifecycle_lock_still_waits_and_refuses(isolated_control, monkeypatch, winerror, code) -> None:
    created = acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation='setup')
    assert created.lease is not None
    created.lease.release()
    _failing_lifecycle_lock(monkeypatch, winerror=winerror, code=code)
    assert acquire_lifecycle_lease(LifecycleMode.STARTUP, operation='serve', timeout_sec=0.2).lease is None


@pytest.mark.skipif(os.name != 'nt', reason='a handle without read or write access is a Windows case')
def test_the_lifecycle_lock_call_tells_a_denied_handle_from_a_held_byte(tmp_path: Path) -> None:
    import ctypes
    import msvcrt
    from ctypes import wintypes

    from daecore._exclusive_lock import lock_contended, lock_operations
    from daecore.relay_support import protocol

    path = tmp_path / 'probe.lock'
    path.write_bytes(b'{}')
    create = ctypes.WinDLL('kernel32', use_last_error=True).CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    # FILE_READ_ATTRIBUTES only, every share mode, OPEN_EXISTING.
    raw = create(str(path), 0x80, 0x7, None, 3, 0, None)
    assert raw not in (None, wintypes.HANDLE(-1).value)
    denied = msvcrt.open_osfhandle(raw, os.O_RDONLY)
    try:
        lock, _unlock = lock_operations(exclusive=True, offset=protocol.LIFECYCLE_LOCK_BYTE)
        with pytest.raises(OSError) as raised:
            lock(denied)
        assert raised.value.winerror == 5 and not lock_contended(raised.value)
    finally:
        os.close(denied)


@pytest.mark.parametrize('state,identity', [
    ('idle', 'current'), ('active', 'dead-owner'), ('idle', 'dead-owner'),
])
def test_contended_lock_never_attributes_stale_disable_metadata(
    isolated_control, monkeypatch, state, identity,
):
    from daecore import lifecycle_gate
    from daecore.relay_support import protocol

    monkeypatch.setattr(lifecycle_gate, '_HEARTBEAT_SECONDS', 60)
    held = acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation='disable')
    assert held.lease is not None
    try:
        path = lifecycle_lock_path()
        payload = json.loads(path.read_text(encoding='utf-8'))
        payload['state'] = state
        if identity == 'dead-owner':
            payload['owner_start_identity'] = 'an-exited-process'
        path.write_text(json.dumps(payload), encoding='utf-8')
        decision = read_lifecycle_decision()
        assert decision.active and decision.retryable
        assert decision.operation is None and decision.mode is None
        assert decision.owner_pid is None and decision.owner_start_identity is None
        assert protocol.maintenance_refusal(**decision.as_dict())['kind'] == protocol.LIFECYCLE_MAINTENANCE_KIND
    finally:
        held.lease.release()
    assert not read_lifecycle_decision().active


def test_unverified_refusal_metadata_cannot_choose_disabled_kind():
    from daecore.relay_support import protocol

    result = protocol.maintenance_refusal(
        reason='OS lease held by an unverified owner', mode='maintenance',
        operation='disable', owner_pid=123, owner_start_identity='old',
        correlation_id='old-disable', owner_verified=False,
    )
    assert result['kind'] == protocol.LIFECYCLE_MAINTENANCE_KIND
    assert result['active'] and result['retryable']
    assert result['operation'] is None and result['owner_pid'] is None


@pytest.mark.parametrize('operation', ['uninstall', 'purge'])
def test_real_startup_owner_wins_before_destructive_maintenance(
    isolated_control: Path,
    tmp_path: Path,
    operation: str,
) -> None:
    """The opposite race ordering is safe: startup settles before removal."""
    env = os.environ.copy()
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[2] / 'src')
    script = (
        'import sys\n'
        'from daecore.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease\n'
        'attempt = acquire_lifecycle_lease(LifecycleMode.STARTUP, operation="serve")\n'
        'assert attempt.lease is not None\n'
        'print("READY", flush=True)\n'
        'sys.stdin.read()\n'
    )
    proc = subprocess.Popen(
        [sys.executable, '-c', script],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == 'READY'
        contender = acquire_lifecycle_lease(
            LifecycleMode.MAINTENANCE,
            operation=operation,
        )
        assert contender.lease is None
        assert contender.decision.mode is LifecycleMode.STARTUP
        assert contender.decision.operation == 'serve'
    finally:
        kill_process_tree(proc)

    retry = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation=operation,
    )
    assert retry.lease is not None
    retry.lease.release()


def test_cmd_serve_refuses_maintenance_before_singleton_or_bind(
    isolated_control: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import daecore.cli.commands.serve as serve_command
    import daecore.daemon.serve as daemon_serve
    from daecore import exit_codes
    from daecore.daemon import automatic_recovery as automatic

    recovery_calls = []

    def recover(*, restart_daemon):
        recovery_calls.append(restart_daemon)
        return automatic.AutomaticRecoveryResult(
            automatic.AutomaticRecoveryState.LIVE_OWNER,
            operation='uninstall',
        )

    monkeypatch.setattr(
        automatic,
        "attempt_automatic_maintenance_recovery",
        recover,
    )

    maintenance = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation='uninstall',
    )
    assert maintenance.lease is not None
    monkeypatch.setattr(
        daemon_serve,
        '_check_singleton',
        lambda *_args, **_kwargs: pytest.fail(
            'maintenance refusal must precede singleton inspection',
        ),
    )
    args = Namespace(
        host='127.0.0.1',
        port=7424,
        pidfile=str(tmp_path / 'daemon.pid'),
        allow_remote=False,
    )
    try:
        rc = serve_command.cmd_serve(args)
    finally:
        maintenance.lease.release()

    assert rc == exit_codes.FAILED
    payload = json.loads(capsys.readouterr().err.strip())
    assert payload['kind'] == 'daecore.lifecycle.maintenance'
    assert payload['active'] is True
    assert payload['mode'] == 'maintenance'
    assert payload['operation'] == 'uninstall'
    assert payload['retryable'] is True
    assert recovery_calls == [False]


def test_cmd_serve_preserves_the_automatic_recovery_failure(
    isolated_control, tmp_path, monkeypatch, capsys,
):
    import daecore.cli.commands.serve as serve_command
    import daecore.daemon.serve as daemon_serve
    from daecore import exit_codes
    from daecore.daemon import automatic_recovery as automatic
    from daecore.daemon.maintenance.intent import begin_maintenance_intent
    from daecore.daemon.spawn_guard import maintenance_artifact_spawn_refusal

    reason = 'RuntimeError: pinned update result is missing'
    recovery_calls = []

    def recover(*, restart_daemon):
        recovery_calls.append(restart_daemon)
        return automatic.AutomaticRecoveryResult(
            automatic.AutomaticRecoveryState.BLOCKED,
            operation='uninstall',
            reason=reason,
        )

    monkeypatch.setattr(automatic, 'attempt_automatic_maintenance_recovery', recover)
    monkeypatch.setattr(
        daemon_serve,
        '_check_singleton',
        lambda *_a, **_kw: pytest.fail('blocked recovery reached singleton inspection'),
    )
    maintenance = acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation='uninstall')
    assert maintenance.lease is not None
    # The durable intent, not the live lease, is the barrier whose refusal carries the recovery's cause.
    begin_maintenance_intent(lease=maintenance.lease)
    try:
        decision = maintenance_artifact_spawn_refusal()
        assert decision is not None
        rc = serve_command.cmd_serve(Namespace(
            host='127.0.0.1', port=7424, pidfile=str(tmp_path / 'daemon.pid'),
            allow_remote=False,
        ))
    finally:
        maintenance.lease.release()

    assert rc == exit_codes.FAILED
    payload = json.loads(capsys.readouterr().err.strip())
    assert payload['kind'] == 'daecore.lifecycle.maintenance'
    assert payload['reason'] == f'{decision.reason}; automatic recovery failed: {reason}'
    for field in ('active', 'mode', 'operation', 'retryable', 'owner_pid',
                  'owner_start_identity', 'correlation_id'):
        assert payload[field] == decision.as_dict()[field]
    assert recovery_calls == [False]


def test_cmd_serve_returns_uninstalled_tombstone_without_singleton_or_bind(
    isolated_control: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import daecore.cli.commands.serve as serve_command
    import daecore.daemon.serve as daemon_serve
    from daecore import exit_codes
    from daecore.daemon.uninstall_transaction import (
        begin_uninstall_transaction,
        build_uninstall_intent,
        commit_uninstall_transaction,
        complete_uninstall_transaction,
    )

    intent = build_uninstall_intent(
        items=[],
        purge=False,
        system_home=tmp_path / 'home',
        home_id=None,
        manifest_version='1.0.0',
        manifest_created_at='2026-07-13T00:00:00+00:00',
        record_count=0,
        bundle_proof={
            'home': str((tmp_path / 'home').resolve(strict=False)),
            'home_id': None,
            'provider': None,
            'stores': [],
            'erasure_present': False,
            'erasure_marker_count': 0,
            'record_count': 0,
        },
    )
    transaction = begin_uninstall_transaction(intent)
    commit_uninstall_transaction(transaction)
    complete_uninstall_transaction(
        transaction.transaction_id,
        disposition='uninstalled',
    )
    monkeypatch.setattr(
        daemon_serve,
        '_check_singleton',
        lambda *_args, **_kwargs: pytest.fail(
            'uninstalled tombstone must precede singleton inspection',
        ),
    )

    rc = serve_command.cmd_serve(Namespace(
        host='127.0.0.1',
        port=7424,
        pidfile=str(tmp_path / 'daemon.pid'),
        allow_remote=False,
    ))

    assert rc == exit_codes.OK
    payload = json.loads(capsys.readouterr().err.strip())
    assert payload['kind'] == 'daecore.lifecycle.uninstall-recovery'
    assert payload['status'] == 'uninstalled'
    assert payload['spawn_allowed'] is False


def test_cmd_serve_accepts_only_the_matching_approved_install_start(
    isolated_control: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import daecore.cli.commands.serve as serve_command
    import daecore.daemon.serve as daemon_serve
    from daecore import exit_codes
    from daecore.daemon.uninstall_transaction import (
        INSTALL_TRANSACTION_ENV_VAR,
        begin_uninstall_transaction,
        build_uninstall_intent,
        commit_uninstall_transaction,
        complete_uninstall_transaction,
    )

    system_home = Path(os.environ['DAECORE_HOME'])
    system_home.mkdir(parents=True)
    intent = build_uninstall_intent(
        items=[],
        purge=True,
        system_home=system_home,
        home_id=None,
        manifest_version='1.0.0',
        manifest_created_at='2026-07-13T00:00:00+00:00',
        record_count=None,
        key_deletion={'home_id': None, 'targets': []},
    )
    transaction = begin_uninstall_transaction(intent)
    commit_uninstall_transaction(transaction)
    complete_uninstall_transaction(
        transaction.transaction_id,
        disposition='purged',
    )
    monkeypatch.setenv(INSTALL_TRANSACTION_ENV_VAR, transaction.transaction_id)
    from daecore.relay_support.environment import handoff_value
    from tests._helpers.handoffs import capture_handoffs

    capture_handoffs(monkeypatch)

    def run_authorized(*, startup_lease, host, port, pidfile, allow_remote):
        assert startup_lease is not None
        assert INSTALL_TRANSACTION_ENV_VAR not in os.environ
        assert handoff_value(INSTALL_TRANSACTION_ENV_VAR) is None
        return exit_codes.OK

    monkeypatch.setattr(
        daemon_serve,
        '_serve_with_lifecycle_lease',
        run_authorized,
    )

    rc = serve_command.cmd_serve(Namespace(
        host='127.0.0.1',
        port=7424,
        pidfile=str(system_home / 'daemon.pid'),
        allow_remote=False,
    ))

    assert rc == exit_codes.OK
    assert uninstall_journal_path().exists()
