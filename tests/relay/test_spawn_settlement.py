"""Managed imports and failed starts are contained at the spawning boundary."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.daemon import spawning
from tests._helpers.processes import assert_stopped, require_breakaway
from tests._helpers.runtime_targets import make_runtime_target
from tests.relay._settlement_trace import traced_settlement
from tests.relay._support import LOOPBACK, load_relay

relay = load_relay('daecore_relay_settlement')


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setattr(relay, '_windows_process_in_job', lambda: False)
    return home


@pytest.mark.parametrize('fallback', [False, True])
def test_managed_start_cannot_import_the_callers_package(isolated_home, tmp_path, monkeypatch, fallback):
    target = make_runtime_target(isolated_home)
    configuration = Path(sys.prefix) / 'pyvenv.cfg'
    assert configuration.is_file()
    shutil.copy2(configuration, target / 'pyvenv.cfg')
    binaries = target / ('Scripts' if os.name == 'nt' else 'bin')
    for name in (('python.exe', 'pythonw.exe') if os.name == 'nt' else ('python',)):
        shutil.copy2(sys.executable, binaries / name)
    (target.parent / 'current').write_text(str(target if not fallback else target.parent / 'missing'))
    output = tmp_path / 'import.json'
    probe = "import json, os, sys\nfrom pathlib import Path\nPath(os.environ['IMPORT_RESULT']).write_text(json.dumps({'source': __file__, 'isolated': sys.flags.isolated, 'prefix': sys.prefix}))\n"
    installed = relay.installed_package_root(target)
    assert installed is not None
    (installed / 'cli.py').write_text(probe)
    caller_dir = tmp_path / 'caller'
    package = caller_dir / 'daecore'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('')
    (package / 'cli.py').write_text(probe)
    monkeypatch.chdir(caller_dir)
    monkeypatch.setenv('IMPORT_RESULT', str(output))
    monkeypatch.setenv('PYTHONPATH', str(caller_dir))
    attempts = []
    try:
        selected = relay.select_runtime(isolated_home)
        prefix = relay._daecore_serve_commands(selected)[0]
        accepted, attempt = relay.spawn_daemon_process(
            [*prefix, 'serve'], env=relay._relay_spawn_env(prefix), boot_log=None,
        )
        assert accepted
        attempts.append(attempt)
        attempt.process.wait(timeout=10)
        observed = json.loads(output.read_text())
        assert Path(observed['source']).parent == installed
        assert observed['isolated'] == 1
        assert Path(observed['prefix']) == target
    finally:
        for attempt in attempts:
            if attempt.process.poll() is None:
                attempt.process.kill()
            attempt.process.wait(timeout=5)
            attempt.close()


def test_timed_out_child_is_dead_before_the_next_election(isolated_home, monkeypatch):
    require_breakaway()
    children = []
    actual_spawn = relay.spawn_daemon_process
    command = [getattr(sys, '_base_executable', sys.executable), '-I', '-c', 'import time; time.sleep(60)']

    def spawn(*_args, **_kwargs):
        assert all(child.poll() is not None for child in children), 'a second live child was started'
        accepted, attempt = actual_spawn(command, env=dict(os.environ), boot_log=None)
        assert accepted
        children.append(attempt.process)
        return attempt

    monkeypatch.setattr(relay, 'tcp_alive', lambda *_a: False)
    monkeypatch.setattr(relay, '_spawn_turn', lambda *_a, **_k: 'lead')
    monkeypatch.setattr(relay, '_daecore_serve_commands', lambda *_a: [command])
    monkeypatch.setattr(relay, '_wait_local_daemon_identity', lambda *_a, **_k: False)
    monkeypatch.setattr(relay, 'spawn_daemon_process', lambda *_a, **_k: (True, spawn()))
    try:
        for _ in range(2):
            with relay.daemon_spawn_election(isolated_home) as elected:
                assert elected
                assert not relay._spawn_elected_daemon('127.0.0.1', 12345, deadline=time.monotonic() + 1)
        assert all(child.poll() is not None for child in children)
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)


@pytest.mark.parametrize('probe_finishes_at', [.5, 1.0, 1.5])
def test_fallback_dispatch_rechecks_deadline_after_admission(
    isolated_home, monkeypatch, probe_finishes_at,
):
    now = [0.0]
    probes = []
    dispatched = []

    def probe(*_args):
        probes.append(True)
        if len(probes) == 2:
            now[0] = probe_finishes_at
        return False

    def spawn(command, **_kwargs):
        dispatched.append(command[0])
        return False, None

    for name in (
        '_native_uninstall_spawn_refusal', '_native_maintenance_artifact_refusal',
        '_native_lifecycle_spawn_refusal',
    ):
        monkeypatch.setattr(relay, name, lambda: None)
    monkeypatch.setattr(relay, 'native_lifecycle_state', lambda: 'enabled')
    monkeypatch.setattr(relay, '_update_in_progress', lambda: False)
    monkeypatch.setattr(relay, '_local_daemon_identity', probe)
    monkeypatch.setattr(relay.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(relay, '_daecore_serve_commands', lambda _selection: [['first'], ['fallback']])
    monkeypatch.setattr(relay, 'spawn_daemon_process', spawn)
    monkeypatch.setattr(relay, '_open_daemon_boot_log', lambda _cmd: None)

    assert not relay._spawn_elected_daemon('127.0.0.1', 12345, deadline=1.0)
    assert dispatched == (['first', 'fallback'] if probe_finishes_at < 1.0 else ['first'])


def _sleeping_attempt():
    command = [getattr(sys, '_base_executable', sys.executable), '-I', '-c', 'import time; time.sleep(60)']
    accepted, attempt = relay.spawn_daemon_process(command, env=dict(os.environ), boot_log=None)
    assert accepted
    return attempt


def _cleanup(attempt):
    if attempt.process is not None and attempt.process.poll() is None:
        attempt.process.kill()
    if attempt.process is not None:
        attempt.process.wait(timeout=5)
    attempt.close()


_LISTENER = (
    "import socket, sys, time\n"
    "s = socket.socket()\n"
    "s.bind(('127.0.0.1', 0))\n"
    "s.listen()\n"
    "with open(sys.argv[1] + '.tmp', 'w') as f:\n"
    "    f.write(str(s.getsockname()[1]))\n"
    "import os; os.replace(sys.argv[1] + '.tmp', sys.argv[1])\n"
    "time.sleep(60)\n"
)


def _listening_attempt(tmp_path, *, abandoned):
    """A start a minute of whose time is left, whose child holds a port and never publishes an identity."""
    port_file = tmp_path / 'port'
    command = [getattr(sys, '_base_executable', sys.executable), '-I', '-c', _LISTENER, str(port_file)]
    accepted, attempt = relay.spawn_daemon_process(command, env=dict(os.environ), boot_log=None, ready_within_sec=60.0)
    assert accepted
    deadline = time.monotonic() + 15
    while not port_file.exists():
        assert time.monotonic() < deadline and attempt.process.poll() is None, 'the listener never bound'
        time.sleep(.05)
    port = int(port_file.read_text())
    pending = {**json.loads(attempt.pending_path.read_text()), 'port': port}
    if abandoned:
        # The spawner is gone: its recorded start token no longer names a live process.
        pending['owner'] = {**pending['owner'], 'start': f"gone-{pending['owner']['start']}"}
    attempt.pending_path.write_text(json.dumps(pending))
    return attempt, port


def test_relay_replaces_an_abandoned_start_holding_the_port_once_its_time_is_over(isolated_home, tmp_path, monkeypatch):
    require_breakaway()
    attempt, port = _listening_attempt(tmp_path, abandoned=True)
    child = attempt.process
    started = []

    def start(*_args, **_kwargs):
        assert_stopped(child)
        started.append(relay.tcp_alive(LOOPBACK, port))
        return True, object()

    for name in (
        '_native_uninstall_spawn_refusal', '_native_maintenance_artifact_refusal',
        '_native_lifecycle_spawn_refusal', 'native_home_refusal',
    ):
        monkeypatch.setattr(relay, name, lambda *_a, **_k: None)
    monkeypatch.setattr(relay, 'native_lifecycle_state', lambda: 'enabled')
    monkeypatch.setattr(relay, '_update_in_progress', lambda: False)
    monkeypatch.setattr(relay, '_local_daemon_identity', lambda *_a, **_k: bool(started))
    monkeypatch.setattr(relay, '_daecore_serve_commands', lambda _selection: [['daecore']])
    monkeypatch.setattr(relay, '_open_daemon_boot_log', lambda _cmd: None)
    monkeypatch.setattr(relay, 'spawn_daemon_process', start)
    monkeypatch.setattr(relay, '_wait_local_daemon_identity', lambda *_a, **_k: True)
    try:
        assert relay.tcp_alive(LOOPBACK, port)
        assert relay.maybe_spawn_daemon(LOOPBACK, port, timeout=.5) is False
        assert started == [] and child.poll() is None
        pending = json.loads(attempt.pending_path.read_text())
        attempt.pending_path.write_text(json.dumps({**pending, 'written_at': pending['written_at'] - 60}))
        assert relay.maybe_spawn_daemon(LOOPBACK, port, timeout=10.0) is True
        # Settlement stopped the abandoned process and freed its port before the new start.
        assert started == [False]
        assert not attempt.pending_path.exists()
    finally:
        _cleanup(attempt)


def test_relay_retires_a_joined_start_that_became_ready_between_two_looks(isolated_home, tmp_path, monkeypatch):
    """Its starter is gone, so a record left here would later let a start stop the running service."""
    require_breakaway()
    attempt, port = _listening_attempt(tmp_path, abandoned=True)

    def ready(*_args):
        # The election has just found the start unfinished.
        assert attempt.pending_path.exists()
        (isolated_home / 'daemon.pid').write_text(json.dumps({
            'schema': relay.PIDFILE_SCHEMA, 'pid': attempt.pid,
            'process_start_token': relay.process_start_token(attempt.pid),
        }))
        return True

    monkeypatch.setattr(relay, '_peer_is_ready', ready)
    monkeypatch.setattr(relay, 'spawn_daemon_process', lambda *_a, **_k: pytest.fail('a second start began'))
    try:
        assert relay.maybe_spawn_daemon(LOOPBACK, port, timeout=10.0) is True
        assert attempt.process.poll() is None
        assert not attempt.pending_path.exists() and not attempt.state_path.exists()
    finally:
        _cleanup(attempt)


def test_relay_uses_a_ready_service_although_it_cannot_retire_the_record(isolated_home, tmp_path, monkeypatch):
    require_breakaway()
    attempt, port = _listening_attempt(tmp_path, abandoned=True)

    def busy(_fd):
        raise OSError('the lock file is busy')

    def ready(*_args):
        monkeypatch.setattr(relay, 'take_spawn_lock', busy)
        return True

    monkeypatch.setattr(relay, '_peer_is_ready', ready)
    try:
        assert relay.maybe_spawn_daemon(LOOPBACK, port, timeout=10.0) is True
        assert attempt.process.poll() is None
    finally:
        _cleanup(attempt)


@pytest.mark.parametrize('abandoned', [True, False])
def test_package_settlement_frees_only_an_abandoned_starts_port(isolated_home, tmp_path, abandoned):
    require_breakaway()
    with socket.socket() as unrecorded:
        unrecorded.bind((LOOPBACK, 0))
        unrecorded.listen()
        # No start recorded this listener: nothing may stop it.
        assert not spawning.settle_abandoned_start(LOOPBACK, unrecorded.getsockname()[1])
    attempt, port = _listening_attempt(tmp_path, abandoned=abandoned)
    try:
        # A live spawner's start is still in progress and is never stopped. Restart and disable
        # free the port at once when the spawner is gone, although the start has time left.
        assert spawning.settle_abandoned_start(LOOPBACK, port) is abandoned
        if abandoned:
            assert_stopped(attempt.process)
        else:
            assert attempt.process.poll() is None
        assert relay.tcp_alive(LOOPBACK, port) is not abandoned
    finally:
        _cleanup(attempt)


@pytest.mark.parametrize('owned', [True, False])
@pytest.mark.parametrize('readiness', ['child', 'peer', 'none'])
def test_posix_cleanup_without_start_tokens_preserves_readiness(
    isolated_home, monkeypatch, owned, readiness,
):
    require_breakaway()
    attempt = _sleeping_attempt()
    child = attempt.process
    state = json.loads(attempt.state_path.read_text())
    state['children'][0]['start'] = None
    attempt.state_path.write_text(json.dumps(state))
    if not owned:
        attempt.process = None
    monkeypatch.setattr(relay, 'process_start_token', lambda _pid: None)
    if readiness != 'none':
        (isolated_home / 'daemon.pid').write_text(json.dumps({
            'schema': relay.PIDFILE_SCHEMA,
            'pid': child.pid if readiness == 'child' else child.pid + 1,
        }))
    stop = relay._stop_spawn_process

    def posix_stop(*args, **kwargs):
        # macOS has no /proc start token or pidfd. Keep the real owned Popen
        # handle while exercising POSIX stopping, without changing host locks.
        with monkeypatch.context() as posix:
            posix.setattr(relay, 'os', SimpleNamespace(name='posix'))
            return stop(*args, **kwargs)

    monkeypatch.setattr(relay, '_stop_spawn_process', posix_stop)
    try:
        assert relay._spawn_record_status(state['children'][0]) == 'unknown'
        keep = readiness == 'child'
        assert attempt.finish() is (not keep and owned)
        assert (child.poll() is None) is (keep or not owned)
        assert attempt.pending_path.exists() is (keep or not owned)
    finally:
        attempt.process = child
        _cleanup(attempt)


def test_unsettled_child_blocks_both_elections_until_identity_is_settled(isolated_home, monkeypatch):
    require_breakaway()
    attempt = _sleeping_attempt()
    stop = relay._stop_spawn_process
    try:
        monkeypatch.setattr(relay, '_stop_spawn_process', lambda *_a, **_k: False)
        assert not attempt.finish()
        old = time.time() - 2 * 86400
        for path in (attempt.path, attempt.state_path, attempt.pending_path):
            os.utime(path, (old, old))
        other = relay.DaemonSpawnAttempt({})
        other.close()
        assert attempt.state_path.exists() and attempt.path.exists()
        with relay.daemon_spawn_election(isolated_home) as elected:
            assert not elected
        assert attempt.process.poll() is None
        state = json.loads(attempt.state_path.read_text())
        unobservable = json.loads(attempt.state_path.read_text())
        for child in unobservable['children']:
            child['start'] = None
        attempt.state_path.write_text(json.dumps(unobservable))
        with spawning.spawn_lock(.2) as elected:
            assert not elected
        attempt.state_path.write_text(json.dumps(state))
        monkeypatch.setattr(relay, '_stop_spawn_process', stop)
        with spawning.spawn_lock(.2) as elected:
            assert elected
            assert_stopped(attempt.process)
        assert not attempt.pending_path.exists()
    finally:
        _cleanup(attempt)


@pytest.mark.parametrize('observed', ['another-start', None])
def test_pid_reuse_or_unverifiable_identity_never_authorizes_a_signal(monkeypatch, observed, tmp_path):
    monkeypatch.setattr(relay, 'process_start_token', lambda _pid: observed)
    monkeypatch.setattr(relay, 'pinned_windows_process', lambda *_a: pytest.fail('unverified PID was signalled'))
    assert relay._stop_spawn_process({'pid': 123456, 'start': 'original-start'}, home=tmp_path) is (observed is not None)


@pytest.mark.skipif(os.name == 'nt', reason='the kill signal this macOS branch sends does not exist on Windows')
@pytest.mark.parametrize(('reread', 'signalled', 'stopped'), [
    ('recorded-start', True, True), ('another-start', False, True), (None, False, False),
], ids=['same process', 'number reused', 'unobservable'])
def test_macos_stops_a_child_it_does_not_own_only_while_its_start_still_matches(
        monkeypatch, tmp_path, reread, signalled, stopped):
    """Nothing pins a process on macOS, so its start is read again right before the signal."""
    import signal

    # The stop reads the start, walks the process tree, and reads it again before it signals.
    reads, sent = iter(['recorded-start', reread]), []
    monkeypatch.setattr(relay, 'process_start_token', lambda _pid: next(reads, ''))
    monkeypatch.setattr(relay, '_spawn_children_protection', lambda *_a, **_k: False)
    monkeypatch.setattr(relay, 'os', SimpleNamespace(name='posix', kill=lambda pid, signum: sent.append((pid, signum))))
    monkeypatch.setattr(relay, 'sys', SimpleNamespace(platform='darwin'))
    assert relay._stop_spawn_process({'pid': 123456, 'start': 'recorded-start'}, home=tmp_path) is stopped
    assert sent == ([(123456, signal.SIGKILL)] if signalled else [])


@pytest.mark.skipif(os.name != 'nt', reason='Windows process access rights')
def test_access_denied_is_not_evidence_that_a_child_exited(monkeypatch, tmp_path):
    def denied(_pid, **_kwargs):
        raise PermissionError('query denied')

    monkeypatch.setattr(relay, 'pinned_windows_process', denied)
    monkeypatch.setattr(relay, 'pid_is_alive', lambda _pid: False)
    assert relay.process_start_token(123456) is None
    assert not relay._stop_spawn_process({'pid': 123456, 'start': 'recorded-start'}, home=tmp_path)


def test_unverifiable_owner_blocks_before_the_recovery_bound(isolated_home, monkeypatch):
    require_breakaway()
    attempt = _sleeping_attempt()
    identity = relay.process_start_token
    try:
        state = json.loads(attempt.state_path.read_text())
        state['owner']['start'] = None
        attempt.state_path.write_text(json.dumps(state))
        pending = json.loads(attempt.pending_path.read_text())
        pending['owner']['start'] = None
        attempt.pending_path.write_text(json.dumps(pending))
        monkeypatch.setattr(relay, 'process_start_token', lambda _pid: 'an-observed-process')
        assert not relay.settle_pending_spawn(isolated_home)
        assert attempt.pending_path.exists() and attempt.process.poll() is None
    finally:
        monkeypatch.setattr(relay, 'process_start_token', identity)
        _cleanup(attempt)


@pytest.mark.skipif(os.name != 'nt', reason='Windows process termination')
def test_a_process_already_exiting_when_settlement_reaches_it_counts_as_stopped(isolated_home, monkeypatch):
    require_breakaway()
    attempt = _sleeping_attempt()
    handle_for = relay.pinned_windows_process

    class Exiting:
        """Windows refuses to terminate a process that is already exiting."""

        def __init__(self, kernel):
            self.kernel = kernel

        def __getattr__(self, name):
            return getattr(self.kernel, name)

        def TerminateProcess(self, handle, code):  # noqa: N802 - the Windows API name
            self.kernel.TerminateProcess(handle, code)
            return 0

    @contextlib.contextmanager
    def exiting(pid, **kwargs):
        with handle_for(pid, **kwargs) as (kernel, handle, start):
            yield Exiting(kernel), handle, start

    monkeypatch.setattr(relay, 'pinned_windows_process', exiting)
    try:
        settled, account = traced_settlement(relay, attempt, attempt.finish)
        assert settled, account
        assert attempt.process.poll() is not None and not attempt.pending_path.exists()
    finally:
        monkeypatch.setattr(relay, 'pinned_windows_process', handle_for)
        _cleanup(attempt)


@pytest.mark.skipif(os.name != 'nt', reason='Windows redirector child identity')
def test_unverifiable_descendant_keeps_the_attempt_reserved(isolated_home, monkeypatch):
    require_breakaway()
    accepted, attempt = relay.spawn_daemon_process(
        [sys.executable, '-I', '-c', 'import time; time.sleep(60)'],
        env=dict(os.environ), boot_log=None,
    )
    assert accepted
    identity = relay.process_start_token
    try:
        deadline = time.monotonic() + 5
        descendants = []
        root = {'pid': attempt.pid, 'start': identity(attempt.pid)}
        while not descendants and time.monotonic() < deadline:
            descendants = relay._spawn_descendants(root)
            time.sleep(.01)
        assert descendants
        child_pid = descendants[0]['pid']
        monkeypatch.setattr(relay, 'process_start_token', lambda pid: None if pid == child_pid else identity(pid))
        assert not attempt.finish()
        assert attempt.pending_path.exists() and attempt.process.poll() is None
    finally:
        monkeypatch.setattr(relay, 'process_start_token', identity)
        settled, account = traced_settlement(relay, attempt, attempt.finish)
        assert settled, account
        _cleanup(attempt)


@pytest.mark.skipif(os.name != 'nt', reason='Windows reuses the number of a dead parent')
def test_an_older_process_that_names_the_same_parent_number_is_no_child_of_a_start():
    """Windows hides its own processes, and some name a parent that died at boot. A start can get that number."""
    import psutil

    parents = {process.info['ppid'] for process in psutil.process_iter(['ppid'])} - set(psutil.pids())
    # Nothing that runs now can be younger than a start in a minute. Windows counts from the year 1601.
    began = str(int((time.time() + 60 + 11_644_473_600) * 10_000_000))
    for number in parents:
        assert relay._spawn_descendants({'pid': number, 'start': began}, stopped_root=True) == []


@pytest.mark.skipif(os.name != 'nt', reason='Windows process access rights')
def test_a_hidden_child_of_a_start_is_named_and_never_counts_as_stopped(monkeypatch, tmp_path):
    def refuse(_pid, **_kwargs):
        raise PermissionError(13, 'Access is denied', None, 5)

    parent = {'pid': os.getpid(), 'start': relay.process_start_token(os.getpid())}
    with subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE) as child:
        record = {'pid': child.pid, 'start': relay.process_start_token(child.pid)}
        monkeypatch.setattr(relay, 'pinned_windows_process', refuse)
        assert record in relay._spawn_descendants(parent)
        assert not relay._stop_spawn_process(record, home=tmp_path)
        assert child.poll() is None


@pytest.mark.skipif(os.name != 'nt', reason='Windows hides its System process')
def test_a_start_is_settled_at_once_although_windows_hides_who_has_its_starters_number(isolated_home):
    require_breakaway()
    attempt = _sleeping_attempt()
    system = {'pid': 4, 'start': '1'}
    try:
        attempt.pending_path.write_text(json.dumps({**json.loads(attempt.pending_path.read_text()), 'owner': system}))
        assert relay.settle_pending_spawn(isolated_home)
        assert_stopped(attempt.process)
        assert not attempt.pending_path.exists()
    finally:
        _cleanup(attempt)


def test_broker_dispatched_after_timeout_cannot_create_a_child(isolated_home, monkeypatch):
    requests = []

    def broker(cmd, *, env, cwd, boot_log_path):
        requests.append(relay._write_spawn_request(cmd, env=env, cwd=cwd, boot_log_path=boot_log_path))
        return True, None

    monkeypatch.setattr(relay, '_windows_process_in_job', lambda: True)
    if os.name != 'nt':
        pytest.skip('broker routing is Windows-only')
    monkeypatch.setattr(relay, '_spawn_via_windows_broker', broker)
    accepted, attempt = relay.spawn_daemon_process(
        [sys.executable, '-I', '-c', 'raise AssertionError("cancelled child")'],
        env=dict(os.environ), boot_log=None,
    )
    assert accepted
    try:
        assert attempt.finish()
        monkeypatch.setattr(subprocess, 'Popen', lambda *_a, **_k: pytest.fail('cancelled broker created a child'))
        assert relay._run_daemon_spawn_broker(requests[0]) == 1
        assert relay.settle_pending_spawn(isolated_home)
    finally:
        attempt.close()


@pytest.mark.skipif(os.name != 'nt', reason='the spawn broker runs only on Windows')
def test_broker_paused_in_dispatch_keeps_election_blocked(isolated_home, monkeypatch):
    entered, resume = threading.Event(), threading.Event()
    popen = subprocess.Popen
    children = []
    env = dict(os.environ)
    attempt = relay.DaemonSpawnAttempt(env)
    attempt.reserve()

    def paused_popen(*args, **kwargs):
        entered.set()
        assert resume.wait(8)
        process = popen(*args, **kwargs)
        children.append(process)
        return process

    monkeypatch.setattr(subprocess, 'Popen', paused_popen)
    command = [getattr(sys, '_base_executable', sys.executable), '-I', '-c', 'import time; time.sleep(60)']
    request = relay._write_spawn_request(command, env=env, cwd=None, boot_log_path=None)
    results = []
    broker = threading.Thread(target=lambda: results.append(relay._run_daemon_spawn_broker(request)))
    broker.start()
    try:
        assert entered.wait(3)
        assert not attempt.finish()
        with relay.daemon_spawn_election(isolated_home) as elected:
            assert not elected, 'uncertain dispatch lost its reservation'
        resume.set()
        broker.join(5)
        assert not broker.is_alive() and results == [0]
        with spawning.spawn_lock(.2) as elected:
            assert elected
            assert_stopped(children[0])
    finally:
        resume.set()
        broker.join(5)
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)
        attempt.close()


@pytest.mark.skipif(os.name != 'nt', reason='Windows redirector launch race')
@pytest.mark.parametrize('publishes', [False, True])
def test_child_created_after_the_first_tree_snapshot_is_still_stopped(isolated_home, tmp_path, monkeypatch, publishes):
    require_breakaway()
    import psutil

    launch = tmp_path / 'launch'
    receipt = tmp_path / 'child.json'
    attempted = tmp_path / 'publication-attempted'
    pidfile = isolated_home / 'daemon.pid'
    child_code = 'import time; time.sleep(60)'
    if publishes:
        child_code = (
            'import msvcrt, os, sys, time\nfrom pathlib import Path\n'
            f'sys.path.insert(0, {str(Path(__file__).resolve().parents[2] / "src")!r})\n'
            'from daecore.daemon.pidfile import write_pidfile\n'
            'native_lock = msvcrt.locking\n'
            'def locking(*args):\n'
            '    try: return native_lock(*args)\n'
            '    except OSError:\n'
            f'        Path({str(attempted)!r}).write_text("blocked")\n'
            '        raise\n'
            'msvcrt.locking = locking\n'
            f'write_pidfile(Path({str(pidfile)!r}), {{"schema": 2, "pid": os.getpid(), "started_at": time.time()}})\n'
            f'Path({str(attempted)!r}).write_text("published")\n'
            'time.sleep(60)\n'
        )
    code = (
        'import subprocess, sys, time\nfrom pathlib import Path\n'
        f'while not Path({str(launch)!r}).exists(): time.sleep(.01)\n'
        f'child = subprocess.Popen([sys.executable, "-I", "-c", {child_code!r}], '
        'creationflags=subprocess.CREATE_NO_WINDOW)\n'
        f'Path({str(receipt)!r}).write_text(str(child.pid))\n'
        'child.wait()\n'
    )
    accepted, attempt = relay.spawn_daemon_process(
        [getattr(sys, '_base_executable', sys.executable), '-I', '-c', code],
        env=dict(os.environ), boot_log=None,
    )
    assert accepted
    snapshot = relay._spawn_descendants
    observed = []
    inherited = []

    def let_redirector_launch(record, *, stopped_root=False):
        found = snapshot(record, stopped_root=stopped_root)
        if not stopped_root and record['pid'] == attempt.pid and not observed:
            inherited.extend(psutil.Process(child['pid']) for child in found)
            launch.touch()
            deadline = time.monotonic() + 5
            # write_text creates the file before it fills it, so wait for the content.
            while not (receipt.exists() and receipt.read_text()) and time.monotonic() < deadline:
                time.sleep(.01)
            observed.append(psutil.Process(int(receipt.read_text())))
            if publishes:
                while time.monotonic() < deadline:
                    if attempted.exists() and attempted.read_text() in {'blocked', 'published'}:
                        break
                    time.sleep(.01)
                assert attempted.exists()
                # The child has either published or actually met the OS lock;
                # neither outcome depends on a scheduler delay in this process.
                assert attempted.read_text() in {'blocked', 'published'}
        return found

    monkeypatch.setattr(relay, '_spawn_descendants', let_redirector_launch)
    try:
        settled, account = traced_settlement(relay, attempt, attempt.finish)
        assert settled, account
        _, alive = psutil.wait_procs(observed, timeout=5)
        assert observed and not alive
        if publishes:
            assert not pidfile.exists(), 'settlement killed a descendant after it published'
    finally:
        for child in [*observed, *inherited]:
            if child.is_running():
                child.kill()
                child.wait(timeout=5)
        _cleanup(attempt)
