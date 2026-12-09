"""Attempt results distinguish peer convergence from terminal startup failure."""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests._helpers.handoffs import capture_handoffs, register_current_receiver
from tests.relay._support import installed_home, load_relay


@pytest.fixture
def relay():
    return load_relay()


@pytest.fixture(autouse=True)
def _installed_home():
    """Every start here happens where Daecore is installed; a relay refuses a folder that is not there."""
    installed_home()


@pytest.mark.parametrize('outcome,disposition', [
    ('peer-startup', 'wait'), ('lifecycle-busy', 'wait'), ('handed-off', 'wait'),
    ('disabled', 'stop'), ('uninstalled', 'stop'), ('maintenance', 'stop'), ('failed', 'stop'),
])
@pytest.mark.parametrize('exit_status', [0, 1])
def test_typed_outcome_controls_wait_regardless_of_exit_code(
    relay, monkeypatch, outcome, disposition, exit_status,
):
    env = {}
    attempt = relay.DaemonSpawnAttempt(env)
    register_current_receiver(relay, monkeypatch, env)
    monkeypatch.setenv(relay.SPAWN_OUTCOME_ENV, env[relay.SPAWN_OUTCOME_ENV])
    capture_handoffs(monkeypatch, relay)
    attempt.process = SimpleNamespace(poll=lambda: exit_status)
    try:
        relay.publish_spawn_outcome(outcome)
        assert attempt.outcome() == outcome
        assert relay.spawn_wait_disposition(attempt) == disposition
        assert not list(attempt.path.parent.glob('*.tmp'))
    finally:
        attempt.close()
    assert not attempt.path.exists()


@pytest.mark.parametrize('payload', [None, 'invalid', {'schema': 2}, {
    'schema': 1, 'attempt': 'another-attempt', 'outcome': 'peer-startup',
}])
def test_unclassified_exit_never_invents_a_peer(relay, payload):
    attempt = relay.DaemonSpawnAttempt({})
    attempt.process = SimpleNamespace(poll=lambda: 0)
    try:
        if payload is None:
            attempt.path.unlink()
        else:
            attempt.path.write_text(json.dumps(payload), encoding='utf-8')
        assert relay.spawn_wait_disposition(attempt) == 'unknown'
    finally:
        attempt.close()


def test_accepted_unobservable_child_remains_uncertain(relay):
    attempt = relay.DaemonSpawnAttempt({})
    try:
        assert relay.spawn_wait_disposition(attempt) == 'wait'
    finally:
        attempt.close()


@pytest.mark.skipif(os.name != 'nt', reason='Windows path length regression')
def test_result_publication_fits_the_reservations_windows_path_budget(relay, monkeypatch, tmp_path):
    # The reservation fits below MAX_PATH; appending a second UUID does not.
    suffix = '/relay/.daemon-outcome-' + '0' * 32 + '.json'
    home = tmp_path / ('h' * (250 - len(str(tmp_path)) - 1 - len(suffix)))
    monkeypatch.setenv('DAECORE_HOME', str(home))
    env = {}
    attempt = relay.DaemonSpawnAttempt(env)
    register_current_receiver(relay, monkeypatch, env)
    monkeypatch.setenv(relay.SPAWN_OUTCOME_ENV, env[relay.SPAWN_OUTCOME_ENV])
    capture_handoffs(monkeypatch, relay)
    try:
        assert len(str(attempt.path)) == 250
        relay.publish_spawn_outcome('disabled')
        assert attempt.outcome() == 'disabled'
    finally:
        attempt.close()


def test_exit_observation_rereads_the_childs_final_publication(relay):
    published = False

    def poll():
        nonlocal published
        published = True
        return 0

    process = SimpleNamespace(poll=poll, outcome=lambda: 'peer-startup' if published else None)
    assert relay.spawn_wait_disposition(process) == 'wait'


def test_deadline_final_probe_cannot_override_a_typed_refusal(relay, monkeypatch):
    monkeypatch.setattr(relay, '_local_daemon_identity', lambda *_a: True)
    process = SimpleNamespace(poll=lambda: 0, outcome=lambda: 'disabled')
    assert not relay._wait_local_daemon_identity('127.0.0.1', 1234, 0, process=process)


def test_late_child_does_not_recreate_a_closed_result(relay, monkeypatch):
    env = {}
    attempt = relay.DaemonSpawnAttempt(env)
    register_current_receiver(relay, monkeypatch, env)
    monkeypatch.setenv(relay.SPAWN_OUTCOME_ENV, env[relay.SPAWN_OUTCOME_ENV])
    capture_handoffs(monkeypatch, relay)
    attempt.close()
    relay.publish_spawn_outcome('peer-startup')
    assert not attempt.path.exists()
    assert not list(attempt.path.parent.glob('*.tmp'))


@pytest.mark.parametrize('stored', [[], {}])
def test_failure_report_leaves_a_malformed_reservation_alone(relay, monkeypatch, stored):
    env = {}
    attempt = relay.DaemonSpawnAttempt(env)
    register_current_receiver(relay, monkeypatch, env)
    monkeypatch.setenv(relay.SPAWN_OUTCOME_ENV, env[relay.SPAWN_OUTCOME_ENV])
    capture_handoffs(monkeypatch, relay)
    try:
        reservation = json.loads(attempt.path.read_text(encoding='utf-8'))
        attempt.path.write_text(json.dumps({**reservation, 'outcome': stored}), encoding='utf-8')
        # The serve entry reports from a finally block; raising there would
        # replace the command's own result.
        relay.publish_spawn_outcome('failed', only_if_pending=True)
        assert json.loads(attempt.path.read_text(encoding='utf-8'))['outcome'] == stored
    finally:
        attempt.close()


def test_close_waits_for_publication_then_removes_its_result(relay, monkeypatch):
    env = {}
    attempt = relay.DaemonSpawnAttempt(env)
    register_current_receiver(relay, monkeypatch, env)
    monkeypatch.setenv(relay.SPAWN_OUTCOME_ENV, env[relay.SPAWN_OUTCOME_ENV])
    capture_handoffs(monkeypatch, relay)
    replacing, resume, closed = (threading.Event() for _ in range(3))
    replace = os.replace

    def paused_replace(source, target):
        replacing.set()
        assert resume.wait(3)
        replace(source, target)

    def close():
        attempt.close()
        closed.set()

    monkeypatch.setattr(os, 'replace', paused_replace)
    publisher = threading.Thread(target=relay.publish_spawn_outcome, args=('disabled',))
    closer = threading.Thread(target=close)
    publisher.start()
    try:
        assert replacing.wait(3)
        closer.start()
        assert not closed.wait(0.1), 'cleanup raced the in-progress atomic publication'
    finally:
        resume.set()
        publisher.join(3)
        if closer.ident is not None:
            closer.join(3)
        attempt.close()
    assert not publisher.is_alive() and not closer.is_alive()
    assert closed.is_set()
    assert not attempt.path.exists()
    assert not list(attempt.path.parent.glob('*.tmp'))


def test_publication_waits_for_an_open_result_reader(relay, monkeypatch):
    env = {}
    attempt = relay.DaemonSpawnAttempt(env)
    register_current_receiver(relay, monkeypatch, env)
    monkeypatch.setenv(relay.SPAWN_OUTCOME_ENV, env[relay.SPAWN_OUTCOME_ENV])
    capture_handoffs(monkeypatch, relay)
    reading, resume, published = (threading.Event() for _ in range(3))
    read_text = Path.read_text

    def paused_read(path, *args, **kwargs):
        if path == attempt.path and threading.current_thread() is reader:
            with path.open('r', **kwargs) as stream:
                reading.set()
                assert resume.wait(3)
                return stream.read()
        return read_text(path, *args, **kwargs)

    def publish():
        relay.publish_spawn_outcome('disabled')
        published.set()

    monkeypatch.setattr(Path, 'read_text', paused_read)
    reader = threading.Thread(target=attempt.outcome)
    publisher = threading.Thread(target=publish)
    reader.start()
    try:
        assert reading.wait(3)
        publisher.start()
        assert not published.wait(0.1), 'publication raced an open reader'
    finally:
        resume.set()
        reader.join(3)
        if publisher.ident is not None:
            publisher.join(3)
    try:
        assert not reader.is_alive() and not publisher.is_alive()
        assert published.is_set()
        assert attempt.outcome() == 'disabled'
    finally:
        attempt.close()


def test_new_attempt_sweeps_old_reservations_and_interrupted_writes(relay):
    orphan = relay.DaemonSpawnAttempt({})
    fresh = relay.DaemonSpawnAttempt({})
    temporary = orphan.path.with_name(f'.daemon-outcome-{uuid.uuid4().hex}.tmp')
    temporary.write_text('partial result', encoding='utf-8')
    unrelated = orphan.path.with_name('.daemon-outcome-keep.json')
    unrelated.write_text('unrelated', encoding='utf-8')
    old = time.time() - 2 * 86400
    for path in (orphan.path, temporary, unrelated):
        os.utime(path, (old, old))
    attempt = relay.DaemonSpawnAttempt({})
    try:
        assert not orphan.path.exists()
        assert not temporary.exists()
        assert fresh.path.exists()
        assert unrelated.read_text(encoding='utf-8') == 'unrelated'
        assert attempt.path.exists()
    finally:
        orphan.close()
        fresh.close()
        attempt.close()


def test_stale_reservation_sweep_is_bounded(relay):
    first = relay.DaemonSpawnAttempt({})
    old = time.time() - 2 * 86400
    paths = []
    for _ in range(140):
        path = first.path.with_name(f'.daemon-outcome-{uuid.uuid4().hex}.json')
        path.write_text('{}', encoding='utf-8')
        os.utime(path, (old, old))
        paths.append(path)
    attempt = relay.DaemonSpawnAttempt({})
    try:
        remaining = sum(path.exists() for path in paths)
        assert 12 <= remaining < len(paths)
    finally:
        first.close()
        attempt.close()


def test_unrelated_and_fresh_entries_cannot_starve_stale_cleanup(relay, monkeypatch):
    first = relay.DaemonSpawnAttempt({})
    directory = first.path.parent
    for index in range(128):
        (directory / f'unrelated-{index}').touch()
    fresh = directory / f'.daemon-outcome-{"0" * 32}.json'
    fresh.write_text('{}', encoding='utf-8')
    orphan = directory / f'.daemon-outcome-{"f" * 32}.json'
    orphan.write_text('{}', encoding='utf-8')
    old = time.time() - 2 * 86400
    os.utime(orphan, (old, old))
    scandir = os.scandir

    class OrderedEntries:
        def __init__(self, path):
            with scandir(path) as entries:
                self.entries = sorted(entries, key=lambda item: item.name == orphan.name)

        def __enter__(self):
            return iter(self.entries)

        def __exit__(self, *_exc):
            return False

    # Directory order is not portable. Keep the orphan behind the persistent
    # entries so repeated bounded scans must actually make forward progress.
    monkeypatch.setattr(os, 'scandir', OrderedEntries)
    attempt = relay.DaemonSpawnAttempt({})
    try:
        assert not orphan.exists()
        assert fresh.exists()
        assert len(list(directory.glob('unrelated-*'))) == 128
    finally:
        first.close()
        attempt.close()


@pytest.mark.parametrize('outcome', ['peer-startup', 'lifecycle-busy', 'handed-off'])
def test_exited_peer_waits_until_matching_identity_appears(relay, monkeypatch, outcome):
    identities = iter([False, False, True])
    monkeypatch.setattr(relay, '_local_daemon_identity', lambda *_a: next(identities))
    monkeypatch.setattr(relay.time, 'sleep', lambda _s: None)
    process = SimpleNamespace(poll=lambda: 0, outcome=lambda: outcome)
    assert relay._wait_local_daemon_identity('127.0.0.1', 1234, 1, process=process)


@pytest.mark.parametrize('outcome', ['disabled', 'uninstalled', 'maintenance', 'failed'])
def test_terminal_outcome_never_tries_another_launcher(relay, monkeypatch, outcome):
    monkeypatch.setattr(relay, '_spawn_turn', lambda *_a, **_k: 'lead')
    monkeypatch.setattr(relay, '_daecore_serve_commands', lambda _selection: [['first'], ['second']])
    monkeypatch.setattr(relay, '_open_daemon_boot_log', lambda _cmd: None)
    monkeypatch.setattr(relay, '_local_daemon_identity', lambda *_a: False)
    commands = []
    process = SimpleNamespace(poll=lambda: 0, outcome=lambda: outcome)

    def spawn(cmd, **kwargs):
        commands.append(cmd)
        return True, process

    monkeypatch.setattr(relay, 'spawn_daemon_process', spawn)
    assert not relay.maybe_spawn_daemon('127.0.0.1', 1234, 1)
    assert [cmd[0] for cmd in commands] == ['first']


def test_only_definite_creation_failure_permits_launcher_fallback(relay, monkeypatch):
    monkeypatch.setattr(relay, '_spawn_turn', lambda *_a, **_k: 'lead')
    monkeypatch.setattr(relay, '_daecore_serve_commands', lambda _selection: [['first'], ['second']])
    monkeypatch.setattr(relay, '_open_daemon_boot_log', lambda _cmd: None)
    monkeypatch.setattr(relay, '_wait_local_daemon_identity', lambda *_a, **_k: True)
    commands = []

    def spawn(cmd, **kwargs):
        commands.append(cmd)
        return (False, None) if cmd[0] == 'first' else (True, None)

    monkeypatch.setattr(relay, 'spawn_daemon_process', spawn)
    assert relay.maybe_spawn_daemon('127.0.0.1', 1234, 1)
    assert [cmd[0] for cmd in commands] == ['first', 'second']


def test_managed_child_does_not_inherit_import_overrides(relay, monkeypatch):
    monkeypatch.setenv('PYTHONPATH', 'an-importing-checkout')
    monkeypatch.setenv('__PYVENV_LAUNCHER__', 'another-runtime')
    monkeypatch.setattr(relay, '_spawn_turn', lambda *_a, **_k: 'lead')
    monkeypatch.setattr(relay, '_daecore_serve_commands', lambda _selection: [['selected-python', '-I', '-m', 'daecore.cli']])
    monkeypatch.setattr(relay, '_windows_process_in_job', lambda: False)
    monkeypatch.setattr(relay, '_wait_local_daemon_identity', lambda *_a, **_k: True)
    observed = []

    def popen(cmd, **kwargs):
        observed.append(kwargs['env'])
        return SimpleNamespace(poll=lambda: None)

    monkeypatch.setattr(subprocess, 'Popen', popen)
    assert relay.maybe_spawn_daemon('127.0.0.1', 1234, 1)
    assert len(observed) == 1
    assert 'PYTHONPATH' not in observed[0]
    assert '__PYVENV_LAUNCHER__' not in observed[0]


@pytest.mark.parametrize('source', ['current', 'receipt', 'scan'])
def test_spawn_keeps_the_selected_runtime_when_current_changes(relay, monkeypatch, source):
    from tests._helpers.runtime_targets import make_runtime_target

    home = relay.daecore_home()
    target = make_runtime_target(home, 'daecore-selected')
    successor = make_runtime_target(home, 'daecore-successor')
    os.utime(successor, (10, 10))
    pointer = home / 'runtime/current'
    pointer.write_text(str(target) if source == 'current' else '', encoding='utf-8')
    if source == 'receipt':
        (home / 'update-state.json').write_text(json.dumps({'runtime_target': str(target)}))
    monkeypatch.setattr(relay, '_spawn_turn', lambda *_a, **_k: 'lead')
    monkeypatch.setattr(relay, '_windows_process_in_job', lambda: False)
    monkeypatch.setattr(relay, '_wait_local_daemon_identity', lambda *_a, **_k: True)
    choose = relay._daecore_serve_commands

    def choose_then_flip(selection):
        commands = choose(selection)
        pointer.write_text(str(successor), encoding='utf-8')
        return commands

    monkeypatch.setattr(relay, '_daecore_serve_commands', choose_then_flip)
    observed = []

    def popen(command, **kwargs):
        observed.append((command, kwargs['env']))
        return SimpleNamespace(poll=lambda: None)

    monkeypatch.setattr(subprocess, 'Popen', popen)
    assert relay.maybe_spawn_daemon('127.0.0.1', 12345, 1)
    (command, _env), = observed
    assert Path(command[0]).parent.parent == target


@pytest.mark.parametrize('state', ['missing-pointer', 'empty-pointer', 'unreadable-pointer'])
def test_existing_managed_installation_never_falls_back_to_seed(relay, monkeypatch, state):
    runtime = relay.daecore_home() / 'runtime'
    (runtime / 'daecore-installed').mkdir(parents=True)
    pointer = runtime / 'current'
    if state == 'missing-pointer':
        (runtime.parent / 'update-state.json').write_text(
            json.dumps({'runtime_target': str(runtime / 'daecore-installed')}),
            encoding='utf-8',
        )
    if state != 'missing-pointer':
        pointer.write_text('', encoding='utf-8')
    if state == 'unreadable-pointer':
        monkeypatch.setattr(relay, 'read_runtime_pointer', lambda _path: None)
    monkeypatch.setattr(relay, 'find_executable', lambda _name: pytest.fail('broken managed state fell back to PATH'))
    with pytest.raises(relay.DaemonRuntimeError, match='repair'):
        relay._daecore_serve_commands()


def test_seed_launcher_is_preserved_and_started_without_a_window(relay, monkeypatch, tmp_path):
    cli = tmp_path / 'daecore.exe'
    cli.touch()
    cli.with_name('pythonw.exe').touch()
    monkeypatch.setenv('DAECORE_CLI', str(cli))
    monkeypatch.setattr(relay, 'find_executable', lambda _name: str(cli))
    monkeypatch.setattr(relay, '_windows_process_in_job', lambda: False)
    monkeypatch.setattr(relay, '_spawn_turn', lambda *_a, **_k: 'lead')
    captured = []

    def popen(cmd, **kwargs):
        captured.append((cmd, kwargs))
        return SimpleNamespace(poll=lambda: None)

    monkeypatch.setattr(subprocess, 'Popen', popen)
    monkeypatch.setattr(relay, '_wait_local_daemon_identity', lambda *_a, **_k: True)
    assert relay.maybe_spawn_daemon('127.0.0.1', 1234, 1)
    assert len(captured) == 1
    cmd, kwargs = captured[0]
    assert cmd[:2] == [str(cli), 'serve']
    if os.name == 'nt':
        assert kwargs['creationflags'] & subprocess.CREATE_NO_WINDOW
        assert kwargs['creationflags'] & subprocess.CREATE_NEW_PROCESS_GROUP


def _spawn_requests(relay):
    return sorted((relay.daecore_home() / 'relay').glob('.daemon-spawn-*.json'))


@pytest.mark.parametrize('stop', ['timeout', 'exit code 1'])
def test_a_stopped_start_request_no_broker_claimed_is_taken_back(relay, monkeypatch, tmp_path, stop):
    monkeypatch.setattr(relay, 'find_executable', lambda name, **_k: str(tmp_path / 'powershell.exe') if name == 'powershell.exe' else str(tmp_path / name))
    sent = []

    def stopped(args, **_kwargs):
        sent.extend(_spawn_requests(relay))
        if stop == 'timeout':
            raise subprocess.TimeoutExpired(args, 10)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(subprocess, 'run', stopped)
    with pytest.raises(relay.SpawnRequestWithdrawn, match='taken back and nothing was started') as raised:
        relay._spawn_via_windows_broker(['daemon', 'serve'], env={}, cwd=None, boot_log_path=None)
    assert ('within 10 seconds' if stop == 'timeout' else 'exit code 1') in str(raised.value)
    assert len(sent) == 1 and _spawn_requests(relay) == []
    # A broker that Windows creates after all finds nothing to claim, so it starts nothing.
    monkeypatch.setattr(subprocess, 'Popen', lambda *_a, **_k: pytest.fail('a withdrawn request started a process'))
    assert relay._run_daemon_spawn_broker(sent[0]) == 2


def test_a_stopped_start_request_a_broker_claimed_first_is_not_started_twice(relay, monkeypatch, tmp_path):
    monkeypatch.setattr(relay, 'find_executable', lambda name, **_k: str(tmp_path / 'powershell.exe') if name == 'powershell.exe' else str(tmp_path / name))

    def claimed_then_timeout(args, **_kwargs):
        [request] = _spawn_requests(relay)
        os.replace(request, relay._claimed_spawn_request_path(request))
        raise subprocess.TimeoutExpired(args, 10)

    monkeypatch.setattr(subprocess, 'run', claimed_then_timeout)
    accepted, process = relay._spawn_via_windows_broker(
        ['daemon', 'serve'], env={}, cwd=None, boot_log_path=None,
    )
    # The broker is starting the service where this process cannot watch it: wait, never start another.
    assert accepted and process is None


def test_a_relay_notes_a_withdrawn_start_and_tries_its_next_command(relay, monkeypatch, capsys):
    monkeypatch.setattr(relay, '_spawn_turn', lambda *_a, **_k: 'lead')
    monkeypatch.setattr(relay, 'select_runtime', lambda _home: None)
    monkeypatch.setattr(relay, '_daecore_serve_commands',
                        lambda _selection: [[relay.sys.executable, 'first'], [relay.sys.executable, 'second']])
    monkeypatch.setattr(relay, '_local_daemon_identity', lambda *_a: False)
    tried = []

    def spawn(cmd, *, boot_log=None, **_kwargs):
        tried.append(cmd[1])
        if boot_log is not None:
            boot_log.close()
        if cmd[1] == 'first':
            raise relay.SpawnRequestWithdrawn('Windows did not answer, so the request was taken back')
        return False, None

    monkeypatch.setattr(relay, 'spawn_daemon_process', spawn)
    assert relay._spawn_elected_daemon('127.0.0.1', 1234, deadline=time.monotonic() + 60) is False
    assert tried == ['first', 'second']
    assert 'daecore relay: Windows did not answer, so the request was taken back' in capsys.readouterr().err
