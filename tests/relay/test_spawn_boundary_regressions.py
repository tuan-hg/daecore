"""Settlement protects daemon ownership across parent loss and damaged state."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from tests._helpers.processes import require_breakaway
from tests._helpers.runtime_targets import make_runtime_target
from tests.relay._support import load_relay


@pytest.fixture
def attempt(tmp_path, monkeypatch):
    require_breakaway()
    relay = load_relay('relay_spawn_boundary')
    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setattr(relay, '_windows_process_in_job', lambda: False)
    accepted, attempt = relay.spawn_daemon_process(
        [getattr(sys, '_base_executable', sys.executable), '-I', '-c', 'import time; time.sleep(60)'],
        env=dict(os.environ), cwd=None, boot_log=None,
    )
    assert accepted
    try:
        yield relay, home, attempt
    finally:
        if attempt.process.poll() is None:
            attempt.process.kill()
        attempt.process.wait(timeout=5)
        attempt.close()


@pytest.mark.parametrize('fault', ['denied', 'malformed'])
def test_unreadable_pidfile_never_authorizes_stopping_a_child(attempt, monkeypatch, fault):
    relay, home, monitor = attempt
    pidfile = home / 'daemon.pid'
    pidfile.write_text('{incomplete', encoding='utf-8')
    read = Path.read_text

    def denied(path, *args, **kwargs):
        if path == pidfile:
            raise PermissionError('pidfile publication is busy')
        return read(path, *args, **kwargs)

    if fault == 'denied':
        monkeypatch.setattr(Path, 'read_text', denied)
    assert not monitor.finish()
    assert monitor.process.poll() is None
    assert monitor.pending_path.exists()


@pytest.mark.parametrize('expired', [False, True])
def test_dead_requester_cannot_stop_its_published_daemon(attempt, monkeypatch, expired):
    relay, home, monitor = attempt
    (home / 'daemon.pid').write_text(json.dumps({
        'schema': relay.PIDFILE_SCHEMA, 'pid': monitor.pid,
        'process_start_token': relay.process_start_token(monitor.pid),
    }))
    pending = json.loads(monitor.pending_path.read_text())
    pending['owner']['start'] = 'an-exited-requester'
    pending['written_at'] -= relay.SPAWN_RECOVERY_WAIT_SEC + 1 if expired else 100
    monitor.pending_path.write_text(json.dumps(pending))
    if expired:
        state = json.loads(monitor.state_path.read_text())
        state['schema'] = -1  # The expiry path must protect readable child identities too.
        monitor.state_path.write_text(json.dumps(state))
    with relay.daemon_spawn_election(home) as elected:
        assert elected
        assert monitor.process.poll() is None
    assert not monitor.pending_path.exists()


def test_damaged_envelope_still_checks_the_fixed_dispatch_lock(tmp_path, monkeypatch):
    relay = load_relay('relay_damaged_dispatch')
    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    env = dict(os.environ)
    monitor = relay.DaemonSpawnAttempt(env)
    monitor.reserve()
    entered, resume = threading.Event(), threading.Event()
    popen = subprocess.Popen
    children, results = [], []

    def paused(*args, **kwargs):
        entered.set()
        assert resume.wait(8)
        process = popen(*args, **kwargs)
        children.append(process)
        return process

    monkeypatch.setattr(subprocess, 'Popen', paused)
    request = relay._write_spawn_request(
        [getattr(sys, '_base_executable', sys.executable), '-I', '-c', 'import time; time.sleep(60)'],
        env=env, cwd=None, boot_log_path=None,
    )
    broker = threading.Thread(target=lambda: results.append(relay._run_daemon_spawn_broker(request)))
    broker.start()
    try:
        assert entered.wait(3)
        monitor.pending_path.write_text('{damaged')
        old = relay.time.time() - relay.SPAWN_RECOVERY_WAIT_SEC - 1
        os.utime(monitor.pending_path, (old, old))
        with relay.daemon_spawn_election(home) as elected:
            assert not elected
        assert monitor.pending_path.exists()
    finally:
        resume.set()
        broker.join(5)
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)


@pytest.mark.parametrize('source', ['explicit', 'path'])
def test_public_launcher_prefixes_are_absolute_before_broker_dispatch(tmp_path, monkeypatch, source):
    relay = load_relay('relay_absolute_launch')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    binary = tmp_path / 'bin' / ('daecore.exe' if os.name == 'nt' else 'daecore')
    binary.parent.mkdir()
    binary.write_text('')
    binary.chmod(0o755)
    relative = os.path.relpath(binary, tmp_path)
    monkeypatch.setenv('DAECORE_CLI', relative if source == 'explicit' else '')
    monkeypatch.setenv('PATH', str(binary.parent) if source == 'path' else '')
    [command] = relay._daecore_serve_commands()
    assert len(command) == 1 and Path(command[0]) == binary


@pytest.mark.parametrize('fault', ['missing-config', 'missing-home', 'missing-base'])
def test_runtime_selection_requires_a_startable_interpreter(tmp_path, fault):
    import _daecore_entry as entry

    relay = load_relay('relay_interpreter_validity')
    target = make_runtime_target(tmp_path)
    if fault == 'missing-config':
        (target / 'pyvenv.cfg').unlink()
    else:
        (target / 'pyvenv.cfg').write_text('home =\n' if fault == 'missing-home' else f'home = {tmp_path / "missing"}\n')
    for selector in (entry, relay):
        assert selector.runtime_target_problem(target, target.parent) is not None


@pytest.mark.skipif(os.name != 'nt', reason='Windows redirector contract')
def test_managed_relay_uses_the_console_redirector_with_no_window_flags(tmp_path, monkeypatch):
    relay = load_relay('relay_console_redirector')
    target = make_runtime_target(tmp_path)
    (target.parent / 'current').write_text(str(target))
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    command = relay._daecore_serve_commands()[0]
    assert Path(command[0]).name == 'python.exe'
    monkeypatch.setattr(relay, '_windows_process_in_job', lambda: False)
    captured = []
    monkeypatch.setattr(subprocess, 'Popen', lambda cmd, **kwargs: captured.append((cmd, kwargs)) or object())
    accepted, monitor = relay.spawn_daemon_process([*command, 'serve'], env=dict(os.environ), cwd=None, boot_log=None)
    assert accepted
    assert captured[0][1]['creationflags'] & subprocess.CREATE_NO_WINDOW
    monitor.close()
