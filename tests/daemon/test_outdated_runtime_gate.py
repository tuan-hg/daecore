"""Serve-time runtime identity gate — outdated installs hand off, never bind."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests._helpers.runtime_targets import make_runtime_target, site_packages


def _make_target(tmp_path: Path, name: str) -> Path:
    target = make_runtime_target(tmp_path, name)
    (tmp_path / 'runtime/current').write_text(str(target), encoding='utf-8')
    return target


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))


def test_source_checkout_is_exempt(monkeypatch, tmp_path):
    from daecore.daemon import spawn_guard

    _make_target(tmp_path, 'daecore-x')
    source_file = tmp_path / 'src' / 'daecore' / '__init__.py'
    source_file.parent.mkdir(parents=True)
    source_file.write_text('', encoding='utf-8')
    assert spawn_guard.outdated_runtime_spawn_divergence(str(source_file)) is None


def test_no_managed_runtime_is_exempt(monkeypatch, tmp_path):
    from daecore.daemon import spawn_guard

    pkg = tmp_path / 'venv' / 'Lib' / 'site-packages' / 'daecore' / '__init__.py'
    pkg.parent.mkdir(parents=True, exist_ok=True)
    pkg.write_text('', encoding='utf-8')
    assert spawn_guard.outdated_runtime_spawn_divergence(str(pkg)) is None


def test_running_inside_current_target_is_current(monkeypatch, tmp_path):
    from daecore.daemon import identity, spawn_guard

    target = _make_target(tmp_path, 'daecore-current')
    # Fingerprinting must not even be consulted for the fast path.
    monkeypatch.setattr(
        identity, 'runtime_fingerprint_for_install',
        lambda _root: (_ for _ in ()).throw(AssertionError('not reached')),
    )
    pkg = site_packages(target) / 'daecore' / '__init__.py'
    pkg.parent.mkdir(parents=True, exist_ok=True)
    pkg.write_text('', encoding='utf-8')
    assert spawn_guard.outdated_runtime_spawn_divergence(str(pkg)) is None


def _foreign_install(tmp_path: Path) -> Path:
    pkg = tmp_path / 'old-venv' / 'Lib' / 'site-packages' / 'daecore' / '__init__.py'
    pkg.parent.mkdir(parents=True, exist_ok=True)
    pkg.write_text('', encoding='utf-8')
    return pkg


def test_foreign_install_with_matching_wheel_is_exempt(monkeypatch, tmp_path):
    from daecore.daemon import identity, spawn_guard

    _make_target(tmp_path, 'daecore-current')
    monkeypatch.setattr(
        identity, 'runtime_fingerprint_for_install', lambda _root: 'same-fp',
    )
    monkeypatch.setattr(identity, 'runtime_fingerprint', lambda: 'same-fp')
    pkg = _foreign_install(tmp_path)
    assert spawn_guard.outdated_runtime_spawn_divergence(str(pkg)) is None


def test_foreign_install_with_diverged_wheel_is_flagged(monkeypatch, tmp_path):
    from daecore.daemon import identity, spawn_guard

    target = _make_target(tmp_path, 'daecore-current')
    monkeypatch.setattr(
        identity, 'runtime_fingerprint_for_install', lambda _root: 'promoted-fp',
    )
    monkeypatch.setattr(identity, 'runtime_fingerprint', lambda: 'ancient-fp')
    pkg = _foreign_install(tmp_path)
    divergence = spawn_guard.outdated_runtime_spawn_divergence(str(pkg))
    assert divergence is not None
    assert divergence.running_fingerprint == 'ancient-fp'
    assert divergence.current_fingerprint == 'promoted-fp'
    assert divergence.current_target == target.resolve()


def test_unreadable_target_metadata_fails_open(monkeypatch, tmp_path):
    from daecore.daemon import identity, spawn_guard

    _make_target(tmp_path, 'daecore-current')
    monkeypatch.setattr(
        identity, 'runtime_fingerprint_for_install', lambda _root: None,
    )
    pkg = _foreign_install(tmp_path)
    assert spawn_guard.outdated_runtime_spawn_divergence(str(pkg)) is None


def test_retired_escape_hatch_cannot_disable_the_gate(monkeypatch, tmp_path):
    from daecore.daemon import identity, spawn_guard

    monkeypatch.setenv('DAECORE_SERVE_IGNORE_RUNTIME_MISMATCH', '1')
    _make_target(tmp_path, 'daecore-current')
    monkeypatch.setattr(
        identity, 'runtime_fingerprint_for_install', lambda _root: 'promoted-fp',
    )
    monkeypatch.setattr(identity, 'runtime_fingerprint', lambda: 'ancient-fp')
    pkg = _foreign_install(tmp_path)
    assert spawn_guard.outdated_runtime_spawn_divergence(str(pkg)) is not None


class _RunningProc:
    def poll(self):
        return None


def _handoff_scaffold(monkeypatch, tmp_path):
    """A promoted target with an interpreter, a captured Popen, and a stubbed
    bind confirmation. Returns ``(divergence, calls, confirmed)``."""
    import subprocess

    from daecore.daemon import spawn_guard

    target = _make_target(tmp_path, 'daecore-current')
    scripts = target / ('Scripts' if os.name == 'nt' else 'bin')
    exe = scripts / ('python.exe' if os.name == 'nt' else 'python')
    exe.write_text('', encoding='utf-8')

    calls: list[tuple[list[str], dict]] = []

    def _fake_popen(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return _RunningProc()

    monkeypatch.setattr(subprocess, 'Popen', _fake_popen)
    confirmed: list[tuple[str, int]] = []
    monkeypatch.setattr(
        spawn_guard, '_wait_for_successor_bind',
        lambda proc, host, port: confirmed.append((host, port)) or True,
    )
    divergence = spawn_guard.OutdatedRuntimeDivergence(
        current_target=target,
        running_fingerprint='ancient-fp',
        current_fingerprint='promoted-fp',
    )
    return divergence, calls, confirmed, exe


@pytest.mark.parametrize('source', ['current', 'receipt', 'scan'])
def test_hand_off_spawns_selected_runtime_with_loop_marker(monkeypatch, tmp_path, source):
    from daecore.daemon import spawn_guard

    divergence, calls, confirmed, exe = _handoff_scaffold(monkeypatch, tmp_path)
    monkeypatch.delenv('DAECORE_SERVE_IGNORE_RUNTIME_MISMATCH', raising=False)
    if source != 'current':
        (tmp_path / 'runtime/current').write_text('', encoding='utf-8')
    if source == 'receipt':
        (tmp_path / 'update-state.json').write_text(json.dumps({'runtime_target': str(divergence.current_target)}))
    assert spawn_guard.hand_off_serve_to_current(
        divergence, host='127.0.0.1', port=7424,
    ) is True
    (cmd, kwargs), = calls
    assert cmd[0] == str(exe)
    assert cmd[1:5] == ['-I', '-m', 'daecore.cli', 'serve']
    assert '--port' in cmd and '7424' in cmd
    assert kwargs['env']['DAECORE_SERVE_HANDOFF'] == '1'
    assert kwargs['env'].get('DAECORE_SERVE_IGNORE_RUNTIME_MISMATCH') is None
    if os.name == 'nt':
        assert kwargs['creationflags'] & subprocess.CREATE_BREAKAWAY_FROM_JOB
    # Success is claimed only through the bind confirmation.
    assert confirmed == [('127.0.0.1', 7424)]
    # No flags the operator didn't ask for.
    assert '--idle-timeout-sec' not in cmd
    assert '--pidfile' not in cmd
    assert '--allow-remote' not in cmd


def test_hand_off_forwards_the_operator_serve_contract(monkeypatch, tmp_path):
    from daecore.daemon import spawn_guard

    divergence, calls, _confirmed, _exe = _handoff_scaffold(monkeypatch, tmp_path)
    assert spawn_guard.hand_off_serve_to_current(
        divergence,
        host='127.0.0.1',
        port=7424,
        pidfile=str(tmp_path / 'custom.pid'),
        allow_remote=True,
    ) is True
    (cmd, _kwargs), = calls
    # A launcher probing a custom pidfile must find the successor there.
    assert cmd[cmd.index('--pidfile') + 1] == str(tmp_path / 'custom.pid')
    # Explicit remote-bind consent crosses the hop, or the successor's
    # safety gate refuses the very bind this process was asked to serve.
    assert '--allow-remote' in cmd
    # Lifetime policy never crosses the hop: the successor reads
    # `[daemon] keep_running` from the installation authority itself.
    assert '--idle-timeout-sec' not in cmd


def test_hand_off_without_interpreter_reports_failure(tmp_path):
    from daecore.daemon import spawn_guard

    target = _make_target(tmp_path, 'daecore-empty')
    (target / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')).unlink()
    divergence = spawn_guard.OutdatedRuntimeDivergence(
        current_target=target,
        running_fingerprint='ancient-fp',
        current_fingerprint='promoted-fp',
    )
    assert spawn_guard.hand_off_serve_to_current(
        divergence, host='127.0.0.1', port=7424,
    ) is False


@pytest.mark.parametrize('change', ['selection-moved', 'partial', 'evidence-removed'])
def test_handoff_revalidates_selection_before_dispatch(monkeypatch, tmp_path, change):
    from daecore.daemon import spawn_guard

    divergence, calls, confirmed, exe = _handoff_scaffold(monkeypatch, tmp_path)
    if change == 'selection-moved':
        _make_target(tmp_path, 'daecore-successor')
    elif change == 'partial':
        exe.unlink()
    else:
        (tmp_path / 'runtime/current').unlink()
    assert spawn_guard.hand_off_serve_to_current(divergence, host='127.0.0.1', port=12345) is False
    assert not calls and not confirmed


def test_successor_bind_confirmed_by_the_port_answering():
    import socket

    from daecore.daemon import spawn_guard

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.bind(('127.0.0.1', 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        assert spawn_guard._wait_for_successor_bind(
            _RunningProc(), '127.0.0.1', port,
        ) is True
    finally:
        listener.close()


def test_dead_successor_with_a_dead_port_reports_failure():
    import socket

    from daecore.daemon import spawn_guard

    class _DeadProc:
        def poll(self):
            return 1

    # An ephemeral port with no listener: bind to reserve, close to free.
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    finally:
        probe.close()
    # A dead successor short-circuits the 30s bind window — the handoff must
    # not claim `handed_off: true` with nothing listening.
    assert spawn_guard._wait_for_successor_bind(
        _DeadProc(), '127.0.0.1', port,
    ) is False


def test_manual_custom_pidfile_handoff_has_no_launcher_cancellation_owner(monkeypatch, tmp_path):
    from daecore.daemon import spawn_guard
    from daecore.relay_support import spawn_tracking, startup_files
    from daecore.subprocesses import no_window_kwargs

    # Own a harmless real child so an accidental settlement cannot pass merely
    # because a mock lacks a PID or termination method.
    child = subprocess.Popen(
        [sys.executable, '-c', 'import time; time.sleep(60)'], **no_window_kwargs(),
    )
    try:
        divergence, _calls, _confirmed, _exe = _handoff_scaffold(monkeypatch, tmp_path)
        calls = []

        def successor(command, **kwargs):
            calls.append((command, kwargs))
            return child

        monkeypatch.setattr(subprocess, 'Popen', successor)
        monkeypatch.delenv(spawn_tracking.SPAWN_OUTCOME_ENV, raising=False)
        assert spawn_guard.hand_off_serve_to_current(
            divergence, host='127.0.0.1', port=7424, pidfile=str(tmp_path / 'custom.pid'),
        )
        (command, kwargs), = calls
        assert command[command.index('--pidfile') + 1] == str(tmp_path / 'custom.pid')
        assert child.poll() is None, 'successful manual successor was terminated'
        channel = Path(kwargs['env'][spawn_tracking.SPAWN_OUTCOME_ENV])
        assert not channel.exists()
        assert not channel.with_name(channel.name.replace('outcome-', 'start-')).exists()
        assert not (startup_files.lifecycle_control_dir(tmp_path) / 'spawn-pending.json').exists()
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=10)


@pytest.mark.ci
@pytest.mark.parametrize('phase', ['create', 'wait'])
@pytest.mark.parametrize('error', [OSError, KeyboardInterrupt, RuntimeError])
def test_manual_attempt_closes_on_spawn_or_wait_failure(monkeypatch, tmp_path, phase, error):
    from daecore.daemon import spawn_guard
    from daecore.relay_support import spawn_tracking, startup_files

    divergence, _calls, _confirmed, _exe = _handoff_scaffold(monkeypatch, tmp_path)
    channels = []
    failure = error('interrupted handoff')

    def create(_command, **kwargs):
        channels.append(Path(kwargs['env'][spawn_tracking.SPAWN_OUTCOME_ENV]))
        if phase == 'create':
            raise failure
        return _RunningProc()

    def wait(*_args):
        raise failure

    monkeypatch.setattr(spawn_tracking, 'tracked_daemon_popen', create)
    monkeypatch.setattr(spawn_guard, '_wait_for_successor_bind', wait)
    if phase == 'create' and error is OSError:
        assert not spawn_guard.hand_off_serve_to_current(divergence, host='127.0.0.1', port=7424)
    else:
        with pytest.raises(error) as caught:
            spawn_guard.hand_off_serve_to_current(divergence, host='127.0.0.1', port=7424)
        assert caught.value is failure
    channel, = channels
    assert not channel.exists()
    assert not channel.with_name(channel.name.replace('outcome-', 'start-')).exists()
    assert not (startup_files.lifecycle_control_dir(tmp_path) / 'spawn-pending.json').exists()
