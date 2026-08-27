"""Serve-time runtime identity gate — outdated installs hand off, never bind."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path


def _make_target(tmp_path: Path, name: str) -> Path:
    target = tmp_path / 'runtime' / name
    target.mkdir(parents=True)
    return target


def test_source_checkout_is_exempt(monkeypatch, tmp_path):
    from daecore.daemon import runtime, spawn_guard

    monkeypatch.setattr(
        runtime, 'current_target', lambda: _make_target(tmp_path, 'daecore-x'),
    )
    source_file = tmp_path / 'src' / 'daecore' / '__init__.py'
    source_file.parent.mkdir(parents=True)
    source_file.write_text('', encoding='utf-8')
    assert spawn_guard.outdated_runtime_spawn_divergence(str(source_file)) is None


def test_no_managed_runtime_is_exempt(monkeypatch, tmp_path):
    from daecore.daemon import runtime, spawn_guard

    monkeypatch.setattr(runtime, 'current_target', lambda: None)
    pkg = tmp_path / 'venv' / 'Lib' / 'site-packages' / 'daecore' / '__init__.py'
    pkg.parent.mkdir(parents=True)
    pkg.write_text('', encoding='utf-8')
    assert spawn_guard.outdated_runtime_spawn_divergence(str(pkg)) is None


def test_running_inside_current_target_is_current(monkeypatch, tmp_path):
    from daecore.daemon import identity, runtime, spawn_guard

    target = _make_target(tmp_path, 'daecore-current')
    monkeypatch.setattr(runtime, 'current_target', lambda: target)
    # Fingerprinting must not even be consulted for the fast path.
    monkeypatch.setattr(
        identity, 'runtime_fingerprint_for_install',
        lambda _root: (_ for _ in ()).throw(AssertionError('not reached')),
    )
    pkg = target / 'Lib' / 'site-packages' / 'daecore' / '__init__.py'
    pkg.parent.mkdir(parents=True)
    pkg.write_text('', encoding='utf-8')
    assert spawn_guard.outdated_runtime_spawn_divergence(str(pkg)) is None


def _foreign_install(tmp_path: Path) -> Path:
    pkg = tmp_path / 'old-venv' / 'Lib' / 'site-packages' / 'daecore' / '__init__.py'
    pkg.parent.mkdir(parents=True)
    pkg.write_text('', encoding='utf-8')
    return pkg


def test_foreign_install_with_matching_wheel_is_exempt(monkeypatch, tmp_path):
    from daecore.daemon import identity, runtime, spawn_guard

    target = _make_target(tmp_path, 'daecore-current')
    monkeypatch.setattr(runtime, 'current_target', lambda: target)
    monkeypatch.setattr(
        identity, 'runtime_fingerprint_for_install', lambda _root: 'same-fp',
    )
    monkeypatch.setattr(identity, 'runtime_fingerprint', lambda: 'same-fp')
    pkg = _foreign_install(tmp_path)
    assert spawn_guard.outdated_runtime_spawn_divergence(str(pkg)) is None


def test_foreign_install_with_diverged_wheel_is_flagged(monkeypatch, tmp_path):
    from daecore.daemon import identity, runtime, spawn_guard

    target = _make_target(tmp_path, 'daecore-current')
    monkeypatch.setattr(runtime, 'current_target', lambda: target)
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
    from daecore.daemon import identity, runtime, spawn_guard

    target = _make_target(tmp_path, 'daecore-current')
    monkeypatch.setattr(runtime, 'current_target', lambda: target)
    monkeypatch.setattr(
        identity, 'runtime_fingerprint_for_install', lambda _root: None,
    )
    pkg = _foreign_install(tmp_path)
    assert spawn_guard.outdated_runtime_spawn_divergence(str(pkg)) is None


def test_escape_hatch_disables_the_gate(monkeypatch, tmp_path):
    from daecore.daemon import identity, runtime, spawn_guard

    monkeypatch.setenv('DAECORE_SERVE_IGNORE_RUNTIME_MISMATCH', '1')
    target = _make_target(tmp_path, 'daecore-current')
    monkeypatch.setattr(runtime, 'current_target', lambda: target)
    monkeypatch.setattr(
        identity, 'runtime_fingerprint_for_install', lambda _root: 'promoted-fp',
    )
    monkeypatch.setattr(identity, 'runtime_fingerprint', lambda: 'ancient-fp')
    pkg = _foreign_install(tmp_path)
    assert spawn_guard.outdated_runtime_spawn_divergence(str(pkg)) is None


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
    scripts.mkdir()
    exe = scripts / ('pythonw.exe' if os.name == 'nt' else 'python')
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


def test_hand_off_spawns_current_runtime_with_loop_marker(monkeypatch, tmp_path):
    from daecore.daemon import spawn_guard

    divergence, calls, confirmed, exe = _handoff_scaffold(monkeypatch, tmp_path)
    assert spawn_guard.hand_off_serve_to_current(
        divergence, host='127.0.0.1', port=7424,
    ) is True
    (cmd, kwargs), = calls
    assert cmd[0] == str(exe)
    assert cmd[1:4] == ['-m', 'daecore.cli', 'serve']
    assert '--port' in cmd and '7424' in cmd
    assert kwargs['env']['DAECORE_SERVE_HANDOFF'] == '1'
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

    divergence = spawn_guard.OutdatedRuntimeDivergence(
        current_target=_make_target(tmp_path, 'daecore-empty'),
        running_fingerprint='ancient-fp',
        current_fingerprint='promoted-fp',
    )
    assert spawn_guard.hand_off_serve_to_current(
        divergence, host='127.0.0.1', port=7424,
    ) is False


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
