"""Relay, serve admission, and CLI spawn agree on a recoverable managed home."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import daecore
import daecore.cli.commands.serve as serve_command
import daecore.daemon.serve as daemon_serve
from daecore import exit_codes
from daecore.daemon import identity, process_control, spawn_guard, uninstall_transaction
from daecore.relay_support import identity as relay_identity
from daecore.relay_support import processes, runtime_selection, spawn_tracking, startup
from tests._helpers.daemon_tls import fixture_certificate
from tests._helpers.runtime_targets import make_runtime_target
from tests.relay._spawn import capture_spawn_commands


@pytest.fixture
def admitted_home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(uninstall_transaction, 'recover_uninstall_transaction', lambda: SimpleNamespace(spawn_allowed=True))
    monkeypatch.setattr(spawn_guard, 'maintenance_artifact_spawn_refusal', lambda: None)
    monkeypatch.setattr(spawn_guard, 'user_disabled_spawn_refusal', lambda: None)
    return tmp_path


@pytest.mark.parametrize('current', ['missing', 'escaping', 'partial'])
@pytest.mark.parametrize('fallback', ['receipt', 'scan'])
def test_relay_selected_fallback_enters_serve(admitted_home, monkeypatch, current, fallback):
    home = admitted_home
    selected = make_runtime_target(home, 'daecore-selected')
    pointer = home / 'runtime/current'
    if current == 'escaping':
        rejected = make_runtime_target(home / 'foreign', 'daecore-rejected')
        pointer.write_text(str(rejected), encoding='utf-8')
    elif current == 'partial':
        rejected = make_runtime_target(home, 'daecore-rejected')
        (rejected / ('Scripts/daecore-mcp.exe' if os.name == 'nt' else 'bin/daecore-mcp')).unlink()
        pointer.write_text(str(rejected), encoding='utf-8')
    (home / 'update-state.json').write_text(json.dumps({
        'runtime_target': str(selected if fallback == 'receipt' else home / 'runtime/daecore-missing'),
    }), encoding='utf-8')
    package = runtime_selection.installed_package_root(selected)
    assert package is not None
    monkeypatch.setattr(daecore, '__file__', str(package / '__init__.py'))
    monkeypatch.setattr(spawn_guard, 'hand_off_serve_to_current', lambda *_a, **_kw: pytest.fail('selected fallback handed off'))
    started = []
    monkeypatch.setattr(daemon_serve, '_serve_with_lifecycle_lease', lambda *_a, **_kw: started.append(selected) or 0)
    monkeypatch.setattr(startup, '_windows_process_in_job', lambda: False)

    dispatch = spawn_tracking.tracked_daemon_popen

    def enter_selected_serve(command, **kwargs):
        assert Path(command[0]).parent.parent == selected
        assert command[1:] == ['-I', '-m', 'daecore.cli', 'serve']
        process = dispatch(command, **kwargs)
        with monkeypatch.context() as child:
            child.setenv(spawn_tracking.SPAWN_OUTCOME_ENV, kwargs['env'][spawn_tracking.SPAWN_OUTCOME_ENV])
            from tests._helpers.handoffs import capture_handoffs

            capture_handoffs(child)
            assert serve_command.cmd_serve(SimpleNamespace()) == exit_codes.OK
        return process

    monkeypatch.setattr(subprocess, 'Popen', lambda *_a, **_k: SimpleNamespace(poll=lambda: None))
    monkeypatch.setattr(spawn_tracking, 'tracked_daemon_popen', enter_selected_serve)
    commands = capture_spawn_commands()
    assert len(commands) == 1
    assert commands[0][-5:] == ['serve', '--host', '127.0.0.1', '--port', '1']
    accepted, attempt = startup.spawn_daemon_process(commands[0][:-4], env=None, cwd=None, boot_log=None)
    try:
        assert accepted and started == [selected]
    finally:
        attempt.close()
    interpreter = process_control.daemon_interpreter()
    assert Path(interpreter.pyvenv_launcher or interpreter.python).parent.parent == selected
    assert process_control.daemon_interpreter().managed
    assert process_control.serving_version() == '1.0.0'

    # A foreign process fingerprints the selected fallback, never raw current.
    monkeypatch.setattr(identity, 'runtime_fingerprint', lambda: 'older-install')
    divergence = spawn_guard.outdated_runtime_spawn_divergence(str(home / 'old/Lib/site-packages/daecore/__init__.py'))
    assert divergence is not None
    assert divergence.current_target == selected
    assert divergence.current_fingerprint == identity.runtime_fingerprint_for_install(selected)


@pytest.mark.parametrize('override', ['0', '1'])
def test_refused_selection_cannot_enter_serve(admitted_home, monkeypatch, capsys, override):
    home = admitted_home
    (home / 'runtime').mkdir()
    (home / 'runtime/current').write_text('', encoding='utf-8')
    monkeypatch.setenv('DAECORE_SERVE_IGNORE_RUNTIME_MISMATCH', override)
    monkeypatch.setattr(daemon_serve, '_serve_with_lifecycle_lease', lambda *_a, **_kw: pytest.fail('refused runtime started'))
    monkeypatch.setattr(subprocess, 'Popen', lambda *_a, **_kw: pytest.fail('refused runtime spawned'))
    with pytest.raises(runtime_selection.DaemonRuntimeError, match='No intact managed runtime'):
        process_control.daemon_interpreter()
    assert capture_spawn_commands() == []
    assert serve_command.cmd_serve(SimpleNamespace()) == exit_codes.FAILED
    assert 'reinstall' in capsys.readouterr().err
    assert process_control.serving_version() is None


@pytest.mark.parametrize('refused_at', ['before', 'fingerprint'])
def test_daemon_identity_never_treats_refused_selection_as_unknown(admitted_home, monkeypatch, refused_at):
    from daecore.config import authority_config_path
    from daecore.daemon.pidfile import running_record, write_pidfile

    home = admitted_home
    target = make_runtime_target(home)
    (home / 'runtime/current').write_text(str(target), encoding='utf-8')
    python = target / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    wrapper = target / ('Scripts/daecore.exe' if os.name == 'nt' else 'bin/daecore')
    config = authority_config_path()
    fingerprint = identity.runtime_fingerprint_for_install(target)
    write_pidfile(home / 'daemon.pid', running_record(tls_certificate=fixture_certificate(),
        pid=4321, host='127.0.0.1', port=12345, started_at=1.0,
        version='1.0.0', runtime_fingerprint=fingerprint,
        python_executable=str(python), config=str(config), attach_token='test-attachment',
    ))
    monkeypatch.setattr(relay_identity, 'tcp_alive', lambda *_a: True)
    monkeypatch.setattr(processes, 'pid_is_alive', lambda _pid: True)
    monkeypatch.setattr(process_control, 'daemon_health', lambda *_a, **_k: {
        'pid': 4321, 'version': '1.0.0', 'drain': {}, 'runtime_fingerprint': fingerprint,
    })
    assert process_control.daemon_trusted('127.0.0.1', 12345, explicit_url=False)
    if refused_at == 'before':
        wrapper.unlink()
    else:
        # The executable check succeeds, then the installation becomes partial
        # before the separate fingerprint observation. Unknown is not a match.
        def config_after_damage():
            wrapper.unlink(missing_ok=True)
            return config

        monkeypatch.setattr('daecore.config.authority_config_path', config_after_damage)
    assert not process_control.daemon_trusted('127.0.0.1', 12345, explicit_url=False)
    assert process_control.serving_version() is None
    monkeypatch.setattr(process_control, 'request_replacement', lambda *_a, **_kw: pytest.fail('unproven candidate drained'))
    monkeypatch.setattr(process_control, 'terminate', lambda *_a: pytest.fail('unproven candidate signalled'))
    assert not process_control.recover_untrusted_daemon('127.0.0.1', 12345)


def test_serving_version_keeps_the_venv_when_python_is_a_symlink(admitted_home):
    target = make_runtime_target(admitted_home)
    (admitted_home / 'runtime/current').write_text(str(target), encoding='utf-8')
    python = target / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    python.unlink()
    try:
        python.symlink_to(sys.executable)
    except OSError:
        pytest.skip('symlink creation is unavailable')
    assert process_control.serving_version() == '1.0.0'
