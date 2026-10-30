"""Public daemon callers report an unusable managed installation without spawning."""
from __future__ import annotations

from argparse import Namespace
from types import SimpleNamespace
from unittest import mock

import pytest

from daecore import exit_codes
from daecore.cli.commands import restart as restart_commands
from daecore.cli.commands.lifecycle import cmd_enable
from daecore.daemon import process_control, spawn_guard
from daecore.relay_support import identity, runtime_selection, spawn_tracking, startup
from daecore.scripts import mcp_launcher


@pytest.mark.parametrize('caller', ['mcp', 'restart', 'enable'])
def test_broken_managed_installation_is_a_controlled_startup_failure(tmp_path, monkeypatch, capsys, caller):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_DAEMON_MODE', 'auto')
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'runtime').mkdir()
    (tmp_path / 'runtime/current').write_text('', encoding='utf-8')
    endpoint = ('http://127.0.0.1:12345/mcp', '127.0.0.1', 12345, False)
    monkeypatch.setattr(process_control, 'resolve_endpoint', lambda: endpoint)
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    monkeypatch.setattr(process_control, 'daemon_health', lambda *_a, **_k: None)
    monkeypatch.setattr(process_control, 'wait_for_daemon', lambda *_a, **_k: pytest.fail('refusal waited'))
    monkeypatch.setattr(spawn_guard, 'daemon_spawn_refusal', lambda **_k: None)
    monkeypatch.setattr(startup, 'spawn_daemon_process', lambda *_a, **_k: pytest.fail('refused runtime spawned'))
    select = mock.Mock(wraps=runtime_selection.select_runtime)
    monkeypatch.setattr(runtime_selection, 'select_runtime', select)

    if caller == 'mcp':
        monkeypatch.setattr('daecore.server.transport.run_stdio', lambda: pytest.fail('refusal fell back in process'))
        monkeypatch.setattr(mcp_launcher, '_run_proxy_hard', lambda *_a, **_k: pytest.fail('refusal attached'))
        with pytest.raises(SystemExit) as stopped:
            mcp_launcher.main()
        assert stopped.value.code == 2
    else:
        monkeypatch.setattr(
            'daecore.enablement.enable',
            lambda **_k: [SimpleNamespace(scope='user', status='noop')],
        )
        handler = cmd_enable if caller == 'enable' else restart_commands.cmd_restart
        assert handler(Namespace()) == exit_codes.FAILED

    select.assert_called_once_with(tmp_path)
    output = capsys.readouterr()
    assert 'No intact managed runtime' not in output.out
    assert output.err.count('No intact managed runtime') == 1
    assert 'reinstall' in output.err
    assert 'Traceback' not in output.err
    assert 'after retries' not in output.err


@pytest.mark.parametrize('caller', ['restart', 'enable'])
def test_pending_start_is_reported_once_with_its_remaining_wait(tmp_path, monkeypatch, capsys, caller):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(startup.time, 'time', lambda: 1800000000.0)
    attempt = spawn_tracking.DaemonSpawnAttempt({})
    attempt.reserve()
    state = attempt.state_path.read_bytes()
    attempt.state_path.unlink()
    endpoint = ('http://127.0.0.1:12345/mcp', '127.0.0.1', 12345, False)
    monkeypatch.setattr(process_control, 'resolve_endpoint', lambda: endpoint)
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    monkeypatch.setattr(process_control, 'daemon_health', lambda *_a, **_k: None)
    monkeypatch.setattr(process_control, 'wait_for_daemon', lambda *_a, **_k: False)
    monkeypatch.setattr(process_control, 'spawn_detached', lambda *_a, **_k: pytest.fail('reserved startup spawned'))
    monkeypatch.setattr(spawn_guard, 'daemon_spawn_refusal', lambda **_k: None)
    monkeypatch.setattr('daecore.enablement.enable', lambda **_k: [SimpleNamespace(scope='user', status='noop')])
    try:
        handler = cmd_enable if caller == 'enable' else restart_commands.cmd_restart
        assert handler(Namespace()) == exit_codes.FAILED
        error = capsys.readouterr().err
        assert error.count('spawn-pending.json') == 1
        assert 'a new start waits at least 915s more' in error
        assert 'Daecore did not become healthy' not in error
        assert 'another Daecore start failed or timed out' not in error
    finally:
        attempt.state_path.write_bytes(state)
        attempt.close()
