"""Update signals only the live daemon identified by both health and pidfile."""
from __future__ import annotations

import json
from unittest import mock

import pytest

from daecore.cli import update_commands
from daecore.daemon.pidfile import PIDFILE_SCHEMA

pytestmark = pytest.mark.usefixtures('runtime_replacement_authority')


def _stop_with_pidfile(tmp_path, content, *, health_owned=True, health_pid=None):
    pidfile = tmp_path / 'daemon.pid'
    pidfile.write_text(content, encoding='utf-8')
    with mock.patch(
             'daecore.cli.daemon_commands._default_pidfile_path', return_value=pidfile,
         ), mock.patch(
             'daecore.scripts.mcp_launcher._tcp_alive', return_value=True,
         ), mock.patch(
             'daecore.scripts.mcp_launcher._read_daemon_health',
             return_value={
                 'pid': 4242 if health_pid is None else health_pid,
                 'version': '0.1.0',
                 'runtime_fingerprint': 'current',
                 'drain': {'state': 'running'},
             },
         ), mock.patch(
             'daecore.scripts.mcp_launcher._health_claims_daecore',
             return_value=health_owned,
         ) as health_claims, mock.patch(
             'daecore.scripts.mcp_launcher._request_daemon_replace',
             return_value=True,
         ), mock.patch(
             'daecore.scripts.mcp_launcher._terminate_pid', return_value=True,
         ) as terminate, mock.patch(
             'daecore.scripts.mcp_launcher._wait_for_tcp_down', return_value=True,
         ):
        try:
            result = update_commands._stop_daemon()
        except RuntimeError as exc:
            result = exc
    return result, terminate, health_claims


@pytest.mark.parametrize('payload', [
    {'pid': 4242, 'host': '127.0.0.1', 'port': 7424},
    {'schema': PIDFILE_SCHEMA, 'state': 'running', 'pid': 4242,
     'host': '127.0.0.1', 'port': 7424},
])
def test_matching_pidfile_and_daecore_health_pid_is_terminated(tmp_path, payload):
    stopped, terminate, health_claims = _stop_with_pidfile(
        tmp_path, json.dumps(payload),
    )
    assert stopped is True
    terminate.assert_called_once_with(4242)
    assert not (tmp_path / 'daemon.pid').exists()
    health_claims.assert_called_once_with(mock.ANY)
    assert health_claims.call_args.args[0]['pid'] == 4242


def test_bare_pid_is_not_process_ownership(tmp_path):
    result, terminate, health_claims = _stop_with_pidfile(tmp_path, '4244')
    assert isinstance(result, RuntimeError)
    assert 'does not carry a valid endpoint' in str(result)
    terminate.assert_not_called()
    health_claims.assert_not_called()


def test_health_pid_must_match_the_pidfile(tmp_path):
    raw = json.dumps({'pid': 4242, 'host': '127.0.0.1', 'port': 7424})
    result, terminate, health_claims = _stop_with_pidfile(
        tmp_path, raw, health_pid=9999,
    )
    assert isinstance(result, RuntimeError)
    assert 'different processes' in str(result)
    terminate.assert_not_called()
    health_claims.assert_called_once_with(mock.ANY)


def test_non_daecore_health_never_reaches_process_termination(tmp_path):
    raw = json.dumps({'pid': 4242, 'host': '127.0.0.1', 'port': 7424})
    result, terminate, health_claims = _stop_with_pidfile(
        tmp_path, raw, health_owned=False,
    )
    assert isinstance(result, RuntimeError)
    assert 'does not prove Daecore identity' in str(result)
    terminate.assert_not_called()
    health_claims.assert_called_once_with(mock.ANY)


def test_unparseable_pidfile_returns_false(tmp_path):
    result, terminate, health_claims = _stop_with_pidfile(
        tmp_path, 'not a pidfile',
    )
    assert isinstance(result, RuntimeError)
    assert 'ownership cannot be proven' in str(result)
    terminate.assert_not_called()
    health_claims.assert_not_called()


def test_absent_listener_with_no_pidfile_is_a_clean_noop(tmp_path):
    pidfile = tmp_path / 'daemon.pid'
    with mock.patch(
        'daecore.cli.daemon_commands._default_pidfile_path', return_value=pidfile,
    ), mock.patch(
        'daecore.scripts.mcp_launcher._resolve_daemon_url',
        return_value=('http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False),
    ), mock.patch(
        'daecore.scripts.mcp_launcher._tcp_alive', return_value=False,
    ):
        assert update_commands._stop_daemon() is False
