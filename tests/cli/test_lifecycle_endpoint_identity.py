"""Lifecycle safety when a bound daemon endpoint has no owned identity."""
from daecore.cli import daemon_commands, exit_codes
from tests.cli.test_lifecycle_daemon_toggle import (
    _args,
    _daemon_result,
    _sentinel_result,
    _stop_helper_seams,
)


def test_stop_helper_leaves_anonymous_listener_running_without_wait(
    tmp_path, monkeypatch,
):
    """No pid may be terminated when both ownership proofs fail."""
    from daecore.scripts import mcp_launcher

    calls = _stop_helper_seams(monkeypatch, tmp_path, tcp_down_ok=False)
    health_reads = []

    def read_health(*_args):
        health_reads.append(True)
        return {'service': 'unknown'}

    monkeypatch.setattr(mcp_launcher, '_read_daemon_health', read_health)
    monkeypatch.setattr(mcp_launcher, '_health_claims_daecore', lambda _h: False)
    monkeypatch.setattr(mcp_launcher, '_pidfile_claims_daemon', lambda *_a: False)

    result = daemon_commands._stop_daemon_for_lifecycle()

    assert result.status == 'unowned'
    assert '127.0.0.1:7424' in result.detail
    assert 'does not identify as Daecore' in result.detail
    assert 'left running' in result.detail
    assert health_reads == [True]
    assert calls['tcp_down'] == []
    assert calls.get('terminated') is None
    assert calls.get('released') is True


def test_disable_reports_partial_when_endpoint_is_unowned(
    tmp_path, monkeypatch, capsys,
):
    monkeypatch.setattr(
        'daecore.sentinel.lifecycle.is_disabled',
        lambda **_kwargs: False,
    )
    monkeypatch.setattr(
        'daecore.sentinel.lifecycle.disable',
        lambda **_kwargs: [_sentinel_result(tmp_path, status='created')],
    )
    monkeypatch.setattr(
        daemon_commands,
        '_stop_daemon_for_lifecycle',
        lambda: _daemon_result(
            'unowned',
            'a process on 127.0.0.1:7424 does not identify as Daecore and '
            'was left running',
        ),
        raising=False,
    )

    code = daemon_commands.cmd_disable(_args(tmp_path))

    rendered = capsys.readouterr().out
    assert code == exit_codes.PARTIAL
    assert 'Needs attention' in rendered
    assert 'Failed' not in rendered
    assert 'does not identify as Daecore' in rendered
    assert 'fenced' in rendered


def test_repeat_disable_remains_partial_for_an_unowned_endpoint(
    tmp_path, monkeypatch, capsys,
):
    monkeypatch.setattr(
        'daecore.sentinel.lifecycle.is_disabled',
        lambda **_kwargs: True,
    )
    monkeypatch.setattr(
        'daecore.sentinel.lifecycle.disable',
        lambda **_kwargs: [_sentinel_result(tmp_path, status='noop')],
    )
    monkeypatch.setattr(
        daemon_commands,
        '_stop_daemon_for_lifecycle',
        lambda: _daemon_result(
            'unowned',
            'a process on 127.0.0.1:7424 does not identify as Daecore and '
            'was left running',
        ),
        raising=False,
    )

    code = daemon_commands.cmd_disable(_args(tmp_path))

    rendered = capsys.readouterr().out
    assert code == exit_codes.PARTIAL
    assert 'Needs attention' in rendered
    assert 'Failed' not in rendered
    assert 'endpoint ownership is unverified' in rendered
    assert 'does not identify as Daecore' in rendered
