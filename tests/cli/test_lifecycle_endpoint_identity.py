"""Lifecycle safety when a bound daemon endpoint has no owned identity."""
import daecore.cli.commands.lifecycle as lifecycle_commands
import daecore.daemon.disable as daemon_control
from daecore import exit_codes
from tests.cli.test_lifecycle_daemon_toggle import (
    _args,
    _daemon_result,
    _sentinel_result,
)


def test_disable_reports_partial_when_endpoint_is_unowned(
    tmp_path, monkeypatch, capsys,
):
    monkeypatch.setattr(
        'daecore.enablement.is_disabled',
        lambda **_kwargs: False,
    )
    monkeypatch.setattr(
        'daecore.enablement.disable',
        lambda **_kwargs: [_sentinel_result(tmp_path, status='created')],
    )
    monkeypatch.setattr(
        daemon_control,
        'stop_disabled_daemon',
        lambda: _daemon_result(
            'unowned',
            'a process on 127.0.0.1:7424 does not identify as Daecore and '
            'was left running',
        ),
        raising=False,
    )

    code = lifecycle_commands.cmd_disable(_args(tmp_path))

    rendered = capsys.readouterr().out
    assert code == exit_codes.DRIFT
    assert 'Needs attention' in rendered
    assert 'Failed' not in rendered
    assert 'does not identify as Daecore' in rendered
    assert 'startups are blocked' in rendered


def test_repeat_disable_remains_partial_for_an_unowned_endpoint(
    tmp_path, monkeypatch, capsys,
):
    monkeypatch.setattr(
        'daecore.enablement.is_disabled',
        lambda **_kwargs: True,
    )
    monkeypatch.setattr(
        'daecore.enablement.disable',
        lambda **_kwargs: [_sentinel_result(tmp_path, status='noop')],
    )
    monkeypatch.setattr(
        daemon_control,
        'stop_disabled_daemon',
        lambda: _daemon_result(
            'unowned',
            'a process on 127.0.0.1:7424 does not identify as Daecore and '
            'was left running',
        ),
        raising=False,
    )

    code = lifecycle_commands.cmd_disable(_args(tmp_path))

    rendered = capsys.readouterr().out
    assert code == exit_codes.DRIFT
    assert 'Needs attention' in rendered
    assert 'Failed' not in rendered
    assert 'endpoint ownership is unverified' in rendered
    assert 'does not identify as Daecore' in rendered
