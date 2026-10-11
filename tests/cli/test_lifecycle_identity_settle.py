"""Daemon shutdown ownership at the listener-release boundary."""
from daecore.cli.commands import daemon as daemon_commands
from tests.cli.test_lifecycle_daemon_toggle import _stop_helper_seams


def _anonymous_endpoint(monkeypatch):
    from daecore.daemon import process_control as control
    from daecore.relay_support import identity

    monkeypatch.setattr(
        control, 'daemon_health',
        lambda *_args, **_kwargs: {'service': 'unknown'},
    )
    monkeypatch.setattr(identity, 'health_identifies_daecore', lambda _h: False)


def test_stop_helper_leaves_a_persistent_anonymous_listener_running(
    tmp_path, monkeypatch,
):
    """No pid may be terminated when both ownership proofs fail."""
    calls = _stop_helper_seams(monkeypatch, tmp_path, tcp_down_ok=False)
    _anonymous_endpoint(monkeypatch)

    result = daemon_commands._stop_daemon_for_lifecycle()

    assert result.status == 'unowned'
    assert '127.0.0.1:7424' in result.detail
    assert 'not proven to be the same Daecore process' in result.detail
    assert 'left running' in result.detail
    assert calls['tcp_down'] == [(
        '127.0.0.1', 7424,
        daemon_commands._IDENTITY_SETTLE_TIMEOUT_SEC,
    )]
    assert calls.get('terminated') is None
    assert calls.get('released') is True


def test_stop_helper_accepts_an_endpoint_that_disappears_during_identity_probe(
    tmp_path, monkeypatch,
):
    """The daemon may honor the disable sentinel before ownership reads finish."""
    calls = _stop_helper_seams(monkeypatch, tmp_path, tcp_down_ok=True)
    _anonymous_endpoint(monkeypatch)

    result = daemon_commands._stop_daemon_for_lifecycle()

    assert result.status == 'absent'
    assert 'went away before ownership could be verified' in result.detail
    assert calls.get('terminated') is None
    assert calls.get('released') is True
