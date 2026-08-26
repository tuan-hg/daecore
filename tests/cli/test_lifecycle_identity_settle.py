"""Daemon shutdown ownership at the listener-release boundary."""
from daecore.cli import daemon_commands
from tests.cli.test_lifecycle_daemon_toggle import _stop_helper_seams


def _anonymous_endpoint(monkeypatch):
    from daecore.scripts import mcp_launcher

    monkeypatch.setattr(
        mcp_launcher, '_read_daemon_health',
        lambda *_args: {'service': 'unknown'},
    )
    monkeypatch.setattr(mcp_launcher, '_health_claims_daecore', lambda _h: False)
    monkeypatch.setattr(
        mcp_launcher, '_pidfile_claims_daemon', lambda *_args: False,
    )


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
