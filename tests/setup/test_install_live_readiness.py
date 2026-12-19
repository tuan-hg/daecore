"""The public installer proves readiness through a real daemon and MCP session."""

from __future__ import annotations

import socket

import pytest

from tests._helpers.daemon_boot_log import boot_log_on_failure


@pytest.mark.smoke
def test_install_readiness_uses_a_real_http_mcp_session(
    request, monkeypatch, apply_install_plan,
):
    import mcp
    from mcp.client import streamable_http

    from daecore import paths
    from daecore.daemon import replacement, trust
    from daecore.doctor import session as doctor_session
    from daecore.relay_support import identity
    from daecore.setup.bootstrap import doctor

    session = mcp.ClientSession
    transport = streamable_http.streamable_http_client
    trusted = trust.daemon_trusted
    endpoint = identity.endpoint_identity
    await_record = doctor.await_health_record
    commands = request.getfixturevalue('install_commands')
    monkeypatch.setattr(mcp, 'ClientSession', session)
    monkeypatch.setattr(streamable_http, 'streamable_http_client', transport)
    monkeypatch.setattr(trust, 'daemon_trusted', trusted)
    monkeypatch.setattr(identity, 'endpoint_identity', endpoint)
    # This daemon is real and creates its own health record.
    monkeypatch.setattr(doctor, 'await_health_record', await_record)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    campaign = doctor_session.run_doctor
    held = []

    def leases():
        secret = trust.pidfile_record().fields['attach_token']
        health = trust.daemon_health('127.0.0.1', port, secret=secret, timeout=10)
        return health['attachments']['attachments']['operation']

    def inspect(**kwargs):
        held.append(leases())
        return campaign(**kwargs)

    monkeypatch.setattr(doctor_session, 'run_doctor', inspect)
    monkeypatch.setenv('DAECORE_DAEMON_MODE', 'auto')
    monkeypatch.setenv('DAECORE_DAEMON_PORT', str(port))
    monkeypatch.setenv('DAECORE_SPAWN_TIMEOUT', '20')
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    monkeypatch.delenv('DAECORE_DAEMON_URL', raising=False)
    try:
        with boot_log_on_failure(paths.home()):
            _, result = apply_install_plan()
            assert result.exit_code == 0, result
            assert result.readiness.verified, result.readiness
            assert result.readiness.status == 'memory-ready', result.readiness
            assert trust.daemon_trusted('127.0.0.1', port, explicit_url=False)
            # Nothing else is connected, so without a lease the daemon could stop itself under Doctor.
            assert held == [1] and leases() == 0
            # No controlled SDK response supplied this evidence.
            assert not {'connect', 'initialize', 'tools', 'health'}.intersection(
                call[0] for call in commands['calls']
            )
    finally:
        pid = trust.owned_daemon_pid('127.0.0.1', port)
        if pid is not None:
            # Stop it as `daecore disable` does: an authenticated drain, then a
            # request to exit, which also works on macOS where no signal is sent.
            start = trust.published_start_token(pid)
            assert replacement.request_replacement('127.0.0.1', port, expected_pid=pid) == 'accepted'
            assert replacement.stop_drained_daemon('127.0.0.1', port, pid, start)
