"""Maintenance waits for a proven Daecore that is only slow to answer, over real TLS sockets."""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from types import SimpleNamespace

import pytest

from daecore.config import authority_config_path
from daecore.daemon import maintenance_client, trust
from daecore.daemon.identity import runtime_fingerprint
from daecore.daemon.pidfile import running_record, write_pidfile
from daecore.daemon.tls import generate_identity
from daecore.paths import home
from daecore.relay_support import processes, protocol
from tests.daemon.test_pinned_tls import listener, silent_listener

QUIESCE, REOPEN = '/admin/maintenance/quiesce', '/admin/maintenance/reopen'
INTENT = SimpleNamespace(intent_hash='a' * 64, correlation_id='b' * 32)


@pytest.fixture
def busy_daemon(isolated_control):
    """This installation's daemon, whose health answers each take the next of ``delays`` seconds.

    ``asked`` holds the admin routes it was asked for, and ``answers`` the status and body of each.
    """
    daemon = SimpleNamespace(delays=iter(()), asked=[], answers={
        QUIESCE: (200, {'quiesced': True}), REOPEN: (200, {'reopened': True}),
    })

    def health(request):
        time.sleep(next(daemon.delays, 0))
        request.reply({'pid': os.getpid(), 'version': 'test', 'drain': {}, 'runtime_fingerprint': runtime_fingerprint()})

    def post(request):
        body = json.loads(request.rfile.read(int(request.headers['Content-Length'])))
        if request.path == protocol.ATTACH_ROUTE_CHALLENGE:
            return request.reply({'nonce': protocol.challenge_answer('secret', body['nonce'], 1)})
        daemon.asked.append(request.path)
        status, answer = daemon.answers[request.path]
        return request.reply(answer) if status == 200 else request.send_error(status)

    with listener() as (port, certificate, handler):
        handler.do_GET, handler.do_POST = health, post
        home().mkdir(parents=True, exist_ok=True)
        _publish(port, certificate)
        daemon.port = port
        yield daemon


def _publish(port, certificate, *, started_earlier=0):
    """Publish this test's process as the daemon, or a process that had its number before it."""
    boot, separator, ticks = processes.process_start_token(os.getpid()).rpartition(':')
    write_pidfile(home() / 'daemon.pid', running_record(
        pid=os.getpid(), host='127.0.0.1', port=port, started_at=1, version='test',
        runtime_fingerprint=runtime_fingerprint(), python_executable=sys.executable,
        config=str(authority_config_path()), attach_token='secret', tls_certificate=certificate,
        process_start_token=f'{boot}{separator}{int(ticks) - started_earlier}',
    ))


def test_a_busy_daemon_is_paused(busy_daemon):
    busy_daemon.delays = itertools.repeat(1.3)

    paused = maintenance_client.quiesce_daemon(INTENT, timeout_sec=5)

    assert (paused.port, paused.pid) == (busy_daemon.port, os.getpid())
    assert busy_daemon.asked == [QUIESCE]


def test_a_busy_daemon_that_did_not_confirm_its_pause_is_put_back_to_work(busy_daemon):
    busy_daemon.delays = itertools.repeat(1.3)
    busy_daemon.answers[QUIESCE] = (409, {})

    with pytest.raises(maintenance_client.SafeMaintenanceEntryError, match='accepting work again'):
        maintenance_client.quiesce_daemon(INTENT, timeout_sec=5)

    assert busy_daemon.asked == [QUIESCE, REOPEN]


@pytest.fixture
def silent_daemon(isolated_control, monkeypatch):
    """A published daemon that takes connections and never answers, on a short proof window."""
    monkeypatch.setattr(trust, 'IDENTITY_PROOF_TIMEOUT_SEC', 0.5)
    certificate, _key = generate_identity()
    home().mkdir(parents=True, exist_ok=True)
    with silent_listener() as port:
        monkeypatch.setenv('DAECORE_DAEMON_PORT', str(port))
        yield SimpleNamespace(port=port, certificate=certificate)


def test_a_silent_listener_is_refused_the_pause_and_asked_nothing(silent_daemon):
    _publish(silent_daemon.port, silent_daemon.certificate)

    with pytest.raises(maintenance_client.SafeMaintenanceEntryError, match='not as a proven Daecore'):
        maintenance_client.quiesce_daemon(INTENT, timeout_sec=5)
