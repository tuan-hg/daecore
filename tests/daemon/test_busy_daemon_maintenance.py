"""Maintenance waits for a proven Daecore that is only slow to answer, over real TLS sockets."""
from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from daecore.config import authority_config_path
from daecore.daemon import maintenance_client, trust
from daecore.daemon.identity import runtime_fingerprint
from daecore.daemon.maintenance.manifest import read_maintenance_manifest
from daecore.daemon.maintenance_client import MaintenanceFenceError
from daecore.daemon.pidfile import running_record, write_pidfile
from daecore.daemon.recovery import recover_offline_maintenance
from daecore.daemon.tls import generate_identity
from daecore.paths import home
from daecore.relay_support import processes, protocol
from tests._helpers.processes import kill_process_tree
from tests.daemon._recovery_support import provisional_entry
from tests.daemon.test_pinned_tls import listener, silent_listener

QUIESCE, REOPEN = '/admin/maintenance/quiesce', '/admin/maintenance/reopen'
THIS_PROCESS = os.getpid()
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


def _publish(port, certificate, *, pid=THIS_PROCESS, started_earlier=0):
    """Publish this test's process as the daemon, or a process that had its number before it.

    With ``started_earlier=None`` the record does not say when its process started.
    """
    boot, separator, ticks = processes.process_start_token(pid).rpartition(':')
    start = None if started_earlier is None else f'{boot}{separator}{int(ticks) - started_earlier}'
    write_pidfile(home() / 'daemon.pid', running_record(
        pid=pid, host='127.0.0.1', port=port, started_at=1, version='test',
        runtime_fingerprint=runtime_fingerprint(), python_executable=sys.executable,
        config=str(authority_config_path()), attach_token='secret', tls_certificate=certificate,
        process_start_token=start,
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


@pytest.mark.parametrize('delays', [(), (2.3,), (2.3,) * 9], ids=['free', 'busy at first', 'busy throughout'])
def test_recovery_puts_a_paused_daemon_back_to_work_before_it_clears_the_records(busy_daemon, delays):
    provisional_entry()
    busy_daemon.delays = iter(delays)

    recover_offline_maintenance(SimpleNamespace(), apply=True)

    assert busy_daemon.asked == [REOPEN]
    assert read_maintenance_manifest() is None


def test_recovery_resumes_a_paused_daemon_of_another_version(busy_daemon, monkeypatch):
    """An installation that changed since the pause must not leave the older daemon paused."""
    provisional_entry()
    monkeypatch.setattr(trust, 'daemon_trusted', lambda *_a, **_k: False)

    recover_offline_maintenance(SimpleNamespace(), apply=True, restart_daemon=False)

    assert busy_daemon.asked == [REOPEN]


@pytest.fixture
def silent_daemon(isolated_control, monkeypatch):
    """A published daemon that takes connections and never answers, on a short proof window."""
    monkeypatch.setattr(trust, 'IDENTITY_PROOF_TIMEOUT_SEC', 0.5)
    certificate, _key = generate_identity()
    home().mkdir(parents=True, exist_ok=True)
    with silent_listener() as port:
        monkeypatch.setenv('DAECORE_DAEMON_PORT', str(port))
        yield SimpleNamespace(port=port, certificate=certificate)


def test_a_silent_daemon_keeps_the_records_that_can_still_resume_it(silent_daemon):
    _publish(silent_daemon.port, silent_daemon.certificate)
    provisional_entry()
    manifest = read_maintenance_manifest()

    with pytest.raises(MaintenanceFenceError, match=f'end process {os.getpid()} first'):
        recover_offline_maintenance(SimpleNamespace(), apply=True)

    assert read_maintenance_manifest() == manifest


def test_ending_the_silent_daemon_that_recovery_names_lets_it_finish(silent_daemon):
    daemon = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])
    try:
        _publish(silent_daemon.port, silent_daemon.certificate, pid=daemon.pid)
        provisional_entry()
        with pytest.raises(MaintenanceFenceError, match=f'end process {daemon.pid} first'):
            recover_offline_maintenance(SimpleNamespace(), apply=True, restart_daemon=False)
    finally:
        kill_process_tree(daemon)

    recover_offline_maintenance(SimpleNamespace(), apply=True, restart_daemon=False)

    assert read_maintenance_manifest() is None


@pytest.mark.parametrize('record', [{'started_earlier': 1}, {'started_earlier': None}, None],
                         ids=['an earlier process with its number', 'a process of unknown start', 'nothing'])
def test_a_silent_listener_not_proven_to_be_the_published_daemon_never_blocks_recovery(silent_daemon, record):
    if record is not None:
        _publish(silent_daemon.port, silent_daemon.certificate, **record)
    provisional_entry()

    recover_offline_maintenance(SimpleNamespace(), apply=True, restart_daemon=False)

    assert read_maintenance_manifest() is None


@pytest.mark.parametrize(('started_earlier', 'refusal'), [
    (0, f'running as process {os.getpid()} but did not answer; try again, and if this repeats, end that process'),
    (1, 'not as a proven Daecore; stop the program that uses it'),
], ids=['the published daemon', 'a later process with its number'])
def test_a_silent_listener_is_named_as_daecore_only_when_it_is_the_published_process(
    silent_daemon, started_earlier, refusal,
):
    _publish(silent_daemon.port, silent_daemon.certificate, started_earlier=started_earlier)

    with pytest.raises(maintenance_client.SafeMaintenanceEntryError, match=refusal):
        maintenance_client.quiesce_daemon(INTENT, timeout_sec=5)
