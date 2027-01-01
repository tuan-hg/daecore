"""Public spawn callers converge on one independently elected peer."""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
from argparse import Namespace
from types import SimpleNamespace

import pytest

from daecore.cli.commands.lifecycle import cmd_enable
from daecore.cli.commands.restart import cmd_restart
from daecore.daemon import fence, replacement, retrieval_client, spawn_guard, spawning, trust
from daecore.lifecycle_gate import LifecycleMode
from daecore.relay_support import home_location, identity, processes, startup
from daecore.scripts import mcp_launcher
from tests._helpers.processes import kill_process_tree
from tests.term.shape import closing_verdicts, shape

#: The peer imports the daemon's TLS code and makes a certificate before it serves.
PEER_READY_SECONDS = 30.0

_PEER = r'''
import contextlib, json, os, socket, sys, threading, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from daecore.config import authority_config_path
from daecore.relay_support import startup
from daecore.daemon.identity import runtime_fingerprint
from daecore.daemon.pidfile import running_record, write_pidfile
from daecore.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease

home = Path(os.environ['DAECORE_HOME'])
home.mkdir(parents=True, exist_ok=True)
with socket.socket() as probe:
    probe.bind(('127.0.0.1', 0))
    port = probe.getsockname()[1]
with contextlib.ExitStack() as held:
    lease = None
    if sys.argv[1] == 'election':
        assert held.enter_context(startup.daemon_spawn_election(home))
    else:
        lease = acquire_lifecycle_lease(LifecycleMode.STARTUP, operation='serve').lease
        assert lease is not None
        held.callback(lease.release)
    print(json.dumps({'pid': os.getpid(), 'port': port}), flush=True)
    action = sys.stdin.readline().strip()
    if action == 'fail':
        sys.exit(1)
    assert action in {'ready', 'wrong-runtime'}
    fingerprint = runtime_fingerprint() if action == 'ready' else 'another-runtime'
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_GET(self):
            body = json.dumps({'pid': os.getpid(), 'version': 'test', 'drain': {},
                               'runtime_fingerprint': fingerprint}).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    server = HTTPServer(('127.0.0.1', port), Handler)
    from daecore.daemon.tls import generate_identity, server_config

    certificate, private_key = generate_identity()
    config = server_config(lambda *_: None, host='127.0.0.1', port=port,
                           certificate=certificate, private_key=private_key, log_level='error')
    server.socket = config.ssl.wrap_socket(server.socket, server_side=True)
    server.timeout = .1
    write_pidfile(home / 'daemon.pid', running_record(
        pid=os.getpid(), host='127.0.0.1', port=port, started_at=time.time(),
        version='test', runtime_fingerprint=fingerprint,
        python_executable=sys.executable, config=str(authority_config_path()),
        attach_token='isolated-peer-secret',
        tls_certificate=certificate,
    ))
    if lease is not None:
        lease.release()
    stop = threading.Event()
    threading.Thread(target=lambda: (sys.stdin.readline(), stop.set()), daemon=True).start()
    try:
        deadline = time.monotonic() + 20
        while not stop.is_set() and time.monotonic() < deadline:
            server.handle_request()
    finally:
        server.server_close()
'''


@contextlib.contextmanager
def _peer(tmp_path, monkeypatch, ownership):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.chdir(tmp_path)
    kwargs = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
    process = subprocess.Popen(
        [sys.executable, '-B', '-c', _PEER, ownership], env=dict(os.environ),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, **kwargs,
    )
    try:
        peer = json.loads(process.stdout.readline())
        yield process, peer
    finally:
        if process.poll() is None:
            kill_process_tree(process)
        else:
            process.wait()
        for stream in (process.stdin, process.stdout, process.stderr):
            stream.close()


def _observe_wait(monkeypatch, process, peer, action='ready'):
    host, port = '127.0.0.1', peer['port']
    endpoint = (f'http://{host}:{port}/mcp', host, port, False)
    monkeypatch.setattr(trust, 'resolve_endpoint', lambda: endpoint)
    monkeypatch.setattr(spawning, 'peer_spawn_wait_timeout', lambda: PEER_READY_SECONDS if action == 'ready' else .3)
    lock = spawning.spawn_lock
    monkeypatch.setattr(spawning, 'spawn_lock', lambda timeout_sec, **options: lock(min(timeout_sec, .05), **options))
    monkeypatch.setattr(spawning, 'spawn_detached', lambda *_a, **_k: pytest.fail('loser created a child'))
    monkeypatch.setattr(replacement, 'terminate', lambda *_a, **_k: pytest.fail('peer was terminated'))
    monkeypatch.setattr(replacement, 'request_replacement', lambda *_a, **_k: pytest.fail('peer was drained'))
    wait = spawning.wait_for_daemon
    waits = []

    def release_and_wait(*args, **kwargs):
        assert not waits
        waits.append(kwargs['timeout_sec'])
        process.stdin.write(action + '\n')
        process.stdin.flush()
        return wait(*args, **kwargs)

    monkeypatch.setattr(spawning, 'wait_for_daemon', release_and_wait)
    return endpoint, waits


@pytest.mark.parametrize('caller', ['spawn', 'restart', 'demand', 'mcp', 'maintenance'])
def test_election_loser_adopts_a_real_peer_without_starting_a_child(tmp_path, monkeypatch, caller):
    with _peer(tmp_path, monkeypatch, 'election') as (process, peer):
        endpoint, waits = _observe_wait(monkeypatch, process, peer)
        if caller == 'spawn':
            assert spawning.spawn_and_wait(*endpoint[1:])
        elif caller == 'restart':
            assert cmd_restart(Namespace()) == 0
        elif caller == 'demand':
            assert retrieval_client.ensure_daemon_for_demand(budget_sec=15) == endpoint
        elif caller == 'maintenance':
            assert fence.restart_daemon()
        else:
            monkeypatch.setenv('DAECORE_DAEMON_MODE', 'auto')
            attached = []
            monkeypatch.setattr(mcp_launcher, '_run_proxy_hard', lambda *_a, **_k: attached.append(True))
            mcp_launcher.main()
            assert attached == [True]
        assert len(waits) == 1 and 0 < waits[0] <= PEER_READY_SECONDS
        assert trust.daemon_trusted(*endpoint[1:3], explicit_url=False)


@pytest.mark.parametrize('caller', ['restart', 'enable', 'maintenance'])
@pytest.mark.parametrize('action', ['ready', 'fail', 'wrong-runtime'])
def test_restart_adopts_verified_startup_or_reports_peer_failure(
    tmp_path, monkeypatch, capsys, caller, action,
):
    with _peer(tmp_path, monkeypatch, 'startup') as (process, peer):
        decision = spawn_guard.daemon_spawn_refusal()
        assert decision.mode is LifecycleMode.STARTUP and decision.retryable
        assert decision.owner_pid == peer['pid'] and decision.owner_start_identity
        _endpoint, waits = _observe_wait(monkeypatch, process, peer, action)
        if caller == 'enable':
            monkeypatch.setattr(
                'daecore.enablement.enable',
                lambda **_k: [SimpleNamespace(scope='user', status='noop')],
            )
        if caller == 'maintenance':
            assert fence.restart_daemon() is (action == 'ready')
        else:
            handler = cmd_enable if caller == 'enable' else cmd_restart
            assert handler(Namespace()) == (0 if action == 'ready' else 1)
        assert len(waits) == 1
        if action != 'ready':
            told = shape(capsys.readouterr().err)
            if caller == 'maintenance':
                assert 'another Daecore start failed' in ' '.join(told)
            else:
                assert told == ['FAIL Daecore did not start — the start that another command began did not finish',
                                'fix: daecore restart']


def test_unverified_startup_owner_refuses_without_waiting(tmp_path, monkeypatch):
    with _peer(tmp_path, monkeypatch, 'startup'):
        monkeypatch.setattr('daecore.lifecycle_gate.process_start_identity', lambda _pid: None)
        monkeypatch.setattr(trust, 'resolve_endpoint', lambda: ('http://127.0.0.1:12345/mcp', '127.0.0.1', 12345, False))
        monkeypatch.setattr(spawning, 'wait_for_daemon', lambda *_a, **_k: pytest.fail('unverified owner was adopted'))
        monkeypatch.setattr(spawning, 'spawn_detached', lambda *_a, **_k: pytest.fail('unverified owner spawned'))
        assert cmd_restart(Namespace()) == 1


@pytest.mark.parametrize('port_went_down', [False, True])
@pytest.mark.parametrize('terminated', [False, True])
def test_restart_adopts_a_peer_published_during_old_daemon_cleanup(tmp_path, monkeypatch, capsys, port_went_down, terminated):
    with _peer(tmp_path, monkeypatch, 'election') as (process, peer):
        host, port = '127.0.0.1', peer['port']
        monkeypatch.setattr(trust, 'resolve_endpoint', lambda: (f'http://{host}:{port}/mcp', host, port, False))
        old_health = {'pid': 999999, 'version': 'test', 'drain': {}}
        health = trust.daemon_health
        monkeypatch.setattr(trust, 'daemon_health', lambda *_a, **_k: old_health)
        alive = identity.tcp_alive
        monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: True)
        monkeypatch.setattr(trust, 'owned_daemon_pid', lambda *_a, **_k: old_health['pid'])
        monkeypatch.setattr(trust, 'serving_version', lambda: '1.0.0')
        monkeypatch.setattr(replacement, 'request_replacement', lambda *_a, **_k: 'accepted')
        monkeypatch.setattr(replacement, 'terminate', lambda pid, _start: terminated and pid == old_health['pid'])
        monkeypatch.setattr(processes, 'wait_for_process_exit', lambda pid, _timeout: pid == old_health['pid'])
        monkeypatch.setattr(spawning, 'spawn_detached', lambda *_a, **_k: pytest.fail('cleanup raced another child'))

        def publish_after_stop(*_a, **_k):
            monkeypatch.setattr(identity, 'tcp_alive', alive)
            monkeypatch.setattr(trust, 'daemon_health', health)
            process.stdin.write('ready\n')
            process.stdin.flush()
            assert spawning.wait_for_daemon(host, port, timeout_sec=PEER_READY_SECONDS)
            return port_went_down

        monkeypatch.setattr(replacement, 'wait_for_endpoint_down', publish_after_stop)
        assert cmd_restart(Namespace()) == 0
        assert trust.pidfile_record().pid == peer['pid']
        [closing] = closing_verdicts(capsys.readouterr().out)
        assert closing.startswith('Daecore restarted — ')
        assert ('the old process 999999 was slow to exit' in closing) is (not terminated)


def test_winner_holds_the_election_through_creation_and_readiness(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    observed = []

    def check_held(phase):
        with startup.daemon_spawn_election(home_location.daecore_home()) as elected:
            assert not elected
        observed.append(phase)

    monkeypatch.setattr(spawning, 'spawn_detached', lambda *_a, **_k: check_held('created'))
    monkeypatch.setattr(spawning, 'wait_for_daemon', lambda *_a, **_k: check_held('ready') or True)
    assert spawning.spawn_and_wait('127.0.0.1', 12345, False)
    assert observed == ['created', 'ready']
    with startup.daemon_spawn_election(home_location.daecore_home()) as elected:
        assert elected


@pytest.mark.parametrize('decision', ['maintenance', 'disabled', 'unverified', 'not-retryable'])
def test_only_verified_retryable_startup_allows_restart_to_wait(monkeypatch, decision):
    from daecore.lifecycle_gate import MaintenanceDecision

    refusal = MaintenanceDecision(
        active=True,
        mode={'maintenance': LifecycleMode.MAINTENANCE, 'disabled': None}.get(decision, LifecycleMode.STARTUP),
        operation='disable' if decision == 'disabled' else 'serve',
        retryable=decision not in {'disabled', 'not-retryable'},
        owner_pid=None if decision == 'unverified' else 1234,
        owner_start_identity=None if decision == 'unverified' else 'verified-start',
    )
    monkeypatch.setattr(spawn_guard, 'daemon_spawn_refusal', lambda **_k: refusal)
    monkeypatch.setattr(trust, 'resolve_endpoint', lambda: ('http://127.0.0.1:12345/mcp', '127.0.0.1', 12345, False))
    monkeypatch.setattr(spawning, 'wait_for_daemon', lambda *_a, **_k: pytest.fail('terminal refusal waited'))
    monkeypatch.setattr(spawning, 'spawn_detached', lambda *_a, **_k: pytest.fail('terminal refusal spawned'))
    assert cmd_restart(Namespace()) == 1


@pytest.mark.parametrize('mode', [LifecycleMode.MAINTENANCE, None])
def test_peer_adoption_rechecks_terminal_barriers_after_readiness(monkeypatch, mode):
    from daecore.lifecycle_gate import MaintenanceDecision

    decisions = iter([
        None,
        MaintenanceDecision(active=True, mode=mode, operation='disable', reason='new barrier'),
    ])
    monkeypatch.setattr(spawn_guard, 'daemon_spawn_refusal', lambda **_k: next(decisions))
    monkeypatch.setattr(spawning, 'wait_for_daemon', lambda *_a, **_k: True)
    assert spawning.wait_for_peer_daemon('127.0.0.1', 12345) is False


def test_election_loser_keeps_the_default_peer_wait_allowance(monkeypatch):
    monkeypatch.setenv('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC', '30')
    monkeypatch.setattr(spawning, 'peer_spawn_wait_timeout', lambda: 60.0)
    monkeypatch.setattr(spawning, 'spawn_lock', lambda **_k: contextlib.nullcontext(False))
    waits = []
    monkeypatch.setattr(spawning, 'wait_for_daemon', lambda *_a, **kw: waits.append(kw['timeout_sec']) or True)
    monkeypatch.setattr(spawning, 'spawn_detached', lambda *_a, **_k: pytest.fail('loser spawned'))
    assert spawning.spawn_and_wait('127.0.0.1', 12345, False)
    assert waits == [pytest.approx(60.0)]


def test_peer_adoption_waits_again_if_startup_changes_during_verification(monkeypatch):
    from daecore.lifecycle_gate import MaintenanceDecision

    starting = MaintenanceDecision(
        active=True, mode=LifecycleMode.STARTUP, retryable=True,
        owner_pid=1234, owner_start_identity='verified-start',
    )
    decisions = iter([starting, starting, None])
    monkeypatch.setattr(spawn_guard, 'daemon_spawn_refusal', lambda **_k: next(decisions))
    waits = []
    monkeypatch.setattr(spawning, 'wait_for_daemon', lambda *_a, **kw: waits.append(kw['timeout_sec']) or True)
    assert spawning.wait_for_peer_daemon('127.0.0.1', 12345, timeout_sec=PEER_READY_SECONDS)
    assert len(waits) == 2 and 0 < waits[1] < waits[0] <= PEER_READY_SECONDS
