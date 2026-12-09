"""A real running daemon meets the pause records of a release newer than itself.

A daemon cannot be updated before it is paused, so the release pausing it can be any number of versions
ahead. Each request here reaches the daemon while the records on disk carry a newer schema and fields it
has never seen, as a later release would write them. The driver plays that release: it restores its own
records between requests, because its strict readers are the later release's, not the daemon's.
"""
from __future__ import annotations

import pytest

from tests.e2e._drill_harness import result, run_driver

pytestmark = pytest.mark.e2e


_DRIVER = r'''
import contextlib, json, os, subprocess, sys, time
from pathlib import Path

from daecore.config import load_daemon_config
from daecore.daemon import fence, replacement, trust
from daecore.daemon.maintenance.intent import maintenance_intent_path
from daecore.daemon.maintenance.manifest import maintenance_manifest_path
from daecore.daemon.maintenance.status import read_maintenance_status
from daecore.operations.contract import Initiator
from daecore.operations.runtime import operation_scope
from daecore.relay_support import http_transport, identity, protocol, relay_state

home = Path(sys.argv[1])
scenario = sys.argv[2]
home.mkdir(parents=True)
(home / 'daecore.toml').write_text('schema_version = 2\n', encoding='utf-8')
port = int(os.environ['DAECORE_DAEMON_PORT'])
url = protocol.http_url('127.0.0.1', port, protocol.MCP_ROUTE)
log = (home / 'serving.log').open('w', encoding='utf-8')
process = subprocess.Popen([sys.executable, '-m', 'daecore.cli', 'serve', '--host', '127.0.0.1',
                            '--port', str(port)], stdout=log, stderr=log)


@contextlib.contextmanager
def later_records():
    saved = {}
    for path in (maintenance_intent_path(), maintenance_manifest_path()):
        if path.exists():
            saved[path] = path.read_bytes()
            record = json.loads(saved[path])
            record['schema_version'] += 1
            record['added_by_a_later_release'] = {'any': ['shape']}
            path.write_bytes(json.dumps(record).encode('utf-8'))
    try:
        yield
    finally:
        for path, raw in saved.items():
            path.write_bytes(raw)


real_urlopen = identity.urlopen
seen_by_daemon = []


def urlopen_as_a_later_release(request, *args, **kwargs):
    target = request if isinstance(request, str) else request.full_url
    if '/admin/maintenance/' not in target and protocol.UPDATE_WINDOW_ROUTE not in target:
        return real_urlopen(request, *args, **kwargs)
    with later_records():
        seen_by_daemon.append(target.rsplit('/', 1)[-1])
        return real_urlopen(request, *args, **kwargs)


identity.urlopen = urlopen_as_a_later_release


def call(name, frame_id=7):
    frame = {'jsonrpc': '2.0', 'id': frame_id, 'method': 'tools/call', 'params': {'name': name, 'arguments': {}}}
    relay_state._stamp_daemon_meta(frame, relay_state._RelayState())
    rows = http_transport.post_jsonrpc(url, frame, timeout=10)
    return next((row for row in rows if row.get('id') == frame_id), {'unmatched': rows})


def first_call(name):
    while True:
        try:
            return call(name)
        except http_transport._DaemonUnreachable as exc:
            if not exc.never_sent:
                raise
            assert process.poll() is None, (home / 'serving.log').read_text(encoding='utf-8')
            assert time.monotonic() < deadline, f'daemon did not prove its identity: {exc}'
            time.sleep(.05)


try:
    deadline = time.monotonic() + 45
    while not (home / 'daemon.pid').exists():
        assert process.poll() is None, (home / 'serving.log').read_text(encoding='utf-8')
        assert time.monotonic() < deadline, 'daemon did not publish its identity'
        time.sleep(.05)
    assert 'result' in first_call('health')
    config = load_daemon_config()
    timings = [dict(kind='update.phase_duration', update_id='drill', phase=phase, duration_ms=1000)
               for phase in ('fence_entry', 'fence_to_checkpoint_manifest', 'manifest_to_cutover',
                             'cutover_to_reopen', 'restart')]
    receipt = dict(id='drill', status='committed', daemon_restarted=True)
    evidence = {'scenario': scenario}
    if scenario == 'cancel':
        # Entry fails after the daemon paused, so it must cancel that exact pause.
        def refuse(_config):
            raise RuntimeError('planted failure after the pause')
        fence.capture_held_identity = refuse
    with operation_scope('daecore.internal.runtime.update', initiator=Initiator.INTERNAL) as operation:
        try:
            owner = fence.enter_offline_maintenance(config, operation_context=operation,
                operation_journal_kind='runtime-update-v1', operation_journal_id='later-release-drill',
                update_read_measurement=(timings, receipt))
        except fence.MaintenanceFenceError as exc:
            evidence['entry_failed'] = 'planted failure' in str(exc)
            owner = None
        if owner is not None:
            try:
                evidence['read_window_pinned'] = owner.read_window.pinned
                with later_records():
                    evidence['served_during_the_pause'] = 'result' in call('health')
                owner.mark_cutover()
                evidence['stopped'] = process.wait(timeout=15) is not None
            finally:
                if not owner._released and owner.lease.read_decision().active:
                    owner.defer_to_recovery()
    if owner is None:
        evidence['serving_again'] = 'result' in call('health')
        evidence['maintenance_active'] = read_maintenance_status().active
    evidence['seen_by_daemon'] = seen_by_daemon
    print('RESULT ' + json.dumps(evidence))
finally:
    if process.poll() is None:
        pid = trust.owned_daemon_pid('127.0.0.1', port)
        if pid is not None:
            replacement.terminate(pid, trust.published_start_token(pid))
        process.terminate()
    process.wait(timeout=15)
    log.close()
'''


def test_a_later_releases_records_pause_a_running_daemon_and_read_through_it(tmp_path):
    evidence = result(run_driver(_DRIVER, tmp_path / 'home', 'pause', timeout=100, starts_service=True))
    assert evidence['read_window_pinned'] is True
    assert evidence['served_during_the_pause'] is True
    assert evidence['stopped'] is True
    assert 'quiesce' in evidence['seen_by_daemon']


def test_a_later_release_can_cancel_a_pause_on_a_running_daemon(tmp_path):
    evidence = result(run_driver(_DRIVER, tmp_path / 'home', 'cancel', timeout=100, starts_service=True))
    assert evidence['entry_failed'] is True
    assert {'quiesce', 'reopen'} <= set(evidence['seen_by_daemon'])
    assert evidence['serving_again'] is True
    assert evidence['maintenance_active'] is False
