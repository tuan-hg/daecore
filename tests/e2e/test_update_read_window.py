"""Real daemon, authenticated relay requests, and retained-process shutdown.

The daemon is deliberately model-free. Resident-model retrieval and read-side
effects are covered through the actual MCP application in the server tests.
This drill owns a temporary home and never installs or updates a runtime.
"""
from __future__ import annotations

import pytest

from tests.e2e._drill_harness import result, run_driver

pytestmark = pytest.mark.e2e


_DRIVER = r'''
import json, os, subprocess, sys, time
from pathlib import Path

from daecore.config import load_daemon_config
from daecore.daemon import fence, replacement, spawning, trust
from daecore.daemon.maintenance.intent import read_maintenance_intent
from daecore.daemon.maintenance.status import read_maintenance_status
from daecore.operations.contract import Initiator
from daecore.operations.runtime import operation_scope
from daecore.relay_support import http_transport, protocol, relay_state

home = Path(sys.argv[1])
scenario = sys.argv[2]
home.mkdir(parents=True)
(home / 'daecore.toml').write_text('schema_version = 2\n', encoding='utf-8')
port = int(os.environ['DAECORE_DAEMON_PORT'])
url = protocol.http_url('127.0.0.1', port, protocol.MCP_ROUTE)
log = (home / 'serving.log').open('w', encoding='utf-8')
process = subprocess.Popen([sys.executable, '-m', 'daecore.cli', 'serve', '--host', '127.0.0.1',
                            '--port', str(port)], stdout=log, stderr=log)

def call(name):
    frame = {'jsonrpc': '2.0', 'id': 7, 'method': 'tools/call', 'params': {'name': name, 'arguments': {}}}
    relay_state._stamp_daemon_meta(frame, relay_state._RelayState())
    rows = http_transport.post_jsonrpc(url, frame, timeout=10)
    # A refusal written before the frame is parsed carries no id; keep it visible.
    return next((row for row in rows if row.get('id') == 7), {'unmatched': rows})

def first_call(name):
    # The identity file appears before the daemon serves. A request that was
    # never sent executed nothing, so repeat it until the daemon proves itself.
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
    reply = first_call('health')
    assert 'result' in reply, reply
    config = load_daemon_config()
    timings = [dict(kind='update.phase_duration', update_id='drill', phase=phase, duration_ms=1000)
               for phase in ('fence_entry', 'fence_to_checkpoint_manifest', 'manifest_to_cutover',
                             'cutover_to_reopen', 'restart')]
    receipt = dict(id='drill', status='committed', daemon_restarted=True)
    with operation_scope('daecore.internal.runtime.update', initiator=Initiator.INTERNAL) as operation:
        owner = fence.enter_offline_maintenance(config, operation_context=operation,
            operation_journal_kind='runtime-update-v1', operation_journal_id='read-window-drill',
            update_read_measurement=(timings, receipt))
        try:
            assert owner.read_window.pinned, (home / 'serving.log').read_text(encoding='utf-8')
            retained_pid = owner.read_window.retained_pid
            assert process.poll() is None
            reply = call('health')
            assert 'result' in reply, reply
            reply = call('remember')
            assert reply.get('error') == protocol.update_window_refusal(5), reply
            if scenario == 'owner_lost':
                # Losing the OS-backed owner proof must revoke the view even
                # though the process itself is still alive.
                owner.lease.release()
                frame = {'jsonrpc': '2.0', 'id': 8, 'method': 'tools/call',
                         'params': {'name': 'health', 'arguments': {}}}
                relay_state._stamp_daemon_meta(frame, relay_state._RelayState())
                replies = http_transport.post_jsonrpc(url, frame, timeout=10)
                assert any(row.get('error') == protocol.update_window_refusal(5) for row in replies), replies
                stopped = fence.quiesce_and_stop_daemon(read_maintenance_intent(), timeout_sec=10)
                assert stopped.was_running
                operation.release_admission_lease()
                owner._close_completion()
            else:
                owner.mark_cutover()
                assert not owner.read_window.pinned and owner.read_window.retained_pid is None
                owner.defer_to_recovery()
            process.wait(timeout=10)
            assert not trust.daemon_trusted('127.0.0.1', port, explicit_url=False)
            assert read_maintenance_status().active
            print('RESULT ' + json.dumps({'retained_pid': retained_pid, 'stopped': True,
                                          'recovery_barrier': True, 'scenario': scenario}))
        finally:
            if not owner._released and owner.lease.read_decision().active:
                owner.defer_to_recovery()
finally:
    if process.poll() is None:
        # The Windows venv launcher may own a native child. Stop the exact
        # daemon published in this isolated home before its launcher.
        pid = trust.owned_daemon_pid('127.0.0.1', port)
        if pid is not None:
            replacement.terminate(pid, trust.published_start_token(pid))
        process.terminate()
    process.wait(timeout=15)
    log.close()
'''


@pytest.mark.parametrize('scenario', ['cutover', 'owner_lost'])
def test_real_process_update_reads_close_before_stop_and_keep_recovery_barriers(tmp_path, scenario):
    evidence = result(run_driver(_DRIVER, tmp_path / 'home', scenario, timeout=100, starts_service=True))
    assert evidence['stopped'] and evidence['recovery_barrier']
    assert evidence['retained_pid'] > 0
