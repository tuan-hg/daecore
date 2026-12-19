"""Opt-in, prepared-model check of quiet demand. Run explicitly under pytest."""
from __future__ import annotations

import json
import time
from contextlib import ExitStack
from pathlib import Path

import psutil
import pytest

from daecore.daemon.attachments import FINAL_DETACH_GRACE_SEC, LEASE_TTL_SEC
from daecore.daemon.pidfile import read_pidfile
from daecore.memory.native_import import discover_native_memory_sources
from daecore.relay_support.identity import read_daemon_health
from daecore.sync.consent import grant_install_sources
from tests._helpers.execution_profile import write_execution_profile
from tests.relay.contract._process import Relay
from tests.relay.contract.test_service import _call, _source_service


def _wait(check, message, timeout=90):
    deadline = time.monotonic() + timeout
    while not (value := check()):
        if time.monotonic() >= deadline:
            pytest.fail(message)
        time.sleep(0.25)
    return value


def _synchronized(home: Path, offset: int):
    path = home / 'reindex_events.jsonl'
    if not path.is_file():
        return False
    with path.open('rb') as stream:
        stream.seek(offset)
        for line in stream:
            if line.endswith(b'\n'):
                event = json.loads(line)
                if event['kind'] == 'native_memory_sync' and event['chunk_count']:
                    assert not event['errors']
                    return event
    return False


def _search(host, label, prefix='imp_'):
    packet = _call(host, 'lookup', 'recall', query=label, id_prefix=[prefix])
    return next((item['id'] for item in packet['items']
                 if item['id'].startswith(prefix) and label in item['content']), None)


@pytest.mark.e2e
def test_quiet_search_and_automatic_sync(tmp_path, monkeypatch, relay_commands, quiet_inputs):
    models, previous = quiet_inputs
    relay = Relay(relay_commands['candidate'], tmp_path)
    monkeypatch.setenv('DAECORE_HOME', str(relay.home))
    codex = tmp_path / 'codex'
    monkeypatch.setenv('CODEX_HOME', str(codex))
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path / 'claude'))
    memory = codex / 'memories' / 'MEMORY.md'
    memory.parent.mkdir(parents=True)
    memory.write_text('The sample lighthouse is named Cerulean Point.\n', encoding='utf-8')
    source, = discover_native_memory_sources(tmp_path)
    assert source.path == memory.parent
    grant_install_sources([source])
    write_execution_profile(home=relay.home)
    with _source_service(relay.home, models=models) as url:
        record = read_pidfile(relay.home / 'daemon.pid').fields

        def attached(n, *, ready=False):
            health = read_daemon_health('127.0.0.1', record['port'], secret=record['attach_token'])
            if ready and health:
                status = health['readiness']
                assert status['phase'] != 'failed', status
                if status['phase'] != 'ready':
                    return False
                assert status['posture'] == 'full', status
            return bool(health and health['pid'] == record['pid']
                        and health['attachments']['attachments']['conversation'] == n)

        with relay.connect(url=url) as candidate:
            with ExitStack() as stack:
                others = [stack.enter_context(relay.connect(url=url, command=cmd))
                          for cmd in (previous, relay_commands['reference'])]
                hosts = [candidate, *others]
                _wait(lambda: attached(3, ready=True), 'three leases with both models ready')
                owners = [psutil.Process(h.process.pid) for h in hosts]
                assert len({p.pid for p in owners}) == 3
                assert all(p.is_running() and not p.children(recursive=True) for p in owners)
                label = 'Juniper Lantern'
                saved = _call(candidate, 'save', 'remember', model='quiet-test',
                              content=f'The lighthouse keeper uses a {label} in fog.')
                assert saved['outcome'] == 'created'
                _wait(lambda: _search(candidate, label, 'mem_') == saved['id'], 'ranked saved memory')
                assert all(_search(h, label, 'mem_') == saved['id'] for h in others)
                first = _wait(lambda: _search(candidate, 'Cerulean Point'), 'initial ranked search')
                assert all(_search(h, 'Cerulean Point') == first for h in others)
            _wait(lambda: attached(1), 'only the candidate should remain')
            assert all(h.process.returncode == 0 for h in others)
            events = relay.home / 'reindex_events.jsonl'
            offset = events.stat().st_size
            # No client traffic, including health polls, until the watcher
            # reports the edit made beyond both the lease and shutdown grace.
            time.sleep(LEASE_TTL_SEC + FINAL_DETACH_GRACE_SEC + 5)
            memory.write_text('The sample lighthouse is named Marigold Spire.\n', encoding='utf-8')
            change = _wait(lambda: _synchronized(relay.home, offset), 'automatic sync during silence')
            assert not change.get('startup')
            assert attached(1, ready=True) and owners[0].is_running()
            _wait(lambda: _search(candidate, 'Marigold Spire'), 'ranked updated memory')
            assert not _search(candidate, 'Cerulean Point')
            assert _search(candidate, label, 'mem_') == saved['id']
        _wait(lambda: attached(0), 'no conversation lease after EOF')
