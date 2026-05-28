"""MCP proxy connection telemetry tests."""
from __future__ import annotations

import json

from daecore.observability import mcp_connections


def _event_kinds(tmp_path):
    path = tmp_path / 'mcp_events.jsonl'
    if not path.exists():
        return []
    return [
        json.loads(line)['kind']
        for line in path.read_text(encoding='utf-8').splitlines()
    ]


def test_connection_open_close_updates_state_and_event_log(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(mcp_connections, '_pid_alive', lambda _pid: True)

    mcp_connections.record_connection_opened(
        'conn-1',
        url='http://127.0.0.1:7424/mcp',
        launcher_pid=1234,
    )
    state = mcp_connections.read_state()
    assert 'conn-1' in state['active']

    mcp_connections.record_connection_closed(
        'conn-1',
        reason='stdio_closed',
        duration_ms=12.3,
    )

    state = mcp_connections.read_state()
    assert 'conn-1' not in state['active']
    assert state['recent'][-1]['connection_id'] == 'conn-1'
    assert state['recent'][-1]['reason'] == 'stdio_closed'
    assert _event_kinds(tmp_path) == [
        'mcp_connection_opened',
        'mcp_connection_closed',
    ]


def test_connection_failure_is_logged_as_error_event(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(mcp_connections, '_pid_alive', lambda _pid: True)

    mcp_connections.record_connection_opened(
        'conn-2',
        url='http://127.0.0.1:7424/mcp',
        launcher_pid=1234,
    )
    mcp_connections.record_connection_closed(
        'conn-2',
        reason='proxy_failed',
        level='error',
        error='RuntimeError: boom',
        duration_ms=5.0,
    )

    events = [
        json.loads(line)
        for line in (tmp_path / 'mcp_events.jsonl').read_text(encoding='utf-8').splitlines()
    ]
    assert events[-1]['kind'] == 'mcp_connection_failed'
    assert events[-1]['level'] == 'error'
    assert events[-1]['error'] == 'RuntimeError: boom'


def test_read_state_prunes_dead_launcher_pids(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(mcp_connections, '_pid_alive', lambda _pid: False)

    state_path = tmp_path / 'mcp_connections.json'
    state_path.write_text(json.dumps({
        'active': {
            'stale-1': {
                'connection_id': 'stale-1',
                'url': 'http://127.0.0.1:7424/mcp',
                'launcher_pid': 999999,
                'opened_at': '2026-05-28T00:00:00+00:00',
            },
        },
        'recent': [],
    }), encoding='utf-8')

    state = mcp_connections.read_state()
    persisted = json.loads(state_path.read_text(encoding='utf-8'))

    assert state['active'] == {}
    assert persisted['active'] == {}
    assert persisted['recent'][-1]['connection_id'] == 'stale-1'
    assert persisted['recent'][-1]['reason'] == 'launcher_pid_dead'
    assert persisted['recent'][-1]['level'] == 'warn'
    assert _event_kinds(tmp_path) == []


def test_opening_connection_prunes_existing_dead_rows(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(mcp_connections, '_pid_alive', lambda pid: pid == 1234)

    state_path = tmp_path / 'mcp_connections.json'
    state_path.write_text(json.dumps({
        'active': {
            'stale-1': {
                'connection_id': 'stale-1',
                'url': 'http://127.0.0.1:7424/mcp',
                'launcher_pid': 999999,
                'opened_at': '2026-05-28T00:00:00+00:00',
            },
        },
        'recent': [],
    }), encoding='utf-8')

    mcp_connections.record_connection_opened(
        'conn-3',
        url='http://127.0.0.1:7424/mcp',
        launcher_pid=1234,
    )
    state = mcp_connections.read_state()

    assert set(state['active']) == {'conn-3'}
    assert state['recent'][-1]['connection_id'] == 'stale-1'
    assert state['recent'][-1]['reason'] == 'launcher_pid_dead'
