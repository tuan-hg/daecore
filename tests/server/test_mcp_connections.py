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
