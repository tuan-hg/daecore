"""MCP proxy connection telemetry tests."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from daecore.observability import mcp_connections
from daecore.relay_support import processes


def _launchers(monkeypatch, alive, *, program='daecore-mcp.exe'):
    monkeypatch.setattr(processes, 'pid_is_alive', alive)
    monkeypatch.setattr(processes, 'process_executable', lambda _pid: program)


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
    _launchers(monkeypatch, lambda _pid: True)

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
    _launchers(monkeypatch, lambda _pid: True)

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
    _launchers(monkeypatch, lambda _pid: False)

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


def _connection_of(tmp_path, pid):
    (tmp_path / 'mcp_connections.json').write_text(json.dumps({'active': {
        'one': {'connection_id': 'one', 'url': 'http://127.0.0.1:7424/mcp', 'launcher_pid': pid,
                'opened_at': '2026-05-28T00:00:00+00:00'},
    }, 'recent': []}), encoding='utf-8')


@pytest.mark.skipif(os.name != 'nt', reason='Windows identifies the program for a live connection')
def test_a_named_agent_relay_stays_connected(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    _launchers(monkeypatch, lambda _pid: True, program=r'C:\Daecore\python\daecore-relay.exe')
    _connection_of(tmp_path, 1234)
    assert 'one' in mcp_connections.read_state()['active']


@pytest.mark.skipif(os.name != 'nt', reason='a Windows pid is soon reused')
def test_a_pid_now_running_another_program_closes_the_connection(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    _launchers(monkeypatch, lambda _pid: True, program=r'C:\Windows\notepad.exe')
    _connection_of(tmp_path, 1234)
    assert mcp_connections.read_state()['active'] == {}


@pytest.mark.skipif(os.name != 'nt', reason='a Windows pid is soon reused')
def test_a_launcher_whose_program_is_unreadable_stays_connected(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    _launchers(monkeypatch, lambda _pid: True, program=None)
    _connection_of(tmp_path, 1234)
    assert 'one' in mcp_connections.read_state()['active']


@pytest.mark.skipif(os.name != 'nt', reason='a Windows process object outlives its exit')
def test_a_launcher_that_exited_closes_while_a_handle_keeps_its_pid(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    launcher = subprocess.Popen([sys.executable, '-c', 'pass'])
    launcher.wait(timeout=60)
    _connection_of(tmp_path, launcher.pid)
    assert mcp_connections.read_state()['active'] == {}


@pytest.mark.skipif(os.name != 'nt', reason='the System process refuses inspection')
def test_a_launcher_that_cannot_be_inspected_stays_connected(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    _connection_of(tmp_path, 4)
    assert 'one' in mcp_connections.read_state()['active']


def test_opening_connection_prunes_existing_dead_rows(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    _launchers(monkeypatch, lambda pid: pid == 1234)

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


def test_concurrent_connection_updates_do_not_lose_state(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    _launchers(monkeypatch, lambda _pid: True)
    real_read_text = Path.read_text
    rendezvous = threading.Barrier(2)

    def synchronised_read(self, *args, **kwargs):
        # Both writers read the state file (absent at first), then meet before
        # either can write, so an unguarded read/modify/write would lose one.
        if self != mcp_connections.state_path():
            return real_read_text(self, *args, **kwargs)
        try:
            return real_read_text(self, *args, **kwargs)
        finally:
            try:
                rendezvous.wait(timeout=0.2)
            except threading.BrokenBarrierError:
                pass

    monkeypatch.setattr(Path, 'read_text', synchronised_read)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(
                mcp_connections.record_connection_opened,
                f'conn-{index}',
                url='http://127.0.0.1:7424/mcp',
                launcher_pid=1234 + index,
            )
            for index in range(2)
        ]
        for future in futures:
            future.result(timeout=5)

    state = mcp_connections.read_state()
    assert set(state['active']) == {'conn-0', 'conn-1'}
    assert not list(tmp_path.glob('mcp_connections.json.*.tmp'))
