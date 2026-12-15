"""Manual connections retain their operational history through interruptions."""
from __future__ import annotations

import io
import json
import subprocess
from types import SimpleNamespace

import pytest

from daecore.scripts import mcp_launcher

# The maintenance owner's intent, which marks an outage as planned.
_MAINTENANCE_INTENT = 'daecore.daemon.maintenance.intent.read_maintenance_intent'


@pytest.fixture
def telemetry_home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    return tmp_path


def _event_rows(home) -> list[dict]:
    path = home / 'mcp_events.jsonl'
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]


def _kinds(home) -> list[str]:
    return [row['kind'] for row in _event_rows(home)]


class RelayTelemetryRecorderTests:
    def test_outage_and_recovery_share_one_correlation(self, telemetry_home, monkeypatch):
        monkeypatch.setattr(_MAINTENANCE_INTENT, lambda: None)
        telemetry = mcp_launcher._RelayTelemetry('https://127.0.0.1:1/mcp')
        telemetry('outage', reason='daemon unreachable')
        telemetry('recovered')
        rows = _event_rows(telemetry_home)
        assert [row['kind'] for row in rows] == [
            'mcp_continuity.outage', 'mcp_continuity.recovered',
        ]
        assert rows[0]['correlation_id'] == rows[1]['correlation_id']
        assert rows[0]['reason'] == 'daemon unreachable'

    def test_active_maintenance_marks_the_episode_planned(self, telemetry_home, monkeypatch):
        monkeypatch.setattr(
            _MAINTENANCE_INTENT, lambda: SimpleNamespace(correlation_id='m-123'),
        )
        telemetry = mcp_launcher._RelayTelemetry('https://127.0.0.1:1/mcp')
        telemetry('outage', reason='daemon replaced')
        rows = _event_rows(telemetry_home)
        assert rows[0]['kind'] == 'mcp_continuity.planned'
        assert rows[0]['maintenance_correlation_id'] == 'm-123'

    def test_clean_close_records_detach_and_connection_row(self, telemetry_home):
        telemetry = mcp_launcher._RelayTelemetry('https://127.0.0.1:1/mcp')
        telemetry.opened()
        telemetry.closed(reason='stdio_closed', level='info')
        kinds = _kinds(telemetry_home)
        assert kinds == [
            'mcp_connection_opened',
            'mcp_continuity.detached',
            'mcp_connection_closed',
        ]
        from daecore.observability.mcp_connections import read_state

        state = read_state()
        assert state['active'] == {}
        assert state['recent'][-1]['reason'] == 'stdio_closed'

    def test_failed_close_keeps_the_outage_episode_open(self, telemetry_home, monkeypatch):
        monkeypatch.setattr(_MAINTENANCE_INTENT, lambda: None)
        telemetry = mcp_launcher._RelayTelemetry('https://127.0.0.1:1/mcp')
        telemetry.closed(reason='proxy_failed', level='error', error='X: boom')
        rows = _event_rows(telemetry_home)
        assert [row['kind'] for row in rows] == [
            'mcp_continuity.outage', 'mcp_connection_failed',
        ]
        assert rows[1]['error'] == 'X: boom'

    def test_close_is_idempotent(self, telemetry_home):
        telemetry = mcp_launcher._RelayTelemetry('https://127.0.0.1:1/mcp')
        telemetry.closed(reason='stdio_closed', level='info')
        telemetry.closed(reason='stdio_closed', level='info')
        assert _kinds(telemetry_home).count('mcp_connection_closed') == 1


class ProxyWiringTests:
    @pytest.mark.parametrize('status', [0, 2])
    def test_console_records_native_connection_events(self, telemetry_home, monkeypatch, status):
        from daecore.daemon import runtime

        class Connection:
            stderr = io.BytesIO(b'daecore.console:outage\ndaecore.console:recovered\n')

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                pass

            def wait(self):
                return status

            poll = wait

        monkeypatch.setattr(runtime, 'selected_native_relay', lambda: SimpleNamespace(command=('relay',)))
        monkeypatch.setattr(subprocess, 'Popen', lambda *a, **kw: Connection())
        monkeypatch.setattr(mcp_launcher, 'start_parent_watchdog', lambda: None)
        monkeypatch.setattr(_MAINTENANCE_INTENT, lambda: None)
        if status:
            with pytest.raises(SystemExit) as excinfo:
                mcp_launcher._run_proxy_hard('https://127.0.0.1:9/mcp', '127.0.0.1', 9)
            assert excinfo.value.code == 2
        else:
            mcp_launcher._run_proxy_hard('https://127.0.0.1:9/mcp', '127.0.0.1', 9)
        assert _kinds(telemetry_home) == [
            'mcp_connection_opened', 'mcp_continuity.outage', 'mcp_continuity.recovered',
            *(['mcp_continuity.outage', 'mcp_connection_failed'] if status
              else ['mcp_continuity.detached', 'mcp_connection_closed']),
        ]
