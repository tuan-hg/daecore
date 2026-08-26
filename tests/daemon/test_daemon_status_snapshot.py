"""Operational daemon status snapshot and rendering tests.

Coverage:
  - build_snapshot returns the documented field set even with no artifacts
  - missing artifacts surface as None values (caller renders placeholders)
  - alive=True only when pidfile present AND heartbeat fresh
  - alive=False when heartbeat older than HEARTBEAT_FRESH_SEC
  - last_update reads the newest update event from daemon_events.jsonl
  - /health enriches runtime fields when the daemon is reachable
  - mcp_connections.json contributes active/recent MCP client counts
  - recent warn/error event summaries are surfaced without dumping full logs
  - render_snapshot returns a Rich Table without crashing on missing values
  - duration formatter handles second / minute / hour / day ranges
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.daemon.status import (  # noqa: E402
    HEARTBEAT_FRESH_SEC,
    _fmt_duration,
    _fmt_duration_ms,
    _fmt_readiness,
    build_snapshot,
    render_snapshot,
    run_live,
)


class ReadinessFormatterTests:
    def test_failed_names_the_failure_and_repair(self):
        rendered = _fmt_readiness({
            'phase': 'failed',
            'failure_class': 'models-missing',
            'repair': 'daecore models prepare',
        })
        assert 'models-missing' in rendered
        assert 'daecore models prepare' in rendered
        assert '[' not in rendered and ']' not in rendered

    def test_failed_without_a_repair_still_names_the_failure(self):
        rendered = _fmt_readiness({'phase': 'failed'})
        assert 'failed' in rendered

    def test_ready_shows_phase_and_posture(self):
        assert _fmt_readiness(
            {'phase': 'ready', 'posture': 'model-free'}
        ) == 'ready (model-free)'

    def test_a_bare_phase_renders_alone(self):
        assert _fmt_readiness({'phase': 'warming'}) == 'warming'

    def test_absent_or_malformed_blocks_render_a_placeholder(self):
        assert _fmt_readiness(None) == '—'
        assert _fmt_readiness({'posture': 'no-phase'}) == '—'
        assert _fmt_readiness('not a dict') == '—'


class SnapshotShapeTests:
    def test_empty_home_returns_documented_fields_with_none(self, tmp_path):
        snap = build_snapshot(daecore_home=tmp_path, now=1000.0)
        assert set(snap.keys()) >= {
            'version', 'pid', 'host', 'port', 'alive', 'started_at',
            'uptime_sec', 'last_seen', 'heartbeat_age_sec',
            'last_update', 'daecore_home',
        }
        assert snap['alive'] is False
        assert snap['version'] is None
        assert snap['pid'] is None

    def test_pidfile_populates_identity_fields(self, tmp_path):
        (tmp_path / 'daemon.pid').write_text(json.dumps({
            'pid': 12345,
            'host': '127.0.0.1',
            'port': 7423,
            'version': '0.1.0',
            'started_at': 900.0,
        }), encoding='utf-8')
        (tmp_path / 'daemon.last_seen').write_text('990.0', encoding='utf-8')
        snap = build_snapshot(daecore_home=tmp_path, now=1000.0)
        assert snap['pid'] == 12345
        assert snap['host'] == '127.0.0.1'
        assert snap['port'] == 7423
        assert snap['version'] == '0.1.0'
        assert snap['started_at'] == 900.0
        assert snap['uptime_sec'] == pytest.approx(100.0)

    def test_health_endpoint_enriches_operational_fields(self, monkeypatch, tmp_path):
        from daecore.daemon import status as live_status

        (tmp_path / 'daemon.pid').write_text(json.dumps({
            'pid': 12345,
            'host': '127.0.0.1',
            'port': 7423,
            'version': '0.1.0',
            'runtime_fingerprint': 'pid-fingerprint',
            'started_at': 900.0,
        }), encoding='utf-8')
        (tmp_path / 'daemon.last_seen').write_text('999.0', encoding='utf-8')

        def fake_fetch_health(host, port):
            assert (host, port) == ('127.0.0.1', 7423)
            return {
                'pid': 12345,
                'version': '0.1.1',
                'runtime_fingerprint': 'runtime-current',
                'started_at': 850.0,
                'uptime_sec': 150.0,
                'in_flight': 2,
                'drain': {'state': 'draining'},
                'last_index_duration_ms': 5432.1,
                'last_update': {
                    'kind': 'update.installed',
                    'target_version': '0.1.1',
                    'timestamp': 't-health',
                },
            }

        monkeypatch.setattr(live_status, '_fetch_health', fake_fetch_health, raising=False)

        snap = build_snapshot(daecore_home=tmp_path, now=1000.0)

        assert snap['alive'] is True
        assert snap['version'] == '0.1.1'
        assert snap['runtime_fingerprint'] == 'runtime-current'
        assert snap['in_flight'] == 2
        assert snap['drain_state'] == 'draining'
        assert snap['last_index_duration_ms'] == pytest.approx(5432.1)
        assert snap['last_update']['timestamp'] == 't-health'

    def test_foreign_or_mismatched_health_cannot_claim_the_pidfile_alive(
        self, monkeypatch, tmp_path,
    ):
        from daecore.daemon import status as live_status

        (tmp_path / 'daemon.pid').write_text(json.dumps({
            'pid': 12345,
            'host': '127.0.0.1',
            'port': 7423,
            'version': '0.1.0',
        }), encoding='utf-8')
        (tmp_path / 'daemon.last_seen').write_text('999.0', encoding='utf-8')
        monkeypatch.setattr(
            live_status,
            '_fetch_health',
            lambda *_args: {
                'pid': 99999,
                'version': 'foreign',
                'drain': {},
            },
        )

        snap = build_snapshot(daecore_home=tmp_path, now=1000.0)

        assert snap['alive'] is False
        assert 'same Daecore process' in snap['health_error']

    def test_health_fetch_failure_keeps_disk_snapshot(self, monkeypatch, tmp_path):
        from daecore.daemon import status as live_status

        (tmp_path / 'daemon.pid').write_text(json.dumps({
            'pid': 12345,
            'host': '127.0.0.1',
            'port': 7423,
            'version': '0.1.0',
            'runtime_fingerprint': 'pid-fingerprint',
            'started_at': 900.0,
        }), encoding='utf-8')
        (tmp_path / 'daemon.last_seen').write_text('999.0', encoding='utf-8')

        def fake_fetch_health(_host, _port):
            raise OSError('connection refused')

        monkeypatch.setattr(live_status, '_fetch_health', fake_fetch_health, raising=False)

        snap = build_snapshot(daecore_home=tmp_path, now=1000.0)

        assert snap['alive'] is True
        assert snap['version'] == '0.1.0'
        assert snap['runtime_fingerprint'] == 'pid-fingerprint'
        assert 'connection refused' in snap['health_error']


class MCPConnectionSnapshotTests:
    def test_mcp_connection_state_is_summarized(self, tmp_path):
        (tmp_path / 'mcp_connections.json').write_text(json.dumps({
            'active': {
                'conn-a': {
                    'connection_id': 'conn-a',
                    'url': 'http://127.0.0.1:7424/mcp',
                    'launcher_pid': 111,
                    'opened_at': '2026-05-22T10:00:00+00:00',
                },
                'conn-b': {
                    'connection_id': 'conn-b',
                    'url': 'http://127.0.0.1:7424/mcp',
                    'launcher_pid': 222,
                    'opened_at': '2026-05-22T10:01:00+00:00',
                },
            },
            'recent': [
                {'connection_id': 'old-ok', 'reason': 'stdio_closed', 'level': 'info'},
                {'connection_id': 'old-fail', 'reason': 'proxy_failed', 'level': 'error'},
            ],
        }), encoding='utf-8')

        snap = build_snapshot(daecore_home=tmp_path, now=1000.0)

        assert snap['mcp_connections']['active_count'] == 2
        assert snap['mcp_connections']['recent_count'] == 2
        assert snap['mcp_connections']['recent_failures'] == 1
        assert snap['mcp_connections']['active'][0]['connection_id'] == 'conn-a'


class EventSummaryTests:
    def test_recent_event_summaries_include_actionable_warn_and_error_records(self, tmp_path):
        (tmp_path / 'mcp_events.jsonl').write_text(
            '\n'.join([
                json.dumps({
                    'timestamp': '2026-05-22T10:00:00+00:00',
                    'kind': 'mcp_connection_opened',
                    'level': 'info',
                }),
                json.dumps({
                    'timestamp': '2026-05-22T10:01:00+00:00',
                    'kind': 'mcp_tool_timeout',
                    'level': 'error',
                    'action_hint': 'restart MCP client',
                }),
            ]) + '\n',
            encoding='utf-8',
        )
        (tmp_path / 'daemon_events.jsonl').write_text(
            json.dumps({
                'timestamp': '2026-05-22T10:02:00+00:00',
                'kind': 'update.installed',
                'level': 'info',
                'target_version': '0.2.0',
                'target_dir': '/opt/daecore/0.2.0',
            }) + '\n',
            encoding='utf-8',
        )
        (tmp_path / 'reindex_events.jsonl').write_text(
            json.dumps({
                'timestamp': '2026-05-22T10:03:00+00:00',
                'kind': 'watcher_failed',
                'level': 'error',
            }) + '\n',
            encoding='utf-8',
        )

        snap = build_snapshot(daecore_home=tmp_path, now=1000.0)

        assert [event['kind'] for event in snap['event_summary']] == [
            'mcp_tool_timeout',
            'watcher_failed',
        ]
        assert snap['event_summary'][0]['source'] == 'mcp_events.jsonl'
        assert snap['event_summary'][0]['action_hint'] == 'restart MCP client'
        assert snap['last_update']['kind'] == 'update.installed'


class LivenessTests:
    def test_alive_true_when_pidfile_and_fresh_heartbeat(self, tmp_path):
        (tmp_path / 'daemon.pid').write_text(json.dumps({
            'pid': 1, 'host': '127.0.0.1', 'port': 7423,
            'version': '0.1.0', 'started_at': 0.0,
        }), encoding='utf-8')
        (tmp_path / 'daemon.last_seen').write_text('999.0', encoding='utf-8')
        snap = build_snapshot(daecore_home=tmp_path, now=1000.0)
        assert snap['alive'] is True
        assert snap['heartbeat_age_sec'] == pytest.approx(1.0)

    def test_alive_false_when_heartbeat_stale(self, tmp_path):
        (tmp_path / 'daemon.pid').write_text(json.dumps({
            'pid': 1, 'host': '127.0.0.1', 'port': 7423,
            'version': '0.1.0', 'started_at': 0.0,
        }), encoding='utf-8')
        stale = 999.0 - (HEARTBEAT_FRESH_SEC + 10.0)
        (tmp_path / 'daemon.last_seen').write_text(str(stale), encoding='utf-8')
        snap = build_snapshot(daecore_home=tmp_path, now=999.0)
        assert snap['alive'] is False

    def test_alive_false_when_pidfile_missing(self, tmp_path):
        (tmp_path / 'daemon.last_seen').write_text('999.0', encoding='utf-8')
        snap = build_snapshot(daecore_home=tmp_path, now=1000.0)
        assert snap['alive'] is False


class LastUpdateTests:
    def test_reads_newest_update_event(self, tmp_path):
        events = [
            {'kind': 'update.installed', 'target_version': '0.1.0', 'timestamp': 't1'},
            {'kind': 'something.else', 'foo': 'bar'},
            {'kind': 'update.installed', 'target_version': '0.2.0', 'timestamp': 't2'},
        ]
        (tmp_path / 'daemon_events.jsonl').write_text(
            '\n'.join(json.dumps(e) for e in events) + '\n',
            encoding='utf-8',
        )
        snap = build_snapshot(daecore_home=tmp_path, now=1000.0)
        assert snap['last_update'] is not None
        assert snap['last_update']['target_version'] == '0.2.0'

    def test_reads_update_event_from_rotated_segment(self, tmp_path):
        (tmp_path / 'daemon_events.jsonl.1').write_text(
            json.dumps({
                'kind': 'update.installed',
                'target_version': '0.2.0',
                'timestamp': 't1',
            }) + '\n',
            encoding='utf-8',
        )
        (tmp_path / 'daemon_events.jsonl').write_text(
            json.dumps({'kind': 'operation.completed', 'timestamp': 't2'}) + '\n',
            encoding='utf-8',
        )

        snap = build_snapshot(daecore_home=tmp_path, now=1000.0)

        assert snap['last_update'] is not None
        assert snap['last_update']['target_version'] == '0.2.0'

    def test_no_update_events_yields_none(self, tmp_path):
        snap = build_snapshot(daecore_home=tmp_path, now=1000.0)
        assert snap['last_update'] is None

    def test_corrupt_event_log_does_not_crash(self, tmp_path):
        (tmp_path / 'daemon_events.jsonl').write_text(
            '{not json\n{"kind":"update.installed","target_version":"0.2.0"}\n',
            encoding='utf-8',
        )
        snap = build_snapshot(daecore_home=tmp_path, now=1000.0)
        assert snap['last_update'] is not None
        assert snap['last_update']['target_version'] == '0.2.0'

class RenderTests:
    def test_render_returns_table_for_empty_snapshot(self, tmp_path):
        snap = build_snapshot(daecore_home=tmp_path, now=1000.0)
        table = render_snapshot(snap)
        # Rich Tables expose .row_count for inspection.
        assert table.row_count >= 5


class LiveLoopTests:
    def test_run_live_refreshes_until_keyboard_interrupt(self, monkeypatch, tmp_path):
        import rich.console
        import rich.live

        from daecore.daemon import status as live_status

        snapshot_homes: list[Path | None] = []
        rendered: list[dict] = []
        live_instances: list[object] = []

        def fake_build_snapshot(*, daecore_home=None, now=None):
            snapshot_homes.append(daecore_home)
            return {'tick': len(snapshot_homes)}

        def fake_render_snapshot(snapshot):
            rendered.append(snapshot)
            return f"rendered-{snapshot['tick']}"

        class FakeLive:
            def __init__(
                self,
                initial_renderable,
                *,
                console,
                refresh_per_second,
                screen,
                redirect_stdout,
                redirect_stderr,
            ):
                self.initial_renderable = initial_renderable
                self.console = console
                self.refresh_per_second = refresh_per_second
                self.screen = screen
                self.redirect_stdout = redirect_stdout
                self.redirect_stderr = redirect_stderr
                self.updates: list[str] = []
                live_instances.append(self)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def update(self, renderable):
                self.updates.append(renderable)

        sleeps: list[float] = []

        def fake_sleep(seconds):
            sleeps.append(seconds)
            if len(sleeps) > 1:
                raise KeyboardInterrupt

        monkeypatch.setattr(live_status, 'build_snapshot', fake_build_snapshot)
        monkeypatch.setattr(live_status, 'render_snapshot', fake_render_snapshot)
        monkeypatch.setattr(live_status.time, 'sleep', fake_sleep)
        monkeypatch.setattr(rich.console, 'Console', lambda: object())
        monkeypatch.setattr(rich.live, 'Live', FakeLive)

        rc = run_live(refresh_sec=0.25, daecore_home=tmp_path)

        assert rc == 0
        assert snapshot_homes == [tmp_path, tmp_path]
        assert rendered == [{'tick': 1}, {'tick': 2}]
        assert sleeps == [0.25, 0.25]
        assert len(live_instances) == 1
        live = live_instances[0]
        assert live.initial_renderable == 'rendered-1'
        assert live.refresh_per_second == 4.0
        assert live.screen is False
        assert live.redirect_stdout is False
        assert live.redirect_stderr is False
        assert live.updates == ['rendered-2']


class DurationFormatterTests:
    def test_seconds_under_minute(self):
        assert _fmt_duration(42.7) == '42.7s'

    def test_minutes_under_hour(self):
        assert _fmt_duration(125.0) == '2m 5s'

    def test_hours_under_day(self):
        assert _fmt_duration(3666.0) == '1h 1m'

    def test_days(self):
        # 1 day + 2 hours = 86400 + 7200 = 93600
        assert _fmt_duration(93600.0) == '1d 2h'

    def test_none_returns_placeholder(self):
        assert _fmt_duration(None) == '—'

    def test_bad_input_returns_placeholder(self):
        assert _fmt_duration('not a number') == '—'

    def test_milliseconds_break_down_to_human_units(self):
        assert _fmt_duration_ms(5432.1) == '5.4s'
        assert _fmt_duration_ms(412.0) == '412 ms'
        assert _fmt_duration_ms(2262000.0) == '37m 42s'

    def test_millisecond_bad_input_returns_placeholder(self):
        assert _fmt_duration_ms('not a number') == '—'
