"""live_status snapshot + render tests.

Coverage:
  - build_snapshot returns the documented field set even with no artifacts
  - missing artifacts surface as None values (caller renders placeholders)
  - alive=True only when pidfile present AND heartbeat fresh
  - alive=False when heartbeat older than HEARTBEAT_FRESH_SEC
  - last_upgrade reads the newest upgrade event from daemon_events.jsonl
  - render_snapshot returns a Rich Table without crashing on missing values
  - duration formatter handles second / minute / hour / day ranges
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.doctor.live_status import (
    HEARTBEAT_FRESH_SEC,
    _fmt_duration,
    build_snapshot,
    render_snapshot,
)


class SnapshotShapeTests:
    def test_empty_home_returns_documented_fields_with_none(self, tmp_path):
        snap = build_snapshot(daecore_home=tmp_path, now=1000.0)
        assert set(snap.keys()) >= {
            'version', 'pid', 'host', 'port', 'alive', 'started_at',
            'uptime_sec', 'last_seen', 'heartbeat_age_sec',
            'last_upgrade', 'scope_state', 'daecore_home',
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


class LastUpgradeTests:
    def test_reads_newest_upgrade_event(self, tmp_path):
        events = [
            {'kind': 'upgrade.installed', 'target_version': '0.1.0', 'timestamp': 't1'},
            {'kind': 'something.else', 'foo': 'bar'},
            {'kind': 'upgrade.installed', 'target_version': '0.2.0', 'timestamp': 't2'},
        ]
        (tmp_path / 'daemon_events.jsonl').write_text(
            '\n'.join(json.dumps(e) for e in events) + '\n',
            encoding='utf-8',
        )
        snap = build_snapshot(daecore_home=tmp_path, now=1000.0)
        assert snap['last_upgrade'] is not None
        assert snap['last_upgrade']['target_version'] == '0.2.0'

    def test_no_upgrade_events_yields_none(self, tmp_path):
        snap = build_snapshot(daecore_home=tmp_path, now=1000.0)
        assert snap['last_upgrade'] is None

    def test_corrupt_event_log_does_not_crash(self, tmp_path):
        (tmp_path / 'daemon_events.jsonl').write_text(
            '{not json\n{"kind":"upgrade.installed","target_version":"0.2.0"}\n',
            encoding='utf-8',
        )
        snap = build_snapshot(daecore_home=tmp_path, now=1000.0)
        assert snap['last_upgrade'] is not None
        assert snap['last_upgrade']['target_version'] == '0.2.0'


class RenderTests:
    def test_render_returns_table_for_empty_snapshot(self, tmp_path):
        snap = build_snapshot(daecore_home=tmp_path, now=1000.0)
        table = render_snapshot(snap)
        # Rich Tables expose .row_count for inspection.
        assert table.row_count >= 5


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
