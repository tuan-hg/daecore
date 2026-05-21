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

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.doctor.live_status import (  # noqa: E402
    HEARTBEAT_FRESH_SEC,
    _fmt_duration,
    build_snapshot,
    render_snapshot,
    run_live,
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


class LiveLoopTests:
    def test_run_live_refreshes_until_keyboard_interrupt(self, monkeypatch, tmp_path):
        import rich.console
        import rich.live

        from daecore.doctor import live_status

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
            ):
                self.initial_renderable = initial_renderable
                self.console = console
                self.refresh_per_second = refresh_per_second
                self.screen = screen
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
