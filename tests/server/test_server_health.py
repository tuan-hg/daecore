"""/health endpoint snapshot tests.

Validates _build_health_snapshot composes the documented response shape
and degrades gracefully when sub-components fail.  The full HTTP route
isn't exercised here — the snapshot helper is the testable surface; the
Starlette plumbing is a thin layer over JSONResponse.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore import server  # noqa: E402


class TestHealthSnapshot:
    def test_snapshot_carries_required_top_level_fields(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        # Reset start anchors so each test gets a fresh capture.
        monkeypatch.setattr(server, '_daemon_started_mono', None)
        monkeypatch.setattr(server, '_daemon_started_wall', None)

        snap = server._build_health_snapshot()
        assert set(snap.keys()) >= {
            'version', 'started_at', 'uptime_sec', 'in_flight',
            'last_request_at', 'drain', 'last_update',
        }

    def test_snapshot_exposes_live_update_coverage_queue_and_pause(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore.server import transport as server_daemon
        expected = {
            'corpus': {
                'state': 'paused', 'watch_count': 2,
                'requested_watch_count': 2, 'queue_depth': 3,
                'pause': {'reason': 'passage_geometry_drift'},
            },
            'native_memory': {'state': 'active', 'queue_depth': 0},
        }
        monkeypatch.setattr(
            'daecore.server.watcher.watcher_health_snapshot',
            lambda: expected,
        )

        assert server_daemon._build_health_snapshot()['live_updates'] == expected

    def test_snapshot_exposes_relay_protocol_version(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore.daemon.identity import RELAY_PROTOCOL_VERSION
        snap = server._build_health_snapshot()
        # The launcher relay reads this to decide it can ADOPT a post-update
        # daemon of the same wire protocol without the host re-spawning it.
        assert snap['protocol_version'] == RELAY_PROTOCOL_VERSION
        assert isinstance(snap['protocol_version'], int)

    def test_snapshot_reports_last_index_duration(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore.server import transport as server_daemon

        monkeypatch.setattr(
            server_daemon,
            '_read_last_index_duration_ms',
            lambda **_kwargs: 5432.1,
            raising=False,
        )

        snap = server_daemon._build_health_snapshot()

        assert snap['last_index_duration_ms'] == pytest.approx(5432.1)

    def test_last_index_duration_reader_is_read_only(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore import storage
        from daecore.retrieval.indexer import LAST_INDEX_DURATION_MS_META
        from daecore.server import transport as server_daemon

        index_path = tmp_path / 'index.db'
        conn = storage.open_db(index_path)
        try:
            conn.execute('CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT)')
            conn.execute(
                'INSERT INTO daecore_meta (key, value) VALUES (?, ?)',
                (LAST_INDEX_DURATION_MS_META, '1234.500'),
            )
            conn.commit()
            # open_db leaves persistent WAL journal mode, under which even a
            # true read-only open materializes '-wal'. Flip back to DELETE so
            # a WAL sidecar after the read is unambiguous writer evidence.
            conn.execute('PRAGMA journal_mode=DELETE')
        finally:
            conn.close()

        monkeypatch.setattr(
            server,
            '_get_config',
            lambda: types.SimpleNamespace(index_path=index_path),
        )

        assert server_daemon._read_last_index_duration_ms() == pytest.approx(1234.5)
        assert not index_path.with_name(f'{index_path.name}-wal').exists()

    def test_last_index_duration_is_read_once_per_served_generation(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore import storage
        from daecore.retrieval.indexer import LAST_INDEX_DURATION_MS_META
        from daecore.server import transport as server_daemon

        index_path = tmp_path / 'index.db'
        conn = storage.open_db(index_path)
        try:
            conn.execute('CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT)')
            conn.execute(
                'INSERT INTO daecore_meta (key, value) VALUES (?, ?)',
                (LAST_INDEX_DURATION_MS_META, '1234.500'),
            )
            conn.commit()
        finally:
            conn.close()

        monkeypatch.setattr(
            server,
            '_get_config',
            lambda: types.SimpleNamespace(index_path=index_path),
        )
        real_open = storage.open_db_readonly
        opens: list[Path] = []

        def _counting_open(path):
            opens.append(Path(path))
            return real_open(path)

        monkeypatch.setattr(storage, 'open_db_readonly', _counting_open)
        monkeypatch.setattr(server_daemon, '_LAST_INDEX_DURATION_CACHE_KEY', None)
        monkeypatch.setattr(server_daemon, '_LAST_INDEX_DURATION_CACHE_VALUE', None)

        first = server_daemon._read_last_index_duration_ms(served_generation=7)
        second = server_daemon._read_last_index_duration_ms(served_generation=7)
        changed = server_daemon._read_last_index_duration_ms(served_generation=8)

        assert first == second == changed == pytest.approx(1234.5)
        assert opens == [index_path, index_path]

    def test_last_index_duration_reader_ignores_invalid_metadata(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore import storage
        from daecore.retrieval.indexer import LAST_INDEX_DURATION_MS_META
        from daecore.server import transport as server_daemon

        index_path = tmp_path / 'index.db'
        conn = storage.open_db(index_path)
        try:
            conn.execute('CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT)')
            conn.execute(
                'INSERT INTO daecore_meta (key, value) VALUES (?, ?)',
                (LAST_INDEX_DURATION_MS_META, 'not-a-number'),
            )
            conn.commit()
        finally:
            conn.close()

        monkeypatch.setattr(
            server,
            '_get_config',
            lambda: types.SimpleNamespace(index_path=index_path),
        )

        assert server_daemon._read_last_index_duration_ms() is None

    def test_uptime_is_non_negative(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setattr(server, '_daemon_started_mono', None)
        monkeypatch.setattr(server, '_daemon_started_wall', None)
        snap = server._build_health_snapshot()
        assert snap['uptime_sec'] >= 0.0

    def test_in_flight_reflects_idle_tracker(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setattr(server, '_daemon_started_mono', None)
        monkeypatch.setattr(server, '_daemon_started_wall', None)
        monkeypatch.setattr(server, '_active_request_count', 3)
        snap = server._build_health_snapshot()
        assert snap['in_flight'] == 3

    def test_last_request_at_translates_monotonic_to_wallclock(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        # Pin start anchors for deterministic translation assertions.
        monkeypatch.setattr(server, '_daemon_started_mono', 1000.0)
        monkeypatch.setattr(server, '_daemon_started_wall', 1_700_000_000.0)
        monkeypatch.setattr(server, '_last_request_at', 1042.5)
        snap = server._build_health_snapshot()
        # delta = 1042.5 - 1000.0 = 42.5; expected wall = 1_700_000_042.5
        assert snap['last_request_at'] == pytest.approx(1_700_000_042.5, abs=0.01)

    def test_no_requests_yet_yields_none_last_request_at(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setattr(server, '_daemon_started_mono', None)
        monkeypatch.setattr(server, '_daemon_started_wall', None)
        monkeypatch.setattr(server, '_last_request_at', None)
        snap = server._build_health_snapshot()
        assert snap['last_request_at'] is None

    def test_drain_block_includes_state(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setattr(server, '_daemon_started_mono', None)
        monkeypatch.setattr(server, '_daemon_started_wall', None)
        from daecore.daemon.drain import reset_controller_for_tests
        reset_controller_for_tests()
        snap = server._build_health_snapshot()
        assert 'state' in snap['drain']
        assert snap['drain']['state'] in ('active', 'draining', 'drained', 'forced')

    def test_last_update_is_none_when_log_empty(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setattr(server, '_daemon_started_mono', None)
        monkeypatch.setattr(server, '_daemon_started_wall', None)
        snap = server._build_health_snapshot()
        assert snap['last_update'] is None

    def test_version_is_string(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setattr(server, '_daemon_started_mono', None)
        monkeypatch.setattr(server, '_daemon_started_wall', None)
        snap = server._build_health_snapshot()
        assert isinstance(snap['version'], str)


class TestHealthSnapshotVisibilityFields:
    """_build_health_snapshot exposes models_warm, accelerator, idle_timeout_sec."""

    def _reset(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setattr(server, '_daemon_started_mono', None)
        monkeypatch.setattr(server, '_daemon_started_wall', None)
        # The accelerator probe is memoized per process; reset it (on the module
        # where the cache globals live) so each test exercises a cold detection
        # and the monkeypatched raise/counter actually fires.
        from daecore.server import transport as _daemon_mod
        monkeypatch.setattr(_daemon_mod, '_ACCEL_INFO_DONE', False, raising=False)
        monkeypatch.setattr(_daemon_mod, '_ACCEL_INFO_CACHE', None, raising=False)

    def test_snapshot_includes_three_visibility_keys(self, monkeypatch, tmp_path):
        self._reset(monkeypatch, tmp_path)
        from daecore.server import transport as server_daemon
        snap = server_daemon._build_health_snapshot()
        assert 'models_warm' in snap
        assert 'accelerator' in snap
        assert 'idle_timeout_sec' in snap

    def test_models_warm_is_bool(self, monkeypatch, tmp_path):
        self._reset(monkeypatch, tmp_path)
        from daecore.server import transport as server_daemon
        snap = server_daemon._build_health_snapshot()
        assert isinstance(snap['models_warm'], bool)

    def test_models_warm_false_when_warm_predicate_raises(self, monkeypatch, tmp_path):
        self._reset(monkeypatch, tmp_path)
        from daecore.server import transport as server_daemon

        def _boom():
            raise RuntimeError('warm predicate exploded')

        monkeypatch.setattr(
            'daecore.server.lifecycle._recall_path_is_warm',
            _boom,
            raising=False,
        )
        snap = server_daemon._build_health_snapshot()
        assert snap['models_warm'] is False

    def test_accelerator_none_when_detect_raises(self, monkeypatch, tmp_path):
        self._reset(monkeypatch, tmp_path)
        from daecore.server import transport as server_daemon

        def _boom():
            raise OSError('onnxruntime probe failed')

        monkeypatch.setattr(
            'daecore.inference.accelerator.detect_accelerator_status',
            _boom,
            raising=False,
        )
        snap = server_daemon._build_health_snapshot()
        assert snap['accelerator'] is None

    def test_accelerator_detection_is_memoized(self, monkeypatch, tmp_path):
        # /health must NOT re-run the (subprocess-spawning) GPU detection on
        # every request — it is detected once per process and cached.
        self._reset(monkeypatch, tmp_path)
        from daecore.server import transport as server_daemon

        calls = []

        class _Status:
            accelerated_providers = ['DmlExecutionProvider']

        def _counting():
            calls.append(1)
            return _Status()

        monkeypatch.setattr(
            'daecore.inference.accelerator.detect_accelerator_status',
            _counting,
            raising=False,
        )
        first = server_daemon._build_health_snapshot()['accelerator']
        second = server_daemon._build_health_snapshot()['accelerator']
        assert len(calls) == 1  # detected once, cached for the second call
        assert first == second == {'providers': ['DmlExecutionProvider'], 'label': 'DirectML'}

    def test_accelerator_is_dict_with_label_and_providers_on_success(self, monkeypatch, tmp_path):
        self._reset(monkeypatch, tmp_path)
        from daecore.server import transport as server_daemon
        snap = server_daemon._build_health_snapshot()
        # accelerator may be None if the probe fails in CI (no GPU), but when
        # it IS set it must have the documented shape.
        if snap['accelerator'] is not None:
            assert 'label' in snap['accelerator']
            assert 'providers' in snap['accelerator']
            assert isinstance(snap['accelerator']['providers'], list)

    def test_idle_timeout_sec_none_when_no_pidfile(self, monkeypatch, tmp_path):
        # tmp_path has no daemon.pid — expect graceful None.
        self._reset(monkeypatch, tmp_path)
        from daecore.server import transport as server_daemon
        snap = server_daemon._build_health_snapshot()
        assert snap['idle_timeout_sec'] is None

    def test_idle_timeout_sec_read_from_pidfile(self, monkeypatch, tmp_path):
        self._reset(monkeypatch, tmp_path)
        import json as _json
        (tmp_path / 'daemon.pid').write_text(
            _json.dumps({'pid': 999, 'idle_timeout_sec': 3600}), encoding='utf-8'
        )
        from daecore.server import transport as server_daemon
        snap = server_daemon._build_health_snapshot()
        assert snap['idle_timeout_sec'] == 3600

    def test_idle_timeout_sec_none_when_pidfile_missing_key(self, monkeypatch, tmp_path):
        self._reset(monkeypatch, tmp_path)
        import json as _json
        (tmp_path / 'daemon.pid').write_text(
            _json.dumps({'pid': 999}), encoding='utf-8'
        )
        from daecore.server import transport as server_daemon
        snap = server_daemon._build_health_snapshot()
        assert snap['idle_timeout_sec'] is None
