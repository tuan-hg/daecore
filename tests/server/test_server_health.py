"""/health endpoint snapshot tests.

Validates build_health_snapshot composes the documented response shape
and degrades gracefully when sub-components fail.  The full HTTP route
isn't exercised here — the snapshot helper is the testable surface; the
Starlette plumbing is a thin layer over JSONResponse.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

from daecore.server import health as server_health
from daecore.server.lifecycle import get_context as serving_context
from tests._helpers.broken_stream import BROKEN_STREAM_ERRORS, BrokenStream


class TestHealthTiers:
    """The real snapshot projects onto exactly the public field set."""

    def test_public_view_of_the_real_snapshot_is_the_allowed_key_set(self, monkeypatch, tmp_path):
        from daecore.relay_support import identity, protocol

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

        snap = server_health.build_health_snapshot()
        view = protocol.public_health_view(snap)

        assert set(view) == set(protocol.PUBLIC_HEALTH_FIELDS)
        assert set(view['drain']) == {'state'}
        assert identity.health_identifies_daecore(view)
        # The private tier is a strict superset carrying what only a
        # credentialed caller may learn.
        assert {'daecore_home', 'attachments', 'readiness', 'transport', 'posture'} <= set(snap)

    def test_snapshot_carries_refusal_tallies_and_posture(self, monkeypatch, tmp_path):
        from daecore.server import auth_gate

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        auth_gate.reset_refusal_counters()

        snap = server_health.build_health_snapshot()

        assert snap['transport'] == auth_gate.refusal_snapshot()
        assert set(snap['posture']) >= {'platform', 'private', 'items'}

    def test_snapshot_hands_the_managed_host_sandboxes_to_the_posture_inspection(
        self, monkeypatch, tmp_path,
    ):
        """The daemon, not the operator, knows which hosts it manages; the
        posture inspection receives their sandbox principals beside the
        configured ones so a Codex grant is named rather than flagged."""
        from types import SimpleNamespace

        from daecore.security import posture

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        codex = (('CodexSandboxUsers', 'Codex sandbox'),)
        monkeypatch.setattr(server_health, 'host_sandboxes_cached', lambda: codex)
        seen: dict[str, object] = {}

        def recording_inspect(home, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(as_dict=lambda: {'platform': 'test', 'private': True, 'items': []})

        monkeypatch.setattr(posture, 'inspect_posture', recording_inspect)

        snap = server_health.build_health_snapshot()

        assert snap['posture'] == {'platform': 'test', 'private': True, 'items': []}
        assert seen['host_sandboxes'] == codex
        assert 'trusted_principals' in seen


@pytest.mark.skipif(os.name != 'nt', reason='host sandboxes exist only on Windows, and elsewhere the planner returns none')
class TestHostSandboxCache:
    """Planning the host inventory parses every host file, seconds on a large
    Codex config, so a health read never plans: the daemon plans at start,
    a moved host artifact re-plans in the background, and a planning fault
    trusts no sandbox rather than a stale one."""

    @pytest.fixture
    def cache(self, monkeypatch, tmp_path):
        from types import SimpleNamespace

        from daecore.setup import assurance_provider, hosts

        monkeypatch.setattr(server_health, '_HOST_SANDBOXES_STAMP', None)
        monkeypatch.setattr(server_health, '_HOST_SANDBOXES_CACHE', ())
        monkeypatch.setattr(server_health, '_HOST_SANDBOXES_PLANNING', False)
        artifact = tmp_path / 'host-config.toml'
        artifact.write_text('host = true', encoding='utf-8')
        state = SimpleNamespace(artifact=artifact, plans=0, result=None)
        state.result = (SimpleNamespace(principal='CodexSandboxUsers', label='Codex sandbox'),)
        monkeypatch.setattr(hosts, 'HOST_INTEGRATIONS', (SimpleNamespace(
            artifacts=(SimpleNamespace(relpath='host-config.toml'),),
            artifact_paths=lambda _artifact: (artifact,),
        ),))

        def plan():
            state.plans += 1
            if isinstance(state.result, Exception):
                raise state.result
            return state.result

        monkeypatch.setattr(assurance_provider, 'managed_host_sandboxes', plan)
        serving_context()
        return state

    def _settled(self, transport, timeout=5.0):
        import time

        deadline = time.monotonic() + timeout
        while server_health._HOST_SANDBOXES_PLANNING and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not server_health._HOST_SANDBOXES_PLANNING, 'background plan did not land'

    def test_start_plans_once_and_reads_reuse_it(self, cache):

        expected = (('CodexSandboxUsers', 'Codex sandbox'),)
        assert server_health.host_sandboxes_cached(wait=True, platform='nt') == expected
        assert server_health.host_sandboxes_cached(platform='nt') == expected
        assert server_health.host_sandboxes_cached(platform='nt') == expected
        assert cache.plans == 1, 'an unchanged inventory reuses the plan'

    def test_a_moved_artifact_replans_in_the_background(self, cache):
        from types import SimpleNamespace

        from daecore.server import transport

        before = (('CodexSandboxUsers', 'Codex sandbox'),)
        assert server_health.host_sandboxes_cached(wait=True, platform='nt') == before

        import os

        changed = cache.artifact.stat().st_mtime_ns + 1_000_000_000
        os.utime(cache.artifact, ns=(changed, changed))
        cache.result = (SimpleNamespace(principal='Other', label='Other sandbox'),)
        assert server_health.host_sandboxes_cached(platform='nt') == before, (
            'a read serves the last planned set instead of planning'
        )
        self._settled(transport)
        assert server_health.host_sandboxes_cached(platform='nt') == (('Other', 'Other sandbox'),)
        assert cache.plans == 2

    def test_a_planning_fault_trusts_no_sandbox(self, cache):

        assert server_health.host_sandboxes_cached(wait=True, platform='nt') != ()
        import os

        changed = cache.artifact.stat().st_mtime_ns + 1_000_000_000
        os.utime(cache.artifact, ns=(changed, changed))
        cache.result = RuntimeError('template missing')
        assert server_health.host_sandboxes_cached(wait=True, platform='nt') == ()

    def test_shutdown_retains_a_running_host_plan(self, cache, monkeypatch):
        import threading

        from daecore.setup import assurance_provider

        entered, release = threading.Event(), threading.Event()
        serving = serving_context()

        def plan():
            entered.set()
            assert release.wait(5)
            return cache.result

        monkeypatch.setattr(assurance_provider, 'managed_host_sandboxes', plan)
        try:
            assert server_health.host_sandboxes_cached(platform='nt') == ()
            assert entered.wait(5)
            with pytest.raises(ExceptionGroup, match='resources remain owned'):
                serving.close(timeout=0.01)
        finally:
            release.set()
        serving.close()
        assert not server_health._HOST_SANDBOXES_PLANNING

    def test_failed_worker_start_allows_the_next_read_to_retry(self, cache, monkeypatch):
        import threading

        from daecore.server import transport

        def unavailable(_thread):
            raise RuntimeError('thread unavailable')

        with monkeypatch.context() as stopped:
            stopped.setattr(threading.Thread, 'start', unavailable)
            assert server_health.host_sandboxes_cached(platform='nt') == ()
        assert not server_health._HOST_SANDBOXES_PLANNING
        assert cache.plans == 0
        assert server_health.host_sandboxes_cached(platform='nt') == ()
        self._settled(transport)
        assert cache.plans == 1

    def test_a_never_planned_process_and_posix_trust_no_sandbox(self, cache):
        from daecore.server import transport

        assert server_health.host_sandboxes_cached(platform='posix') == ()
        assert cache.plans == 0, 'no host sandbox exists outside Windows'
        assert server_health.host_sandboxes_cached(platform='nt') == (), (
            'a read before the start plan lands trusts nothing'
        )
        self._settled(transport)
        assert cache.plans == 1


class TestHealthSnapshot:
    def test_snapshot_carries_required_top_level_fields(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

        snap = server_health.build_health_snapshot()
        assert set(snap.keys()) >= {
            'version', 'started_at', 'uptime_sec', 'in_flight',
            'attachments', 'readiness', 'drain',
        }

    def test_snapshot_exposes_live_update_coverage_queue_and_pause(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        expected = {
            'corpus': {
                'state': 'paused', 'watch_count': 2,
                'requested_watch_count': 2, 'queue_depth': 3,
                'pause': {'reason': 'passage_geometry_drift'},
            },
            'native_memory': {'state': 'active', 'queue_depth': 0},
        }
        monkeypatch.setattr(
            serving_context().watchers, 'snapshot',
            lambda: expected,
        )

        assert server_health.build_health_snapshot()['live_updates'] == expected

    def test_snapshot_exposes_relay_protocol_version(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore.daemon.identity import RELAY_PROTOCOL_VERSION
        snap = server_health.build_health_snapshot()
        # The launcher relay reads this to decide it can ADOPT a post-update
        # daemon of the same wire protocol without the host re-spawning it.
        assert snap['protocol_version'] == RELAY_PROTOCOL_VERSION
        assert isinstance(snap['protocol_version'], int)

    def test_last_index_duration_reader_is_read_only(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore.retrieval.build.global_build import LAST_INDEX_DURATION_MS_META
        from daecore.storage.index import connections

        index_path = tmp_path / 'index.db'
        conn = connections.open_db(index_path)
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
            serving_context(),
            'config',
            lambda: types.SimpleNamespace(index_path=index_path),
        )

        before = index_path.read_bytes()
        assert server_health.build_health_snapshot()['last_index_duration_ms'] == pytest.approx(1234.5)
        assert index_path.read_bytes() == before
        assert not index_path.with_name(f'{index_path.name}-wal').exists()

    def test_last_index_duration_is_read_once_per_served_generation(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore.retrieval.build.global_build import LAST_INDEX_DURATION_MS_META
        from daecore.storage.index import connections

        index_path = tmp_path / 'index.db'
        conn = connections.open_db(index_path)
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
            serving_context(),
            'config',
            lambda: types.SimpleNamespace(index_path=index_path),
        )
        real_open = connections.open_db_readonly
        opens: list[Path] = []

        def _counting_open(path, **kwargs):
            opens.append(Path(path))
            return real_open(path, **kwargs)

        monkeypatch.setattr(connections, 'open_db_readonly', _counting_open)
        monkeypatch.setattr(server_health, '_LAST_INDEX_DURATION_CACHE_KEY', None)
        monkeypatch.setattr(server_health, '_LAST_INDEX_DURATION_CACHE_VALUE', None)

        from daecore.storage.index import generations

        generation = 7
        monkeypatch.setattr(
            generations, 'served_generation_state', lambda _path: (generation, None),
        )
        first = server_health.build_health_snapshot()['last_index_duration_ms']
        second = server_health.build_health_snapshot()['last_index_duration_ms']
        generation = 8
        changed = server_health.build_health_snapshot()['last_index_duration_ms']

        assert first == second == changed == pytest.approx(1234.5)
        assert opens == [index_path, index_path]

    def test_last_index_duration_reader_ignores_invalid_metadata(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore.retrieval.build.global_build import LAST_INDEX_DURATION_MS_META
        from daecore.storage.index import connections

        index_path = tmp_path / 'index.db'
        conn = connections.open_db(index_path)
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
            serving_context(),
            'config',
            lambda: types.SimpleNamespace(index_path=index_path),
        )

        assert server_health.build_health_snapshot()['last_index_duration_ms'] is None

    def test_uptime_is_non_negative(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        snap = server_health.build_health_snapshot()
        assert snap['uptime_sec'] >= 0.0

    def test_in_flight_reflects_the_drain_controllers_count(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore.daemon.drain import get_controller, reset_controller_for_tests
        reset_controller_for_tests()
        controller = get_controller()
        assert controller.try_admit_request()
        assert server_health.build_health_snapshot()['in_flight'] == 1
        controller.finish_request()
        assert server_health.build_health_snapshot()['in_flight'] == 0

    def test_attachments_is_none_outside_a_serve_context(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore.daemon.attachments import reset_registry_for_tests
        reset_registry_for_tests()
        assert server_health.build_health_snapshot()['attachments'] is None

    def test_attachments_carries_the_registry_snapshot(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore.daemon import attachments
        attachments.reset_registry_for_tests()
        attachments.install_registry(attachments.AttachmentRegistry()).acquire('conversation')
        block = server_health.build_health_snapshot()['attachments']
        # Content-free lifetime facts: counts and posture, never lease ids.
        assert block['attachments'] == {'conversation': 1, 'operation': 0}
        assert block['shutdown_pending'] is False

    def test_drain_block_includes_state(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore.daemon.drain import reset_controller_for_tests
        reset_controller_for_tests()
        snap = server_health.build_health_snapshot()
        assert 'state' in snap['drain']
        assert snap['drain']['state'] == 'active'

    def test_update_history_is_no_longer_a_health_field(self, monkeypatch, tmp_path):
        # Update history left the product surface: /health carries no
        # last-update presentation, and events stay diagnostic-log-only.
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        snap = server_health.build_health_snapshot()
        assert 'last_update' not in snap

    def test_version_is_string(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        snap = server_health.build_health_snapshot()
        assert isinstance(snap['version'], str)


class TestHealthSnapshotVisibilityFields:
    """build_health_snapshot exposes models_warm, accelerator, readiness."""

    def _reset(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        # The accelerator probe is memoized per process; reset it (on the module
        # where the cache globals live) so each test exercises a cold detection
        # and the monkeypatched raise/counter actually fires.
        monkeypatch.setattr(server_health, '_ACCEL_INFO_DONE', False, raising=False)
        monkeypatch.setattr(server_health, '_ACCEL_INFO_CACHE', None, raising=False)

    def test_snapshot_includes_both_visibility_keys(self, monkeypatch, tmp_path):
        self._reset(monkeypatch, tmp_path)
        snap = server_health.build_health_snapshot()
        assert 'models_warm' in snap
        assert 'accelerator' in snap

    def test_models_warm_is_bool(self, monkeypatch, tmp_path):
        self._reset(monkeypatch, tmp_path)
        snap = server_health.build_health_snapshot()
        assert isinstance(snap['models_warm'], bool)

    def test_models_warm_false_when_warm_predicate_raises(self, monkeypatch, tmp_path):
        self._reset(monkeypatch, tmp_path)

        def _boom():
            raise RuntimeError('warm predicate exploded')

        monkeypatch.setattr(
            serving_context(), 'is_warm',
            _boom,
            raising=False,
        )
        snap = server_health.build_health_snapshot()
        assert snap['models_warm'] is False

    def test_accelerator_none_when_detect_raises(self, monkeypatch, tmp_path):
        self._reset(monkeypatch, tmp_path)

        calls = []

        def _unexpected_probe():
            calls.append(1)
            raise OSError('health ran the hardware probe')

        monkeypatch.setattr(
            'daecore.inference.accelerator.detect_accelerator_status',
            _unexpected_probe,
            raising=False,
        )
        snap = server_health.build_health_snapshot()
        assert snap['accelerator'] is None
        assert calls == []

    @BROKEN_STREAM_ERRORS
    def test_a_broken_stderr_still_settles_a_failed_detection(self, monkeypatch, tmp_path, stream_error):
        self._reset(monkeypatch, tmp_path)
        calls = []

        def _failing_probe():
            calls.append(1)
            raise OSError('no accelerator driver')

        monkeypatch.setattr(
            'daecore.inference.accelerator.detect_accelerator_status',
            _failing_probe,
            raising=False,
        )
        monkeypatch.setattr(sys, 'stderr', BrokenStream(stream_error))

        assert server_health.accelerator_info_cached() is None
        assert server_health.accelerator_info_cached() is None
        assert calls == [1]

    def test_accelerator_detection_is_memoized(self, monkeypatch, tmp_path):
        # /health must NOT re-run the (subprocess-spawning) GPU detection on
        # every request — it is detected once per process and cached.
        self._reset(monkeypatch, tmp_path)

        calls = []

        from daecore.inference.accelerator import AcceleratorStatus

        def _counting():
            calls.append(1)
            return AcceleratorStatus(('WebGpuExecutionProvider',), True, 'AMD Radeon', 'win32')

        monkeypatch.setattr(
            'daecore.inference.accelerator.detect_accelerator_status',
            _counting,
            raising=False,
        )
        first = server_health.accelerator_info_cached()
        second = server_health.build_health_snapshot()['accelerator']
        assert len(calls) == 1  # detected once, cached for the second call
        assert first == second == {'providers': ['WebGpuExecutionProvider'], 'label': 'Vulkan', 'device': 'AMD Radeon',
                                   'driver': None}

    def test_accelerator_is_dict_with_label_and_providers_on_success(self, monkeypatch, tmp_path):
        self._reset(monkeypatch, tmp_path)
        snap = server_health.build_health_snapshot()
        # accelerator may be None if the probe fails in CI (no GPU), but when
        # it IS set it must have the documented shape.
        if snap['accelerator'] is not None:
            assert 'label' in snap['accelerator']
            assert 'providers' in snap['accelerator']
            assert isinstance(snap['accelerator']['providers'], list)

    def test_readiness_carries_the_coordinator_payload(self, monkeypatch, tmp_path):
        self._reset(monkeypatch, tmp_path)
        block = server_health.build_health_snapshot()['readiness']
        assert set(block) == {'phase', 'posture', 'failure_class', 'detail', 'repair', 'warm_ms'}
        assert block['phase'] == 'pending'

    def test_readiness_reports_a_terminal_failure_and_its_repair(self, monkeypatch, tmp_path):
        self._reset(monkeypatch, tmp_path)
        serving_context().readiness.begin(locked_reason='master key unavailable')
        block = server_health.build_health_snapshot()['readiness']
        assert block['phase'] == 'failed'
        assert block['failure_class'] == 'locked'
        assert block['repair'] == 'daecore doctor'

    def test_readiness_is_none_when_the_coordinator_cannot_be_read(self, monkeypatch, tmp_path):
        self._reset(monkeypatch, tmp_path)

        def _boom():
            raise RuntimeError('readiness state broken')
        monkeypatch.setattr(serving_context().readiness, 'snapshot', _boom)
        assert server_health.build_health_snapshot()['readiness'] is None
