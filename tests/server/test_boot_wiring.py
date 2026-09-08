"""Background boot wiring: what is optional, and what is not.

Model warm-up belongs to the readiness coordinator (its own thread, begun in
`_common_boot`); `_background_boot` owns the file watcher, native-memory sync,
and noncritical catch-up housekeeping. The two synchronization services are
not optimizations and never depend on model readiness.

Two defects lived here historically. The whole boot thread was once gated on
the retired eager-load flag, so a default install started neither subsystem;
and native-memory sync ran at the tail of `_start_file_watcher`, behind that
function's early returns, so any corpus-side problem silently stranded
mirrored native memory too.
"""
from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from tests._server_test_helpers import _stub_deps

_stub_deps()


class BackgroundBootWiring(unittest.TestCase):
    def _run_boot(
        self,
        *,
        watcher_side_effect=None,
        start_lifecycle_services: bool = True,
    ):
        from daecore.server import transport

        calls: list[str] = []
        with (
            patch.dict(os.environ, {}, clear=False),
            patch('daecore.server.lifecycle._warmup',
                  side_effect=lambda: calls.append('warmup')),
            patch('daecore.server.watcher._start_file_watcher',
                  side_effect=watcher_side_effect
                  or (lambda: calls.append('watcher'))),
            patch('daecore.server.watcher._start_native_memory_sync',
                  side_effect=lambda: calls.append('native')),
            patch.object(
                transport, '_accelerator_info_cached',
                side_effect=lambda: calls.append('accelerator'),
            ),
            patch.object(transport, '_run_boot_housekeeping'),
        ):
            transport._background_boot(
                start_lifecycle_services=start_lifecycle_services,
            )
        return calls

    def test_watcher_and_native_sync_boot_and_warmup_is_not_here(self):
        """Warm-up moved to the readiness coordinator; the boot thread owns
        only the synchronization services and starts both."""
        calls = self._run_boot()
        self.assertEqual(calls, ['accelerator', 'watcher', 'native'])

    def test_native_sync_boots_even_when_the_watcher_fails(self):
        """Native memory is mirrored state; corpus watching must not strand it."""
        def _boom():
            raise RuntimeError('no watchdog / no specs / Observer.start failed')

        calls = self._run_boot(watcher_side_effect=_boom)
        self.assertIn('native', calls)

    def test_non_daemon_boot_never_starts_singleton_lifecycle_services(self):
        calls = self._run_boot(start_lifecycle_services=False)
        self.assertEqual(calls, [])

    def test_boot_services_are_independent_of_model_readiness(self):
        """A FAILED readiness (missing model bytes) must not strand corpus or
        native-memory synchronization: the services boot regardless."""
        from daecore.server.readiness import (
            get_coordinator,
            reset_coordinator_for_tests,
        )

        reset_coordinator_for_tests()
        try:
            get_coordinator().begin(locked_reason='keychain unavailable')
            calls = self._run_boot()
            self.assertEqual(calls, ['accelerator', 'watcher', 'native'])
        finally:
            reset_coordinator_for_tests()

    def test_stdio_starts_without_singleton_lifecycle_services(self):
        from daecore.server import transport

        mcp = SimpleNamespace(run=Mock())
        module = SimpleNamespace(mcp=mcp)
        with (
            patch('daecore.server.response_write.serve_stdio', new_callable=AsyncMock) as serve,
            patch.object(transport, '_server_mod', return_value=module),
            patch.object(transport, '_common_boot') as boot,
            patch(
                'daecore.daemon.spawn_guard.maintenance_artifact_spawn_refusal',
                return_value=None,
            ),
            patch('daecore.sentinel.lifecycle.sentinel_state_any', return_value='enabled'),
        ):
            transport.run_stdio()

        boot.assert_called_once_with(start_lifecycle_services=False)
        serve.assert_awaited_once_with(mcp)

    def test_http_passes_bind_address_to_mcp_v2_run(self):
        """MCP v2 moved host/port off ``settings`` and onto ``run``."""
        from daecore.server import transport

        mcp = SimpleNamespace(run=Mock())
        module = SimpleNamespace(mcp=mcp)
        with (
            patch.object(transport, '_server_mod', return_value=module),
            patch.object(transport, '_register_admin_routes_once'),
            patch.object(transport, '_common_boot') as boot,
        ):
            transport.run_http(host='127.0.0.2', port=8123)

        boot.assert_called_once_with(start_lifecycle_services=True)
        mcp.run.assert_called_once_with(
            transport='streamable-http',
            host='127.0.0.2',
            port=8123,
        )

    def test_http_always_stops_watcher_services_when_transport_unwinds(self):
        """A clean return or transport failure cannot leave watchdog threads alive."""
        from daecore.server import transport

        mcp = SimpleNamespace(run=Mock(side_effect=RuntimeError('transport stopped')))
        module = SimpleNamespace(mcp=mcp)
        with (
            patch.object(transport, '_server_mod', return_value=module),
            patch.object(transport, '_register_admin_routes_once'),
            patch.object(transport, '_common_boot'),
            patch('daecore.server.watcher._stop_file_watchers') as stop_watchers,
            pytest.raises(RuntimeError, match='transport stopped'),
        ):
            transport.run_http()

        stop_watchers.assert_called_once_with()


class NativeSyncIsNotNestedInTheWatcher(unittest.TestCase):
    def test_native_sync_boots_its_own_observer(self):
        from daecore.server import watcher

        config = SimpleNamespace()
        with (
            patch.object(watcher, '_get_config', return_value=config),
            patch.object(watcher, '_sync_native_memory_on_startup') as startup,
            patch.object(watcher, '_start_periodic_native_memory_sync') as periodic,
            patch.object(watcher, '_start_native_memory_watcher') as native_watcher,
            patch.object(watcher._state._lifecycle_stopping, 'is_set', return_value=False),
        ):
            watcher._start_native_memory_sync()

        startup.assert_called_once_with(config)
        periodic.assert_called_once_with(config)
        native_watcher.assert_called_once_with(config)

    def test_native_observer_respects_live_reindex_disabled(self):
        from daecore.server import watcher

        config = SimpleNamespace()
        with (
            patch.object(watcher, '_automatic_sync_enabled', return_value=False),
            patch.object(watcher, '_resolve_native_watch_specs') as resolve,
            patch.object(watcher._state._lifecycle_stopping, 'is_set', return_value=False),
        ):
            watcher._start_native_memory_watcher(config)

        resolve.assert_not_called()

    def test_sync_off_skips_native_startup_periodic_and_observer(self):
        from daecore.server import watcher

        config = SimpleNamespace()
        with (
            patch.object(watcher, '_get_config', return_value=config),
            patch.object(watcher, '_automatic_sync_enabled', return_value=False),
            patch.object(watcher, '_sync_native_memory_on_startup') as startup,
            patch.object(watcher, '_start_periodic_native_memory_sync') as periodic,
            patch.object(watcher, '_start_native_memory_watcher') as native_watcher,
            patch.object(watcher._state._lifecycle_stopping, 'is_set', return_value=False),
        ):
            watcher._start_native_memory_sync()

        startup.assert_not_called()
        periodic.assert_not_called()
        native_watcher.assert_not_called()


def test_sync_off_skips_corpus_watcher(monkeypatch):
    from daecore.server import watcher

    monkeypatch.setattr(watcher._state, '_watcher_started', False)
    monkeypatch.setattr(watcher, '_automatic_sync_enabled', lambda: False)
    monkeypatch.setattr(
        watcher,
        '_get_config',
        lambda: SimpleNamespace(live_reindex=SimpleNamespace()),
    )
    resolve = unittest.mock.Mock()
    monkeypatch.setattr(watcher, '_resolve_watch_specs', resolve)
    watcher._state._lifecycle_stopping.clear()

    watcher._start_file_watcher()

    resolve.assert_not_called()


def test_observer_start_oserror_records_lifecycle_failure(
    monkeypatch, tmp_path,
):
    """Every failed enabled boot must supersede a prior healthy event."""
    from watchdog import observers

    from daecore.server import watcher

    class _Observer:
        def schedule(self, *_args, **_kwargs):
            return None

        def start(self):
            raise OSError('thread resource unavailable')

    events: list[dict] = []
    monkeypatch.setattr(observers, 'Observer', _Observer)
    monkeypatch.setattr(
        watcher,
        '_get_config',
        lambda: SimpleNamespace(
            live_reindex=SimpleNamespace(),
        ),
    )
    monkeypatch.setattr(
        watcher,
        '_resolve_watch_specs',
        lambda _config: [(tmp_path, True)],
    )
    monkeypatch.setattr(watcher, '_make_watcher_handler', lambda: object())
    monkeypatch.setattr(watcher, '_append_reindex_event', events.append)
    monkeypatch.setattr(watcher._state, '_watcher_started', False)
    watcher._state._lifecycle_stopping.clear()

    watcher._start_file_watcher()

    assert events[-1]['kind'] == 'watcher_failed'
    assert 'thread resource unavailable' in events[-1]['error']


def test_partial_watch_scheduling_records_requested_coverage(
    monkeypatch, tmp_path,
):
    """A started observer must not make a skipped source root invisible."""
    from watchdog import observers

    from daecore.server import watcher

    watched = tmp_path / 'watched'
    missed = tmp_path / 'missed'
    watched.mkdir()
    missed.mkdir()

    class _Observer:
        def schedule(self, _handler, path, *, recursive):
            del recursive
            if path == str(missed):
                raise OSError('handle limit')

        def start(self):
            return None

    class _Thread:
        def __init__(self, **_kwargs):
            pass

        def start(self):
            pass

    events: list[dict] = []
    monkeypatch.setattr(observers, 'Observer', _Observer)
    monkeypatch.setattr(
        watcher,
        '_get_config',
        lambda: SimpleNamespace(
            live_reindex=SimpleNamespace(
                quiet_window_ms=10,
                max_wait_ms=20,
            ),
        ),
    )
    monkeypatch.setattr(
        watcher,
        '_resolve_watch_specs',
        lambda _config: [(watched, True), (missed, True)],
    )
    monkeypatch.setattr(watcher, '_make_watcher_handler', lambda: object())
    monkeypatch.setattr(watcher, '_append_reindex_event', events.append)
    monkeypatch.setattr(watcher.threading, 'Thread', _Thread)
    monkeypatch.setattr(watcher._state, '_watcher_started', False)
    watcher._state._lifecycle_stopping.clear()

    watcher._start_file_watcher()

    started = next(event for event in events if event['kind'] == 'watcher_started')
    assert started['watch_count'] == 1
    assert started['requested_watch_count'] == 2


def test_startup_sweep_records_substages_and_tags_its_replays(
    monkeypatch, tmp_path,
):
    """The boot sweep publishes its cost and marks the paths it re-enqueued."""
    from watchdog import observers

    from daecore.server import watcher

    watched = tmp_path / 'watched'
    watched.mkdir()
    replayed = watched / 'late-edit.md'
    replayed.write_text('# late', encoding='utf-8')

    class _Observer:
        def schedule(self, _handler, path, *, recursive):
            del path, recursive

        def start(self):
            return None

    class _Thread:
        def __init__(self, **_kwargs):
            pass

        def start(self):
            pass

    events: list[dict] = []
    enqueued: list[str] = []
    monkeypatch.setattr(observers, 'Observer', _Observer)
    monkeypatch.setattr(
        watcher,
        '_get_config',
        lambda: SimpleNamespace(
            live_reindex=SimpleNamespace(quiet_window_ms=10, max_wait_ms=20),
        ),
    )
    monkeypatch.setattr(
        watcher, '_resolve_watch_specs', lambda _config: [(watched, True)],
    )
    monkeypatch.setattr(watcher, '_make_watcher_handler', lambda: object())
    monkeypatch.setattr(watcher, '_append_reindex_event', events.append)
    monkeypatch.setattr(watcher, '_enqueue_event', enqueued.append)
    monkeypatch.setattr(
        watcher,
        '_startup_changed_paths',
        lambda _config: watcher._StartupSweep(
            paths=(replayed,),
            workspace_count=2,
            enumerated=7,
            substages={'enumeration_ms': 3.0, 'stat_ms': 1.0, 'compare_ms': 0.5},
            claims={os.path.normcase(str(replayed)): 'ws-a'},
            skipped=1,
            degraded=1,
        ),
    )
    monkeypatch.setattr(watcher.threading, 'Thread', _Thread)
    monkeypatch.setattr(watcher._state, '_watcher_started', False)
    monkeypatch.setattr(watcher._state, '_startup_replay_pending', {})
    watcher._state._lifecycle_stopping.clear()

    watcher._start_file_watcher()

    assert enqueued == [str(replayed)]
    sweep = next(event for event in events if event['kind'] == 'watcher_sweep')
    # The sweep's own counts pass through; the event adds the enqueue cost
    # the watcher paid and publishes the replay claims for the worker.
    assert sweep['workspace_count'] == 2
    assert sweep['skipped'] == 1
    assert sweep['degraded'] == 1
    assert sweep['enumerated'] == 7
    assert sweep['replay_count'] == 1
    assert set(sweep['substages']) == {
        'enumeration_ms', 'stat_ms', 'compare_ms', 'enqueue_ms',
    }
    assert sweep['substages']['enqueue_ms'] >= 0.0
    assert watcher._state._startup_replay_pending == {
        os.path.normcase(str(replayed)): 'ws-a',
    }


def test_watcher_supervisor_failure_is_bound_to_this_daemon(monkeypatch):
    from daecore.server import watcher

    class _DeadObserver:
        @staticmethod
        def is_alive():
            return False

    events: list[dict] = []
    monkeypatch.setattr(watcher, '_append_reindex_event', events.append)
    monkeypatch.setattr(watcher._state, '_watcher_started', True)
    watcher._state._lifecycle_stopping.clear()

    watcher._watcher_supervisor(_DeadObserver())

    assert events[-1]['kind'] == 'watcher_failed'
    assert events[-1]['pid'] > 0


if __name__ == '__main__':
    unittest.main()
