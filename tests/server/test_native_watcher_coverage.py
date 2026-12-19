"""Consent changes update live OS watches without replacing the serving process."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import watchdog.observers
from watchdog.observers.polling import PollingObserver

from daecore.daemon import sync_policy
from daecore.memory import native_import
from daecore.memory.native_providers import SOURCE_CLAUDE
from daecore.observability import query_log
from daecore.server.lifecycle import ServingContext
from tests._helpers.serving_index import config_for_index


@pytest.fixture
def native(tmp_path, monkeypatch):
    roots = [tmp_path / name for name in ('existing', 'added')]
    for root in roots:
        root.mkdir()
    sources = [native_import.NativeMemorySource(SOURCE_CLAUDE, root, (), f'imported:{SOURCE_CLAUDE}:test-{i}') for i, root in enumerate(roots)]
    routes, observers = [], []

    def observer():
        instance = PollingObserver(timeout=0.05)
        observers.append(instance)
        return instance

    monkeypatch.setattr(watchdog.observers, 'Observer', observer)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))
    monkeypatch.setattr(native_import, 'consented_native_memory_routes', lambda: list(routes))
    with ServingContext(config_for_index(tmp_path / 'index.db')) as serving:
        yield serving.watchers, routes, sources, observers
    assert all(not item.is_alive() and not item.emitters for item in observers)


@pytest.mark.parametrize('initial_consent', [True, False])
def test_next_tick_adds_consented_roots_to_one_live_observer(native, initial_consent):
    watchers, routes, sources, observers = native
    if initial_consent:
        routes.append(sources[0])
    watchers.reconcile_native_coverage()
    assert len(observers) == (1 if initial_consent else 0)
    routes[:] = sources
    watchers.reconcile_native_coverage()
    assert len(observers) == 1 and observers[0].is_alive()
    assert {emitter.watch.path for emitter in observers[0].emitters} == {str(source.path) for source in sources}
    snap = watchers.snapshot()['native_memory']
    assert snap['watch_count'] == snap['requested_watch_count'] == 2


def test_failed_new_watch_remains_visible_and_retries(native, monkeypatch):
    watchers, routes, sources, observers = native
    routes.append(sources[0])
    watchers.reconcile_native_coverage()
    schedule = PollingObserver.schedule

    def denied(observer, handler, path, **kwargs):
        if path == str(sources[1].path):
            raise OSError('watch denied')
        return schedule(observer, handler, path, **kwargs)

    monkeypatch.setattr(PollingObserver, 'schedule', denied)
    routes[:] = sources
    watchers.reconcile_native_coverage()
    snap = watchers.snapshot()['native_memory']
    assert snap['watch_count'] == 1 and snap['requested_watch_count'] == 2
    events = [json.loads(line) for line in query_log.reindex_log_path().read_text(encoding='utf-8').splitlines()]
    assert any(row['kind'] == 'native_watcher_failed' and 'watch denied' in row['error'] for row in events)
    monkeypatch.setattr(PollingObserver, 'schedule', schedule)
    watchers.reconcile_native_coverage()
    snap = watchers.snapshot()['native_memory']
    assert snap['watch_count'] == snap['requested_watch_count'] == 2
    assert len(observers) == 1


def test_disconnected_root_stops_its_emitter_on_the_next_tick(native):
    watchers, routes, sources, observers = native
    routes[:] = sources
    watchers.reconcile_native_coverage()
    old = {emitter.watch.path: emitter for emitter in observers[0].emitters}
    routes.pop()
    watchers.reconcile_native_coverage()
    assert old[str(sources[0].path)].is_alive()
    assert not old[str(sources[1].path)].is_alive()
    assert len(observers) == 1
    snap = watchers.snapshot()['native_memory']
    assert snap['watch_count'] == snap['requested_watch_count'] == 1


def test_shutdown_during_native_scheduling_keeps_the_captured_coverage(native, monkeypatch):
    import threading

    watchers, routes, sources, observers = native
    routes.append(sources[0])
    watchers.reconcile_native_coverage()
    scheduled, release = threading.Event(), threading.Event()
    schedule = PollingObserver.schedule
    errors = []

    def paused(observer, handler, path, **kwargs):
        result = schedule(observer, handler, path, **kwargs)
        scheduled.set()
        assert release.wait(5)
        return result

    def reconcile():
        try:
            watchers.reconcile_native_coverage()
        except BaseException as exc:  # noqa: BLE001 - assert every worker failure in the calling thread
            errors.append(exc)

    monkeypatch.setattr(PollingObserver, 'schedule', paused)
    routes[:] = sources
    worker = threading.Thread(target=reconcile)
    worker.start()
    try:
        assert scheduled.wait(5)
        watchers.close(timeout=2)
        assert not observers[0].is_alive() and not observers[0].emitters
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    assert errors == []


def test_native_start_receipt_keeps_its_original_requested_coverage(native, monkeypatch):
    from daecore.server.watch.observer_lifetime import ObserverLifetime

    watchers, routes, sources, _observers = native
    routes.append(sources[0])
    start = ObserverLifetime.start

    def refresh_before_receipt(lifetime, prepare, published):
        def refreshed(started):
            # The native coverage tick can run after publication, without taking
            # the startup lock. Exercise that window with real OS watch changes.
            routes[:] = sources
            watchers.reconcile_native_coverage()
            published(started)
        return start(lifetime, prepare, refreshed)

    monkeypatch.setattr(ObserverLifetime, 'start', refresh_before_receipt)
    watchers.reconcile_native_coverage()
    events = [json.loads(line) for line in query_log.reindex_log_path().read_text(encoding='utf-8').splitlines()]
    receipt = next(row for row in events if row['kind'] == 'native_watcher_started')
    assert receipt['requested_watch_count'] == 1
    assert receipt['watch_count'] == 2  # The original watch map now includes the added root.
    current = watchers.snapshot()['native_memory']
    assert current['watch_count'] == current['requested_watch_count'] == 2


def test_shutdown_while_native_roots_are_read_schedules_nothing_afterwards(native, monkeypatch):
    watchers, routes, sources, observers = native
    routes.append(sources[0])
    watchers.reconcile_native_coverage()
    consented = native_import.consented_native_memory_routes

    def retired_meanwhile():
        # The tick already holds the observer; it is retired before the tick reaches its watches.
        watchers.close()
        return consented()

    monkeypatch.setattr(native_import, 'consented_native_memory_routes', retired_meanwhile)
    watchers.reconcile_native_coverage()
    assert not observers[0].is_alive() and not observers[0].emitters


def test_turning_automatic_sync_off_leaves_the_watched_folders_as_they_are(native, monkeypatch):
    watchers, routes, sources, observers = native
    routes.append(sources[0])
    watchers.reconcile_native_coverage()
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=False))
    routes[:] = sources
    watchers.reconcile_native_coverage()
    assert {emitter.watch.path for emitter in observers[0].emitters} == {str(sources[0].path)}


def test_a_failed_startup_import_still_leaves_the_folders_watched(native, monkeypatch, capsys):
    from daecore.server.watch.native_sync import NativeSync

    watchers, routes, sources, _observers = native
    routes[:] = sources

    def unreadable(_sync, _config, **_options):
        raise OSError('a memory file cannot be read')

    monkeypatch.setattr(NativeSync, 'synchronize', unreadable)
    monkeypatch.setattr(NativeSync, 'start', lambda _sync, _config: None)
    watchers.start_native()
    assert 'a memory file cannot be read' in capsys.readouterr().err
    assert watchers.snapshot()['native_memory']['watch_count'] == 2
