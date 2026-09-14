"""Consent changes update live OS watches without replacing the serving process."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import watchdog.observers
from watchdog.observers.polling import PollingObserver

from daecore.daemon import sync_policy
from daecore.memory import native_import
from daecore.memory.native_import.providers import SOURCE_CLAUDE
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
