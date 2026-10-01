"""Real watchdog emitter ownership when observer startup only partly succeeds."""
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import watchdog.observers
from watchdog.observers.polling import PollingObserver

from daecore.daemon import sync_policy
from daecore.server.lifecycle import ServingContext
from tests._helpers.serving_index import config_for_index


@pytest.mark.parametrize('cleanup_fails', [False, True])
def test_failed_observer_start_retires_emitters_or_retains_them_for_close(monkeypatch, tmp_path, cleanup_fails):
    observers, emitters = [], []
    original_start = threading.Thread.start

    def observer_factory():
        observer = PollingObserver(timeout=0.1)
        observers.append(observer)
        return observer

    def start(thread):
        if isinstance(thread, PollingObserver):
            emitters.extend(thread.emitters)
            assert all(emitter.is_alive() for emitter in emitters)
            raise RuntimeError('dispatcher start failed after emitters started')
        original_start(thread)

    original_stop = PollingObserver.stop
    stops = 0

    def stop(observer):
        nonlocal stops
        stops += 1
        if cleanup_fails and stops == 1:
            raise OSError('observer cleanup interrupted')
        original_stop(observer)

    monkeypatch.setattr(watchdog.observers, 'Observer', observer_factory)
    monkeypatch.setattr(threading.Thread, 'start', start)
    monkeypatch.setattr(PollingObserver, 'stop', stop)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))
    serving = ServingContext(config_for_index(tmp_path / 'index.db'))
    try:
        serving.watchers.start_corpus()
        assert len(observers) == 1
        from daecore.observability import query_log
        events = [json.loads(line) for line in query_log.reindex_log_path().read_text(encoding='utf-8').splitlines()]
        failure = next(row for row in events if row['kind'] == 'watcher_failed')
        assert failure['pid'] == os.getpid()
        assert 'dispatcher start failed' in failure['error']
        assert stops == 1, 'partial startup left its emitters without a cleanup attempt'
        if cleanup_fails:
            serving.watchers.start_corpus()
            assert len(observers) == 1, 'a retry replaced the observer whose cleanup failed'
        else:
            assert not any(emitter.is_alive() for emitter in emitters)
        serving.close()

        assert not any(emitter.is_alive() for emitter in emitters)
    finally:
        for observer in observers:
            original_stop(observer)
        serving.close()


def test_shutdown_does_not_wait_past_its_deadline_for_observer_start(monkeypatch, tmp_path):
    entered, release = threading.Event(), threading.Event()
    start = PollingObserver.start

    def delayed(observer):
        entered.set()
        assert release.wait(5)
        start(observer)

    monkeypatch.setattr(watchdog.observers, 'Observer', PollingObserver)
    monkeypatch.setattr(PollingObserver, 'start', delayed)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))
    serving = ServingContext(config_for_index(tmp_path / 'index.db'))
    serving.run_background('start-watcher', serving.watchers.start_corpus)
    with ThreadPoolExecutor(1) as closers:
        try:
            assert entered.wait(5)
            future = closers.submit(serving.close, timeout=0.01)
            with pytest.raises(ExceptionGroup, match='shutdown is incomplete'):
                future.result(1)
        finally:
            release.set()
        serving.close(timeout=5)


def test_observer_stops_while_the_startup_sweep_is_still_owned(watched_corpus, monkeypatch):
    from daecore.retrieval import freshness
    from daecore.server.lifecycle import close_serving, get_context

    entered, release = threading.Event(), threading.Event()
    scan = freshness.files_changed_since_indexed

    def delayed(config):
        entered.set()
        assert release.wait(5)
        return scan(config)

    close_serving()
    serving = get_context()
    monkeypatch.setattr(freshness, 'files_changed_since_indexed', delayed)
    serving.run_background('start-watcher', serving.watchers.start_corpus)
    try:
        assert entered.wait(5)
        observer = watched_corpus.observers[-1]
        assert observer.is_alive()
        with pytest.raises(ExceptionGroup, match='shutdown is incomplete'):
            serving.close(timeout=0.1)
        assert serving.watchers.snapshot()['corpus']['state'] == 'stopping'
        assert not observer.is_alive(), 'a slow sweep must not prevent stopping the observer'
    finally:
        release.set()
        serving.close(timeout=5)


@pytest.mark.parametrize('native', [False, pytest.param(True, marks=pytest.mark.skipif(os.name != 'nt', reason='Windows observer'))])
def test_shutdown_retains_a_blocked_dispatcher_without_waiting_past_its_deadline(watched_corpus, monkeypatch, native):
    from watchdog.events import FileModifiedEvent

    from daecore.retrieval.build import source as build_source

    harness = watched_corpus
    if native:
        from watchdog.observers.read_directory_changes import WindowsApiObserver

        def observer_factory():
            observer = WindowsApiObserver(timeout=0.1)
            harness.observers.append(observer)
            return observer

        monkeypatch.setattr(watchdog.observers, 'Observer', observer_factory)
        harness.restart()
    observer = harness.observers[-1]
    entered, release = threading.Event(), threading.Event()
    normalize = build_source.normalize_source_path

    def delayed(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return normalize(*args, **kwargs)

    monkeypatch.setattr(build_source, 'normalize_source_path', delayed)
    path = harness.root / 'docs' / 'guide.md'
    path.write_text('# Guide\n', encoding='utf-8')
    watch = next(iter(observer.emitters)).watch
    observer.event_queue.put((FileModifiedEvent(str(path)), watch))
    with ThreadPoolExecutor(1) as closers:
        try:
            assert entered.wait(5)
            future = closers.submit(harness.serving.close, timeout=0.01)
            with pytest.raises(ExceptionGroup, match='shutdown is incomplete'):
                future.result(1)
            assert observer.is_alive()
        finally:
            release.set()
        harness.serving.close(timeout=5)
    assert not observer.is_alive() and not observer.emitters


def test_unexpected_dispatcher_exit_retires_emitters_and_clears_reported_coverage(watched_corpus):
    from tests._helpers.watching import wait_for

    harness = watched_corpus
    observer = harness.observers[0]
    # Simulate the dispatcher terminating independently of serving shutdown.
    # Its real emitters remain live until the watcher owner reclaims them.
    emitters = tuple(observer.emitters)
    observer.stopped_event.set()
    observer.event_queue.put_nowait(observer.stop_event)
    observer.join(timeout=1)
    assert not observer.is_alive() and any(emitter.is_alive() for emitter in emitters)
    wait_for(lambda: harness.receipts('watcher_failed'), timeout=7)
    wait_for(lambda: harness.serving.watchers.snapshot()['corpus']['state'] == 'not_running')
    assert harness.serving.watchers.snapshot()['corpus']['watch_count'] == 0
    assert all(not emitter.is_alive() for emitter in emitters)
    assert any('observer thread terminated' in row['error'] for row in harness.receipts('watcher_failed'))
