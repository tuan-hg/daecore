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


def _record_native_closes(monkeypatch):
    from watchdog.observers import read_directory_changes

    closed_handles, lock = [], threading.Lock()
    close_handle = read_directory_changes.close_directory_handle

    def recorded_close(handle):
        with lock:
            closed_handles.append(handle)
            # Close the real resource once; a regression must fail its count
            # assertion without closing a handle Windows may have reassigned.
            if closed_handles.count(handle) == 1:
                close_handle(handle)

    monkeypatch.setattr(read_directory_changes, 'close_directory_handle', recorded_close)
    return closed_handles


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
    closed_handles = []
    if native:
        from watchdog.observers.read_directory_changes import WindowsApiObserver

        from daecore.server import watch_events

        closed_handles = _record_native_closes(monkeypatch)
        create_observer = watch_events.create_observer

        def observer_factory():
            observer = create_observer()
            harness.observers.append(observer)
            return observer

        monkeypatch.setattr(watchdog.observers, 'Observer', WindowsApiObserver)
        monkeypatch.setattr(watch_events, 'create_observer', observer_factory)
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
    if native:
        assert closed_handles and len(closed_handles) == len(set(closed_handles))


@pytest.mark.skipif(os.name != 'nt', reason='Windows observer')
@pytest.mark.parametrize('cleanup_fails', [False, True])
def test_windows_cleanup_retries_failure_and_serializes_concurrent_stops(monkeypatch, tmp_path, cleanup_fails):
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import read_directory_changes

    from daecore.server import watch_events

    observer = watch_events.create_observer()
    observer.schedule(FileSystemEventHandler(), str(tmp_path))
    observer.start()
    emitter, = observer.emitters
    entered, release, second_entered = (threading.Event() for _ in range(3))
    closed_handles = _record_native_closes(monkeypatch)
    close_handle = read_directory_changes.close_directory_handle
    calls = 0

    def delayed_close(handle):
        nonlocal calls
        calls += 1
        if cleanup_fails and calls == 1:
            raise OSError('cleanup interrupted before release')
        entered.set()
        assert release.wait(5)
        close_handle(handle)

    def second_stop():
        second_entered.set()
        emitter.stop()

    monkeypatch.setattr(read_directory_changes, 'close_directory_handle', delayed_close)
    try:
        if cleanup_fails:
            with pytest.raises(OSError, match='cleanup interrupted before release'):
                emitter.stop()
        with ThreadPoolExecutor(2) as closers:
            try:
                first = closers.submit(emitter.stop)
                assert entered.wait(5)
                second = closers.submit(second_stop)
                assert second_entered.wait(5)
                with pytest.raises(TimeoutError):
                    second.result(timeout=0.1)
            finally:
                release.set()
            first.result(5)
            second.result(5)
        observer.stop()
        observer.join(timeout=5)
        assert not observer.is_alive() and not emitter.is_alive()
        assert calls == (2 if cleanup_fails else 1)
        assert len(closed_handles) == 1
    finally:
        release.set()
        observer.stop()
        observer.join(timeout=5)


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


@pytest.mark.parametrize('failure', ['none', 'cleanup', 'start'])
def test_a_stopped_corpus_observer_starts_again_without_a_restart(watched_corpus, monkeypatch, failure):
    from daecore.server import workspace_lifecycle
    from daecore.workspace.filesystem import inspect_root
    from daecore.workspace.probes import RootProbePool
    from daecore.workspace.registry import load_registry
    from tests._helpers.watching import wait_for

    harness = watched_corpus
    requests = []
    queue_coverage = workspace_lifecycle.WorkspaceLifecycle.queue_coverage

    def recorded(lifecycle):
        requests.append(lifecycle)
        queue_coverage(lifecycle)

    def ticking(until):
        def check():
            # The daemon's maintenance tick, as often as the wait polls.
            harness.serving.watchers.reconcile_corpus()
            return until()
        return check

    monkeypatch.setattr(RootProbePool, 'poll', lambda _pool, entries, **_kwargs: [
        (entry, inspect_root(entry.root_path, entry.root_identity)) for entry in entries])
    monkeypatch.setattr(workspace_lifecycle.WorkspaceLifecycle, 'queue_coverage', recorded)
    # The first ticks verify the workspace root and ask for coverage; after
    # them, only the observer's death can ask again.
    wait_for(ticking(lambda: requests and requests[0].verified_for_watching(load_registry().get('ws-test'))))
    requested = len(requests)
    original_start, original_stop = PollingObserver.start, PollingObserver.stop
    calls = {'start': 0, 'cleanup': 0}

    def start(observer):
        calls['start'] += 1
        if failure == 'start' and calls['start'] == 1:
            raise RuntimeError('dispatcher start failed')
        original_start(observer)

    def stop(observer):
        calls['cleanup'] += 1
        if failure == 'cleanup' and calls['cleanup'] == 1:
            raise OSError('observer cleanup interrupted')
        original_stop(observer)

    monkeypatch.setattr(PollingObserver, 'start', start)
    monkeypatch.setattr(PollingObserver, 'stop', stop)
    observer = harness.observers[0]
    observer.stopped_event.set()
    observer.event_queue.put_nowait(observer.stop_event)
    observer.join(timeout=1)
    wait_for(ticking(lambda: len(harness.receipts('watcher_started')) == 2), timeout=20)
    assert len(requests) > requested, 'the stopped observer did not ask for coverage'
    assert harness.observers[-1].is_alive()
    assert harness.serving.watchers.snapshot()['corpus']['state'] == 'active'
    # A stopped observer whose cleanup failed is retired before another starts.
    assert not observer.emitters
    failed = [row['error'] for row in harness.receipts('watcher_failed')]
    assert failed[0] == 'observer thread terminated'
    assert any('cleanup incomplete' in error for error in failed) is (failure == 'cleanup')
    assert any('dispatcher start failed' in error for error in failed) is (failure == 'start')


def test_each_restarted_corpus_observer_is_supervised_again(watched_corpus, monkeypatch):
    from daecore.server import workspace_lifecycle
    from daecore.workspace.filesystem import inspect_root
    from daecore.workspace.probes import RootProbePool
    from daecore.workspace.registry import load_registry
    from tests._helpers.watching import wait_for

    harness = watched_corpus
    lifecycles = []
    queue_coverage = workspace_lifecycle.WorkspaceLifecycle.queue_coverage

    def started():
        return len(harness.receipts('watcher_started'))

    def slow_to_return(lifecycle):
        lifecycles.append(lifecycle)
        before = started()
        queue_coverage(lifecycle)
        if threading.current_thread().name.startswith('daecore-watcher-supervisor'):
            # The stopped observer's supervisor returns only after its replacement started.
            wait_for(lambda: started() > before, timeout=15)

    def ticking(until):
        def check():
            harness.serving.watchers.reconcile_corpus()
            return until()
        return check

    monkeypatch.setattr(RootProbePool, 'poll', lambda _pool, entries, **_kwargs: [
        (entry, inspect_root(entry.root_path, entry.root_identity)) for entry in entries])
    monkeypatch.setattr(workspace_lifecycle.WorkspaceLifecycle, 'queue_coverage', slow_to_return)
    wait_for(ticking(lambda: lifecycles and lifecycles[0].verified_for_watching(load_registry().get('ws-test'))))
    for death in (1, 2):
        observer = harness.observers[-1]
        observer.stopped_event.set()
        observer.event_queue.put_nowait(observer.stop_event)
        observer.join(timeout=1)
        wait_for(ticking(lambda death=death: started() == death + 1), timeout=20)
        assert harness.observers[-1].is_alive()
