"""A blocked agent folder must leave the lifecycle tick and consent enforcement usable."""
from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import watchdog.observers
from watchdog.observers.polling import PollingEmitter, PollingObserver

from daecore.daemon import sync_policy
from daecore.daemon_process import stop, watch
from daecore.memory import consent, native_import
from daecore.memory.native_providers import SOURCE_CLAUDE
from daecore.server.lifecycle import ServingContext, get_context
from daecore.sync.consent import grant_install_sources
from tests._helpers.serving_index import config_for_index
from tests._helpers.two_workspaces import two_workspace_service


def _grant(root):
    root.mkdir()
    name = root.name
    source = native_import.NativeMemorySource(
        SOURCE_CLAUDE, root, (), f'imported:{SOURCE_CLAUDE}:{name}', workspace_id='ws-' + name,
    )
    grant_install_sources([source], names={source.workspace_id: name})
    return source


def _revoke(source):
    with consent.consent_write_guard():
        entries = consent.consent_state()
        entries[source.consent_key].update(enabled=False, lifecycle='disconnected', disconnected_at=consent.utc_timestamp())
        consent.save_consent_entries(entries)


@pytest.fixture
def running(tmp_path, monkeypatch):
    observers = []

    def observer():
        observers.append(PollingObserver(timeout=0.05))
        return observers[-1]

    monkeypatch.setattr(watchdog.observers, 'Observer', observer)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))
    with ServingContext(config_for_index(tmp_path / 'index.db')) as serving:
        first = _grant(tmp_path / 'first')
        serving.watchers.reconcile_native_coverage()
        second = _grant(tmp_path / 'second')
        yield serving, observers[0], first, second
    assert all(not item.is_alive() and not item.emitters for item in observers)


@contextmanager
def _blocked(monkeypatch, stage, root):
    owner, name = (Path, 'resolve') if stage == 'resolve' else (PollingObserver, 'schedule')
    original = getattr(owner, name)
    entered, release = threading.Event(), threading.Event()
    calls = []

    def blocked(*args, **kwargs):
        candidate = args[0] if stage == 'resolve' else args[2]
        if Path(candidate) == root:
            calls.append(candidate)
            entered.set()
            if not release.wait(15):
                raise TimeoutError('test did not release the folder')
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, blocked)
    try:
        yield entered, calls
    finally:
        release.set()


@contextmanager
def _ticks(serving, monkeypatch, pidfile):
    polls = []
    finished = threading.Event()

    def config_poll():
        polls.append('config')
        if polls.count('config') >= 4:
            finished.set()

    config = SimpleNamespace(dispatch_scope=None, poll=config_poll)
    monkeypatch.setattr('daecore.server.lifecycle.get_context', lambda: serving)
    monkeypatch.setattr('daecore.server.config_observer.start_config_observer', lambda **_: config)
    monkeypatch.setattr(serving.watchers, 'reconcile_corpus', lambda **_: polls.append('corpus'))
    monkeypatch.setattr(stop, 'shutdown_daemon_if_lifecycle_fenced', lambda _pidfile: False)
    stopped = watch.start_lifecycle_watcher(pidfile, listener_failed=threading.Event())
    try:
        yield polls, finished
    finally:
        stopped.set()


@pytest.mark.parametrize('stage', ['resolve', 'schedule'])
def test_slow_folder_does_not_hold_the_tick_or_restore_revoked_consent(running, monkeypatch, stage, tmp_path):
    serving, observer, first, second = running
    with _blocked(monkeypatch, stage, second.path) as (entered, calls):
        with _ticks(serving, monkeypatch, tmp_path / 'daemon.pid') as (polls, finished):
            assert entered.wait(5)
            assert finished.wait(8)
            assert polls[:8] == ['corpus', 'config'] * 4 and len(calls) == 1
            _revoke(second)
            routes = serving.watchers._native._sources
            assert routes.takes(first.path / 'feedback_choice.md')
            assert not routes.takes(second.path / 'feedback_choice.md')
    serving._work.wait_idle(timeout=5, include_supervisors=False)
    assert {emitter.watch.path for emitter in observer.emitters} == {str(first.path)}
    status = serving.watchers.snapshot()['native_memory']
    assert status['watch_count'] == status['requested_watch_count'] == 1
    third = _grant(first.path.parent / 'third')
    serving.watchers.request_native_coverage()
    serving._work.wait_idle(timeout=5, include_supervisors=False)
    assert {emitter.watch.path for emitter in observer.emitters} == {str(first.path), str(third.path)}


def test_first_registration_cannot_publish_consent_revoked_during_start(tmp_path, monkeypatch):
    observers = []
    original = PollingObserver.start
    source = _grant(tmp_path / 'initial')

    def start(observer):
        original(observer)
        observers.append(observer)
        _revoke(source)

    monkeypatch.setattr(PollingObserver, 'start', start)
    monkeypatch.setattr(watchdog.observers, 'Observer', PollingObserver)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))
    with ServingContext(config_for_index(tmp_path / 'index.db')) as serving:
        serving.watchers.reconcile_native_coverage()
        assert len(observers) == 1
        assert not observers[0].is_alive() and not observers[0].emitters
        assert serving.watchers.snapshot()['native_memory']['state'] == 'not_running'


def test_unreadable_consent_retains_coverage_but_an_empty_ledger_removes_it(running):
    serving, observer, first, _second = running
    path = consent.consent_path()
    path.write_text('{', encoding='utf-8')
    serving.watchers.reconcile_native_coverage()
    assert {emitter.watch.path for emitter in observer.emitters} == {str(first.path)}
    assert not serving.watchers._native._sources.takes(first.path / 'feedback_choice.md')
    consent.save_consent_entries({})
    serving.watchers.reconcile_native_coverage()
    assert not observer.emitters


def test_uncertain_root_preserves_its_emitter_until_consent_changes(running, monkeypatch):
    serving, observer, first, second = running
    resolve = Path.resolve

    def denied(path, *args, **kwargs):
        if path == first.path:
            raise PermissionError('volume temporarily unavailable')
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'resolve', denied)
    serving.watchers.reconcile_native_coverage()
    assert {item.watch.path for item in observer.emitters} == {str(first.path), str(second.path)}
    _revoke(first)
    serving.watchers.reconcile_native_coverage()
    assert {item.watch.path for item in observer.emitters} == {str(second.path)}


def test_replacing_consent_at_the_same_size_and_time_invalidates_old_routes(running):
    serving, _observer, _first, second = running
    routes = serving.watchers._native._sources
    assert routes.takes(second.path / 'feedback_choice.md')
    ledger = consent.consent_path()
    original = ledger.stat()
    entries = consent.consent_state()
    entry = entries[second.consent_key]
    [path] = entry['source_paths']
    changed = str(second.path.with_name('thirds'))
    entry['source_paths'] = [changed]
    entry['source_segments'] = {changed: entry['source_segments'][path]}
    consent.save_consent_entries(entries)
    os.utime(ledger, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert ledger.stat().st_size == original.st_size
    assert ledger.stat().st_mtime_ns == original.st_mtime_ns
    assert not routes.takes(second.path / 'feedback_choice.md')
    assert routes.takes(second.path.with_name('thirds') / 'feedback_choice.md')


def test_stop_during_emitter_start_keeps_ownership_until_retry(running, monkeypatch):
    serving, observer, _, second = running
    entered, release = threading.Event(), threading.Event()
    start = PollingEmitter.on_thread_start

    def delayed(emitter):
        if Path(emitter.watch.path) == second.path:
            entered.set()
            assert release.wait(10)
        start(emitter)

    monkeypatch.setattr(PollingEmitter, 'on_thread_start', delayed)
    with ThreadPoolExecutor(2) as executor:
        try:
            executor.submit(serving.watchers.request_native_coverage).result(timeout=3)
            assert entered.wait(5)
            closing = executor.submit(serving.close, timeout=0.05)
            with pytest.raises(ExceptionGroup, match='shutdown is incomplete'):
                closing.result(timeout=2)
            assert observer.is_alive()
        finally:
            release.set()
    serving.close(timeout=5)
    assert not observer.is_alive() and not observer.emitters


def test_the_tick_goes_on_to_watch_the_workspaces_whose_folders_it_checked(tmp_path, monkeypatch):
    """With the real settings observer: a stand-in can keep a method the tick calls after the observer lost it."""
    with two_workspace_service(tmp_path, monkeypatch) as service:
        monkeypatch.setattr('daecore.server.lifecycle.get_context', lambda: service.serving)
        monkeypatch.setattr(stop, 'shutdown_daemon_if_lifecycle_fenced', lambda _pidfile: False)
        # The first tick asks for the checks. Only a later one, which has the observer, takes in their answers.
        stopped = watch.start_lifecycle_watcher(tmp_path / 'daemon.pid', listener_failed=threading.Event())
        try:
            deadline = time.monotonic() + 30
            while service.watched < 2 and time.monotonic() < deadline:
                time.sleep(.05)
        finally:
            stopped.set()
        assert service.watchers.snapshot()['corpus']['state'] == 'active'
        assert service.watched == 2


@pytest.mark.usefixtures('isolated_daecore_home')
def test_watcher_retries_each_observation_and_reports_each_failure_once(monkeypatch, caplog, tmp_path):
    serving = get_context()
    callbacks = []
    native = []
    config_polls = []
    starts = []
    baseline = object()
    dispatch = object()
    recovered = threading.Event()

    def corpus(*, on_available):
        callbacks.append(on_available)
        if len(callbacks) in (1, 2, 4):
            raise PermissionError('private source')

    def poll_config():
        config_polls.append(True)
        if len(config_polls) < 3:
            raise ValueError('private configuration')
        if len(config_polls) == 4:
            recovered.set()

    def construct(*, serving, baseline_doc):
        starts.append(baseline_doc)
        if len(starts) == 1:
            raise OSError('private load error')
        return SimpleNamespace(dispatch_scope=dispatch, poll=poll_config)

    monkeypatch.setattr(serving.watchers, 'reconcile_corpus', corpus)
    monkeypatch.setattr(serving.watchers, 'reconcile_native_coverage', lambda: native.append(True))
    monkeypatch.setattr('daecore.server.config_observer.start_config_observer', construct)
    monkeypatch.setattr(stop, 'shutdown_daemon_if_lifecycle_fenced', lambda _pidfile: False)
    stopped = watch.start_lifecycle_watcher(tmp_path / 'daemon.pid', listener_failed=threading.Event(),
                                            baseline_doc=baseline)
    try:
        assert recovered.wait(30)
    finally:
        stopped.set()
    serving._work.wait_idle(timeout=5, include_supervisors=False)
    assert starts == [baseline, baseline]
    assert callbacks == [None, None, dispatch, dispatch, dispatch]
    assert len(native) == 5 and len(config_polls) == 4
    _check_recovery_warnings(caplog)


def _check_recovery_warnings(caplog):
    warnings = [r.getMessage() for r in caplog.records if r.name == 'daecore.daemon_process.watch']
    assert sum('observe corpus' in row for row in warnings) == 2
    assert sum('observe configuration' in row for row in warnings) == 1
    assert all('private' not in row for row in warnings)
