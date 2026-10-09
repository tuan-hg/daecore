"""Live native imports use consent, canonical-store authority, and owned queues."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from watchdog.events import FileCreatedEvent, FileDeletedEvent, FileModifiedEvent

from daecore.memory import native_import
from daecore.memory.native_providers import SOURCE_CLAUDE
from daecore.operations.context import current_operation_context
from daecore.operations.contract import Authority, Effect
from daecore.server import native_sync, watch_queues
from tests._helpers.watching import wait_for


@pytest.fixture
def native_events(watched_corpus, monkeypatch):
    harness = watched_corpus
    roots = [harness.root / 'docs' / name for name in ('native-a', 'native-b')]
    for root in roots:
        root.mkdir()
    sources = [native_import.NativeMemorySource(SOURCE_CLAUDE, root, (),
               f'imported:{SOURCE_CLAUDE}:test', workspace_id='ws-test', segment_key=str(i))
               for i, root in enumerate(roots)]
    from daecore.sync.consent import grant_install_sources

    grant_install_sources(sources, names={'ws-test': 'test'})

    def forbidden(*_args, **_kwargs):
        raise AssertionError('a live event ran full provider discovery')

    monkeypatch.setattr(native_import, 'discover_native_memory_sources', forbidden)
    harness.serving.watchers.reconcile_native_coverage()
    assert len(harness.observers) == 2
    return harness, sources


def native_file(source, name='feedback_choice.md'):
    path = source.path / name
    path.write_text('# A useful preference\n', encoding='utf-8')
    assert native_import.is_importable_native_memory_file(source.kind, path)
    return path


def test_both_observers_route_native_content_only_to_its_consented_store_owner(native_events, monkeypatch):
    from daecore.retrieval import delta

    harness, sources = native_events
    path = native_file(sources[0])
    calls = []

    def imported(_config, group, **kwargs):
        context = current_operation_context()
        assert context.descriptor.permits(Authority.CANONICAL_STORE, Effect.MUTATE)
        assert not context.descriptor.permits(Authority.INDEX_GENERATION, Effect.MUTATE)
        calls.append((group, kwargs))
        return native_import.NativeImportReport(records_imported=1, files_seen=1,
                                               stage_ms={'read': 1.25}, unchanged_replays=1)

    def forbidden(*_args, **_kwargs):
        raise AssertionError('native content entered corpus delta work')

    monkeypatch.setattr(native_import, 'import_native_memory_sources', imported)
    monkeypatch.setattr(delta, 'delta_update_for_file', forbidden)
    monkeypatch.setattr(delta, 'delta_update_discovered_file', forbidden)
    for observer in harness.observers:
        harness.emit(FileModifiedEvent(str(path)), observer=observer)
    wait_for(lambda: harness.receipts('native_memory_sync'))
    assert len(calls) == 1
    group, kwargs = calls[0]
    assert len(group) == 1 and group[0].path == sources[0].path
    assert group[0].files and group[0].files[0].path == path
    assert kwargs['complete_source_set'] is False
    assert kwargs['store'] is harness.serving.memory_store()
    assert kwargs['reconciliation'].positive_removed_paths == ()


@pytest.mark.parametrize('permanent', [False, True])
@pytest.mark.parametrize('failure', ['errors', 'transient_unavailable_sources'])
def test_native_overflow_retries_only_its_root_without_false_removal_or_recovery(native_events, monkeypatch, permanent, failure):
    harness, sources = native_events
    monkeypatch.setattr(watch_queues, 'NATIVE_CHANGE_QUEUE_LIMIT', 1)
    paths = [native_file(sources[0], name) for name in ('feedback_a.md', 'feedback_b.md')]
    attempts = []

    def imported(_config, group, **kwargs):
        attempts.append((group, kwargs))
        if permanent or len(attempts) == 1:
            return native_import.NativeImportReport(**{failure: ['source temporarily unreadable'] if failure == 'errors' else 1})
        return native_import.NativeImportReport(records_updated=2)

    monkeypatch.setattr(native_import, 'import_native_memory_sources', imported)
    harness.emit(*(FileCreatedEvent(str(path)) for path in paths), observer=harness.observers[1])
    if permanent:
        rows = wait_for(lambda: [row for row in harness.receipts('error')
                                if 'scope blocked' in row.get('error', '')])
        assert 'daecore restart' in rows[0]['error']
        assert not harness.receipts('native_watcher_recovered')
        assert len(attempts) == 3
    else:
        wait_for(lambda: harness.receipts('native_watcher_recovered'))
        assert len(attempts) == 2
    for group, kwargs in attempts:
        assert len(group) == 1 and group[0].path == sources[0].path
        assert kwargs['complete_source_set'] is False
        assert kwargs['reconciliation'].positive_removed_paths == ()


def test_a_size_refusal_finishes_the_scope_without_a_retry(native_events, monkeypatch):
    harness, sources = native_events
    monkeypatch.setattr(watch_queues, 'NATIVE_CHANGE_QUEUE_LIMIT', 1)
    paths = [native_file(sources[0], name) for name in ('feedback_a.md', 'feedback_b.md')]
    attempts = []

    def imported(_config, group, **_kwargs):
        attempts.append(group)
        return native_import.NativeImportReport(skipped=[f'{paths[0]}: over the limit for one file'])

    monkeypatch.setattr(native_import, 'import_native_memory_sources', imported)
    harness.emit(*(FileCreatedEvent(str(path)) for path in paths), observer=harness.observers[1])
    wait_for(lambda: harness.receipts('native_watcher_recovered'))
    # Retrying cannot shrink the file, so the scope finishes on its first pass.
    assert len(attempts) == 1
    assert not [row for row in harness.receipts('error') if 'scope blocked' in row.get('error', '')]
    named = [error for row in harness.receipts('native_memory_sync') for error in row['errors']]
    assert f'skipped: {paths[0]}: over the limit for one file' in named


def test_a_readable_source_deletion_carries_only_the_observed_removed_path(native_events, monkeypatch):
    harness, sources = native_events
    path = native_file(sources[0])
    path.unlink()
    removals = []

    def imported(_config, group, **kwargs):
        assert group[0].readable
        removals.append(kwargs['reconciliation'].positive_removed_paths)
        return native_import.NativeImportReport(records_withdrawn=1)

    monkeypatch.setattr(native_import, 'import_native_memory_sources', imported)
    harness.emit(FileDeletedEvent(str(path)), observer=harness.observers[1])
    wait_for(lambda: harness.receipts('native_memory_sync'))
    assert removals == [(path,)]


def test_native_store_sync_does_not_wait_for_corpus_index_work(native_events, monkeypatch):
    harness, sources = native_events
    path = native_file(sources[0])
    imported = threading.Event()

    def sync(*_args, **_kwargs):
        imported.set()
        return native_import.NativeImportReport()

    monkeypatch.setattr(native_import, 'import_native_memory_sources', sync)
    with harness.serving.index_updates():
        harness.emit(FileModifiedEvent(str(path)), observer=harness.observers[1])
        assert imported.wait(0.5), 'canonical memory import waited behind corpus indexing'


@pytest.mark.parametrize('finish', ['resume', 'disable', 'shutdown'])
def test_startup_import_honors_each_file_checkpoint_and_can_stop_while_deferred(native_events, monkeypatch, finish):
    from daecore import enablement as lifecycle
    from daecore.daemon.quiescence import get_quiescence_controller
    from daecore.sync import discovery

    harness, sources = native_events
    native_file(sources[0])
    entered, completed = threading.Event(), threading.Event()
    bodies = []

    def imported(_config, group, **kwargs):
        entered.set()
        try:
            with kwargs['mutation_scope'](group[0], group[0].files[0]):
                assert current_operation_context().descriptor.permits(Authority.CANONICAL_STORE, Effect.MUTATE)
                bodies.append(group[0].path)
            return native_import.NativeImportReport()
        finally:
            completed.set()

    monkeypatch.setattr(native_import, 'import_native_memory_sources', imported)
    monkeypatch.setattr(discovery, 'seconds_until_native_discovery', lambda: 86400)
    controller = get_quiescence_controller()
    controller.request_quiescence('foreground observation')
    try:
        harness.serving.run_background('native-startup-test', harness.serving.watchers.start_native)
        assert entered.wait(5)
        assert not completed.wait(0.05) and bodies == []
        assert controller.snapshot().active_units == ()
        if finish == 'resume':
            controller.reopen_after_failed_maintenance()
            assert completed.wait(2)
            assert bodies == [sources[0].path]
            wait_for(lambda: harness.receipts('native_memory_sync'))
            assert harness.receipts('native_memory_sync')[-1]['startup'] is True
        elif finish == 'disable':
            from daecore.operations.contract import Initiator
            from daecore.operations.runtime import operation_scope

            with operation_scope('daecore.cli.disable', initiator=Initiator.CLI):
                result, = lifecycle.disable(scope='user', reason='test shutdown')
                assert result.status == 'created'
            assert completed.wait(2)
            wait_for(lambda: harness.receipts('error'))
            assert bodies == []
            assert 'stopped by lifecycle state' in harness.receipts('error')[-1]['error']
        else:
            harness.serving.close(timeout=2)
            assert completed.is_set() and bodies == []
    finally:
        controller.reopen_after_failed_maintenance()


def test_daily_discovery_retries_an_incomplete_import_before_reading_its_watermark(native_events, monkeypatch):
    from daecore.sync import discovery

    harness, sources = native_events
    scans, imports, schedule_reads = [], [], []
    scheduled_next = threading.Event()

    def scan(**kwargs):
        assert kwargs == {'include_empty': True}
        scans.append(True)
        return sources

    def imported(_config, group, **kwargs):
        imports.append(tuple(source.path for source in group))
        if len(imports) == 2:
            assert discovery.read_native_discovery_state().last_complete_scan_at is not None
            return native_import.NativeImportReport(errors=['one file is unreadable'])
        return native_import.NativeImportReport()

    def schedule():
        schedule_reads.append(len(imports))
        if len(schedule_reads) == 1:
            return 0
        scheduled_next.set()
        return 86400

    monkeypatch.setattr(native_import, 'discover_native_memory_sources', scan)
    monkeypatch.setattr(native_import, 'import_native_memory_sources', imported)
    monkeypatch.setattr(discovery, 'seconds_until_native_discovery', schedule)
    monkeypatch.setattr(native_sync, 'NATIVE_DISCOVERY_RETRY_SECONDS', 0.01)
    harness.serving.watchers.start_native()
    assert scheduled_next.wait(5)
    assert len(scans) == 2 and schedule_reads == [1, 3]
    expected = tuple(source.path for source in sources)
    assert imports == [expected, expected, expected]
    assert discovery.read_native_discovery_state().last_complete_scan_at is not None
    assert {item.paths for item in discovery.read_native_discovery()} == {tuple(str(source.path) for source in sources)}
    assert len(harness.observers) == 2


def test_daily_discovery_defers_its_durable_write_during_foreground_observation(watched_corpus, monkeypatch):
    from daecore.daemon.quiescence import get_quiescence_controller
    from daecore.sync import discovery

    harness = watched_corpus
    scanned = threading.Event()

    def scan(**_kwargs):
        scanned.set()
        return []

    monkeypatch.setattr(native_import, 'discover_native_memory_sources', scan)
    monkeypatch.setattr(discovery, 'seconds_until_native_discovery', lambda: 0 if not discovery.discovery_path().exists() else 86400)
    monkeypatch.setattr(native_sync, 'NATIVE_DISCOVERY_RETRY_SECONDS', 0.01)
    controller = get_quiescence_controller()
    controller.request_quiescence('foreground observation')
    try:
        harness.serving.watchers.start_native()
        assert scanned.wait(5)
        assert not discovery.discovery_path().exists()
        controller.reopen_after_failed_maintenance()
        wait_for(lambda: discovery.read_native_discovery_state().last_complete_scan_at)
    finally:
        controller.reopen_after_failed_maintenance()


def test_an_off_policy_does_not_start_native_work_or_poll_the_daily_schedule(watched_corpus, monkeypatch):
    from daecore.daemon import sync_policy
    from daecore.sync import discovery

    def forbidden(*_args, **_kwargs):
        raise AssertionError('disabled automatic sync started native work')

    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=False))
    monkeypatch.setattr(native_import, 'refresh_consented_native_memory_sources', forbidden)
    monkeypatch.setattr(discovery, 'seconds_until_native_discovery', forbidden)
    watched_corpus.serving.watchers.start_native()
    watched_corpus.serving.close()
    assert len(watched_corpus.observers) == 1
    assert not watched_corpus.receipts('native_memory_sync')


@pytest.mark.parametrize('disable', [True, False])
def test_buffered_native_work_defers_for_observation_and_drops_only_on_disable(native_events, monkeypatch, disable):
    from daecore import enablement as lifecycle
    from daecore.daemon.quiescence import get_quiescence_controller
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    harness, sources = native_events
    path = native_file(sources[0])
    calls = []

    def imported(*_args, **_kwargs):
        calls.append(True)
        return native_import.NativeImportReport()

    monkeypatch.setattr(native_import, 'import_native_memory_sources', imported)
    controller = get_quiescence_controller()
    controller.request_quiescence('foreground observation')
    try:
        harness.emit(FileModifiedEvent(str(path)), observer=harness.observers[1])
        wait_for(lambda: harness.serving.watchers.snapshot()['native_memory']['oldest_deferred_age_seconds'] is not None)
        assert calls == []
        if disable:
            with operation_scope('daecore.cli.disable', initiator=Initiator.CLI):
                result, = lifecycle.disable(scope='user', reason='test shutdown')
                assert result.status == 'created'
        controller.reopen_after_failed_maintenance()
        wait_for(lambda: harness.serving.watchers.snapshot()['native_memory']['oldest_deferred_age_seconds'] is None)
        if disable:
            assert calls == [] and not harness.receipts('native_memory_sync')
        else:
            wait_for(lambda: harness.receipts('native_memory_sync'))
            assert calls == [True]
    finally:
        controller.reopen_after_failed_maintenance()
