"""Filesystem events reach one owned queue with current workspace authority."""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import pytest
from watchdog.events import (
    DirDeletedEvent,
    FileCreatedEvent,
    FileDeletedEvent,
    FileModifiedEvent,
    FileMovedEvent,
)

from daecore.corpus_pause import clear_corpus_pause, latch_corpus_pause
from daecore.retrieval import delta as delta_module
from daecore.retrieval import freshness
from daecore.server import watch_events, watch_queues
from daecore.workspace.config_transaction import set_workspace_disabled
from daecore.workspace.registry import load_registry
from tests._helpers.broken_stream import BROKEN_STREAM_ERRORS, BrokenStream
from tests._helpers.watching import OVERFLOW_QUIET_MS, wait_for


def write_document(harness, name='guide.md'):
    path = harness.root / 'docs' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('# Guide\n', encoding='utf-8')
    return path


def idle(harness):
    state = harness.serving.watchers.snapshot()['corpus']
    return state['queue_depth'] == state['inflight'] == state['dirty_scopes'] == 0


def test_event_waits_for_the_first_root_probe(watched_corpus, deltas):
    harness = watched_corpus
    service = harness.serving.watchers
    service.reconcile_corpus()
    path = write_document(harness)
    harness.emit(FileCreatedEvent(str(path)))
    wait_for(lambda: service.snapshot()['corpus']['oldest_deferred_age_seconds'] is not None)
    assert not deltas

    def drained():
        service.reconcile_corpus()
        return bool(deltas) and idle(harness)

    wait_for(drained, timeout=10)
    assert [item[1] for item in deltas] == [path]


@pytest.fixture
def deltas(monkeypatch):
    calls = []

    def delta(config, path, **_kwargs):
        calls.append((config.workspace_id, Path(path), threading.get_ident()))
        return {'action': 'modified', 'source_path': path.relative_to(config.repo_root).as_posix(),
                'inserted': 0, 'deleted': 0, 'unchanged': 3, 'chunk_count': 3}

    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    return calls


def test_a_file_update_receipt_says_where_its_time_went(watched_corpus, monkeypatch):
    """Later work is measured by this log: the stages must cover the whole update, with no time counted twice."""
    from daecore.stage_timings import FILE_UPDATE_STAGES, stage

    def delta(config, path, **_kwargs):
        with stage('structure'):
            time.sleep(0.03)
            with stage('read'):
                time.sleep(0.03)
        with stage('query_embedding'):  # a tool call's stage: uncounted here, so its time is `other`
            time.sleep(0.03)
        return {'action': 'modified', 'source_path': path.relative_to(config.repo_root).as_posix(),
                'inserted': 0, 'deleted': 0, 'unchanged': 3, 'chunk_count': 3}

    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    path = write_document(watched_corpus)
    watched_corpus.emit(FileModifiedEvent(str(path)))
    row = wait_for(lambda: watched_corpus.receipts('modified'))[0]
    stages = row['stage_ms']
    assert set(stages) == set(FILE_UPDATE_STAGES)
    assert min(stages['structure'], stages['read'], stages['other']) >= 20
    # `duration_ms` is cut to a whole millisecond and each stage is rounded to a tenth.
    assert abs(sum(stages.values()) - row['duration_ms']) <= 2


def test_an_index_fault_halts_live_reindex_while_its_generation_is_published(watched_corpus, deltas):
    """Edits are consumed, never applied: the operator's `daecore refresh --all` inventories them again."""
    from daecore.server.change_queue import QueueOutcome
    from daecore.storage.index.generations import generation_token

    harness = watched_corpus
    path = write_document(harness)
    service = harness.serving.watchers
    config = service._config_for_event_path(path)
    assert config is not None
    queues = service._watch_queues
    fault = 'Index vectors were embedded under another release.'
    # A report about a generation other than the published one halts nothing.
    harness.serving.readiness.record_index_fault((-2, 0.0, -2), fault)
    assert queues._apply_corpus_queued_event(str(path), 'ws-test', config) is QueueOutcome.APPLIED
    harness.serving.readiness.record_index_fault(generation_token(config.index_path), fault)
    assert queues._apply_corpus_queued_event(str(path), 'ws-test', config) is QueueOutcome.DROP
    assert queues._recover_corpus_scope('ws-test', config) is QueueOutcome.DROP
    assert [item[1] for item in deltas] == [path]


def test_generation_contention_defers_delta_without_an_error_receipt(watched_corpus, deltas, capsys):
    from daecore.server.change_queue import QueueOutcome
    from daecore.storage.index.generations import generation_lease

    harness = watched_corpus
    path = write_document(harness)
    service = harness.serving.watchers
    config = service._config_for_event_path(path)
    assert config is not None
    with generation_lease(config.index_path):
        assert service._watch_queues._apply_corpus_queued_event(str(path), 'ws-test', config) is QueueOutcome.DEFER
    assert not deltas and not harness.receipts('error')
    assert 'delta failed' not in capsys.readouterr().err


@pytest.mark.parametrize('watched_corpus', [60000], indirect=True)
def test_one_worker_coalesces_paths_and_shutdown_drains_the_pending_batch(watched_corpus, deltas):
    harness = watched_corpus
    a, b = write_document(harness, 'a.md'), write_document(harness, 'b.md')
    harness.emit(*(FileModifiedEvent(str(path)) for path in (a, a, a, b)))
    assert deltas == []
    assert harness.serving.watchers.snapshot()['corpus']['queue_depth'] == 2
    harness.serving.close()
    assert [path for _scope, path, _thread in deltas] == [a, b]
    assert {scope for scope, _path, _thread in deltas} == {'ws-test'}
    workers = {thread for _scope, _path, thread in deltas}
    assert len(workers) == 1 and threading.get_ident() not in workers
    assert len(harness.receipts('modified')) == 2


@pytest.mark.parametrize('relative', ['notes.md', '.daecoreignore', 'docs/drafts/deep/private.md'])
def test_unowned_and_excluded_paths_do_no_delta_work(watched_corpus, deltas, relative):
    path = watched_corpus.root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('unchanged source policy', encoding='utf-8')
    watched_corpus.emit(FileModifiedEvent(str(path)), FileDeletedEvent(str(path)))
    watched_corpus.serving.close()
    assert deltas == []
    assert not watched_corpus.receipts('modified')


def _store_declared_file(index_path, rel_path: str) -> None:
    """Record in the index what a build that parsed ``rel_path`` under the `docs` declaration leaves."""
    from contextlib import closing

    from daecore.storage.index import connections, ingestion_reports
    from tests._helpers.serving_index import generation_lease_when_free

    def entry(kind, **fields):
        return ingestion_reports.IngestionReportEntry(
            workspace_id='ws-test', entry_kind=kind, source_name='docs', source_path=rel_path,
            origin='declared', **fields)

    with generation_lease_when_free(index_path), closing(connections.open_db(index_path)) as conn:
        ingestion_reports.begin_ingestion_report(
            conn, workspace_id='ws-test', admission_snapshot_sha256=None, ignore_sha256=None,
            source_manifest_sha256='a' * 64, enumeration_complete=True, enumeration_error=None,
            directories_seen=1, files_seen=1, prototype_fingerprint=None, embedder_fingerprint=None,
        )
        ingestion_reports.upsert_ingestion_entries(conn, [
            entry('admission', reason='declared source', verdict='admit', stage='declared'),
            entry('parser', reason='parsed', parser_disposition='parsed', chunk_count=1,
                  input_content_sha256='b' * 64),
        ])
        ingestion_reports.finalize_ingestion_report(conn, 'ws-test')
        conn.commit()


def test_a_declared_file_of_any_suffix_is_updated_live(watched_corpus, deltas):
    # The `docs` declaration takes every file directly inside it, and a build
    # indexes `module.py` as text; an edit and a deletion reach the same update.
    path = watched_corpus.root / 'docs' / 'module.py'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('"""A module the docs folder declares."""\n', encoding='utf-8')
    watched_corpus.emit(FileModifiedEvent(str(path)))
    wait_for(lambda: deltas)
    # The stand-in update stores nothing, so record what a real one leaves: the index holds the file.
    _store_declared_file(watched_corpus.serving.config().index_path, 'docs/module.py')
    path.unlink()
    watched_corpus.emit(FileDeletedEvent(str(path)))
    wait_for(lambda: len(deltas) == 2)
    assert [item[1] for item in deltas] == [path, path]


def test_unmodified_projection_keeps_the_reader_and_skips_delta_and_admission(watched_corpus, monkeypatch):
    harness = watched_corpus
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    path = write_document(harness)
    reader = harness.serving.searcher(allow_build=False)
    assert reader is not None
    no_op = {'action': 'no_chunks', 'source_path': 'docs/guide.md', 'inserted': 0,
             'deleted': 0, 'unchanged': 3, 'chunk_count': 3, 'content_unchanged': True}
    monkeypatch.setattr(delta_module, 'unchanged_source_projection', lambda *_args: no_op)

    def forbidden(*_args, **_kwargs):
        raise AssertionError('unchanged bytes reached delta or admission')

    monkeypatch.setattr(delta_module, 'delta_update_for_file', forbidden)
    monkeypatch.setattr(delta_module, 'delta_update_discovered_file', forbidden)
    harness.emit(FileModifiedEvent(str(path)))
    row = wait_for(lambda: harness.receipts('no_chunks'))[0]
    assert row['content_unchanged'] is True and row['unchanged'] == 3
    assert row['inserted'] == row['deleted'] == 0
    assert harness.serving.searcher(allow_build=False) is reader


@pytest.mark.parametrize('first_fails', [True, False])
def test_startup_replay_claim_is_used_only_by_its_first_attempt(watched_corpus, monkeypatch, first_fails):
    harness = watched_corpus
    path = write_document(harness)
    attempts = []

    def delta(_config, _path, **_kwargs):
        attempts.append(_path)
        if first_fails and len(attempts) == 1:
            raise OSError('temporary file lock')
        return {'action': 'modified', 'source_path': 'docs/guide.md', 'inserted': 1,
                'deleted': 0, 'unchanged': 0, 'chunk_count': 1}

    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    harness.restart()
    first = wait_for(lambda: harness.receipts('modified'))[0]
    assert first.get('replay', False) is (not first_fails)
    assert 'content_unchanged' not in first
    if first_fails:
        assert 'temporary file lock' in harness.receipts('error')[0]['error']
    sweep = harness.receipts('watcher_sweep')[-1]
    assert sweep['replay_count'] == sweep['enumerated'] == 1
    assert set(sweep['substages']) == {'enumeration_ms', 'stat_ms', 'compare_ms', 'enqueue_ms'}
    path.write_text('# New guide\n', encoding='utf-8')
    harness.emit(FileModifiedEvent(str(path)))
    live = wait_for(lambda: len(harness.receipts('modified')) == 2)
    assert live and 'replay' not in harness.receipts('modified')[-1]


def test_a_routing_refusal_releases_the_startup_claim(watched_corpus, monkeypatch, deltas):
    from types import SimpleNamespace

    from daecore.daemon import sync_policy

    harness = watched_corpus
    path = write_document(harness)
    policy = {'automatic': True}
    sweep = freshness.files_changed_since_indexed

    def swept(config):
        report = sweep(config)
        policy['automatic'] = False
        return report

    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=policy['automatic']))
    monkeypatch.setattr(freshness, 'files_changed_since_indexed', swept)
    harness.restart()
    assert harness.receipts('watcher_sweep')[-1]['replay_count'] == 1
    assert deltas == []
    policy['automatic'] = True
    harness.emit(FileModifiedEvent(str(path)))
    row = wait_for(lambda: harness.receipts('modified'))[0]
    assert 'replay' not in row


@pytest.mark.parametrize('overflow', [False, True])
def test_a_discarded_startup_event_cannot_tag_a_later_live_edit_as_replay(watched_corpus, monkeypatch, deltas, overflow):
    harness = watched_corpus
    if overflow:
        monkeypatch.setattr(watch_queues, 'CORPUS_CHANGE_QUEUE_LIMIT', 1)
    paths = [write_document(harness, name) for name in ('a.md', 'b.md')]
    latch_corpus_pause(scope='ws-test', reason='passage_geometry_drift', detail='old geometry', required_action='daecore refresh --all')
    harness.restart()
    wait_for(lambda: idle(harness))
    assert deltas == []
    clear_corpus_pause(scope='ws-test')
    harness.emit(*(FileModifiedEvent(str(path)) for path in paths))
    wait_for(lambda: len(harness.receipts('modified')) == 2)
    assert all('replay' not in row for row in harness.receipts('modified'))


@pytest.mark.parametrize('overflow', [False, True])
def test_config_pause_retains_work_and_a_disabled_workspace_drops_it(watched_corpus, monkeypatch, deltas, overflow):
    harness = watched_corpus
    if overflow:
        monkeypatch.setattr(watch_queues, 'CORPUS_CHANGE_QUEUE_LIMIT', 1)
    latch_corpus_pause(scope='ws-test', reason='global_config_invalid', detail='invalid authority', required_action='repair configuration')
    paths = [write_document(harness, name) for name in ('a.md', 'b.md')]
    harness.emit(*(FileCreatedEvent(str(path)) for path in paths))
    wait_for(lambda: harness.serving.watchers.snapshot()['corpus']['oldest_deferred_age_seconds'] is not None)
    assert deltas == []
    set_workspace_disabled('ws-test', True)
    wait_for(lambda: idle(harness))
    assert deltas == []
    clear_corpus_pause(scope='ws-test')
    set_workspace_disabled('ws-test', False)
    # Re-enabling requires one successful scoped publication before deltas may
    # serve again. This queue test models that completion; build tests exercise it.
    from daecore.workspace.availability import mark_caught_up
    from daecore.workspace.registry import load_registry

    assert mark_caught_up(load_registry().get('ws-test'))
    # A real edit: an unchanged file's event is dropped once two seconds have passed.
    paths[0].write_text('# Guide, edited\n', encoding='utf-8')
    harness.emit(FileModifiedEvent(str(paths[0])))
    wait_for(lambda: harness.receipts('modified'))
    assert [path for _scope, path, _thread in deltas] == [paths[0]]


@pytest.mark.parametrize('watched_corpus', [OVERFLOW_QUIET_MS], indirect=True)
@pytest.mark.parametrize('overflow', [False, True])
def test_repairing_a_config_pause_applies_retained_work(watched_corpus, monkeypatch, deltas, overflow):
    harness = watched_corpus
    if overflow:
        monkeypatch.setattr(watch_queues, 'CORPUS_CHANGE_QUEUE_LIMIT', 1)
    latch_corpus_pause(scope='ws-test', reason='global_config_invalid', detail='invalid authority', required_action='repair configuration')
    paths = [write_document(harness, name) for name in ('a.md', 'b.md')]
    harness.emit(*(FileCreatedEvent(str(path)) for path in paths))
    wait_for(lambda: harness.serving.watchers.snapshot()['corpus']['oldest_deferred_age_seconds'] is not None)
    assert deltas == []
    clear_corpus_pause(scope='ws-test')
    wait_for(lambda: len(harness.receipts('modified')) == 2)
    assert {path for _scope, path, _thread in deltas} == set(paths)
    if overflow:
        # Recovery is published after the final modified receipt, by the worker.
        wait_for(lambda: harness.receipts('watcher_recovered'))
    assert bool(harness.receipts('watcher_recovered')) is overflow


@pytest.mark.parametrize('event_type', [FileDeletedEvent, DirDeletedEvent])
def test_identity_gate_rearms_after_deletion_even_if_bytes_and_mtime_repeat(watched_corpus, deltas, event_type):
    harness = watched_corpus
    path = write_document(harness)
    aged = path.stat().st_mtime - 60
    os.utime(path, (aged, aged))
    harness.emit(FileModifiedEvent(str(path)))
    wait_for(lambda: len(deltas) == 1 and idle(harness))
    harness.emit(FileModifiedEvent(str(path)))
    assert idle(harness) and len(deltas) == 1
    harness.emit(event_type(str(path if event_type is FileDeletedEvent else path.parent)))
    wait_for(lambda: idle(harness))
    before = len(deltas)
    harness.emit(FileModifiedEvent(str(path)))
    wait_for(lambda: len(deltas) == before + 1)
    assert deltas[-1][1] == path


def test_fresh_same_size_saves_are_not_lost_to_coarse_file_timestamps(watched_corpus, deltas):
    harness = watched_corpus
    path = write_document(harness)
    harness.emit(FileModifiedEvent(str(path)))
    wait_for(lambda: len(deltas) == 1 and idle(harness))
    harness.emit(FileModifiedEvent(str(path)))
    wait_for(lambda: len(deltas) == 2)


def test_move_removes_the_old_path_and_indexes_the_new_path(watched_corpus, deltas):
    harness = watched_corpus
    old = write_document(harness, 'old.md')
    new = old.with_name('new.md')
    old.rename(new)
    harness.emit(FileMovedEvent(str(old), str(new)))
    wait_for(lambda: len(deltas) == 2)
    assert [path for _scope, path, _thread in deltas] == [old, new]


@pytest.mark.parametrize('callback_fails', [False, True])
def test_returned_workspace_transition_retries_until_the_rebuild_is_accepted(watched_corpus, callback_fails):
    harness = watched_corpus
    rebuilds = []

    def observed():
        # The first sample records the root's identity: a revision of its own
        # that rightly asks for another catch-up, so settle it first.
        harness.serving.watchers.reconcile_corpus(on_available=None)
        return bool(load_registry().get('ws-test').root_identity)

    wait_for(observed, timeout=15.0)
    set_workspace_disabled('ws-test', True)
    harness.serving.watchers.reconcile_corpus(on_available=rebuilds.append)
    set_workspace_disabled('ws-test', False)
    assert harness.serving.watchers.reconcile_corpus(on_available=None) is None
    if callback_fails:
        def failed(scope):
            raise OSError('configuration observer not ready')
        assert harness.serving.watchers.reconcile_corpus(on_available=failed) is None
    def dispatched():
        harness.serving.watchers.reconcile_corpus(on_available=rebuilds.append)
        return bool(rebuilds)

    wait_for(dispatched)
    assert harness.serving.watchers.reconcile_corpus(on_available=rebuilds.append) is None
    assert rebuilds == ['ws-test']


def test_an_import_leaving_a_record_pending_removal_asks_for_its_second_look(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from daecore.memory import native_import
    from daecore.server.native_sync import NativeSync

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    source = native_import.NativeMemorySource('codex', tmp_path / 'codex', (), 'imported:codex')
    other = native_import.NativeMemorySource('claude-code', tmp_path / 'claude', (), 'imported:claude-code')
    pending = iter([{source.path}, set(), {source.path}])

    def import_sources(_config, _sources, **_kwargs):
        waiting = next(pending)
        return native_import.NativeImportReport(
            records_imported=0, records_updated=0, records_withdrawn=0,
            records_pending_removal=len(waiting), pending_removal_sources=waiting, transient_unavailable_sources=0,
            skipped_unchanged=0, errors=[], stage_ms={}, unchanged_replays=0,
        )

    monkeypatch.setattr(native_import, 'import_native_memory_sources', import_sources)
    monkeypatch.setattr(native_import, 'refresh_native_memory_source', lambda source: source)
    serving = SimpleNamespace(
        memory_store=lambda: None,
        config=lambda: SimpleNamespace(live_reindex=SimpleNamespace(quiet_window_ms=50)),
    )
    owed = []
    sync = NativeSync(serving, threading.Event(), on_pending_removal=owed.append)

    sync.sync_sources(None, [source, other], startup=False)
    sync.sync_sources(None, [source, other], startup=False)
    sync.apply_event(source.path / 'MEMORY.md', (source,))

    # The scheduled pass and the file event each left a record waiting in one
    # source, which alone is owed a look; the clean pass owes nothing.
    assert [list(sources) for sources in owed] == [[source], [source]]


def test_the_second_look_waits_on_the_native_queue_and_runs_under_admission(monkeypatch, tmp_path):
    import contextlib
    import time
    from types import SimpleNamespace

    from daecore.daemon import quiescence
    from daecore.memory import native_import

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    units = []

    @contextlib.contextmanager
    def admitted(name, **_kwargs):
        units.append(name)
        yield True

    monkeypatch.setattr(quiescence, 'background_mutation_unit', admitted)
    looks = []
    native = SimpleNamespace(apply_event=lambda path, sources: looks.append((path, sources, list(units))) or True)
    config = SimpleNamespace(live_reindex=SimpleNamespace(quiet_window_ms=50, max_wait_ms=100))
    queues = watch_queues.WatchQueues(SimpleNamespace(), SimpleNamespace(config=lambda: config),
                                      stopping=threading.Event(), native_sync=native, mutation=None)
    source = native_import.NativeMemorySource('codex', tmp_path, (), 'imported:codex')

    queues.recheck_native_removals([source])
    queue = queues.native_queue(config)
    try:
        assert queue.drain_ready(now=time.monotonic() + watch_queues.NATIVE_REMOVAL_RECHECK_SECONDS - 1) == 0
        assert queue.drain_ready(now=time.monotonic() + watch_queues.NATIVE_REMOVAL_RECHECK_SECONDS + 1) == 1
    finally:
        queue.close()
    # The look rereads the existing source folder, which never counts as a deletion by itself.
    assert looks == [(tmp_path, (source,), ['native-memory-sync'])]


class NativeSyncEventShapeTests:
    """The built event must pass the reindex_events schema.

    The validator drops a non-conforming event silently by design, so the
    native synchronization path must publish a valid receipt.
    """

    @staticmethod
    def _report():
        from daecore.memory.native_import import NativeImportReport
        return NativeImportReport(
            records_imported=1,
            records_updated=2,
            records_withdrawn=0,
            records_pending_removal=0,
            transient_unavailable_sources=0,
            skipped_unchanged=3,
            errors=[],
            stage_ms={'read': 1.25, 'parse': 0.5, 'compare': 2.0},
            unchanged_replays=1,
        )

    def test_count_reports_produce_schema_valid_events(self, monkeypatch, tmp_path):
        import json
        from types import SimpleNamespace

        from daecore.memory import native_import
        from daecore.observability.query_log import reindex_log_path
        from daecore.observability.semconv import validate_event_record
        from daecore.server.native_sync import NativeSync

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setattr(
            native_import, 'import_native_memory_sources',
            lambda *args, **kwargs: self._report(),
        )
        sync = NativeSync(SimpleNamespace(memory_store=lambda: None), threading.Event())
        source = native_import.NativeMemorySource('codex', tmp_path, (), 'imported:codex')
        assert sync.sync_sources(None, [source])
        event, = [json.loads(line) for line in reindex_log_path().read_text(encoding='utf-8').splitlines()]
        issues = validate_event_record(
            'reindex_events', event, file='reindex_events.jsonl',
        )
        assert ([issue.message for issue in issues]) == []
        assert event['source_path'] == 'native-memory'
        assert event['startup'] is True
        # Substage telemetry rides the same event, content-free.
        assert event['substages'] == {'compare': 2.0, 'parse': 0.5, 'read': 1.25}
        assert event['unchanged_replays'] == 1

    def test_watcher_queue_pause_and_native_lifecycle_events_are_schema_valid(self):
        from daecore.observability.semconv import validate_event_record

        cases = [
            {
                'kind': 'watcher_overflow', 'scope': 'ws-a',
                'dropped_paths': 4, 'recovery': 'workspace-inventory-rescan',
            },
            {
                'kind': 'watcher_recovered', 'scope': 'ws-a',
                'recovery': 'workspace-inventory-rescan', 'path_count': 12,
            },
            {
                'kind': 'native_watcher_overflow', 'scope': 'native-a',
                'dropped_paths': 2, 'recovery': 'native-source-reconciliation',
            },
            {
                'kind': 'native_watcher_recovered', 'scope': 'native-a',
                'recovery': 'native-source-reconciliation',
            },
            {
                'kind': 'watcher_paused', 'scope': 'ws-a',
                'reason': 'passage_geometry_drift',
                'detail': 'geometry changed',
                'required_action': 'daecore refresh --all', 'pid': 42,
            },
            {
                'kind': 'native_watcher_started', 'pid': 42,
                'watch_count': 1, 'requested_watch_count': 2,
            },
            {'kind': 'native_watcher_failed', 'pid': 42, 'error': 'stopped'},
        ]
        for event in cases:
            full = {'ts': '2026-08-06T00:00:00.000Z', **event}
            issues = validate_event_record(
                'reindex_events', full, file='reindex_events.jsonl',
            )
            assert ([issue.message for issue in issues]) == [], event

@pytest.mark.skipif(sys.platform != 'win32', reason='the notification mask is a Windows contract')
class WindowsNotifyMaskTests:
    def test_observer_mask_reports_edits_creations_and_renames_only(self, tmp_path, monkeypatch):
        import threading

        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import winapi

        from daecore import file_watch
        original = winapi.WATCHDOG_FILE_NOTIFY_FLAGS
        try:
            file_watch.narrow_windows_notify_flags()
            mask = winapi.WATCHDOG_FILE_NOTIFY_FLAGS
            for name in (
                'FILE_NOTIFY_CHANGE_LAST_ACCESS',
                'FILE_NOTIFY_CHANGE_ATTRIBUTES',
                'FILE_NOTIFY_CHANGE_SECURITY',
            ):
                assert mask & getattr(winapi, name) == 0, name
            for name in (
                'FILE_NOTIFY_CHANGE_LAST_WRITE',
                'FILE_NOTIFY_CHANGE_SIZE',
                'FILE_NOTIFY_CHANGE_FILE_NAME',
                'FILE_NOTIFY_CHANGE_DIR_NAME',
                'FILE_NOTIFY_CHANGE_CREATION',
            ):
                assert mask & getattr(winapi, name) != 0, name
            # Observe the actual native read rather than watchdog's helper names.
            seen, entered = [], threading.Event()

            def capture(function):
                def read(*args):
                    seen.append(args[4])
                    entered.set()
                    return function(*args)
                return read

            for name in ('ReadDirectoryChangesW', 'ReadDirectoryChangesExW'):
                if hasattr(winapi, name):
                    monkeypatch.setattr(winapi, name, capture(getattr(winapi, name)))
            observer = file_watch.create_observer()
            observer.schedule(FileSystemEventHandler(), str(tmp_path))
            try:
                observer.start()
                assert entered.wait(5)
                assert seen and all(value == mask for value in seen)
            finally:
                observer.stop()
                observer.join(5)
            assert not observer.is_alive()
        finally:
            winapi.WATCHDOG_FILE_NOTIFY_FLAGS = original


@BROKEN_STREAM_ERRORS
def test_an_unwritable_event_log_and_broken_stderr_lose_only_the_event(tmp_path, monkeypatch, stream_error):
    blocked = tmp_path / 'a-file-not-a-directory'
    blocked.write_text('')
    monkeypatch.setattr(watch_events.query_log, 'reindex_log_path', lambda: blocked / 'reindex_events.jsonl')
    monkeypatch.setattr(sys, 'stderr', BrokenStream(stream_error))

    watch_events.append_reindex_event({
        'kind': 'error', 'source_path': '<automatic-index-build>', 'error': 'build failed: OSError',
        'inserted': 0, 'deleted': 0, 'unchanged': 0, 'chunk_count': 0,
    })
