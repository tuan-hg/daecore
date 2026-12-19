"""Filesystem events reach one owned queue with current workspace authority."""
from __future__ import annotations

import os
import sys
import threading
import time

import pytest
from watchdog.events import (
    FileCreatedEvent,
    FileModifiedEvent,
    FileMovedEvent,
)

from daecore.server.watch import event_log, file_events
from daecore.server.watch import queues as watch_queues
from daecore.workspace.config_transaction import set_workspace_disabled
from daecore.workspace.registry import load_registry
from tests._helpers.broken_stream import BROKEN_STREAM_ERRORS, BrokenStream
from tests._helpers.watching import wait_for


def write_document(harness, name='guide.md', data=b'# Guide\n\nThe first version of this document.'):
    path = harness.root / 'docs' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def wait_for_bytes(harness, path):
    from hashlib import sha256

    expected = sha256(path.read_bytes()).hexdigest()
    key = path.relative_to(harness.root).as_posix()
    wait_for(lambda: (row := harness.file(key)) and row.stored_fingerprint == expected)


def test_a_file_update_receipt_says_where_its_time_went(watched_corpus):
    from daecore.stage_timings import FILE_UPDATE_STAGES

    path = write_document(watched_corpus)
    watched_corpus.emit(FileCreatedEvent(str(path)))
    wait_for_bytes(watched_corpus, path)
    def rows():
        return [r for r in watched_corpus.receipts('file_turn') if r['source_path'] == 'docs/guide.md']
    wait_for(rows)
    row = rows()[-1]
    assert row['duration_ms'] >= 0 and row['action'] in {'survey', 'indexed'}
    stages = row['stage_ms']
    assert set(stages) == {name.removesuffix('_ms') for name in FILE_UPDATE_STAGES}
    assert abs(sum(stages.values()) - row['duration_ms']) <= 2
    # An edit's own turn opens the served index and writes the file's passages and record: both are timed.
    seen = len(rows())
    path.write_bytes(path.read_bytes() + b'\n\nOne more paragraph about the guide.')
    watched_corpus.emit(FileModifiedEvent(str(path)))
    def edited():
        return [r for r in rows()[seen:] if r['action'] == 'indexed']
    wait_for(edited)
    row = edited()[-1]
    stages = row['stage_ms']
    assert stages['open'] > 0 and stages['write'] > 0
    opening = row['open_detail_ms']
    assert set(opening) == {'database', 'bind_payloads', 'verify_contract'}
    assert opening['database'] > 0 and opening['bind_payloads'] > 0
    assert abs(sum(opening.values()) - stages['open']) <= 0.21  # each stage is rounded to tenths of a millisecond


@pytest.mark.parametrize('watched_corpus', [60000], indirect=True)
def test_one_worker_coalesces_paths_and_shutdown_drains_the_pending_batch(watched_corpus):
    harness = watched_corpus
    paths = [write_document(harness, name) for name in ('a.md', 'b.md')]
    harness.emit(*(FileModifiedEvent(str(path)) for path in (paths[0], paths[0], *paths)))
    assert harness.serving.watchers.snapshot()['corpus']['queue_depth'] == 2
    harness.serving.close()
    for path in paths:
        wait_for_bytes(harness, path)
    assert [r['source_path'] for r in harness.receipts('file_turn')] == ['docs/a.md', 'docs/b.md']


@pytest.mark.parametrize('key', ['notes.md', '.daecoreignore', 'docs/drafts/deep/private.md'])
def test_unowned_and_excluded_paths_never_gain_a_row(watched_corpus, key):
    path = watched_corpus.root / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('An unrelated file.', encoding='utf-8')
    watched_corpus.emit(FileCreatedEvent(str(path)))
    watched_corpus.serving.close()
    assert watched_corpus.file(key) is None


def test_a_declared_file_of_any_suffix_is_updated_live(watched_corpus):
    path = write_document(watched_corpus, 'module.py', b'# One\n\nProse in a declared Python file.')
    watched_corpus.emit(FileCreatedEvent(str(path)))
    wait_for(lambda: watched_corpus.file('docs/module.py') is not None)
    before = watched_corpus.file('docs/module.py')
    path.write_bytes(b'# Two\n\nThe declared file changed.')
    watched_corpus.emit(FileModifiedEvent(str(path)))
    wait_for(lambda: watched_corpus.file('docs/module.py').verdict_fingerprint != before.verdict_fingerprint)
    assert watched_corpus.file('docs/module.py').source_name == 'docs'


@pytest.fixture
def saves_stay_fresh(monkeypatch):
    """Keep a save that reuses an earlier timestamp inside the settle window, however slow this machine is."""
    monkeypatch.setattr(file_events, 'SETTLE_SECONDS', 3600.0)


@pytest.mark.usefixtures('saves_stay_fresh')
def test_fresh_same_size_saves_are_not_lost_to_coarse_file_timestamps(watched_corpus):
    path = write_document(watched_corpus)
    watched_corpus.emit(FileCreatedEvent(str(path)))
    wait_for_bytes(watched_corpus, path)
    stamp = path.stat()
    for version in (b'X', b'Y'):
        path.write_bytes(path.read_bytes()[:-1] + version)
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        watched_corpus.emit(FileModifiedEvent(str(path)))
        wait_for_bytes(watched_corpus, path)


@pytest.mark.usefixtures('saves_stay_fresh')
@pytest.mark.parametrize('refusal', ['open', 'stat', 'locked'])
def test_watched_edits_retry_one_refusal_and_back_off_if_still_locked(watched_corpus, monkeypatch, refusal):
    from datetime import datetime, timedelta
    from hashlib import sha256
    from pathlib import Path

    from daecore import file_probe, source_capture

    path = write_document(watched_corpus)
    key = 'docs/guide.md'
    watched_corpus.emit(FileCreatedEvent(str(path)))
    wait_for_bytes(watched_corpus, path)
    wait_for(lambda: any(r['source_path'] == key for r in watched_corpus.receipts('file_turn')))
    original = watched_corpus.file(key).stored_fingerprint
    stamp = path.stat()
    path.write_bytes(path.read_bytes()[:-1] + b'X')
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    expected = sha256(path.read_bytes()).hexdigest()
    module, name = (file_probe, 'path_stat') if refusal == 'stat' else (source_capture, 'open_checked_regular')
    actual = getattr(module, name)
    failures = []

    def sometimes_locked(target, *args, **kwargs):
        # The event first checks the spelling of the directory entry without following it.
        if Path(target) == path and kwargs.get('follow_symlinks', True) and (not failures or refusal == 'locked'):
            failures.append(time.monotonic())
            raise PermissionError(13, 'file in use', str(target))
        return actual(target, *args, **kwargs)

    monkeypatch.setattr(module, name, sometimes_locked)
    watched_corpus.emit(FileModifiedEvent(str(path)))
    wait_for(lambda: failures)
    if refusal == 'locked':
        wait_for(lambda: watched_corpus.file(key).attempt_count == 2, timeout=10)
        row = watched_corpus.file(key)
        assert row.stored_fingerprint == original and row.attempt_cause == 'input_unreadable'
        assert datetime.fromisoformat(row.next_attempt_at) - datetime.fromisoformat(row.attempted_at) == timedelta(minutes=15)
        watched_corpus.emit(FileModifiedEvent(str(path)))
        watched_corpus.serving.close()
        assert len(failures) == 2
    else:
        wait_for(lambda: watched_corpus.file(key).stored_fingerprint == expected, timeout=10)
        actions = [r['action'] for r in watched_corpus.receipts('file_turn') if r['source_path'] == key]
        assert ('unexamined' if refusal == 'stat' else 'attempt') in actions


def test_move_removes_the_old_path_and_indexes_the_new_path(watched_corpus):
    old = write_document(watched_corpus)
    watched_corpus.emit(FileCreatedEvent(str(old)))
    wait_for_bytes(watched_corpus, old)
    new = old.with_name('new.md')
    old.rename(new)
    watched_corpus.emit(FileMovedEvent(str(old), str(new)))
    wait_for_bytes(watched_corpus, new)
    wait_for(lambda: watched_corpus.file('docs/guide.md') is None)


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
    from daecore.server.watch.native_sync import NativeSync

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

    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', import_sources)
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
    from types import SimpleNamespace

    from daecore.daemon import quiescence
    from daecore.memory import native_import
    from daecore.server.watch.change_queue import QueueOutcome

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    units = []

    @contextlib.contextmanager
    def admitted(name, **_kwargs):
        units.append(name)
        yield True

    monkeypatch.setattr(quiescence, 'background_mutation_unit', admitted)
    looks = []
    native = SimpleNamespace(apply_event=lambda path, sources: looks.append((path, sources, list(units))) or QueueOutcome.APPLIED)
    config = SimpleNamespace(live_reindex=SimpleNamespace(quiet_window_ms=50, max_wait_ms=100))
    queues = watch_queues.WatchQueues(SimpleNamespace(), SimpleNamespace(config=lambda: config),
                                      stopping=threading.Event(), native_sync=native, mutation=None, rescans=None)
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
        from daecore.server.watch.native_sync import NativeSync

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setattr('daecore.sync.reattach.import_native_sources',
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
    monkeypatch.setattr(event_log.query_log, 'reindex_log_path', lambda: blocked / 'reindex_events.jsonl')
    monkeypatch.setattr(sys, 'stderr', BrokenStream(stream_error))

    event_log.append_reindex_event({
        'kind': 'error', 'source_path': '<automatic-index-build>', 'error': 'build failed: OSError',
        'inserted': 0, 'deleted': 0, 'unchanged': 0, 'chunk_count': 0,
    })
