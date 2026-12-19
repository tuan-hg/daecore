"""Live native imports use consent, canonical-store authority, and owned queues."""
from __future__ import annotations

import dataclasses
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from watchdog.events import FileCreatedEvent, FileDeletedEvent, FileModifiedEvent

from daecore.memory import native_import
from daecore.memory.native_providers import SOURCE_CLAUDE
from daecore.operations.context import current_operation_context
from daecore.operations.contract import Authority, Effect
from daecore.server.watch import native_sync
from daecore.server.watch import queues as watch_queues
from daecore.server.watch.change_queue import QueueOutcome
from tests._helpers.broken_stream import BROKEN_STREAM_ERRORS, BrokenStream
from tests._helpers.watching import OVERFLOW_QUIET_MS, wait_for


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
    assert native_import.is_importable_native_memory_file(source, path)
    return path


def test_native_observer_supervisor_does_not_block_snapshot_preparation(native_events):
    harness, _sources = native_events
    assert all(observer.is_alive() for observer in harness.observers)
    harness.serving.prepare_frozen_reads(timeout=1)
    assert all(observer.is_alive() for observer in harness.observers)
    harness.serving.close(timeout=2)
    assert all(not observer.is_alive() for observer in harness.observers)


def test_both_observers_route_native_content_only_to_its_consented_store_owner(native_events, monkeypatch):

    harness, sources = native_events
    path = native_file(sources[0])
    calls = []
    corpus_calls = []

    def imported(_config, group, **kwargs):
        context = current_operation_context()
        assert context.descriptor.permits(Authority.CANONICAL_STORE, Effect.MUTATE)
        assert not context.descriptor.permits(Authority.INDEX_GENERATION, Effect.MUTATE)
        calls.append((group, kwargs))
        return native_import.NativeImportReport(records_imported=1, files_seen=1,
                                               stage_ms={'read': 1.25}, unchanged_replays=1)

    def forbidden(*_args, **_kwargs):
        corpus_calls.append((_args, _kwargs))
        raise AssertionError('native content entered corpus indexing')

    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', imported)
    monkeypatch.setattr(harness.serving.file_turns, 'mark_edit', forbidden)
    monkeypatch.setattr(harness.serving.file_turns, 'observe', forbidden)
    for observer in harness.observers:
        harness.emit(FileModifiedEvent(str(path)), observer=observer)
    wait_for(lambda: harness.receipts('native_memory_sync'))
    assert corpus_calls == []
    assert len(calls) == 1
    group, kwargs = calls[0]
    assert len(group) == 1 and group[0].path == sources[0].path
    assert group[0].files and group[0].files[0].path == path
    assert kwargs['complete_source_set'] is False
    assert kwargs['store'] is harness.serving.memory_store()
    assert kwargs['reconciliation'].positive_removed_paths == ()


@pytest.mark.parametrize('watched_corpus', [OVERFLOW_QUIET_MS], indirect=True)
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

    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', imported)
    harness.emit(*(FileCreatedEvent(str(path)) for path in paths), observer=harness.observers[1])
    if permanent:
        rows = wait_for(lambda: [row for row in harness.receipts('error')
                                if 'scope blocked' in row.get('error', '')])
        # A blocked scope resumes by itself; nothing sends the operator to a restart.
        assert 'resumes on its next change' in rows[0]['error']
        assert 'restart' not in rows[0]['error']
        assert not harness.receipts('native_watcher_recovered')
        assert len(attempts) == 3
    else:
        wait_for(lambda: harness.receipts('native_watcher_recovered'))
        assert len(attempts) == 2
    for group, kwargs in attempts:
        assert len(group) == 1 and group[0].path == sources[0].path
        assert kwargs['complete_source_set'] is False
        assert kwargs['reconciliation'].positive_removed_paths == ()


@pytest.mark.parametrize('watched_corpus', [OVERFLOW_QUIET_MS], indirect=True)
@pytest.mark.parametrize('resume', ['native-full-sync', 'change-after-cooldown'])
def test_a_blocked_native_scope_resumes_without_a_restart(native_events, monkeypatch, resume):
    from daecore.sync import discovery

    harness, sources = native_events
    monkeypatch.setattr(watch_queues, 'NATIVE_CHANGE_QUEUE_LIMIT', 1)
    monkeypatch.setattr(watch_queues, 'BLOCKED_SCOPE_COOLDOWN_SECONDS', 0.0 if resume == 'change-after-cooldown' else 3600.0)
    monkeypatch.setattr(discovery, 'seconds_until_native_discovery', lambda: 86400)
    paths = [native_file(sources[0], name) for name in ('feedback_a.md', 'feedback_b.md')]
    broken = True

    def imported(_config, _group, **_kwargs):
        if broken:
            return native_import.NativeImportReport(errors=['source temporarily unreadable'])
        return native_import.NativeImportReport(records_updated=1)

    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', imported)
    harness.emit(*(FileCreatedEvent(str(path)) for path in paths), observer=harness.observers[1])
    wait_for(lambda: [row for row in harness.receipts('error') if 'scope blocked' in row.get('error', '')])
    assert harness.serving.watchers.snapshot()['native_memory']['blocked_scopes'] == 1
    broken = False
    if resume == 'native-full-sync':
        harness.serving.watchers.start_native()
    else:
        paths[0].write_text('# A changed preference\n', encoding='utf-8')
        harness.emit(FileModifiedEvent(str(paths[0])), observer=harness.observers[1])
    wait_for(lambda: harness.receipts('native_watcher_recovered'))
    assert [(row['scope'], row['recovery']) for row in harness.receipts('watcher_unblocked')] == [
        (str(sources[0].path), resume),
    ]
    assert harness.serving.watchers.snapshot()['native_memory']['blocked_scopes'] == 0


def test_a_stopped_native_observer_whose_cleanup_failed_starts_again(native_events, monkeypatch):
    from watchdog.observers.polling import PollingObserver

    harness, _sources = native_events
    observer = harness.observers[1]
    original_stop = PollingObserver.stop
    stops = 0

    def stop(target):
        nonlocal stops
        stops += 1
        if stops == 1:
            raise OSError('observer cleanup interrupted')
        original_stop(target)

    monkeypatch.setattr(PollingObserver, 'stop', stop)
    observer.stopped_event.set()
    observer.event_queue.put_nowait(observer.stop_event)
    observer.join(timeout=1)
    wait_for(lambda: [row for row in harness.receipts('native_watcher_failed')
                      if 'cleanup incomplete' in row['error']], timeout=7)

    def tick():
        # The daemon's maintenance tick, as often as the wait polls.
        harness.serving.watchers.reconcile_native_coverage()
        return len(harness.observers) == 3

    wait_for(tick)
    assert harness.observers[2].is_alive() and not observer.emitters
    assert harness.serving.watchers.snapshot()['native_memory']['state'] == 'active'


def test_a_native_start_that_keeps_failing_is_recorded_once_until_it_runs(watched_corpus, monkeypatch):
    from watchdog.observers.polling import PollingObserver

    from daecore.sync.consent import grant_install_sources

    harness = watched_corpus
    root = harness.root / 'docs' / 'native-a'
    root.mkdir()
    grant_install_sources(
        [native_import.NativeMemorySource(SOURCE_CLAUDE, root, (), f'imported:{SOURCE_CLAUDE}:test', workspace_id='ws-test')],
        names={'ws-test': 'test'},
    )
    original_start = PollingObserver.start
    failing = True

    def start(observer):
        if failing:
            raise OSError('watch limit reached')
        original_start(observer)

    monkeypatch.setattr(PollingObserver, 'start', start)

    def limit_failures():
        return [row for row in harness.receipts('native_watcher_failed') if row['error'] == 'watch limit reached']

    watcher = harness.serving.watchers
    for _ in range(3):
        # The daemon's one-second maintenance tick retries the start each time.
        watcher.reconcile_native_coverage()
    assert len(limit_failures()) == 1
    failing = False
    wait_for(lambda: watcher.reconcile_native_coverage() or harness.receipts('native_watcher_started'))
    # Once it ran, the same failure is news again.
    failing = True
    native = harness.observers[-1]
    native.stopped_event.set()
    native.event_queue.put_nowait(native.stop_event)
    native.join(timeout=1)
    wait_for(lambda: watcher.reconcile_native_coverage() or len(limit_failures()) == 2, timeout=8)
    failing = False
    wait_for(lambda: watcher.reconcile_native_coverage() or len(harness.receipts('native_watcher_started')) == 2)


def test_each_native_attempt_reads_its_source_files_again(native_events, monkeypatch):
    harness, sources = native_events
    kept, deleted = (native_file(sources[0], name) for name in ('feedback_a.md', 'feedback_b.md'))
    seen = []

    def imported(_config, group, **_kwargs):
        seen.append({item.path for item in group[0].files})
        if len(seen) == 1:
            deleted.unlink()
            return native_import.NativeImportReport(errors=['a file vanished while it was read'])
        return native_import.NativeImportReport(records_updated=1)

    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', imported)
    harness.emit(FileCreatedEvent(str(kept)), observer=harness.observers[1])
    wait_for(lambda: len(seen) == 2)
    # The retry sees the file deleted since the event was routed.
    assert seen == [{kept, deleted}, {kept}]


@pytest.mark.parametrize('watched_corpus', [OVERFLOW_QUIET_MS], indirect=True)
def test_a_size_refusal_finishes_the_scope_without_a_retry(native_events, monkeypatch):
    harness, sources = native_events
    monkeypatch.setattr(watch_queues, 'NATIVE_CHANGE_QUEUE_LIMIT', 1)
    paths = [native_file(sources[0], name) for name in ('feedback_a.md', 'feedback_b.md')]
    attempts = []

    refused = [native_import.SkippedItem(paths[0], f'passage {n} is over the limit') for n in range(1, 26)]

    def imported(_config, group, **_kwargs):
        attempts.append(group)
        return native_import.NativeImportReport(skipped=list(refused))

    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', imported)
    harness.emit(*(FileCreatedEvent(str(path)) for path in paths), observer=harness.observers[1])
    wait_for(lambda: harness.receipts('native_watcher_recovered'))
    # Retrying cannot shrink the file, so the scope finishes on its first pass.
    assert len(attempts) == 1
    assert not [row for row in harness.receipts('error') if 'scope blocked' in row.get('error', '')]
    named = [error for row in harness.receipts('native_memory_sync') for error in row['errors']]
    assert f'skipped: {paths[0]}: passage 1 is over the limit' in named
    # The running daemon keeps naming them until the file changes, within a bounded health document.
    native = harness.serving.watchers.snapshot()['native_memory']
    assert native['skipped'] == [str(item) for item in refused[:20]]
    assert native['skipped_count'] == 25
    assert (native['failures'], native['failure_count']) == ([], 0), 'a size refusal is not a failure'


def _two_refusable_notes(tmp_path):
    """Two Codex folders with one note each, a size refusal for each note, and a bare sync."""
    folders = [tmp_path / 'a' / 'memories', tmp_path / 'b' / 'memories']
    notes = []
    for folder in folders:
        folder.mkdir(parents=True)
        notes.append(folder / 'MEMORY.md')
        notes[-1].write_text('A note.', encoding='utf-8')
    sources = [
        native_import.NativeMemorySource(
            'codex', folder, (native_import.NativeMemoryFile(note, note.name, 'raw'),), 'imported:codex',
        )
        for folder, note in zip(folders, notes, strict=True)
    ]
    refused = [native_import.SkippedItem(note, 'over the limit for one file') for note in notes]
    serving = SimpleNamespace(
        config=lambda: SimpleNamespace(live_reindex=SimpleNamespace(quiet_window_ms=50)),
        memory_store=lambda: None,
    )
    return notes, sources, refused, native_sync.NativeSync(serving, threading.Event())


def test_the_daemon_names_each_size_refusal_until_its_file_is_judged_again(tmp_path, monkeypatch):
    notes, sources, refused, sync = _two_refusable_notes(tmp_path)
    reports = iter([
        native_import.NativeImportReport(skipped=list(refused)),
        native_import.NativeImportReport(skipped=[refused[0]]),
        native_import.NativeImportReport(skipped=list(refused)),
        native_import.NativeImportReport(),
        native_import.NativeImportReport(),
        native_import.NativeImportReport(skipped=[refused[0]]),
    ])
    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', lambda *_a, **_kw: next(reports))

    assert sync.sync_sources(object(), sources) is True
    assert sync.skipped_items() == [str(item) for item in refused]
    # A full pass replaces every refusal, even of a file that still exists.
    assert sync.sync_sources(object(), sources) is True
    assert sync.skipped_items() == [str(refused[0])]
    assert sync.sync_sources(object(), sources) is True
    # Re-judging one folder clears its refusal and leaves the other folder's.
    assert sync.apply_event(notes[0], sources[:1]) is QueueOutcome.APPLIED
    assert sync.skipped_items() == [str(refused[1])]
    # A deleted file has nothing left to refuse, judged or not.
    notes[1].unlink()
    assert sync.apply_event(notes[0], sources[:1]) is QueueOutcome.APPLIED
    assert sync.skipped_items() == []
    # A full pass replaces everything, and one over no source clears it.
    assert sync.sync_sources(object(), sources[:1]) is True
    assert sync.skipped_items() == [str(refused[0])]
    assert sync.sync_sources(object(), []) is True
    assert sync.skipped_items() == []


def test_a_long_refusal_is_cut_to_fit_health_and_keeps_its_file_and_fix(tmp_path, monkeypatch):
    notes, sources, _refused, sync = _two_refusable_notes(tmp_path)
    long = native_import.SkippedItem(notes[0], f'{"a reason longer than health shows " * 20}save it as UTF-8')
    monkeypatch.setattr('daecore.sync.reattach.import_native_sources',
                        lambda *_a, **_kw: native_import.NativeImportReport(skipped=[long]))

    assert sync.sync_sources(object(), sources) is True
    [shown] = sync.skipped_items()
    # Every refusal health shows is cut from the middle, as a failure is, so twenty of them always fit.
    assert len(shown) < 300 and shown.startswith(str(notes[0])[:20]) and shown.endswith('save it as UTF-8')


def test_the_daemon_names_what_agent_memory_sync_could_not_import_until_a_full_sync_judges_it_again(
    tmp_path, monkeypatch,
):
    notes, sources, _refused, sync = _two_refusable_notes(tmp_path)
    mismatch = 'stored native records belong to a different source identity'
    unreadable = f'{notes[0]}: could not be read into passages: invalid bytes'
    outcomes = iter([
        RuntimeError(mismatch),
        native_import.NativeImportReport(errors=[unreadable]),
        native_import.NativeImportReport(errors=[f'{notes[1]}: the file is locked']),
        native_import.NativeImportReport(),
    ])

    def imported(*_args, **_kwargs):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', imported)
    assert sync.sync_sources(object(), sources) is False
    assert sync.sync_failures() == ([f'agent memory sync: {mismatch}'], 1)
    # Each full pass replaces what the one before it found.
    assert sync.sync_sources(object(), sources) is False
    assert sync.sync_failures() == ([unreadable], 1)
    # A one-file import adds what it found, until the next full pass judges every file again.
    assert sync.apply_event(notes[1], sources[1:]) is QueueOutcome.RETRY
    assert sync.sync_failures() == ([unreadable, f'{notes[1]}: the file is locked'], 2)
    assert sync.sync_sources(object(), sources) is True
    assert sync.sync_failures() == ([], 0)


def test_a_file_that_keeps_failing_to_import_counts_once(tmp_path, monkeypatch):
    """Each retry of a file that still cannot be read finds the same failure, which health counts once."""
    notes, sources, _refused, sync = _two_refusable_notes(tmp_path)
    locked = f'{notes[0]}: the file is locked'
    monkeypatch.setattr('daecore.sync.reattach.import_native_sources',
                        lambda *_a, **_kw: native_import.NativeImportReport(errors=[locked]))

    for _attempt in range(3):
        assert sync.apply_event(notes[0], sources[:1]) is QueueOutcome.RETRY

    assert sync.sync_failures() == ([locked], 1)


def _locked_files(monkeypatch) -> set[Path]:
    """Files another program holds open: opening one to sync it fails until it leaves the set."""
    from daecore import file_read

    locked: set[Path] = set()
    opened = file_read.open_checked_regular

    def open_unless_locked(path, *args, **kwargs):
        if Path(path).resolve() in locked:
            # No file name: the failure already starts with the path, and a second
            # copy takes a CI runner's long test path past what health keeps whole.
            raise PermissionError(13, 'the file is locked')
        return opened(path, *args, **kwargs)

    monkeypatch.setattr(file_read, 'open_checked_regular', open_unless_locked)
    return locked


@pytest.mark.parametrize('late_full_result', [False, True])
def test_one_file_repaired_after_a_full_import_retires_only_its_failure(native_events, monkeypatch, late_full_result):
    from daecore.sync import reattach

    harness, sources = native_events
    paths = [native_file(sources[0], name) for name in ('feedback_a.md', 'feedback_b.md')]
    locked = _locked_files(monkeypatch)
    locked.update(path.resolve() for path in paths)
    source = native_import.refresh_native_memory_source(sources[0])
    sync = native_sync.NativeSync(harness.serving, threading.Event())
    imported, publish = threading.Event(), threading.Event()
    run_import = reattach.import_native_sources

    def hold_result(*args, **kwargs):
        report = run_import(*args, **kwargs)
        if 'mutation_scope' in kwargs:
            imported.set()
            assert publish.wait(10)
        return report

    monkeypatch.setattr(reattach, 'import_native_sources', hold_result)
    results = []
    full = threading.Thread(target=lambda: results.append(sync.sync_sources(harness.serving.config(), [source])))
    full.start()
    try:
        assert imported.wait(10)
        if not late_full_result:
            publish.set()
            full.join(10)
            assert sync.sync_failures()[1] == 2
        locked.discard(paths[0].resolve())
        paths[0].write_bytes(b'The first file is readable again.')
        assert sync.apply_event(paths[0], [source]) is QueueOutcome.APPLIED
    finally:
        publish.set()
        full.join(10)
    assert results == [False]
    shown, count = sync.sync_failures()
    assert count == 1 and len(shown) == 1 and str(paths[1]) in shown[0]
    locked.discard(paths[1].resolve())
    paths[1].write_bytes(b'The second file is readable again.')
    assert sync.apply_event(paths[1], [source]) is QueueOutcome.APPLIED
    assert sync.sync_failures() == ([], 0)


@pytest.mark.parametrize('replacement', ['oversized', 'deleted', 'returned'])
def test_a_new_file_judgment_supersedes_its_read_error_only(native_events, monkeypatch, replacement):
    from daecore.input_budget import MAX_NATIVE_MEMORY_BYTES
    from daecore.sync import reattach

    harness, sources = native_events
    path = native_file(sources[0])
    _locked_files(monkeypatch).add(path.resolve())
    source = native_import.refresh_native_memory_source(sources[0])
    sync = native_sync.NativeSync(harness.serving, threading.Event())
    run_import = reattach.import_native_sources

    def import_with_another_failure(*args, **kwargs):
        if replacement == 'returned' and 'mutation_scope' not in kwargs:
            path.write_bytes(b'back before the import can confirm the deletion')
        report = run_import(*args, **kwargs)
        if 'mutation_scope' in kwargs:
            report.errors.append('another source is not connected')
        return report

    monkeypatch.setattr(reattach, 'import_native_sources', import_with_another_failure)
    assert sync.sync_sources(harness.serving.config(), [source]) is False
    original, count = sync.sync_failures()
    assert count == 2 and str(path) in original[0]
    if replacement == 'oversized':
        path.write_bytes(b'x' * (MAX_NATIVE_MEMORY_BYTES + 1))
    else:
        path.unlink()
    sync.apply_event(path, [source])
    if replacement == 'returned':
        assert sync.sync_failures() == (original, 2)
    else:
        assert sync.sync_failures() == (['another source is not connected'], 1)
    assert bool(sync.skipped_items()) == (replacement == 'oversized')


def test_deleting_the_trigger_file_cannot_clear_a_failed_folder_import(native_events, monkeypatch):
    from daecore.input_budget import MAX_NATIVE_MEMORY_BYTES

    harness, sources = native_events
    trigger = native_file(sources[0], 'feedback_large.md')
    with trigger.open('r+b') as stream:
        stream.truncate(MAX_NATIVE_MEMORY_BYTES + 1)
    native_file(sources[0], 'feedback_other.md')
    sync = native_sync.NativeSync(harness.serving, threading.Event())

    def unavailable(*_args, **_kwargs):
        raise RuntimeError('shared tokenizer unavailable')

    with monkeypatch.context() as patch:
        patch.setattr('daecore.inference.passage_geometry.passage_geometry_for_config', unavailable)
        # The oversized file triggers a folder pass. Only its sibling needs the tokenizer.
        sync.apply_event(trigger, sources[:1])
        shown, count = sync.sync_failures()
        assert count == 1 and 'shared tokenizer unavailable' in shown[0]
        trigger.unlink()
        sync.apply_event(trigger, sources[:1])
        assert sync.sync_failures() == (shown, 1)
        # The same failure in another watched root has a separate cause to report.
        native_file(sources[1])
        sync.apply_event(sources[1].path, sources[1:])
        shown, count = sync.sync_failures()
        assert count == 2
        assert all(any(str(source.path) in error for error in shown) for source in sources)
    refreshed = [native_import.refresh_native_memory_source(source) for source in sources]
    assert sync.sync_sources(harness.serving.config(), refreshed)
    assert sync.sync_failures() == ([], 0)


def test_a_file_still_inaccessible_when_reporting_preserves_its_refusal_and_reports_the_error(native_events, monkeypatch):
    from daecore.input_budget import MAX_NATIVE_MEMORY_BYTES

    harness, sources = native_events
    path = native_file(sources[0])
    path.write_bytes(b'x' * (MAX_NATIVE_MEMORY_BYTES + 1))
    source = native_import.refresh_native_memory_source(sources[0])
    assert source.blocked_files == (path,)
    sync = native_sync.NativeSync(harness.serving, threading.Event())
    config = harness.serving.config()
    assert sync.sync_sources(config, [source]) is True
    refusal = sync.skipped_items()
    assert len(refusal) == 1 and str(path) in refusal[0]
    stat = Path.stat

    def denied(target, *args, **kwargs):
        if target == path:
            raise PermissionError('permission denied')
        return stat(target, *args, **kwargs)

    with monkeypatch.context() as blocked:
        blocked.setattr(Path, 'stat', denied)
        assert sync.sync_sources(config, [source]) is False
        shown, count = sync.sync_failures()
        assert count == 1 and str(path) in shown[0] and 'permission denied' in shown[0]
        assert sync.skipped_items() == refusal
    path.unlink()
    sync.apply_event(path, [source])
    assert sync.sync_failures() == ([], 0)
    assert sync.skipped_items() == []


def test_health_counts_every_sync_failure_and_keeps_the_file_and_reason_of_each_it_shows(tmp_path, monkeypatch):
    notes, sources, _refused, sync = _two_refusable_notes(tmp_path)
    deep = 'x' * 400
    errors = [f'{notes[0]}{deep}{index}: could not be read into passages: invalid bytes' for index in range(7)]
    monkeypatch.setattr('daecore.sync.reattach.import_native_sources',
                        lambda *_a, **_kw: native_import.NativeImportReport(errors=errors))

    assert sync.sync_sources(object(), sources) is False
    shown, count = sync.sync_failures()
    assert count == 7 and len(shown) == 5
    assert all(len(text) <= 300 and text.startswith(str(notes[0])) and text.endswith('invalid bytes')
               for text in shown)


def test_a_disconnection_that_fails_is_named_with_the_pass_that_tried_it(tmp_path, monkeypatch):
    from contextlib import contextmanager

    _notes, sources, _refused, sync = _two_refusable_notes(tmp_path)

    @contextmanager
    def admitted(*_args, **_kwargs):
        yield True

    monkeypatch.setattr('daecore.sync.reattach.import_native_sources',
                        lambda *_a, **_kw: native_import.NativeImportReport(gone_sources=['imported:codex']))
    monkeypatch.setattr('daecore.daemon.quiescence.background_mutation_unit', admitted)
    monkeypatch.setattr('daecore.sync.consent.iter_disconnection_errors', lambda _gone: ['the consent file is locked'])

    assert sync.sync_sources(object(), sources) is False
    assert sync.sync_failures() == (['agent memory that is gone could not be disconnected: the consent file is locked'], 1)


def test_a_full_sync_that_started_earlier_keeps_what_a_later_file_import_could_not_import(tmp_path, monkeypatch):
    notes, sources, _refused, sync = _two_refusable_notes(tmp_path)
    entered, release = threading.Event(), threading.Event()
    locked = f'{notes[0]}: the file is locked'

    def imported(_config, group, **kwargs):
        if 'mutation_scope' in kwargs:
            # The full pass read its files first, then publishes a clean result after a file import failed.
            entered.set()
            assert release.wait(5)
            return native_import.NativeImportReport()
        return native_import.NativeImportReport(errors=[locked])

    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', imported)
    full = threading.Thread(target=sync.sync_sources, args=(object(), sources))
    full.start()
    try:
        assert entered.wait(5)
        assert sync.apply_event(notes[0], sources[:1]) is QueueOutcome.RETRY
    finally:
        release.set()
        full.join(5)
    assert not full.is_alive()
    assert sync.sync_failures() == ([locked], 1)


@pytest.mark.parametrize('older_found_refusal', [True, False])
def test_a_full_sync_that_started_earlier_never_overrides_a_later_file_import(tmp_path, monkeypatch, older_found_refusal):
    notes, sources, refused, sync = _two_refusable_notes(tmp_path)
    entered, release = threading.Event(), threading.Event()

    def imported(_config, group, **kwargs):
        if 'mutation_scope' in kwargs:
            # The daily full pass read its files first, then publishes after a file import.
            entered.set()
            assert release.wait(5)
            return native_import.NativeImportReport(
                skipped=[refused[0], refused[1]] if older_found_refusal else [refused[1]],
            )
        return native_import.NativeImportReport(skipped=[] if older_found_refusal else [refused[0]])

    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', imported)
    full = threading.Thread(target=sync.sync_sources, args=(object(), sources))
    full.start()
    try:
        assert entered.wait(5)
        assert sync.apply_event(notes[0], sources[:1]) is QueueOutcome.APPLIED
    finally:
        release.set()
        full.join(5)
    assert not full.is_alive()
    # The full pass still names the refusal of the file the later import did not judge.
    assert sync.skipped_items() == ([str(refused[1])] if older_found_refusal else [str(refused[0]), str(refused[1])])


@pytest.mark.parametrize('older', ['file', 'full'])
def test_an_import_that_started_before_a_full_sync_never_overrides_it(tmp_path, monkeypatch, older):
    notes, sources, refused, sync = _two_refusable_notes(tmp_path)
    entered, release = threading.Event(), threading.Event()

    def imported(*_args, **_kwargs):
        if threading.current_thread().name == 'older-import':
            # The older import found a refusal, then reports after a clean full pass.
            entered.set()
            assert release.wait(5)
            return native_import.NativeImportReport(skipped=[refused[0]])
        return native_import.NativeImportReport()

    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', imported)
    run = {'file': lambda: sync.apply_event(notes[0], sources[:1]),
           'full': lambda: sync.sync_sources(object(), sources)}[older]
    thread = threading.Thread(target=run, name='older-import')
    thread.start()
    try:
        assert entered.wait(5)
        assert sync.sync_sources(object(), sources) is True
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    assert sync.skipped_items() == []


@pytest.mark.parametrize('startup', [True, False], ids=['startup', 'daily'])
def test_a_sync_that_cannot_list_any_source_fails_and_judges_nothing(tmp_path, monkeypatch, startup):
    from daecore.daemon import sync_policy

    notes, sources, refused, sync = _two_refusable_notes(tmp_path)
    monkeypatch.setattr('daecore.sync.reattach.import_native_sources',
                        lambda *_a, **_kw: native_import.NativeImportReport(skipped=list(refused)))
    assert sync.sync_sources(object(), sources) is True

    def unreadable(*_args, **_kwargs):
        raise OSError('consented source inventory cannot be read')

    monkeypatch.setattr(native_import, 'discover_native_memory_sources', unreadable)
    monkeypatch.setattr(native_import, 'refresh_consented_native_memory_sources', unreadable)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))

    assert sync.synchronize(object(), startup=startup) is False
    assert sync.skipped_items() == [str(item) for item in refused]


def test_the_daily_pass_connects_a_registered_workspace_and_imports_it_in_one_go(tmp_path, monkeypatch):
    from daecore.daemon import sync_policy
    from daecore.memory.consent import consent_state

    _notes, _sources, _refused, sync = _two_refusable_notes(tmp_path)
    folder = tmp_path / 'claude' / 'memory'
    folder.mkdir(parents=True)
    source = native_import.NativeMemorySource(
        SOURCE_CLAUDE, folder,
        (native_import.NativeMemoryFile(folder / 'feedback_rules.md', 'feedback_rules.md', 'feedback'),),
        f'imported:{SOURCE_CLAUDE}:sample', workspace_id='ws-sample',
    )
    monkeypatch.setattr(native_import, 'discover_native_memory_sources', lambda **_kw: [source])
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))
    workspace = SimpleNamespace(workspace_id='ws-sample', display_name='sample')
    monkeypatch.setattr('daecore.workspace.registry.load_registry', lambda: SimpleNamespace(
        workspaces=(workspace,), enabled_workspaces=lambda: (workspace,),
    ))
    imported = []
    monkeypatch.setattr(sync, 'sync_sources', lambda _config, group, **_kw: imported.extend(group) or True)

    assert sync.synchronize(object(), startup=False) is True

    assert consent_state()[source.consent_key]['enabled'] is True
    assert imported == [source]


@pytest.mark.parametrize('incomplete', [{'readable': False}, {'scan_complete': False}], ids=['unreadable', 'partial-scan'])
def test_a_full_sync_that_could_not_read_a_source_keeps_that_source_s_refusals(tmp_path, monkeypatch, incomplete):
    notes, sources, refused, sync = _two_refusable_notes(tmp_path)
    reports = iter([native_import.NativeImportReport(skipped=list(refused)), native_import.NativeImportReport()])
    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', lambda *_a, **_kw: next(reports))
    assert sync.sync_sources(object(), sources) is True
    unread = dataclasses.replace(sources[1], files=(), **incomplete)

    sync.sync_sources(object(), [sources[0], unread])

    # The pass judged only the folder it could read, so it set no ordering floor either.
    assert sync.skipped_items() == [str(refused[1])]


def test_a_refusal_found_for_a_file_deleted_before_the_import_records_is_dropped(tmp_path, monkeypatch):
    notes, sources, refused, sync = _two_refusable_notes(tmp_path)
    monkeypatch.setattr('daecore.sync.reattach.import_native_sources',
                        lambda *_a, **_kw: native_import.NativeImportReport(skipped=list(refused)))
    # The import read both files; one is deleted before it records.
    notes[1].unlink()
    assert sync.sync_sources(object(), sources) is True
    assert sync.skipped_items() == [str(refused[0])]


@pytest.mark.parametrize('previous_refusal', [False, True])
def test_a_deletion_outranks_an_older_full_sync_that_reports_after_the_file_returns(
    tmp_path, monkeypatch, previous_refusal,
):
    notes, sources, refused, sync = _two_refusable_notes(tmp_path)
    entered, release = threading.Event(), threading.Event()
    clean = native_import.NativeImportReport()
    reports = iter([native_import.NativeImportReport(skipped=[refused[0]]), clean] if previous_refusal else [clean])

    def imported(*_args, **_kwargs):
        if threading.current_thread().name == 'older-import':
            entered.set()
            assert release.wait(5)
            return native_import.NativeImportReport(skipped=[refused[0]])
        return next(reports)

    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', imported)
    if previous_refusal:
        assert sync.apply_event(notes[0], sources[:1]) is QueueOutcome.APPLIED
        assert sync.skipped_items() == [str(refused[0])]
    thread = threading.Thread(target=lambda: sync.sync_sources(object(), sources), name='older-import')
    thread.start()
    try:
        assert entered.wait(5)
        notes[0].unlink()
        # The deletion event reads the folder again and finds no file left to list.
        assert sync.apply_event(notes[0], sources[:1]) is QueueOutcome.APPLIED
        assert sync.skipped_items() == []
        # An atomic save brings the file back before the older pass reports.
        notes[0].write_text('Now within the file limit.', encoding='utf-8')
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    assert sync.skipped_items() == []


def test_a_slow_file_check_never_holds_up_the_refusal_status(tmp_path, monkeypatch):
    notes, sources, refused, sync = _two_refusable_notes(tmp_path)
    monkeypatch.setattr('daecore.sync.reattach.import_native_sources',
                        lambda *_a, **_kw: native_import.NativeImportReport(skipped=[refused[0]]))
    entered, release = threading.Event(), threading.Event()
    stat = os.stat

    def stalled(path, *args, **kwargs):
        if not isinstance(path, int) and Path(path) == notes[0]:
            entered.set()
            assert release.wait(5)
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(os, 'stat', stalled)
    full = threading.Thread(target=sync.sync_sources, args=(object(), sources))
    full.start()
    try:
        assert entered.wait(5)
        read = []
        reader = threading.Thread(target=lambda: read.append(sync.skipped_items()))
        reader.start()
        reader.join(1)
        assert read == [[]], 'a status read waited for a file check'
    finally:
        release.set()
        full.join(5)
    assert sync.skipped_items() == [str(refused[0])]


@pytest.mark.parametrize('pass_kind', ['startup', 'watcher'])
def test_a_pass_that_reads_a_whole_source_saves_what_it_found(tmp_path, monkeypatch, pass_kind):
    from daecore.daemon import sync_policy
    from daecore.sync import discovery

    notes, sources, _refused, sync = _two_refusable_notes(tmp_path)
    source = sources[0]
    # An earlier runtime judged this source incomplete; this one reads it whole.
    discovery.persist_native_discovery([dataclasses.replace(source, scan_complete=False)], complete_scan=True)
    monkeypatch.setattr('daecore.sync.reattach.import_native_sources',
                        lambda *_a, **_kw: native_import.NativeImportReport())
    monkeypatch.setattr(native_import, 'refresh_consented_native_memory_sources',
                        lambda: [native_import.refresh_native_memory_source(source)])
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))

    if pass_kind == 'startup':
        assert sync.synchronize(object(), startup=True) is True
    else:
        assert sync.apply_event(notes[0], [source]) is QueueOutcome.APPLIED

    assert discovery.read_native_discovery()[0].scan_complete is True


def test_a_change_to_a_listed_file_refreshes_it_alone_and_a_folder_look_reads_every_file(tmp_path, monkeypatch):
    notes, sources, _refused, sync = _two_refusable_notes(tmp_path)
    files = []

    def imported(_config, _group, **kwargs):
        files.append(kwargs['file'])
        return native_import.NativeImportReport()

    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', imported)
    # A file the folder does not list as memory is no single file's change; a deleted path is that path's.
    unlisted = tmp_path / 'a' / 'memories' / 'unlisted.txt'
    unlisted.write_text('Not memory.', encoding='utf-8')
    assert sync.apply_event(sources[0].path, sources[:1]) is QueueOutcome.APPLIED
    assert sync.apply_event(notes[0], sources[:1]) is QueueOutcome.APPLIED
    assert sync.apply_event(unlisted, sources[:1]) is QueueOutcome.APPLIED
    unlisted.unlink()
    assert sync.apply_event(unlisted, sources[:1]) is QueueOutcome.APPLIED
    assert files == [None, notes[0], None, unlisted]


def test_a_readable_source_deletion_carries_only_the_observed_removed_path(native_events, monkeypatch):
    harness, sources = native_events
    path = native_file(sources[0])
    path.unlink()
    removals = []

    def imported(_config, group, **kwargs):
        assert group[0].readable
        removals.append((kwargs['reconciliation'].positive_removed_paths, kwargs['file']))
        return native_import.NativeImportReport(records_withdrawn=1)

    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', imported)
    harness.emit(FileDeletedEvent(str(path)), observer=harness.observers[1])
    wait_for(lambda: harness.receipts('native_memory_sync'))
    # The deleted file alone is judged, and its deletion is the only evidence.
    assert removals == [((path,), path)]


def test_native_store_sync_does_not_wait_for_corpus_index_work(native_events, monkeypatch):
    harness, sources = native_events
    path = native_file(sources[0])
    imported = threading.Event()

    def sync(*_args, **_kwargs):
        imported.set()
        return native_import.NativeImportReport()

    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', sync)
    with harness.serving.index_updates():
        harness.emit(FileModifiedEvent(str(path)), observer=harness.observers[1])
        assert imported.wait(30), 'canonical memory import waited behind corpus indexing'


def test_a_watcher_waiting_for_a_full_import_does_not_hold_up_maintenance(native_events, monkeypatch):
    from contextlib import contextmanager

    from daecore.daemon import quiescence
    from daecore.memory import consent

    harness, sources = native_events
    path = native_file(sources[0])
    source = native_import.refresh_native_memory_source(sources[0])
    sync = native_sync.NativeSync(harness.serving, threading.Event())
    controller = quiescence.get_quiescence_controller()
    checkpoint, competing, resume = threading.Event(), threading.Event(), threading.Event()
    admission = quiescence.background_mutation_unit
    guard = consent.source_transition_guard

    @contextmanager
    def observe_checkpoint(name, **kwargs):
        with admission(name, **kwargs) as admitted:
            yield admitted
        if threading.current_thread() is full and admitted and not checkpoint.is_set():
            # The file committed. The import still guards this source until it settles the folder.
            checkpoint.set()
            assert resume.wait(10)

    @contextmanager
    def observe_competitor(*args, **kwargs):
        if threading.current_thread() is not full and checkpoint.is_set():
            competing.set()
        with guard(*args, **kwargs):
            yield

    monkeypatch.setattr(quiescence, 'background_mutation_unit', observe_checkpoint)
    monkeypatch.setattr(consent, 'source_transition_guard', observe_competitor)
    results = []
    full = threading.Thread(target=lambda: results.append(sync.sync_sources(harness.serving.config(), [source])))
    full.start()
    try:
        assert checkpoint.wait(10)
        harness.emit(FileModifiedEvent(str(path)), observer=harness.observers[1])
        assert competing.wait(10)
        controller.request_quiescence('maintenance between native import units')
        resume.set()
        assert controller.wait_for_quiescence(timeout_sec=2), controller.snapshot()
    finally:
        controller.reopen_after_failed_maintenance()
        resume.set()
        full.join(10)
    assert results == [True]
    wait_for(lambda: any(row['source_path'] == str(path) for row in harness.receipts('native_memory_sync')))
    assert not harness.receipts('error')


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

    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', imported)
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
                result, = lifecycle.disable(scope='user')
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
    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', imported)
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


def test_a_user_decision_waits_for_the_next_scan_but_a_mixed_failure_retries(native_events, monkeypatch):
    from daecore.sync import discovery

    harness, sources = native_events
    problem = 'several retained identities need a decision'
    blocked = native_import.NativeImportReport(errors=[problem], needs_user=[problem])
    reports = iter((blocked, dataclasses.replace(blocked, transient_unavailable_sources=1),
                    dataclasses.replace(blocked, errors=[problem, 'locked file']), blocked,
                    native_import.NativeImportReport()))
    attempts, scheduled, reconciled = [], [], []
    stopping = threading.Event()
    sync = native_sync.NativeSync(harness.serving, stopping,
                                 on_reconciled=lambda: reconciled.append(len(attempts)))

    def import_next(*_args, **_kwargs):
        attempts.append(True)
        return next(reports)

    def schedule():
        scheduled.append((len(attempts), sync.sync_failures()[1]))
        if len(attempts) >= 5:
            stopping.set()
            return 86400
        return 0

    monkeypatch.setattr(native_import, 'discover_native_memory_sources', lambda **_kwargs: sources)
    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', import_next)
    monkeypatch.setattr(discovery, 'seconds_until_native_discovery', schedule)
    monkeypatch.setattr(native_sync, 'NATIVE_DISCOVERY_RETRY_SECONDS', 0)
    sync.start(harness.serving.config())
    try:
        assert stopping.wait(10)
    finally:
        stopping.set()
    assert scheduled == [(0, 0), (1, 1), (4, 1), (5, 0)]
    assert reconciled == [5]


def test_an_event_blocked_on_a_user_choice_waits_for_new_evidence(tmp_path, monkeypatch):
    notes, sources, _, sync = _two_refusable_notes(tmp_path)
    problem = 'several retained identities need a decision'
    reports = iter((native_import.NativeImportReport(errors=[problem], needs_user=[problem]),
                    native_import.NativeImportReport(errors=[problem, 'read refused'], needs_user=[problem])))
    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', lambda *_a, **_kw: next(reports))
    assert sync.apply_event(notes[0], sources[:1]) is QueueOutcome.DROP
    assert sync.sync_failures() == ([problem], 1)
    assert sync.apply_event(notes[0], sources[:1]) is QueueOutcome.RETRY


@BROKEN_STREAM_ERRORS
def test_a_lost_failure_note_never_stops_daily_discovery(watched_corpus, monkeypatch, stream_error):
    import sys

    from daecore.sync import discovery

    harness = watched_corpus
    reads = []
    resumed = threading.Event()

    def schedule():
        reads.append(True)
        if len(reads) == 1:
            raise OSError('discovery schedule unreadable')
        resumed.set()
        return 86400

    monkeypatch.setattr(native_import, 'discover_native_memory_sources', lambda **_kwargs: [])
    monkeypatch.setattr('daecore.sync.reattach.import_native_sources',
                        lambda *_a, **_kw: native_import.NativeImportReport())
    monkeypatch.setattr(discovery, 'seconds_until_native_discovery', schedule)
    monkeypatch.setattr(sys, 'stderr', BrokenStream(stream_error))
    harness.serving.watchers.start_native()
    # The loop noted the unreadable schedule, ran discovery, and read the schedule again.
    assert resumed.wait(5)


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

    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', imported)
    controller = get_quiescence_controller()
    controller.request_quiescence('foreground observation')
    try:
        harness.emit(FileModifiedEvent(str(path)), observer=harness.observers[1])
        wait_for(lambda: harness.serving.watchers.snapshot()['native_memory']['oldest_deferred_age_seconds'] is not None)
        assert calls == []
        if disable:
            with operation_scope('daecore.cli.disable', initiator=Initiator.CLI):
                result, = lifecycle.disable(scope='user')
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


def test_a_source_another_transition_holds_puts_an_event_off_without_a_failed_attempt(tmp_path, monkeypatch):
    from daecore.memory.consent import SourceTransitionBusy

    notes, sources, _refused, sync = _two_refusable_notes(tmp_path)

    def held(*_args, **_kwargs):
        raise SourceTransitionBusy

    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', held)
    assert sync.apply_event(notes[0], sources[:1]) is QueueOutcome.DEFER
    assert sync.sync_failures() == ([], 0)


def test_an_event_whose_disconnection_waits_for_its_turn_is_put_off(tmp_path, monkeypatch):
    from daecore.memory.consent import SourceTransitionBusy

    notes, sources, _refused, sync = _two_refusable_notes(tmp_path)

    def held(_gone):
        raise SourceTransitionBusy

    monkeypatch.setattr('daecore.sync.reattach.import_native_sources',
                        lambda *_a, **_kw: native_import.NativeImportReport(gone_sources=['imported:x']))
    monkeypatch.setattr('daecore.sync.consent.iter_disconnection_errors', held)
    assert sync.apply_event(notes[0], sources[:1]) is QueueOutcome.DEFER


def test_a_full_sync_whose_disconnection_waits_for_its_turn_keeps_the_earlier_failures(tmp_path, monkeypatch):
    from daecore.memory.consent import SourceTransitionBusy

    notes, sources, _refused, sync = _two_refusable_notes(tmp_path)
    locked = f'{notes[0]}: the file is locked'
    reports = [native_import.NativeImportReport(errors=[locked]), native_import.NativeImportReport(gone_sources=['imported:x'])]

    def held(_gone):
        raise SourceTransitionBusy

    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', lambda *_a, **_kw: reports.pop(0))
    monkeypatch.setattr('daecore.sync.consent.iter_disconnection_errors', held)
    assert [sync.sync_sources(object(), sources) for _ in range(2)] == [False, False]
    assert sync.sync_failures() == ([locked], 1)


def test_a_listed_files_failed_import_is_cleared_by_its_next_good_one(tmp_path, monkeypatch):
    notes, sources, _refused, sync = _two_refusable_notes(tmp_path)
    broken = True

    def imported(*_args, **_kwargs):
        if broken:
            raise OSError('the file is locked')
        return native_import.NativeImportReport(file_outcomes={notes[0]: None})

    monkeypatch.setattr('daecore.sync.reattach.import_native_sources', imported)
    assert sync.apply_event(notes[0], sources[:1]) is QueueOutcome.RETRY
    assert sync.sync_failures() == ([f'{notes[0]}: the file is locked'], 1)
    broken = False
    assert sync.apply_event(notes[0], sources[:1]) is QueueOutcome.APPLIED
    assert sync.sync_failures() == ([], 0)
