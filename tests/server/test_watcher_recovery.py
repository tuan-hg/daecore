"""Blocked updates recover on maintenance, without a mutating health read."""
from __future__ import annotations

import json
import os
import threading
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path

import pytest
from watchdog.events import FileCreatedEvent, FileModifiedEvent

from daecore.corpus_pause import read_corpus_pause
from daecore.retrieval import delta as delta_module
from daecore.server import watch_queues
from daecore.storage.index import connections, errors, metadata, pointer
from tests._helpers.serving_index import publish_index
from tests._helpers.watching import OVERFLOW_QUIET_MS, wait_for


def test_recovery_of_a_missing_index_does_not_create_an_empty_database(watched_corpus, monkeypatch):
    harness = watched_corpus
    base = harness.serving.config().index_path
    base.unlink()
    document = harness.root / 'docs' / 'guide.md'
    document.write_text('# Guide\n', encoding='utf-8')

    def missing(*_args, **_kwargs):
        raise FileNotFoundError('the index disappeared')

    monkeypatch.setattr(delta_module, 'delta_update_for_file', missing)
    harness.emit(FileModifiedEvent(str(document)))
    wait_for(lambda: [row for row in harness.receipts('error')
                      if 'scope blocked' in row.get('error', '')])
    assert not base.exists(), 'a failed inventory read provisioned a new database'


@pytest.mark.usefixtures('generation_publication_authority')
@pytest.mark.parametrize('disposition', ['unreadable', 'malformed', 'unsupported'])
def test_startup_watcher_reparses_identical_bytes_after_an_unsettled_parse(watched_corpus, monkeypatch, disposition):
    from dataclasses import replace

    from daecore.retrieval.build.global_build import build_global_index
    from daecore.storage.index import ingestion_reports
    from daecore.workspace.registry import load_registry
    from tests._helpers.model_stubs import model_free_release_stack

    harness = watched_corpus
    document = harness.root / 'docs' / 'empty.md'
    document.write_text('# Heading only\n', encoding='utf-8')
    config = harness.serving.config()
    with model_free_release_stack(monkeypatch=monkeypatch):
        build_global_index(config, load_registry())
        with closing(connections.open_db(config.index_path)) as conn:
            entry, = ingestion_reports.read_ingestion_report_entries(
                conn, workspace_id='ws-test', entry_kind='parser', source_path='docs/empty.md')
            assert entry.parser_disposition == 'empty'
            ingestion_reports.upsert_ingestion_entries(conn, [replace(entry, parser_disposition=disposition)])
            ingestion_reports.finalize_ingestion_report(conn, 'ws-test')
            conn.commit()

        def settled():
            with closing(connections.open_db_readonly(config.index_path, allow_wal=True)) as conn:
                current, = ingestion_reports.read_ingestion_report_entries(
                    conn, workspace_id='ws-test', entry_kind='parser', source_path='docs/empty.md')
                return current.parser_disposition == 'empty'

        harness.restart()
        wait_for(settled)
        assert not harness.receipts('error')


@pytest.mark.usefixtures('generation_publication_authority')
@pytest.mark.parametrize('initially_readable', [True, False])
def test_only_a_later_publication_rearms_a_blocked_scope(watched_corpus, monkeypatch, initially_readable):
    harness = watched_corpus
    serving = harness.serving
    base = serving.config().index_path
    if initially_readable:
        publish_index(base)
    document = harness.root / 'docs' / 'guide.md'
    document.write_text('# Guide\n', encoding='utf-8')
    attempts = []
    broken = True

    def delta(_config, path, **_kwargs):
        attempts.append(path)
        if broken:
            raise OSError('index is temporarily unreadable')
        return {'action': 'modified', 'source_path': 'docs/guide.md',
                'inserted': 1, 'deleted': 0, 'unchanged': 0, 'chunk_count': 1}

    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    harness.emit(FileModifiedEvent(str(document)))
    blocked = wait_for(lambda: [row for row in harness.receipts('error')
                               if 'scope blocked' in row.get('error', '')])
    initial_attempts = len(attempts)
    assert initial_attempts >= 3
    assert 'resumes on its next change' in blocked[0]['error']
    assert 'daecore refresh' in blocked[0]['error']
    broken = False

    if initially_readable:
        # An in-place write changes the database stat, but cannot rearm work
        # against the same published generation.
        with closing(connections.open_db(pointer.resolve_index_path(base))) as conn:
            metadata.set_meta(conn, 'unblock-test', 'changed')
            conn.commit()
        serving.watchers.reconcile_corpus()
        assert not harness.receipts('watcher_unblocked')
    else:
        # The first readable generation only establishes a baseline when the
        # generation at the time of failure was unknown.
        publish_index(base)
        serving.watchers.reconcile_corpus()
        assert not harness.receipts('watcher_unblocked')

    publish_index(base)
    for _ in range(3):
        assert serving.watchers.snapshot()['corpus']['blocked_scopes'] == 1
    assert len(attempts) == initial_attempts
    assert not harness.receipts('watcher_unblocked')
    serving.watchers.reconcile_corpus()
    wait_for(lambda: harness.receipts('watcher_recovered'))
    assert len(harness.receipts('watcher_unblocked')) == 1
    assert len(attempts) == initial_attempts + 1
    assert serving.watchers.snapshot()['corpus']['blocked_scopes'] == 0


def test_a_change_after_the_cooldown_rearms_a_blocked_scope(watched_corpus, monkeypatch):
    harness = watched_corpus
    monkeypatch.setattr(watch_queues, 'BLOCKED_SCOPE_COOLDOWN_SECONDS', 0.0)
    document = harness.root / 'docs' / 'guide.md'
    document.write_text('# Guide\n', encoding='utf-8')
    broken = True

    def delta(_config, _path, **_kwargs):
        if broken:
            raise OSError('index is temporarily unreadable')
        return {'action': 'modified', 'source_path': 'docs/guide.md',
                'inserted': 1, 'deleted': 0, 'unchanged': 0, 'chunk_count': 1}

    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    harness.emit(FileModifiedEvent(str(document)))
    wait_for(lambda: [row for row in harness.receipts('error') if 'scope blocked' in row.get('error', '')])
    broken = False
    document.write_text('# Guide, repaired\n', encoding='utf-8')
    harness.emit(FileModifiedEvent(str(document)))
    wait_for(lambda: harness.receipts('watcher_recovered'))
    assert [(row['scope'], row['recovery']) for row in harness.receipts('watcher_unblocked')] == [
        ('ws-test', 'change-after-cooldown'),
    ]
    assert harness.serving.watchers.snapshot()['corpus']['blocked_scopes'] == 0


@pytest.mark.parametrize('overflow', [False, True])
@pytest.mark.parametrize('error_type, reason', [
    (errors.PassageGeometryMismatchError, 'passage_geometry_drift'),
    (errors.EmbeddingCompatibilityMismatchError, 'embedding_compatibility_drift'),
])
def test_geometry_drift_pauses_once_without_reporting_recovery(watched_corpus, monkeypatch, overflow, error_type, reason):
    harness = watched_corpus
    if overflow:
        monkeypatch.setattr(watch_queues, 'CORPUS_CHANGE_QUEUE_LIMIT', 1)
    paths = [harness.root / 'docs' / name for name in ('a.md', 'b.md')]
    for path in paths:
        path.write_text('# Guide\n', encoding='utf-8')
    calls = []

    def drift(_config, path, **_kwargs):
        calls.append(path)
        raise error_type('index contract changed')

    monkeypatch.setattr(delta_module, 'delta_update_for_file', drift)
    harness.emit(*(FileCreatedEvent(str(path)) for path in paths))
    wait_for(lambda: harness.receipts('watcher_paused'))
    harness.emit(FileModifiedEvent(str(paths[-1])))
    harness.serving.close()
    assert calls == [paths[0]]
    assert len(harness.receipts('watcher_paused')) == 1
    assert not harness.receipts('watcher_recovered')
    pause = read_corpus_pause(scope='ws-test')
    assert pause.reason == reason and pause.required_action == 'daecore refresh --all'


@pytest.mark.parametrize('watched_corpus', [OVERFLOW_QUIET_MS], indirect=True)
@pytest.mark.parametrize('permanent', [False, True])
def test_recovery_retries_only_bad_files_and_keeps_healthy_files_live(watched_corpus, monkeypatch, permanent):
    harness = watched_corpus
    monkeypatch.setattr(watch_queues, 'CORPUS_CHANGE_QUEUE_LIMIT', 1)
    paths = [harness.root / 'docs' / name for name in ('bad.md', 'good.md')]
    for path in paths:
        path.write_text('# Guide\n', encoding='utf-8')
    calls = Counter()

    def delta(config, path, **_kwargs):
        calls[path.name] += 1
        if path.name == 'bad.md' and (permanent or calls[path.name] == 1):
            raise OSError('file is unreadable')
        return {'action': 'modified', 'source_path': path.relative_to(config.repo_root).as_posix(),
                'inserted': 1, 'deleted': 0, 'unchanged': 0, 'chunk_count': 1}

    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    harness.emit(*(FileCreatedEvent(str(path)) for path in paths))
    if permanent:
        row = wait_for(lambda: [row for row in harness.receipts('error')
                               if 'gave up' in row.get('error', '')])[0]
        assert 'bad.md' in row['error'] and 'good.md' not in row['error']
        assert not harness.receipts('watcher_recovered')
    else:
        wait_for(lambda: harness.receipts('watcher_recovered'))
    assert calls == {'bad.md': 2, 'good.md': 1}
    assert harness.serving.watchers.snapshot()['corpus']['blocked_scopes'] == 0
    paths[1].write_text('# Guide, edited\n', encoding='utf-8')
    harness.emit(FileModifiedEvent(str(paths[1])))
    wait_for(lambda: calls['good.md'] == 2)


@pytest.mark.parametrize('resolution', ['later-change', 'workspace-disabled'])
def test_a_given_up_file_stays_in_the_status_while_it_is_still_owed(watched_corpus, monkeypatch, resolution):
    from daecore.workspace.config_transaction import set_workspace_disabled

    harness = watched_corpus
    monkeypatch.setattr(watch_queues, 'CORPUS_CHANGE_QUEUE_LIMIT', 1)
    bad, good = [harness.root / 'docs' / name for name in ('bad.md', 'good.md')]
    for path in (bad, good):
        path.write_text('# Guide\n', encoding='utf-8')
    unreadable = {'bad.md'}

    def delta(config, path, **_kwargs):
        if path.name in unreadable:
            raise OSError('file is unreadable')
        return {'action': 'modified', 'source_path': path.relative_to(config.repo_root).as_posix(),
                'inserted': 1, 'deleted': 0, 'unchanged': 0, 'chunk_count': 1}

    def corpus():
        return harness.serving.watchers.snapshot()['corpus']

    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    harness.emit(*(FileCreatedEvent(str(path)) for path in (bad, good)))

    wait_for(lambda: corpus()['given_up_count'] == 1)
    assert [os.path.basename(path) for path in corpus()['given_up_paths']] == ['bad.md']
    if resolution == 'later-change':
        # Its next change retries it; once that applies, nothing is left unresolved.
        unreadable.clear()
        bad.write_text('# Guide, repaired\n', encoding='utf-8')
        harness.emit(FileModifiedEvent(str(bad)))
        wait_for(lambda: corpus()['given_up_count'] == 0)
    else:
        # A workspace the operator turned off owes nothing.
        set_workspace_disabled('ws-test', True)
        assert corpus()['given_up_count'] == 0
    assert corpus()['given_up_paths'] == []


def _give_up_on_bad(harness, monkeypatch) -> Counter:
    """Give up on ``bad.md`` after two failed recovery passes while ``good.md`` applies."""
    monkeypatch.setattr(watch_queues, 'CORPUS_CHANGE_QUEUE_LIMIT', 1)
    paths = [harness.root / 'docs' / name for name in ('bad.md', 'good.md')]
    for path in paths:
        path.write_text('# Guide\n', encoding='utf-8')
    calls = Counter()

    def delta(config, path, **_kwargs):
        calls[path.name] += 1
        if path.name == 'bad.md':
            raise OSError('file is unreadable')
        return {'action': 'modified', 'source_path': path.relative_to(config.repo_root).as_posix(),
                'inserted': 1, 'deleted': 0, 'unchanged': 0, 'chunk_count': 1}

    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    harness.emit(*(FileCreatedEvent(str(path)) for path in paths))
    wait_for(lambda: harness.serving.watchers.snapshot()['corpus']['given_up_count'] == 1)
    return calls


def _recorded_given_up() -> dict[str, list[str]]:
    from daecore.server.watch_queues import given_up_path

    scopes = json.loads(given_up_path().read_text(encoding='utf-8'))['scopes']
    return {scope: [os.path.basename(path) for path in paths] for scope, paths in scopes.items()}


def test_a_file_given_up_before_a_restart_is_retried_and_shown_after_it(watched_corpus, monkeypatch):
    import time

    from daecore.server.watch_queues import given_up_path
    from daecore.storage.index import chunk_projection
    from tests._helpers.chunks import make_chunk, project_chunks

    harness = watched_corpus
    base = harness.serving.config().index_path
    monkeypatch.setattr(watch_queues, 'CORPUS_CHANGE_QUEUE_LIMIT', 1)
    bad, good = [harness.root / 'docs' / name for name in ('bad.md', 'good.md')]
    # Both files are indexed already, and their edits predate the next successful delta.
    with closing(connections.open_db(base)) as conn:
        for path in (bad, good):
            path.write_text('# Edited content\n', encoding='utf-8')
            os.utime(path, (time.time() - 20, time.time() - 20))
            chunk = project_chunks([make_chunk(
                'Previous indexed content ' + path.name, source='docs',
                source_path='docs/' + path.name, workspace_id='ws-test',
            )], source_name='docs')[0]
            chunk_projection.stage_chunk(conn, chunk=chunk, now_epoch=int(time.time()) - 40)
        conn.commit()
    unreadable = {'bad.md'}
    calls = Counter()

    def delta(config, path, **_kwargs):
        calls[path.name] += 1
        if path.name in unreadable:
            raise OSError('temporarily unreadable file')
        # A successful delta moves the index-wide watermark past the failed edit.
        with closing(connections.open_db(base)) as conn:
            metadata.set_meta(conn, 'indexed_at_micro', repr(time.time()))
            conn.commit()
        return {'action': 'modified', 'source_path': 'docs/' + path.name,
                'inserted': 1, 'deleted': 1, 'unchanged': 0, 'chunk_count': 1}

    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    harness.emit(*(FileCreatedEvent(str(path)) for path in (bad, good)))
    wait_for(lambda: harness.serving.watchers.snapshot()['corpus']['given_up_count'] == 1)
    # The record is saved just after the count changes; the restart below needs it.
    wait_for(given_up_path().is_file)
    tried = calls['bad.md']
    unreadable.clear()

    harness.restart()

    # The new daemon still owes the file, and its startup sweep retries it.
    wait_for(lambda: calls['bad.md'] > tried)
    wait_for(lambda: harness.serving.watchers.snapshot()['corpus']['given_up_count'] == 0)
    # The maintenance tick records the resolution.
    harness.serving.watchers.reconcile_corpus()
    assert _recorded_given_up() == {}


def _publish_as_a_refresh(harness) -> None:
    """Publish a generation from outside the daemon, stamped as a refresh stamps it."""
    config = harness.serving.config()
    with closing(connections.open_db(publish_index(config.index_path))) as conn:
        metadata.set_meta(conn, 'config_hash', config.registry_signature)
        metadata.set_meta(conn, 'authority_geometry_hash', config.authority_geometry_hash)
        conn.commit()


@pytest.mark.parametrize('persisted', [False, True], ids=['offline-edit', 'persisted-debt'])
@pytest.mark.parametrize('failure', ['exception', 'refused', 'queue-start'])
def test_startup_handoff_retries_without_another_edit_or_publication(watched_corpus, monkeypatch, persisted, failure):
    from daecore.server.change_queue import CoalescingChangeQueue
    from daecore.workspace.filesystem import inspect_root
    from daecore.workspace.probes import RootProbePool

    harness = watched_corpus
    monkeypatch.setattr(RootProbePool, 'poll', lambda _pool, entries, **_kwargs: [
        (entry, inspect_root(entry.root_path, entry.root_identity)) for entry in entries])
    if persisted:
        _give_up_on_bad(harness, monkeypatch)
    else:
        (harness.root / 'docs' / 'bad.md').write_text('# Offline edit\n', encoding='utf-8')
    applied = []

    def delta(config, path, **_kwargs):
        applied.append(path.name)
        return {'action': 'modified', 'source_path': path.relative_to(config.repo_root).as_posix(),
                'inserted': 1, 'deleted': 0, 'unchanged': 0, 'chunk_count': 1}

    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    enqueue, start = CoalescingChangeQueue.enqueue, threading.Thread.start

    def failed_enqueue(queue, path, **kwargs):
        if Path(path).name == 'bad.md':
            if failure == 'exception':
                raise OSError('startup routing interrupted')
            return False
        return enqueue(queue, path, **kwargs)

    def failed_start(worker):
        if worker.name == 'daecore-corpus-change-queue':
            raise RuntimeError('queue startup interrupted')
        return start(worker)

    with monkeypatch.context() as fault:
        if failure == 'queue-start':
            fault.setattr(threading.Thread, 'start', failed_start)
        else:
            fault.setattr(CoalescingChangeQueue, 'enqueue', failed_enqueue)
        harness.restart()
        assert 'bad.md' not in applied
    for _ in range(3):
        harness.serving.watchers.reconcile_corpus()
    wait_for(lambda: 'bad.md' in applied)
    wait_for(lambda: harness.serving.watchers.snapshot()['corpus']['given_up_count'] == 0)


@contextmanager
def _park_replay_worker(serving):
    entered, release = threading.Event(), threading.Event()

    def parked():
        entered.set()
        assert release.wait(5)

    assert serving.run_background('daecore-given-up-replay', parked)
    try:
        assert entered.wait(2)
        yield
    finally:
        release.set()
        assert serving._work.wait_for('daecore-given-up-replay')


@pytest.mark.usefixtures('generation_publication_authority')
@pytest.mark.parametrize('handoff', ['ready', 'busy', 'start-fails'])
def test_a_given_up_file_is_retried_once_a_refresh_publishes_elsewhere(watched_corpus, monkeypatch, handoff):
    from daecore.workspace.filesystem import inspect_root
    from daecore.workspace.probes import RootProbePool

    harness = watched_corpus
    serving = harness.serving
    _publish_as_a_refresh(harness)
    # The first tick checks the workspace root in process; routed events wait for that check.
    monkeypatch.setattr(RootProbePool, 'poll', lambda _pool, entries, **_kwargs: [
        (entry, inspect_root(entry.root_path, entry.root_identity)) for entry in entries])
    monkeypatch.setattr(watch_queues, 'CORPUS_CHANGE_QUEUE_LIMIT', 1)
    bad, good = [harness.root / 'docs' / name for name in ('bad.md', 'good.md')]
    for path in (bad, good):
        path.write_text('# Guide\n', encoding='utf-8')
    unreadable = {'bad.md'}
    calls = Counter()

    def delta(config, path, **_kwargs):
        calls[path.name] += 1
        if path.name in unreadable:
            raise OSError('file is unreadable')
        return {'action': 'modified', 'source_path': path.relative_to(config.repo_root).as_posix(),
                'inserted': 1, 'deleted': 0, 'unchanged': 0, 'chunk_count': 1}

    def corpus():
        return harness.serving.watchers.snapshot()['corpus']

    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    harness.emit(*(FileCreatedEvent(str(path)) for path in (bad, good)))
    wait_for(lambda: corpus()['given_up_count'] == 1)
    unreadable.clear()
    tried = calls['bad.md']
    for _ in range(3):
        harness.serving.watchers.reconcile_corpus()
    # Without a publication, ticks leave the given-up path alone; a retry
    # would run in the background well within this pause.
    threading.Event().wait(0.5)
    assert calls['bad.md'] == tried and corpus()['given_up_count'] == 1

    _publish_as_a_refresh(harness)
    if handoff == 'busy':
        with _park_replay_worker(serving):
            serving.watchers.reconcile_corpus()
            assert calls['bad.md'] == tried
    elif handoff == 'start-fails':
        start = threading.Thread.start

        def cannot_start(thread):
            if thread.name == 'daecore-given-up-replay':
                raise RuntimeError('replay worker could not start')
            return start(thread)

        with monkeypatch.context() as fault:
            fault.setattr(threading.Thread, 'start', cannot_start)
            with pytest.raises(RuntimeError, match='could not start'):
                serving.watchers.reconcile_corpus()
    harness.serving.watchers.reconcile_corpus()
    wait_for(lambda: corpus()['given_up_count'] == 0)
    assert calls['bad.md'] == tried + 1


@pytest.mark.parametrize('saved_by', ['tick', 'shutdown'])
def test_a_given_up_record_that_failed_to_save_is_saved_later(watched_corpus, monkeypatch, saved_by):
    from daecore import _atomic_file
    from daecore.server.watch_queues import given_up_path

    harness = watched_corpus
    write = _atomic_file.atomic_write_bytes
    failing = True

    def flaky_write(dest, payload):
        if failing and Path(dest).name == given_up_path().name:
            return False
        return write(dest, payload)

    monkeypatch.setattr(_atomic_file, 'atomic_write_bytes', flaky_write)
    _give_up_on_bad(harness, monkeypatch)
    assert not given_up_path().exists()
    harness.serving.watchers.reconcile_corpus()
    assert not given_up_path().exists()

    failing = False
    if saved_by == 'tick':
        harness.serving.watchers.reconcile_corpus()
    else:
        harness.serving.close()
    assert _recorded_given_up() == {'ws-test': ['bad.md']}


def test_the_tick_returns_after_a_save_already_writing(watched_corpus, monkeypatch):
    from daecore import _atomic_file
    from daecore.server.watch_queues import given_up_path

    harness = watched_corpus
    write = _atomic_file.atomic_write_bytes
    writing, release = threading.Event(), threading.Event()

    def slow_write(dest, payload):
        if Path(dest).name == given_up_path().name:
            writing.set()
            release.wait(5)
        return write(dest, payload)

    monkeypatch.setattr(_atomic_file, 'atomic_write_bytes', slow_write)
    _give_up_on_bad(harness, monkeypatch)
    assert writing.wait(5)
    tick = threading.Thread(target=harness.serving.watchers.reconcile_corpus)
    tick.start()
    tick.join(0.2)
    # The save already writing has taken the pending change; the tick waits for it to land.
    assert tick.is_alive()
    release.set()
    tick.join(5)
    assert not tick.is_alive()
    assert _recorded_given_up() == {'ws-test': ['bad.md']}


@pytest.mark.parametrize('damaged', [
    '{"schema_version": 1, "scopes": {', '["not", "a", "record"]',
    '{"schema_version": 1, "scopes": {"ws-test": "not-a-list"}}',
    '{"schema_version": 1, "scopes": {"ws-test": [null]}}',
])
def test_an_unreadable_given_up_record_is_kept_and_read_again_later(watched_corpus, monkeypatch, damaged):
    from daecore.server.watch_queues import given_up_path
    from daecore.workspace.filesystem import inspect_root
    from daecore.workspace.probes import RootProbePool

    harness = watched_corpus

    def corpus():
        return harness.serving.watchers.snapshot()['corpus']

    # The first tick checks the workspace root in process; routed events wait for that check.
    monkeypatch.setattr(RootProbePool, 'poll', lambda _pool, entries, **_kwargs: [
        (entry, inspect_root(entry.root_path, entry.root_identity)) for entry in entries])

    given_up_path().write_text(damaged, encoding='utf-8')
    harness.restart()
    assert corpus()['given_up_record_unreadable'] is True
    calls = _give_up_on_bad(harness, monkeypatch)
    harness.serving.watchers.reconcile_corpus()
    # Neither the give-up nor the tick replaced the record this daemon could not read.
    assert given_up_path().read_text(encoding='utf-8') == damaged
    assert corpus()['given_up_record_unreadable'] is True

    owed = harness.root / 'docs' / 'owed.md'
    owed.write_text('# Owed\n', encoding='utf-8')
    given_up_path().write_text(json.dumps({'schema_version': 1, 'scopes': {'ws-test': [str(owed)]}}),
                               encoding='utf-8')
    with _park_replay_worker(harness.serving):
        harness.serving.watchers.reconcile_corpus()
        assert calls['owed.md'] == 0
    harness.serving.watchers.reconcile_corpus()
    assert corpus()['given_up_record_unreadable'] is False
    # The late read retries the path it owed and keeps what this daemon gave up.
    wait_for(lambda: calls['owed.md'] == 1)
    wait_for(lambda: [os.path.basename(path) for path in corpus()['given_up_paths']] == ['bad.md'])
    harness.serving.watchers.reconcile_corpus()
    assert _recorded_given_up() == {'ws-test': ['bad.md']}


def test_a_given_up_record_another_version_wrote_is_discarded(tmp_path, monkeypatch):
    from daecore.server.watch_queues import given_up_path, read_given_up

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    given_up_path().parent.mkdir(parents=True)
    given_up_path().write_text(json.dumps({'schema_version': 2, 'scopes': {'ws-test': ['owed.md']}}),
                               encoding='utf-8')
    assert read_given_up() == {}
    # A damaged record of this version is still kept and read again later.
    given_up_path().write_text('{"schema_version": 1, "scopes": {', encoding='utf-8')
    assert read_given_up() is None


@pytest.mark.parametrize('failure', ['exception', 'refused'])
def test_partial_replay_keeps_only_paths_not_yet_accepted(watched_corpus, monkeypatch, failure):
    from daecore.server.change_queue import CoalescingChangeQueue
    from daecore.server.watch_queues import given_up_path
    from daecore.workspace.filesystem import inspect_root
    from daecore.workspace.probes import RootProbePool

    harness = watched_corpus
    given_up_path().write_text('{', encoding='utf-8')
    harness.restart()
    monkeypatch.setattr(RootProbePool, 'poll', lambda _pool, entries, **_kwargs: [
        (entry, inspect_root(entry.root_path, entry.root_identity)) for entry in entries])
    first, second = [harness.root / 'docs' / name for name in ('first.md', 'second.md')]
    for path in (first, second):
        path.write_text('# Retry this file\n', encoding='utf-8')
    given_up_path().write_text(json.dumps({'schema_version': 1, 'scopes': {
        'ws-test': [str(first), str(second)]}}), encoding='utf-8')
    applied = Counter()

    def apply(config, path, **_kwargs):
        applied[path.name] += 1
        return {'action': 'modified', 'source_path': path.relative_to(config.repo_root).as_posix(),
                'inserted': 1, 'deleted': 0, 'unchanged': 0, 'chunk_count': 1}

    monkeypatch.setattr(delta_module, 'delta_update_for_file', apply)
    service = harness.serving.watchers
    enqueue = CoalescingChangeQueue.enqueue

    def interrupted(queue, path, **kwargs):
        if Path(path) == second:
            if failure == 'exception':
                raise OSError('routing interrupted')
            return False
        return enqueue(queue, path, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(CoalescingChangeQueue, 'enqueue', interrupted)
        service.reconcile_corpus()
        assert harness.serving._work.wait_for('daecore-given-up-replay')
        wait_for(lambda: applied['first.md'] == 1)
        assert applied['second.md'] == 0
    service.reconcile_corpus()
    wait_for(lambda: service.snapshot()['corpus']['given_up_count'] == 0)
    assert applied == {'first.md': 1, 'second.md': 1}


@pytest.mark.usefixtures('generation_publication_authority')
def test_older_replay_acknowledgement_does_not_consume_a_new_publication(watched_corpus, monkeypatch):
    harness = watched_corpus
    _publish_as_a_refresh(harness)
    _give_up_on_bad(harness, monkeypatch)
    queues = harness.serving.watchers._watch_queues
    assert queues.pending_replays() == []
    with monkeypatch.context() as unreadable:
        def cannot_read(_path):
            raise OSError('generation pointer temporarily unavailable')
        unreadable.setattr(pointer, 'read_pointer', cannot_read)
        assert queues.pending_replays() == []
    assert queues.pending_replays() == []
    _publish_as_a_refresh(harness)
    (path, old_token), = queues.pending_replays()
    _publish_as_a_refresh(harness)
    (same_path, new_token), = queues.pending_replays()
    assert same_path == path and new_token is not old_token
    queues.acknowledge_replay(path, old_token)
    assert queues.pending_replays() == [(path, new_token)]
    queues.acknowledge_replay(path, new_token)
    assert queues.pending_replays() == []


@pytest.mark.usefixtures('generation_publication_authority')
@pytest.mark.parametrize('owed_before', [False, True])
def test_a_retry_owed_during_an_apply_survives_its_success(watched_corpus, monkeypatch, owed_before):
    from daecore.server.change_queue import QueueOutcome

    harness = watched_corpus
    _publish_as_a_refresh(harness)
    _give_up_on_bad(harness, monkeypatch)
    queues = harness.serving.watchers._watch_queues
    assert queues.pending_replays() == []
    if owed_before:
        # The apply starts owing an older retry, which the newer one replaces.
        _publish_as_a_refresh(harness)
        assert len(queues.pending_replays()) == 1
    bad = harness.root / 'docs' / 'bad.md'
    owed = []

    def delta(config, path, **_kwargs):
        # A refresh publishes while this apply still runs, so the new generation owes a retry.
        _publish_as_a_refresh(harness)
        owed.extend(queues.pending_replays())
        return {'action': 'modified', 'source_path': path.relative_to(config.repo_root).as_posix(),
                'inserted': 1, 'deleted': 0, 'unchanged': 0, 'chunk_count': 1}

    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    config = harness.serving.watchers._config_for_event_path(bad)
    assert queues._apply_corpus_queued_event(str(bad), 'ws-test', config) is QueueOutcome.APPLIED
    assert len(owed) == 1
    assert queues.pending_replays() == owed


@pytest.mark.parametrize('watched_corpus', [OVERFLOW_QUIET_MS], indirect=True)
def test_a_concurrent_new_path_keeps_its_first_retry_when_an_old_path_gives_up(watched_corpus, monkeypatch):
    harness = watched_corpus
    monkeypatch.setattr(watch_queues, 'CORPUS_CHANGE_QUEUE_LIMIT', 1)
    bad, good, fresh = [harness.root / 'docs' / name for name in ('bad.md', 'good.md', 'fresh.md')]
    for path in (bad, good):
        path.write_text('# Guide\n', encoding='utf-8')
    first_recovery, release = threading.Event(), threading.Event()
    calls = Counter()

    def delta(config, path, **_kwargs):
        calls[path.name] += 1
        if path == bad:
            if calls[path.name] == 1:
                first_recovery.set()
                # Inside the worker: expiring here would end the recovery silently.
                assert release.wait(30)
            raise OSError('bad file')
        if path == fresh and calls[path.name] == 1:
            raise OSError('new file temporarily locked')
        return {'action': 'modified', 'source_path': path.relative_to(config.repo_root).as_posix(),
                'inserted': 1, 'deleted': 0, 'unchanged': 0, 'chunk_count': 1}

    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    try:
        harness.emit(FileCreatedEvent(str(bad)), FileCreatedEvent(str(good)))
        assert first_recovery.wait(30)
        fresh.write_text('# Fresh\n', encoding='utf-8')
        harness.emit(FileCreatedEvent(str(fresh)))
    finally:
        release.set()
    wait_for(lambda: harness.receipts('watcher_recovered'))
    assert calls == {'bad.md': 2, 'good.md': 1, 'fresh.md': 2}
    give_up = [row for row in harness.receipts('error') if 'gave up' in row['error']]
    assert len(give_up) == 1
    assert 'bad.md' in give_up[0]['error'] and 'fresh.md' not in give_up[0]['error']
    # The narrowed pass that recovered the new path never retried the given-up one.
    given_up = harness.serving.watchers.snapshot()['corpus']['given_up_paths']
    assert [os.path.basename(path) for path in given_up] == ['bad.md']


@pytest.mark.parametrize('watched_corpus', [OVERFLOW_QUIET_MS], indirect=True)
@pytest.mark.parametrize('fence_at_start', [True, False])
def test_foreground_observation_defers_inventory_work_and_can_run_between_paths(watched_corpus, monkeypatch, fence_at_start):
    from daecore.daemon.quiescence import get_quiescence_controller

    harness = watched_corpus
    monkeypatch.setattr(watch_queues, 'CORPUS_CHANGE_QUEUE_LIMIT', 1)
    paths = [harness.root / 'docs' / name for name in ('a.md', 'b.md')]
    for path in paths:
        path.write_text('# Guide\n', encoding='utf-8')
    calls, scans = [], []
    controller = get_quiescence_controller()
    scandir = os.scandir

    def observed_scan(path):
        if threading.current_thread().name == 'daecore-corpus-change-queue':
            scans.append(path)
        return scandir(path)

    def delta(config, path, **_kwargs):
        calls.append(path)
        if not fence_at_start and len(calls) == 1:
            controller.request_quiescence('foreground observation between files')
        return {'action': 'modified', 'source_path': path.relative_to(config.repo_root).as_posix(),
                'inserted': 1, 'deleted': 0, 'unchanged': 0, 'chunk_count': 1}

    monkeypatch.setattr(os, 'scandir', observed_scan)
    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    if fence_at_start:
        controller.request_quiescence('foreground observation before recovery')
    try:
        harness.emit(*(FileCreatedEvent(str(path)) for path in paths))
        wait_for(lambda: harness.serving.watchers.snapshot()['corpus']['oldest_deferred_age_seconds'] is not None)
        assert not harness.receipts('watcher_recovered')
        assert controller.snapshot().active_units == ()
        if fence_at_start:
            assert scans == [], 'a fenced recovery still walked the source tree'
            assert calls == []
        else:
            assert calls == [paths[0]]
        controller.reopen_after_failed_maintenance()
        wait_for(lambda: harness.receipts('watcher_recovered'))
        assert calls == (paths if fence_at_start else [paths[0], *paths])
    finally:
        controller.reopen_after_failed_maintenance()
