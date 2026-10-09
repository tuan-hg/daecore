"""Blocked updates recover on maintenance, without a mutating health read."""
from __future__ import annotations

import os
import threading
from collections import Counter
from contextlib import closing

import pytest
from watchdog.events import FileCreatedEvent, FileModifiedEvent

from daecore.corpus_pause import read_corpus_pause
from daecore.retrieval import delta as delta_module
from daecore.server import watch_queues
from daecore.storage.index import connections, errors, metadata, pointer
from tests._helpers.serving_index import publish_index
from tests._helpers.watching import wait_for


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
    harness.emit(FileModifiedEvent(str(paths[1])))
    wait_for(lambda: calls['good.md'] == 2)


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
                assert release.wait(5)
            raise OSError('bad file')
        if path == fresh and calls[path.name] == 1:
            raise OSError('new file temporarily locked')
        return {'action': 'modified', 'source_path': path.relative_to(config.repo_root).as_posix(),
                'inserted': 1, 'deleted': 0, 'unchanged': 0, 'chunk_count': 1}

    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    try:
        harness.emit(FileCreatedEvent(str(bad)), FileCreatedEvent(str(good)))
        assert first_recovery.wait(5)
        fresh.write_text('# Fresh\n', encoding='utf-8')
        harness.emit(FileCreatedEvent(str(fresh)))
    finally:
        release.set()
    wait_for(lambda: harness.receipts('watcher_recovered'))
    assert calls == {'bad.md': 2, 'good.md': 1, 'fresh.md': 2}
    give_up = [row for row in harness.receipts('error') if 'gave up' in row['error']]
    assert len(give_up) == 1
    assert 'bad.md' in give_up[0]['error'] and 'fresh.md' not in give_up[0]['error']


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
