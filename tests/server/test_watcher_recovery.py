"""Recovery is keyed by file and survives losing the in-memory watcher queue."""
from hashlib import sha256

import pytest
from watchdog.events import FileModifiedEvent

from tests._helpers.watching import wait_for


def test_a_failed_read_keeps_its_passages_and_does_not_block_its_neighbor_across_restart(watched_corpus):
    from tests.indexing.test_file_ingest import _locked

    harness = watched_corpus
    key = 'docs/anchor.md'
    bad = harness.root / key
    before = harness.file(key)
    assert before.verdict == 'indexed'
    bad.write_bytes(b'# Changed\n\nThis edit cannot be read just yet.')
    good = harness.root / 'docs/good.md'
    good.write_bytes(b'# Healthy\n\nThis neighboring document can still be read.')
    with _locked(bad):
        harness.emit(FileModifiedEvent(str(bad)), FileModifiedEvent(str(good)))
        wait_for(lambda: (row := harness.file(key)) and row.attempt_cause)
        wait_for(lambda: (row := harness.file('docs/good.md')) and row.stored_fingerprint == sha256(good.read_bytes()).hexdigest())
        failed = harness.file(key)
        assert failed.stored_fingerprint == before.stored_fingerprint
        assert failed.passage_count == before.passage_count > 0
        harness.restart()
        assert harness.file(key).next_attempt_at == failed.next_attempt_at
    bad.write_bytes(b'# Recovered\n\nA new save makes this file immediately due.')
    harness.emit(FileModifiedEvent(str(bad)))
    wait_for(lambda: harness.file(key).stored_fingerprint == sha256(bad.read_bytes()).hexdigest())
    assert harness.file(key).attempt_cause is None


def test_an_older_delivery_does_not_consume_a_second_hint_queued_during_a_routing_refusal(watched_corpus, monkeypatch):
    from daecore.paths import home
    from daecore.server.watch.queues import WatchQueues

    harness = watched_corpus
    key = 'docs/anchor.md'
    path = harness.root / key
    old = harness.file(key)
    retired = home() / 'config.toml'
    first = b'# First\n\nDeferred first edit.'
    second = b'# Second\n\nSaved again during delivery.'
    delivered = []
    acknowledge = WatchQueues.acknowledge_replay

    def save_during_acknowledgment(queues, received, token):
        if received == path:
            if not delivered:
                retired.write_bytes(b'registry_version = 3')
                try:
                    path.write_bytes(second)
                    harness.emit(FileModifiedEvent(str(path)))
                finally:
                    retired.unlink()
            delivered.append(token)
        acknowledge(queues, received, token)

    monkeypatch.setattr(WatchQueues, 'acknowledge_replay', save_during_acknowledgment)
    retired.write_bytes(b'registry_version = 3')
    try:
        path.write_bytes(first)
        harness.emit(FileModifiedEvent(str(path)))
        assert harness.file(key) == old
    finally:
        retired.unlink()

    def applied():
        harness.serving.watchers.reconcile_corpus()
        return len(delivered) >= 2 and harness.file(key).stored_fingerprint == sha256(second).hexdigest()

    wait_for(applied)
    assert delivered[0] is not delivered[1]


def test_checks_of_a_missing_index_leave_the_file_absent(tmp_path):
    from daecore.server.lifecycle import ServingContext
    from daecore.storage.index import generations
    from tests._helpers.serving_index import config_for_index

    config = config_for_index(tmp_path / 'never-built.db')
    with ServingContext(config) as serving:
        assert serving.file_turns.check_workspace(config, trigger='startup').end == 'no-index'
        assert serving.file_turns.observe(config, 'doc.md', embed=pytest.fail) == 'no-index'
    assert not generations.index_exists(config.index_path)
    assert not config.index_path.exists()




@pytest.mark.parametrize('failure', ['refused', 'exception'])
def test_a_tick_retries_only_the_hints_whose_delivery_failed(watched_corpus, monkeypatch, failure):
    from threading import Event

    from daecore.paths import home
    from daecore.server.watch.change_queue import CoalescingChangeQueue
    from daecore.server.watch.queues import WatchQueues

    harness = watched_corpus
    paths = [harness.root / 'docs' / f'{name}.md' for name in ('first', 'second')]
    retired = home() / 'config.toml'
    retired.write_bytes(b'registry_version = 3')
    try:
        for path in paths:
            path.write_bytes(f'# {path.stem}\n\nAwaiting delivery.'.encode())
            harness.emit(FileModifiedEvent(str(path)))
    finally:
        retired.unlink()

    refused = Event()
    release = Event()
    accepted = []
    enqueue = CoalescingChangeQueue.enqueue
    acknowledge = WatchQueues.acknowledge_replay

    def defer_second(queue, key, **kwargs):
        if key == str(paths[1]) and not release.is_set():
            refused.set()
            if failure == 'exception':
                raise OSError('queue temporarily unavailable')
            return False
        return enqueue(queue, key, **kwargs)

    def record(queues, path, token):
        accepted.append(path)
        acknowledge(queues, path, token)

    monkeypatch.setattr(CoalescingChangeQueue, 'enqueue', defer_second)
    monkeypatch.setattr(WatchQueues, 'acknowledge_replay', record)
    harness.serving.watchers.reconcile_corpus()
    assert refused.wait(5)
    assert accepted == paths[:1]
    release.set()

    def finished():
        harness.serving.watchers.reconcile_corpus()
        return accepted == paths and all(
            (row := harness.file('docs/' + path.name)) and row.verdict == 'indexed' for path in paths)

    wait_for(finished)
    assert accepted == paths
