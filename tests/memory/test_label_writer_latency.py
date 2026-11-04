"""Measure real foreground writes while bounded label commits remain active."""
import contextvars
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.daemon.labeler import Labeler, labeling_lease
from daecore.memory.store import MemoryStore
from tests._helpers.classification import FakeClassifier, use_classifier
from tests._helpers.memory_store import store_config

pytestmark = [pytest.mark.perf, pytest.mark.usefixtures('checked_daecore_home', 'canonical_store_authority')]


def test_paced_labels_keep_foreground_writer_p95_below_two_seconds(tmp_path, monkeypatch):
    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    store = MemoryStore(store_config(tmp_path), encryption_key=b'P' * 32)
    for number in range(256):
        store.remember(f'Existing text number {number} requires a background label.')
    labeler = Labeler(SimpleNamespace(index_path=Path(store.database.memory_dir) / 'no-index.db'), store,
                      store.database.projection_worker_database(), load_classifier=lambda: classifier)
    stop, began = threading.Event(), threading.Event()
    errors, committed = [], []

    def work():
        try:
            with labeling_lease() as held:
                assert held
                while not stop.is_set():
                    batch = labeler.label_batch(pause=stop.wait)
                    if not batch.planned:
                        break
                    assert not batch.dropped and batch.failed == 0
                    assert batch.labeled == batch.planned
                    committed.append(time.monotonic())
                    began.set()
        except BaseException as exc:  # noqa: BLE001 -- propagate worker failures to the test thread
            errors.append(exc)
            began.set()

    context = contextvars.copy_context()
    worker = threading.Thread(target=context.run, args=(work,))
    elapsed = []
    try:
        worker.start()
        assert began.wait(10), 'the labeler never reached its first commit'
        sample_started = time.monotonic()
        for number in range(24):
            started = time.monotonic()
            result = store.remember(f'Foreground memory number {number} arrives during labeling.')
            elapsed.append(time.monotonic() - started)
            assert store.get(result.record.id).content == result.record.content
            time.sleep(0.1)
        sample_ended = time.monotonic()
    finally:
        stop.set()
        worker.join(10)
        assert not worker.is_alive(), 'the labeler did not stop'
        labeler.close()
        store.close()
    assert not errors, errors
    concurrent_commits = sum(sample_started <= at <= sample_ended for at in committed)
    assert concurrent_commits >= 3, 'the sample did not overlap sustained label commits'
    p95 = sorted(elapsed)[22]
    print(f'writer p95={p95:.3f}s over {len(elapsed)} saves and {concurrent_commits} concurrent label commits')
    assert p95 < 2.0
