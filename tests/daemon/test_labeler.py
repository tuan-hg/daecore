"""The labeler labels owed text once, survives failures, and never outlives an erasure."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.classifier.inputs import input_digest, memory_input
from daecore.daemon.labeler import Labeler, LabelingDeferred, LabelingUnavailable, labeling_lease
from daecore.inference.failures import AcceleratorError
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.store import MemoryStore
from tests._helpers.classification import FakeClassifier, label_owed, use_classifier
from tests._helpers.memory_store import store_config

pytestmark = [pytest.mark.ci, pytest.mark.usefixtures('checked_daecore_home', 'canonical_store_authority')]


@pytest.fixture
def store(tmp_path):
    store = MemoryStore(store_config(tmp_path), encryption_key=b'L' * 32)
    try:
        yield store
    finally:
        store.close()


def _labeler(store, classifier, **kwargs) -> Labeler:
    config = SimpleNamespace(index_path=Path(store.database.memory_dir) / 'no-index.db')
    return Labeler(config, store, store.database.projection_worker_database(),
                   load_classifier=lambda: classifier, **kwargs)


def _digest(record) -> bytes:
    return input_digest(memory_input(record.content))


def test_owed_memories_are_labeled_once_and_a_label_is_never_replaced(store, monkeypatch):
    first = FakeClassifier(facet='decision')
    use_classifier(monkeypatch, first)
    records = [store.remember(text).record for text in ('The pool holds ten workers.', 'Retries back off.')]

    assert label_owed(store, classifier=first) == 2
    assert label_owed(store, classifier=first) == 0
    labels = store.facet_labels([_digest(record) for record in records], contract=first.contract_digest)
    assert {label.content_types for label in labels.values()} == {('decision',)}

    # The same text written again owes nothing: labels belong to text, not records.
    store.remember('The pool holds ten workers.', author=MemoryAuthor(producer_id='second-writer'))
    assert label_owed(store, classifier=first) == 0
    assert first.calls == [record.content for record in records]


def test_a_new_contract_owes_everything_again_and_hides_the_old_labels(store, monkeypatch):
    old = FakeClassifier(facet='decision', classifier_version='clf-old')
    use_classifier(monkeypatch, old)
    record = store.remember('A durable rule about cache sizes.').record
    assert label_owed(store, classifier=old) == 1

    new = FakeClassifier(facet='constraint', classifier_version='clf-new')
    use_classifier(monkeypatch, new)
    assert store.facet_labels([_digest(record)], contract=new.contract_digest) == {}
    assert label_owed(store, classifier=new) == 1
    assert store.facet_labels([_digest(record)], contract=new.contract_digest)[_digest(record)].content_types == (
        'constraint',
    )
    assert store.facet_labels([_digest(record)], contract=old.contract_digest)[_digest(record)].content_types == (
        'decision',
    )


def test_nothing_due_never_loads_the_classifier(store, monkeypatch):
    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    loads = []

    def load():
        loads.append(1)
        return classifier

    labeler = Labeler(SimpleNamespace(index_path=Path(store.database.memory_dir) / 'no-index.db'), store,
                      store.database.projection_worker_database(), load_classifier=load)
    try:
        assert labeler.label_batch().planned == 0
        assert loads == []
        store.remember('Now something is owed.')
        assert labeler.label_batch().labeled == 1
        assert loads == [1]
    finally:
        labeler.close()


def test_the_classifier_is_held_only_while_there_is_labeling_to_do(store, monkeypatch):
    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    labeler = _labeler(store, classifier)
    try:
        assert labeler.label_batch().planned == 0
        assert not labeler.resident
        store.remember('A memory that needs a label.')
        assert labeler.label_batch().labeled == 1
        assert labeler.resident
        labeler.release()
        assert not labeler.resident
    finally:
        labeler.close()


def test_an_erasure_while_a_batch_classifies_drops_the_whole_batch(store, monkeypatch):
    record = store.remember('This memory is about to be erased.').record

    class ErasingClassifier(FakeClassifier):
        def classify_batch(self, texts, *, on_progress=None):
            results = super().classify_batch(texts)
            # Erasure completes after the labeler read its inputs.
            store.database.commit_erasure(
                {record.id: record.incarnation_id},
                erasure_generation=store.database.erasure_generation_floor() + 1,
            )
            return results

    classifier = ErasingClassifier()
    use_classifier(monkeypatch, classifier)
    labeler = _labeler(store, classifier)
    try:
        batch = labeler.label_batch()
        assert batch.dropped and batch.labeled == 0
        assert store.facet_labels([_digest(record)], contract=classifier.contract_digest) == {}
        # The erased record is gone, so nothing is owed any more.
        assert labeler.label_batch().planned == 0
    finally:
        labeler.close()


def test_erasure_removes_the_labels_of_the_erased_text(store, monkeypatch):
    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    kept = store.remember('A memory that stays.').record
    erased = store.remember('A memory that goes.').record
    assert label_owed(store, classifier=classifier) == 2

    store.database.commit_erasure(
        {erased.id: erased.incarnation_id},
        erasure_generation=store.database.erasure_generation_floor() + 1,
    )

    remaining = store.facet_labels([_digest(kept), _digest(erased)], contract=classifier.contract_digest)
    assert set(remaining) == {_digest(kept)}


@pytest.mark.parametrize('corruption', ['fingerprint', 'payload'])
def test_erasure_clears_all_derived_labels_when_the_input_binding_is_unknown(store, monkeypatch, corruption):
    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    erased = store.remember('The erased text has a damaged input binding.').record
    kept = store.remember('This separate memory remains canonical.').record
    assert label_owed(store, classifier=classifier) == 2
    conn = store.database._connection()
    if corruption == 'fingerprint':
        conn.execute('UPDATE records SET classifier_input_digest=? WHERE id=?', (b'x' * 32, erased.id))
    else:
        conn.execute('UPDATE records SET payload=? WHERE id=?', ('{}', erased.id))
    conn.commit()
    store.database.commit_erasure(
        {erased.id: erased.incarnation_id},
        erasure_generation=store.database.erasure_generation_floor() + 1,
    )
    assert store.facet_labels([_digest(kept), _digest(erased)], contract=classifier.contract_digest) == {}
    assert store.get(kept.id).content == kept.content


def test_foreground_and_background_batches_share_pacing_outside_the_writer(store, monkeypatch):
    from daecore.daemon import labeler as module

    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    for text in ('First text to label.', 'Second text to label.'):
        store.remember(text)
    waits = []
    clock = [100.0]

    def wait(seconds):
        waits.append(seconds)
        # A real foreground write succeeds while the labeler yields.
        store.remember('Another writer can save during the pause.')
        clock[0] += seconds
        return False

    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=lambda: clock[0], sleep=wait))
    labeler = _labeler(store, classifier, batch_size=1)
    try:
        assert labeler.label_batch().labeled == 1
        assert not waits
        assert labeler.label_batch().labeled == 1
        assert waits == [0.5]
        assert labeler.label_batch(pause=wait).labeled == 1
        assert waits == [0.5, 0.5]
    finally:
        labeler.close()


def test_an_unreconstructable_corpus_input_backs_off_without_starving_later_text(store, monkeypatch):
    from daecore.storage.index import chunk_projection, connections
    from tests._helpers.chunks import projected_chunk, write_source_document

    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    index = Path(store.database.memory_dir) / 'no-index.db'
    with connections.open_db(index) as conn:
        chunk_projection.init_schema(conn)
        for text in ('A damaged binding.', 'A healthy section.'):
            chunk_projection.stage_chunk(conn, chunk=projected_chunk(text, source_path=text + '.md'), now_epoch=1)
            write_source_document(conn, workspace_id='ws-test', source_path=text + '.md', text=text)
        conn.execute('UPDATE chunks SET classifier_input_digest=? WHERE source_path=?',
                     (bytes(32), 'A damaged binding..md'))
        conn.commit()
    labeler = _labeler(store, classifier, batch_size=1, pace_seconds=0)
    try:
        assert labeler.owed().inputs == 2
        failed = labeler.label_batch()
        assert failed.planned == failed.failed == 1 and failed.labeled == 0
        assert labeler.label_batch().labeled == 1
        assert classifier.calls == ['A healthy section.']
        owed = labeler.owed()
        assert owed.inputs == owed.retrying == 1 and owed.due == 0
    finally:
        labeler.close()


def test_a_failing_input_waits_alone_while_the_rest_are_labeled(store, monkeypatch):
    class OneBadText(FakeClassifier):
        def classify_batch(self, texts, *, on_progress=None):
            if any('poison' in text for text in texts):
                raise ValueError('this text cannot be classified')
            return super().classify_batch(texts)

    classifier = OneBadText()
    use_classifier(monkeypatch, classifier)
    good = store.remember('A healthy memory about queues.').record
    bad = store.remember('A poison memory the classifier rejects.').record
    labeler = _labeler(store, classifier)
    try:
        batch = labeler.label_batch()
        assert (batch.labeled, batch.failed) == (1, 1)
        owed = labeler.owed()
        assert (owed.memories, owed.inputs, owed.retrying, owed.due) == (1, 1, 1, 0)
        # Backing off, the failed input is not attempted again yet.
        assert labeler.label_batch().planned == 0
    finally:
        labeler.close()
    labels = store.facet_labels([_digest(good), _digest(bad)], contract=classifier.contract_digest)
    assert set(labels) == {_digest(good)}


def test_a_busy_accelerator_is_a_wait_that_spends_no_attempt(store, monkeypatch):
    class Busy(FakeClassifier):
        def classify_batch(self, texts, *, on_progress=None):
            raise AcceleratorError('gpu_queue_timeout')

    classifier = Busy()
    use_classifier(monkeypatch, classifier)
    store.remember('A memory waiting for the accelerator.')
    labeler = _labeler(store, classifier)
    try:
        with pytest.raises(LabelingDeferred):
            labeler.label_batch()
        owed = labeler.owed()
        assert (owed.retrying, owed.due) == (0, 1)
    finally:
        labeler.close()


def test_only_the_commit_is_admitted_and_a_refused_commit_spends_no_attempt(store, monkeypatch):
    from contextlib import contextmanager

    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    store.remember('A memory labeled outside admission.')
    sought = []

    @contextmanager
    def refused():
        # Admission is sought only after planning and inference finished.
        sought.append(len(classifier.calls))
        yield False

    labeler = _labeler(store, classifier)
    try:
        with pytest.raises(LabelingDeferred):
            labeler.label_batch(admit=refused)
        assert sought == [1]
        owed = labeler.owed()
        assert (owed.retrying, owed.due) == (0, 1)
        assert labeler.label_batch().labeled == 1
    finally:
        labeler.close()


def test_without_a_staged_classifier_nothing_is_labeled(store, monkeypatch):
    use_classifier(monkeypatch, None)
    store.remember('A memory with no classifier to read it.')
    labeler = _labeler(store, None)
    try:
        with pytest.raises(LabelingUnavailable):
            labeler.label_batch()
        with pytest.raises(LabelingUnavailable):
            labeler.owed()
    finally:
        labeler.close()


def test_one_process_labels_at_a_time():
    with labeling_lease() as first:
        assert first
        with labeling_lease() as second:
            assert not second
    with labeling_lease() as again:
        assert again



def test_a_lease_fault_shows_in_status_and_the_worker_keeps_going(store, monkeypatch):
    import errno
    import time
    from contextlib import contextmanager

    from daecore.daemon import labeler as labeler_module
    from daecore.daemon.labeler import LabelerService

    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    attempts = []

    @contextmanager
    def lease():
        attempts.append(True)
        if len(attempts) == 1:
            raise OSError(errno.EACCES, 'the labeling lease was denied')
        yield False  # another process labels; the worker is alive and waiting

    monkeypatch.setattr(labeler_module, 'labeling_lease', lease)
    service = LabelerService(_labeler(store, classifier, pace_seconds=0), idle_seconds=60)
    service.start()
    try:
        seen = []
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and service.status().state != 'elsewhere':
            seen.append(service.status())
            time.sleep(0.01)
        assert any(status.state == 'failed' and 'denied' in (status.detail or '') for status in seen)
        assert service.status().state == 'elsewhere'
    finally:
        service.stop()


def test_background_service_reports_owed_work_and_wakes_for_new_text(store, monkeypatch):
    import time

    from daecore.daemon.labeler import LabelerService

    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    store.remember('The first input awaits a background label.')
    service = LabelerService(_labeler(store, classifier, pace_seconds=0), idle_seconds=60)

    def completed(count):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status = service.status()
            if status.state == 'idle' and status.labeled == count and status.owed is not None:
                assert status.owed.inputs == 0 and status.owed.retrying == 0
                return
            time.sleep(0.01)
        pytest.fail(f'background labeling did not complete: {service.status()}')

    service.start()
    try:
        completed(1)
        store.remember('A second input arrives while the worker is idle.')
        service.notify()
        completed(2)
        assert store.database.facet_label_count() == 2
    finally:
        service.stop()
    assert classifier.released == 1



def test_update_progress_reads_debt_without_loading_a_classifier(tmp_path, monkeypatch, capsys):
    from contextlib import closing

    from daecore.daemon.labeler import report_labeling

    config = store_config(tmp_path)
    config.index_path = tmp_path / 'no-index.db'
    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    with closing(MemoryStore(config)) as store:
        store.remember('This text will be labeled by the daemon later.')
    report_labeling(config)
    assert '1 texts remain; 0 waiting to retry' in capsys.readouterr().out
    assert classifier.calls == []
    use_classifier(monkeypatch, None)
    report_labeling(config)
    assert capsys.readouterr().out == ''
