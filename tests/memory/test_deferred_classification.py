"""First classification is a durable stage: queued with the record, applied fenced, published once."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.canonical.access_lock import StoreAccessBusyError
from daecore.memory.canonical.errors import MAX_PROJECTION_ATTEMPTS, MemoryStoreLockTimeout
from daecore.memory.correction import supersede_record
from daecore.memory.deferred_classification import ClassificationDeferred, classify_obligation
from daecore.memory.projection_outbox import OutboxDrainer
from daecore.memory.records.citations import CitationInput
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.coordinates import has_complete_facet_stamp
from daecore.memory.records.remember import ClassificationState, RememberDisposition
from daecore.memory.store import MemoryStore
from tests._helpers.classification import FakeClassifier, complete_pending_classification
from tests._helpers.memory_state import set_exact_record_state
from tests._helpers.memory_store import store_config
from tests._helpers.stamp_ledger import read_stamps

NOW = datetime(2026, 9, 17, tzinfo=UTC)
KEY = b'C' * 32

pytestmark = [pytest.mark.usefixtures('canonical_store_authority'), pytest.mark.ci]


def _ops(store) -> list[tuple[str, str]]:
    return [(item.record_id, item.op) for item in store.backend.pending_projection()]


def _stamped(record) -> bool:
    return has_complete_facet_stamp(
        record.content_types, record.facet_posteriors, record.classifier_version, record.tau_version,
    )


def _events(store, record_id, kind):
    return [e for e in store.subject_events_for_record(record_id) if e.event_type is kind]


@pytest.mark.parametrize('fault', ['full', 'commit_denied'])
def test_database_failure_keeps_valid_classification_queued_until_recovery(store, monkeypatch, fault):
    from daecore.storage.database import DB_ERRORS

    record = store.remember('Valid classification must survive unavailable storage. ' * 200, now=NOW).record
    clock = [100.0]
    monkeypatch.setattr('daecore.memory.projection_outbox.time.monotonic', lambda: clock[0])
    with closing(store.backend.projection_worker_backend()) as worker:
        conn = worker._connection()
        page_limit = conn.execute('PRAGMA max_page_count').fetchone()[0]
        if fault == 'full':
            pages = conn.execute('PRAGMA page_count').fetchone()[0]
            assert conn.execute(f'PRAGMA max_page_count={pages}').fetchone()[0] == pages
        blocked = True
        observed = []

        def classify(item):
            if blocked and fault == 'commit_denied':
                def deny_commit(action, operation, _arg, _database, _trigger):
                    if action == sqlite3.SQLITE_TRANSACTION and operation == 'COMMIT':
                        conn.set_authorizer(None)
                        return sqlite3.SQLITE_DENY
                    return sqlite3.SQLITE_OK

                conn.set_authorizer(deny_commit)
            try:
                return classify_obligation(store, item, classifier=FakeClassifier(), worker_backend=worker)
            except DB_ERRORS as error:
                observed.append(error.sqlite_errorcode)
                raise

        drainer = OutboxDrainer(worker, project=lambda _record: None, remove=lambda _id: None, classify=classify)
        for _ in range(MAX_PROJECTION_ATTEMPTS + 1):
            assert drainer.drain_once() == 0
            (stage,) = worker.pending_projection()
            assert (stage.op, stage.attempts) == ('classify', 0)
            assert stage.last_error and not conn.in_transaction
            assert not _stamped(store.get(record.id))
            count = len(observed)
            assert drainer.drain_once() == 0 and len(observed) == count
            clock[0] += 29.0
            assert drainer.drain_once() == 0 and len(observed) == count
            clock[0] += 1.0
        expected_code = sqlite3.SQLITE_FULL if fault == 'full' else sqlite3.SQLITE_AUTH
        assert observed == [expected_code] * (MAX_PROJECTION_ATTEMPTS + 1)
        blocked = False
        conn.execute(f'PRAGMA max_page_count={page_limit}')
        assert drainer.drain_once() == 1
        assert _stamped(store.get(record.id))
        assert len(_events(store, record.id, MemoryEventType.CLASSIFIED)) == 1
        assert _ops(store) == [(record.id, 'upsert')]
        assert drainer.drain_once() == 1 and _ops(store) == []


def test_a_free_form_write_commits_unstamped_with_one_bound_stage_and_no_model_pass(store, monkeypatch) -> None:
    def never():
        raise AssertionError('the write path must not touch the classifier')

    monkeypatch.setattr('daecore.memory.write_classifier.get_write_classifier', never)

    result = store.remember('the pool size is ten', now=NOW)

    record = result.record
    assert result.disposition is RememberDisposition.CREATED
    assert result.classification is ClassificationState.PENDING
    assert record.content_types == ['observation'] and not _stamped(record)
    assert _ops(store) == [(record.id, 'classify')], 'publication derives from the stage'
    (stage,) = store.backend.pending_projection()
    assert (stage.incarnation_id, stage.content_revision) == (record.incarnation_id, record.correction_revision_identity)
    assert store.backend.has_pending_classification(record.id)
    assert store.remember('the pool size is ten', now=NOW + timedelta(seconds=1)).classification is ClassificationState.PENDING
    assert _ops(store) == [(record.id, 'classify')], 'a reaffirmation behind the stage queues nothing new'


def test_completion_stamps_only_classifier_fields_and_derives_one_publication(store, monkeypatch) -> None:
    evidence = store.remember('measured under load', now=NOW).record
    record = store.remember('the pool size is ten', citations=(CitationInput(evidence.id),), now=NOW + timedelta(seconds=1)).record
    classifier = FakeClassifier()

    monkeypatch.setattr('daecore.memory.engine.utc_now', lambda: NOW + timedelta(seconds=1))
    outcomes = complete_pending_classification(store, classifier=classifier)

    assert outcomes == ['stamped', 'stamped'] and len(classifier.calls) == 2
    after = store.get(record.id)
    assert after.content_types == ['decision'] and after.classifier_version == 'clf-test' and _stamped(after)
    assert after.updated_at == record.updated_at and after.created_at == record.created_at
    assert after.declared_types is None, 'the residual is not a caller declaration'
    assert after.citations == record.citations and after.citations_revision == record.citations_revision
    assert after.dormant_at == record.dormant_at and after.tier_mode == record.tier_mode
    (classified,) = _events(store, record.id, MemoryEventType.CLASSIFIED)
    assert classified.metadata == {'classifier_version': 'clf-test', 'tau_version': 'tau-test'}
    assert [entry['record_id'] for entry in read_stamps(store.backend)] == [evidence.id, record.id]
    assert sorted(_ops(store)) == sorted([(evidence.id, 'upsert'), (record.id, 'upsert')])
    assert not store.backend.has_pending_classification(record.id)

    again = store.remember('the pool size is ten', now=NOW + timedelta(seconds=2))
    assert again.classification is ClassificationState.COMPLETE and _stamped(again.record)
    assert len(classifier.calls) == 2, 'a stamped winner is never reclassified by a reaffirmation'
    assert complete_pending_classification(store, classifier=classifier) == []


def test_an_unavailable_classifier_completes_without_a_stamp_and_still_publishes(store) -> None:
    store.backend.set_meta('classifier_version', 'clf-test')
    record = store.remember('the pool size is ten', now=NOW).record
    assert store.backend.get_meta('classifier_version') == 'clf-test', 'a pending stage is not an unrepaired write'
    revision = store.backend.record_revision()
    before = record.to_dict()

    assert complete_pending_classification(store, classifier=None) == ['unstamped']
    assert store.backend.record_revision() == revision
    assert store.get(record.id).to_dict() == before

    after = store.get(record.id)
    assert not _stamped(after) and after.content_types == ['observation']
    assert _events(store, record.id, MemoryEventType.CLASSIFIED) == []
    assert _ops(store) == [(record.id, 'upsert')]
    assert store.backend.get_meta('classifier_version') is None, 'now it is a recovery obligation'
    assert store.remember('the pool size is ten', now=NOW + timedelta(seconds=1)).classification is ClassificationState.UNAVAILABLE


def test_a_matching_stamp_preserves_the_store_anchor(store) -> None:
    store.backend.set_meta('classifier_version', 'clf-test')
    store.remember('the pool size is ten', now=NOW)

    complete_pending_classification(store, classifier=FakeClassifier(classifier_version='clf-test'))

    assert store.backend.get_meta('classifier_version') == 'clf-test'


def test_a_stale_stage_writes_nothing(store) -> None:
    record = store.remember('the pool size is ten', now=NOW).record
    (stage,) = store.backend.pending_projection()
    store.backend.complete_projection(stage.seq)  # a newer obligation replaced it
    before = store.get(record.id).to_dict()
    events_before = len(store.list_events())

    assert store.complete_classification(stage, FakeClassifier().classify(record.content)) == 'stale'

    assert store.get(record.id).to_dict() == before and len(store.list_events()) == events_before
    assert _ops(store) == []


def test_a_stage_bound_to_an_earlier_incarnation_never_stamps_the_new_body(store) -> None:
    record = store.remember('the pool size is ten', now=NOW).record
    recreated = store.get(record.id)
    recreated.incarnation_id = 'e' * 64  # the same words remembered again after erasure
    set_exact_record_state(store, [recreated])
    (stage,) = store.backend.pending_projection()
    assert stage.op == 'classify' and stage.incarnation_id == record.incarnation_id
    classifier = FakeClassifier()

    assert complete_pending_classification(store, classifier=classifier) == ['unstamped']

    assert classifier.calls == [] and not _stamped(store.get(record.id))
    assert _ops(store) == [(record.id, 'upsert')], 'the current body still publishes'


def test_a_correction_replacement_is_classified_once_and_published_once(store, monkeypatch) -> None:
    monkeypatch.setattr('daecore.memory.engine.utc_now', lambda: NOW)
    target = store.remember('the pool size is eight', now=NOW).record
    complete_pending_classification(store, classifier=FakeClassifier())
    for item in store.backend.pending_projection():
        store.backend.complete_projection(item.seq)
    winner = store.remember(
        'the pool size is ten', now=NOW + timedelta(seconds=1), _pending_winner_for=target.id,
    ).record
    supersede_record(
        store, target.id, reason='measured ten', winner=winner, winner_created=True,
        activate_winner=True, now=NOW + timedelta(seconds=2),
    )
    assert sorted(_ops(store)) == sorted([(winner.id, 'classify'), (target.id, 'upsert')])
    monkeypatch.setattr('daecore.memory.engine.utc_now', lambda: NOW + timedelta(seconds=3))
    classifier = FakeClassifier()

    assert complete_pending_classification(store, classifier=classifier) == ['stamped']

    activated = store.get(winner.id)
    assert activated.is_current and _stamped(activated) and classifier.calls == ['the pool size is ten']
    assert sorted(_ops(store)) == sorted([(winner.id, 'upsert'), (target.id, 'upsert')])


def test_a_write_that_stamps_a_pending_record_publishes_it_directly(store) -> None:
    from daecore.memory.facet_restamp import restamp_from_stamps
    from tests._helpers.operation_authority import offline_store_operation

    record = store.remember('the pool size is ten', now=NOW).record
    change = restamp_from_stamps(record, FakeClassifier().classify(record.content))

    with offline_store_operation('daecore.cli.memory.reclassify.apply'):
        assert store.apply_facet_restamps([change], now=NOW + timedelta(seconds=1)) == 1

    assert _ops(store) == [(record.id, 'upsert')], 'the stage is moot once the record carries a stamp'
    assert complete_pending_classification(store, classifier=FakeClassifier()) == []
    assert _stamped(store.get(record.id))


def test_the_pending_record_reservation_covers_a_record_behind_its_stage(store) -> None:
    record = store.remember('the pool size is ten', now=NOW).record

    assert [item.id for item in store.backend.pending_projection_records()] == [record.id]


@pytest.mark.parametrize('during_inference', [False, True], ids=['classifier-load', 'classifier-call'])
def test_a_bundle_mid_staging_leaves_the_stage_and_its_budget_untouched(store, monkeypatch, during_inference) -> None:
    from daecore.inference.model.registry import ModelStagingInProgress

    record = store.remember('the pool size is ten', now=NOW).record

    def staging():
        raise ModelStagingInProgress('another stager holds the bundle lock')

    class StagingClassifier:
        def classify(self, _content):
            return staging()

    monkeypatch.setattr('daecore.memory.write_classifier.get_write_classifier',
                        (lambda: StagingClassifier()) if during_inference else staging)
    worker = store.backend.projection_worker_backend()
    try:
        drainer = OutboxDrainer(
            worker, project=lambda item: None, remove=lambda _id: None,
            classify=lambda item: classify_obligation(store, item),
        )
        assert drainer.drain_once() == 0
    finally:
        worker.close()
    (stage,) = store.backend.pending_projection()
    assert (stage.record_id, stage.op, stage.attempts, stage.last_error) == (record.id, 'classify', 0, None)
    assert not _stamped(store.get(record.id))
    assert store.remember('the pool size is ten', now=NOW + timedelta(seconds=1)).classification is ClassificationState.PENDING


def test_an_incomplete_caller_stamp_is_reported_as_unavailable(store) -> None:
    """Posteriors without classifier versions are no stamp; the result says so."""
    result = store.remember(
        'the pool size is ten', content_types=['decision'], facet_posteriors={'decision': 0.9}, now=NOW,
    )

    assert result.disposition is RememberDisposition.CREATED
    assert result.classification is ClassificationState.UNAVAILABLE
    assert not _stamped(result.record) and _ops(store) == [(result.record.id, 'upsert')]


def test_the_drainer_runs_the_stage_then_publishes_and_defers_a_held_record(store) -> None:
    record = store.remember('the pool size is ten', now=NOW).record
    projected: list[str] = []
    classifier = FakeClassifier()
    worker = store.backend.projection_worker_backend()
    try:
        drainer = OutboxDrainer(
            worker, project=lambda item: projected.append(item.id), remove=lambda _id: None,
            classify=lambda item: classify_obligation(store, item, classifier=classifier),
        )
        assert drainer.drain_once() == 1 and projected == []
        assert _stamped(store.get(record.id)) and _ops(store) == [(record.id, 'upsert')]
        assert drainer.drain_once() == 1 and projected == [record.id] and _ops(store) == []

        second = store.remember('the retry budget is three', now=NOW + timedelta(seconds=1)).record

        def held(_item):
            raise ClassificationDeferred('held')

        deferring = OutboxDrainer(
            worker, project=lambda item: projected.append(item.id), remove=lambda _id: None, classify=held,
        )
        assert deferring.drain_once() == 0
        (stage,) = store.backend.pending_projection()
        assert (stage.record_id, stage.op, stage.attempts) == (second.id, 'classify', 0)
        assert stage.last_error == 'held'

        unconfigured = OutboxDrainer(worker, project=lambda item: None, remove=lambda _id: None)
        assert unconfigured.drain_once() == 0
        (stage,) = store.backend.pending_projection()
        assert stage.attempts == 0 and 'no classification worker' in stage.last_error
    finally:
        worker.close()


@pytest.mark.parametrize('contention', [
    lambda: MemoryStoreLockTimeout('timed out waiting for memory store lock'),
    lambda: StoreAccessBusyError('memory write timed out waiting for the canonical store lease'),
], ids=['store_lock', 'access_lease'])
def test_store_lock_contention_leaves_the_stage_and_its_budget_untouched(store, contention) -> None:
    """A held writer lock says nothing about the record: a backup or an erasure
    holding the canonical store must not spend the record's five retries."""
    record = store.remember('the pool size is ten', now=NOW).record

    def contended(_item):
        raise contention()

    worker = store.backend.projection_worker_backend()
    try:
        drainer = OutboxDrainer(worker, project=lambda item: None, remove=lambda _id: None, classify=contended)
        for _poll in range(MAX_PROJECTION_ATTEMPTS + 1):
            assert drainer.drain_once() == 0
    finally:
        worker.close()
    (stage,) = store.backend.pending_projection()
    assert (stage.record_id, stage.op, stage.attempts, stage.last_error) == (record.id, 'classify', 0, None)
    assert store.backend.pending_projection(max_attempts=MAX_PROJECTION_ATTEMPTS), 'still visible to the drainer'
    assert store.remember('the pool size is ten', now=NOW + timedelta(seconds=1)).classification is ClassificationState.PENDING

def test_the_worker_transaction_is_invisible_to_request_reads_until_commit(store) -> None:
    record = store.remember('the pool size is ten', now=NOW).record
    (stage,) = store.backend.pending_projection()
    worker = store.backend.projection_worker_backend()
    observations: list[bool] = []

    def during_transaction(statement):
        if statement.lstrip().startswith('INSERT') and 'INTO events' in statement:
            observations.append(_stamped(store.get(record.id)))

    try:
        worker._connection().set_trace_callback(during_transaction)
        classify_obligation(store, stage, classifier=FakeClassifier(), worker_backend=worker)
    finally:
        worker.close()
    assert observations == [False] and _stamped(store.get(record.id))


def test_a_missing_worker_keeps_the_stage_and_classifier_anchor_for_retry(store):
    record = store.remember('Pending classification with no configured worker.', now=NOW).record
    store.backend.set_meta('classifier_version', 'clf-test')
    worker = store.backend.projection_worker_backend()
    try:
        drainer = OutboxDrainer(worker, project=lambda _record: None, remove=lambda _id: None)
        for _ in range(MAX_PROJECTION_ATTEMPTS + 1):
            assert drainer.drain_once() == 0
    finally:
        worker.close()
    (stage,) = store.backend.pending_projection()
    assert (stage.record_id, stage.op, stage.attempts) == (record.id, 'classify', 0)
    assert 'no classification worker' in stage.last_error
    assert store.backend.get_meta('classifier_version') == 'clf-test'


def test_a_stage_that_spends_its_budget_retires_into_an_unstamped_publication(store) -> None:
    """Five record-specific failures must not strand the record outside the index."""
    record = store.remember('the pool size is ten', now=NOW).record
    projected: list[str] = []

    class BrokenClassifier:
        def classify(self, _content):
            raise ValueError('the body cannot be classified')

    worker = store.backend.projection_worker_backend()
    try:
        drainer = OutboxDrainer(
            worker, project=lambda item: projected.append(item.id), remove=lambda _id: None,
            classify=lambda item: classify_obligation(store, item, classifier=BrokenClassifier()),
        )
        for _ in range(MAX_PROJECTION_ATTEMPTS):
            assert drainer.drain_once() == 0
        (row,) = store.backend.pending_projection()
        assert (row.record_id, row.op, row.attempts) == (record.id, 'upsert', 0)
        assert 'cannot be classified' in str(row.last_error)
        assert not store.backend.has_pending_classification(record.id)
        assert drainer.drain_once() == 1
    finally:
        worker.close()
    assert projected == [record.id] and not _stamped(store.get(record.id))


def test_a_held_record_defers_its_stage_until_the_hold_lifts(store) -> None:
    """A hold hides the record from ordinary reads; the stage must wait for it,
    not retire as if the record were gone."""
    from daecore.memory.canonical.record_holds import payload_sha256

    record = store.remember('the pool size is ten', now=NOW).record
    (stage,) = store.backend.pending_projection()
    conn = store.backend._connection()
    raw_payload = conn.execute('SELECT payload FROM records WHERE id = ?', (record.id,)).fetchone()[0]
    malformed = json.loads(raw_payload)
    malformed['origin'] = 'invalid-origin'
    held_payload = json.dumps(malformed)
    conn.execute('UPDATE records SET payload = ? WHERE id = ?', (held_payload, record.id))
    conn.execute(
        'INSERT INTO record_holds ('
        'record_id, payload_sha256, hold_type, reason_code, validator_identity, runtime_identity, '
        "record_schema_version, created_at, last_checked_at) VALUES (?, ?, 'quarantined', 'test_hold', "
        "'prior-validator', 'test-runtime', 5, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
        (record.id, payload_sha256(held_payload)),
    )
    conn.commit()

    with pytest.raises(ClassificationDeferred):
        classify_obligation(store, stage, classifier=FakeClassifier())
    assert _ops(store) == [(record.id, 'classify')]

    healthy = store.remember('The later write must still reach the index.', now=NOW + timedelta(seconds=1)).record
    projected = []
    worker = store.backend.projection_worker_backend()
    try:
        drainer = OutboxDrainer(
            worker, project=lambda item: projected.append(item.id), remove=lambda _id: None,
            classify=lambda item: classify_obligation(store, item, classifier=FakeClassifier(), worker_backend=worker),
        )
        assert drainer.drain_once(limit=1) == 1
        assert _stamped(store.get(healthy.id))
        assert drainer.drain_once(limit=1) == 1 and projected == [healthy.id]
        assert _ops(store) == [(record.id, 'classify')]
        assert not drainer._has_pending_work(), 'a held-only queue does not spin the worker'

        conn.execute('UPDATE records SET payload = ? WHERE id = ?', (raw_payload, record.id))
        conn.execute('DELETE FROM record_holds WHERE record_id = ?', (record.id,))
        conn.commit()
        assert drainer._has_pending_work()
        assert drainer.drain_once(limit=1) == 1
        assert _stamped(store.get(record.id)) and _ops(store) == [(record.id, 'upsert')]
        assert drainer.drain_once(limit=1) == 1 and projected == [healthy.id, record.id]
    finally:
        worker.close()


def test_discovering_a_malformed_pending_record_keeps_its_classification_job(store):
    record = store.remember('A pending record whose payload became unreadable.', now=NOW).record
    (stage,) = store.backend.pending_projection()
    malformed = {**record.to_dict(), 'origin': 'invalid-origin'}
    conn = store.backend._connection()
    conn.execute('UPDATE records SET payload=? WHERE id=?', (json.dumps(malformed), record.id))
    conn.commit()
    classifier = FakeClassifier()
    with pytest.raises(ClassificationDeferred, match='held'):
        classify_obligation(store, stage, classifier=classifier)
    assert classifier.calls == []
    assert store.backend.is_record_held(record.id)
    assert store.get(record.id) is None
    assert store.backend.pending_projection() == [stage]


@pytest.mark.parametrize('pending_winner', [False, True])
def test_reopening_releases_a_validated_hold_without_canceling_classification(store, tmp_path, pending_winner):
    from contextlib import closing

    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold

    target = store.remember('The correction target.', now=NOW).record if pending_winner else None
    record = store.remember('A held body awaiting its first classification.', now=NOW,
                            _pending_winner_for=target.id if target else None).record
    stage = next(item for item in store.backend.pending_projection() if item.record_id == record.id)
    with store._locked():
        conn = store.backend._connection()
        raw = conn.execute('SELECT payload FROM records WHERE id=?', (record.id,)).fetchone()[0]
        create_hold(conn, record_id=record.id, raw_payload=raw,
                    failure=PayloadFailure('payload_schema_invalid', record.schema_version),
                    current_runtime_identity='prior-runtime')
        conn.commit()
    store.close()
    with closing(MemoryStore(store_config(tmp_path), encryption_key=KEY)) as reopened:
        assert reopened.get(record.id) is not None
        assert not reopened.backend.is_record_held(record.id)
        assert next(item for item in reopened.backend.pending_projection() if item.record_id == record.id) == stage
        assert classify_obligation(reopened, stage, classifier=FakeClassifier()) == 'stamped'
        current = reopened.get(record.id)
        assert _stamped(current)
        assert current.is_current is not pending_winner


def test_a_stage_that_spends_its_budget_leaves_the_record_visible_to_reclassify(store) -> None:
    """A record that will never be stamped is unrepaired, not merely pending.

    While a stage is queued the recovery anchor is left standing, because
    the stage's completion was going to decide it. A stage that exhausts its
    attempts never completes, so nothing else would clear the anchor and the
    permanently unstamped record would be invisible to reconciliation.
    """
    from daecore.memory.canonical.errors import MAX_PROJECTION_ATTEMPTS

    store.backend.set_meta('classifier_version', 'a-pinned-classifier')
    record = store.remember('a free-form note that never gets scored').record
    (item,) = store.backend.pending_projection()
    assert item.op == 'classify' and store.backend.get_meta('classifier_version') is not None

    for _attempt in range(MAX_PROJECTION_ATTEMPTS):
        store.backend.record_projection_failure(item.seq, 'the classifier could not be loaded')
    (converted,) = store.backend.pending_projection()
    assert converted.op == 'upsert', 'the stage retired into the publication it stood in for'
    assert converted.seq != item.seq, 'publication must have a fresh acknowledgment token'
    assert store.backend.get_meta('classifier_version') is None, (
        'the unstamped record must be visible to reclassification')
    assert store.get(record.id).classifier_version is None
    assert store.complete_classification(item, FakeClassifier().classify(record.content)) == 'stale'
    store.backend.complete_projection(item.seq)
    store.backend.record_projection_failure(item.seq, 'late classification failure')
    assert store.backend.pending_projection() == [converted]


def test_retirement_replaces_classification_with_an_index_obligation(store) -> None:
    """Retirement must reach the index without waiting for inference."""
    store.backend.set_meta('classifier_version', 'clf-test')
    target = store.remember('the pool size is ten').record
    (stage,) = store.backend.pending_projection()
    assert stage.op == 'classify'

    supersede_record(store, target.id, reason='the pool grew')
    (publication,) = store.backend.pending_projection()
    assert publication.op == 'upsert' and publication.seq != stage.seq
    assert not store.get(target.id).is_current
    assert store.backend.get_meta('classifier_version') is None

    classifier = FakeClassifier()
    assert classify_obligation(store, stage, classifier=classifier) == 'stale'
    assert classifier.calls == []
    assert store.backend.pending_projection() == [publication], 'a stale worker cannot consume the replacement'


def test_completion_preserves_edits_made_while_inference_is_running(store, monkeypatch):
    from daecore.memory.correction import annotate_record
    from daecore.memory.evidence_inspection import inspect_evidence
    from daecore.memory.records.citations import citations_revision_for

    evidence = store.remember('The supporting measurement.', now=NOW).record
    record = store.remember('A pending claim.', now=NOW).record
    stage = next(item for item in store.backend.pending_projection() if item.record_id == record.id)
    assert inspect_evidence(record.id, store=store)['record']['classification'] == 'pending'
    latest = {}

    class EditingClassifier(FakeClassifier):
        def classify(self, content):
            annotate_record(store, record.id, content='A concurrent note.', now=NOW + timedelta(seconds=1))
            current = store.get(record.id)
            store.update_citations(record.id, citations_revision=citations_revision_for(current),
                                   add=(CitationInput(evidence.id),), now=NOW + timedelta(seconds=2))
            latest.update(store.get(record.id).to_dict())
            return super().classify(content)

    monkeypatch.setattr('daecore.memory.engine.utc_now', lambda: NOW + timedelta(seconds=3))
    assert classify_obligation(store, stage, classifier=EditingClassifier()) == 'stamped'
    after = store.get(record.id).to_dict()
    classifier_fields = {'content_type', 'content_types', 'facet_confidence', 'facet_posteriors',
                         'classifier_version', 'tau_version'}
    assert {k: v for k, v in after.items() if k not in classifier_fields} == {
        k: v for k, v in latest.items() if k not in classifier_fields}
    assert inspect_evidence(record.id, store=store)['record']['classification'] == 'complete'


def test_regressed_completion_clock_waits_without_spending_the_record_budget(store, monkeypatch):
    record = store.remember('A record from a later instant.', now=NOW).record
    (stage,) = store.backend.pending_projection()
    before = record.to_dict(), store.backend.record_revision(), len(store.list_events())
    monkeypatch.setattr('daecore.memory.engine.utc_now', lambda: NOW - timedelta(seconds=1))
    drainer = OutboxDrainer(store.backend, project=lambda _record: None, remove=lambda _id: None,
                           classify=lambda item: classify_obligation(store, item, classifier=FakeClassifier()))
    for _ in range(MAX_PROJECTION_ATTEMPTS + 1):
        assert drainer.drain_once() == 0
    (waiting,) = store.backend.pending_projection()
    assert (waiting.seq, waiting.op, waiting.attempts) == (stage.seq, 'classify', 0)
    assert 'clock' in waiting.last_error
    assert (store.get(record.id).to_dict(), store.backend.record_revision(), len(store.list_events())) == before
    monkeypatch.setattr('daecore.memory.engine.utc_now', lambda: NOW)
    assert drainer.drain_once() == 1
    assert _stamped(store.get(record.id))


def test_failed_completion_rolls_back_every_effect_and_resumes_after_reopen(store, tmp_path, monkeypatch):
    from contextlib import closing

    record = store.remember('A durably accepted claim.', now=NOW).record
    (stage,) = store.backend.pending_projection()
    before = record.to_dict(), store.backend.record_revision(), len(store.list_events())

    from tests._helpers.sql_faults import fail_after_write

    with monkeypatch.context() as patch:
        fault = fail_after_write(patch, store.backend,
            matches=lambda sql, _args: sql.startswith('INSERT INTO stamp_ledger'),
            error=RuntimeError('stamp journal interrupted'))
        with pytest.raises(RuntimeError, match='stamp journal interrupted'):
            classify_obligation(store, stage, classifier=FakeClassifier())
        assert fault.matches == 1
    assert (store.get(record.id).to_dict(), store.backend.record_revision(), len(store.list_events())) == before
    assert store.backend.pending_projection() == [stage]
    assert read_stamps(store.backend) == []
    store.close()
    with closing(MemoryStore(store_config(tmp_path), encryption_key=KEY)) as reopened:
        assert reopened.backend.pending_projection() == [stage]
        assert classify_obligation(reopened, stage, classifier=FakeClassifier()) == 'stamped'
        assert classify_obligation(reopened, stage, classifier=FakeClassifier()) == 'stale'
        assert len(_events(reopened, record.id, MemoryEventType.CLASSIFIED)) == 1
        assert len(read_stamps(reopened.backend)) == 1
        assert _ops(reopened) == [(record.id, 'upsert')]


def test_erasure_and_same_content_recreation_cannot_inherit_a_late_stamp(store):
    record = store.remember('The same words in two separate lifetimes.', now=NOW).record
    (stage,) = store.backend.pending_projection()
    stamps = FakeClassifier().classify(record.content)
    with store._locked():
        store.backend.commit_erasure({record.id: record.incarnation_id})
    recreated = store.remember(record.content, now=NOW + timedelta(seconds=1)).record
    (new_stage,) = store.backend.pending_projection()
    assert recreated.id == record.id and recreated.incarnation_id != record.incarnation_id
    assert store.complete_classification(stage, stamps) == 'stale'
    assert store.get(record.id).to_dict() == recreated.to_dict()
    assert store.backend.pending_projection() == [new_stage]
    assert not _events(store, record.id, MemoryEventType.CLASSIFIED)


@pytest.mark.parametrize('binding', [(None, None), ('a' * 64, None), (None, 'b' * 64),
                                   ('bad', 'b' * 64), ('a' * 64, 'B' * 64)])
def test_a_durable_classification_stage_requires_complete_identity_binding(store, binding):
    from daecore.storage.database import DB_ERRORS

    record = store.remember('A stage with a complete binding.', now=NOW).record
    (stage,) = store.backend.pending_projection()
    conn = store.backend._connection()
    with pytest.raises(DB_ERRORS, match='CHECK constraint failed'):
        conn.execute('UPDATE projection_outbox SET incarnation_id=?, content_revision=? WHERE seq=?',
                     (*binding, stage.seq))
    conn.rollback()
    assert store.backend.pending_projection() == [stage]
    assert store.get(record.id).incarnation_id == stage.incarnation_id


@pytest.mark.parametrize('stage', ['classify', 'upsert'])
def test_a_temporary_gpu_failure_keeps_the_stage_and_its_retries_until_the_device_recovers(store, monkeypatch, stage):
    """Queued GPU work says nothing about the record: past five such failures the
    stage is still the same, no retry is spent, and recovery completes it once."""
    from daecore.inference.execution import AcceleratorError

    record = store.remember('the queue drains once the device recovers', now=NOW).record
    clock = [100.0]
    monkeypatch.setattr('daecore.memory.projection_outbox.time.monotonic', lambda: clock[0])
    available = [stage == 'upsert']
    classifier, projected, tries = FakeClassifier(), [], []

    class _Device:
        def classify(self, content):
            tries.append(content)
            if not available[0]:
                raise AcceleratorError('gpu_queue_timeout')
            return classifier.classify(content)

    def project(item):
        tries.append(item.id)
        if not available[0]:
            raise AcceleratorError('gpu_queue_timeout')
        projected.append(item.id)

    with closing(store.backend.projection_worker_backend()) as worker:
        drainer = OutboxDrainer(
            worker, project=project, remove=lambda _id: None,
            classify=lambda item: classify_obligation(store, item, classifier=_Device()),
        )
        if stage == 'upsert':
            # The stage classifies, then the device goes away before publication.
            assert drainer.drain_once() == 1 and _ops(store) == [(record.id, 'upsert')]
            available[0] = False
        (before,) = store.backend.pending_projection()
        for _ in range(MAX_PROJECTION_ATTEMPTS + 2):
            tried = len(tries)
            assert drainer.drain_once() == 0 and len(tries) == tried + 1
            clock[0] += 29.0  # the device is not asked again before 30 seconds
            assert drainer.drain_once() == 0 and len(tries) == tried + 1
            clock[0] += 1.0
        (pending,) = store.backend.pending_projection()
        assert (pending.op, pending.attempts) == (stage, 0)
        assert (pending.seq, pending.incarnation_id, pending.content_revision) == (
            before.seq, before.incarnation_id, before.content_revision)
        assert 'GPU' in pending.last_error

        available[0] = True
        for _ in range(4):
            drainer.drain_once()
            clock[0] += 30.0
    assert _ops(store) == []
    assert _stamped(store.get(record.id)) and projected == [record.id]
