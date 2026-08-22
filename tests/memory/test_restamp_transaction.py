"""Bulk classifier re-stamping commits atomically and touches only facets.

The defect this suite pins: a re-stamp used to write the changed records in
one transaction and append each ``RESTAMPED`` event in another, so a failure
between them left durable classifier fields with no lifecycle evidence.

Durability assertions read a REOPENED store. The interruption regression also
checks the still-live connection because the CLI catches Ctrl-C and continues
through recovery on that same backend handle.
"""
from __future__ import annotations

import json
import types
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

import pytest

from daecore.inference.classifier import FacetStamps
from daecore.memory import sqlcipher_backend
from daecore.memory.facet_restamp import FacetRestamp, restamp_records
from daecore.memory.lifecycle import TierMode
from daecore.memory.schema import MemoryEventType
from daecore.memory.store import MemoryStore
from tests._helpers.memory_state import set_exact_record_state
from tests._helpers.operation_authority import offline_store_operation

NOW = datetime(2026, 4, 2, 9, 0, tzinfo=UTC)
RESTAMP_AT = NOW + timedelta(days=1)

# Exactly the fields a re-stamp owns. Everything else on the record —
# lifecycle, correction, provenance, workspace, content — must be untouched.
RESTAMP_OWNED_FIELDS = {
    'content_type',
    'content_types',
    'declared_types',
    'facet_confidence',
    'facet_posteriors',
    'classifier_version',
    'tau_version',
    'updated_at',
}


@pytest.fixture(autouse=True)
def _restamp_operation_authority():
    with offline_store_operation('daecore.cli.memory.reclassify.apply'):
        yield


@contextmanager
def _store(root, **kwargs):
    store = MemoryStore(types.SimpleNamespace(repo_root=root), **kwargs)
    try:
        yield store
    finally:
        store.close()


def _stamps(facet: str, *, version: str = 'clf-v9') -> FacetStamps:
    return FacetStamps(
        content_types=(facet,),
        posteriors={
            'trap': 0.05,
            'decision': 0.91 if facet == 'decision' else 0.12,
            'constraint': 0.08,
            'mechanism': 0.93 if facet == 'mechanism' else 0.11,
            'procedure': 0.07,
        },
        classifier_version=version,
        tau_version='tau-v9',
    )


class _StubClassifier:
    """Deterministic stamps, and a record of how many batches it ran."""

    def __init__(self, facet: str = 'mechanism') -> None:
        self.facet = facet
        self.batches = 0

    def classify_batch(self, contents, on_progress=None):
        self.batches += 1
        out = []
        for index, _content in enumerate(contents, start=1):
            out.append(_stamps(self.facet))
            if on_progress is not None:
                on_progress(index, len(contents))
        return out


def _seed(store, count: int = 3) -> list[str]:
    ids = []
    for index in range(count):
        record = store.remember(
            f'A durable observation number {index}.',
            now=NOW + timedelta(minutes=index),
        )
        ids.append(record.id)
    return ids


def _durable_state(root) -> dict:
    """Read records, events, and projection obligations from reopened bytes."""
    with _store(root) as reopened:
        return {
            'records': {
                record.id: record.to_dict()
                for record in reopened.list_records(include_inactive=True)
            },
            'events': [event.to_dict() for event in reopened.list_events()],
            'outbox': [
                (item.record_id, item.op)
                for item in reopened.backend.pending_projection()
            ],
        }


def _changes(ids, *, facet: str = 'mechanism') -> list[FacetRestamp]:
    return [
        FacetRestamp(
            record_id=record_id,
            content_types=(facet,),
            posteriors=dict(_stamps(facet).posteriors),
            classifier_version='clf-v9',
            tau_version='tau-v9',
        )
        for record_id in ids
    ]


# ---------------------------------------------------------------------------
# The regression: a fault inside the transaction leaves nothing behind.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'fault_target',
    ['_enqueue_projection_core', '_upsert_record_core'],
)
def test_a_fault_inside_the_restamp_transaction_leaves_no_partial_state(
    tmp_path, monkeypatch, fault_target,
) -> None:
    """Records, events, and obligations roll back together.

    ``_enqueue_projection_core`` is the load-bearing case: it runs after the
    records AND their events are already in the open transaction, which is
    exactly where the old split-commit path had already made the record write
    durable.
    """
    with _store(tmp_path) as store:
        ids = _seed(store)
    before = _durable_state(tmp_path)

    with _store(tmp_path) as store:
        original = getattr(store.backend, fault_target)
        calls = {'n': 0}

        def fault(*args, **kwargs):
            calls['n'] += 1
            if calls['n'] >= 2:
                raise RuntimeError('injected transaction fault')
            return original(*args, **kwargs)

        monkeypatch.setattr(store.backend, fault_target, fault)
        with pytest.raises(RuntimeError, match='injected transaction fault'):
            store.apply_facet_restamps(_changes(ids), now=RESTAMP_AT)

    assert _durable_state(tmp_path) == before


def test_a_fault_between_record_and_event_rows_leaves_no_partial_state(
    tmp_path, monkeypatch,
) -> None:
    """The exact old failure window: records persisted, events not yet.

    Injected at the module's event-row encoder so the fault lands after the
    record upserts regardless of how the events are subsequently inserted.
    """
    with _store(tmp_path) as store:
        ids = _seed(store)
    before = _durable_state(tmp_path)

    original = sqlcipher_backend._event_row

    def fault(event):
        if event.event_type is MemoryEventType.RESTAMPED:
            raise RuntimeError('injected event write failure')
        return original(event)

    monkeypatch.setattr(sqlcipher_backend, '_event_row', fault)
    with _store(tmp_path) as store:
        with pytest.raises(RuntimeError, match='injected event write failure'):
            store.apply_facet_restamps(_changes(ids), now=RESTAMP_AT)

    assert _durable_state(tmp_path) == before


def test_an_interrupt_inside_the_transaction_leaves_no_partial_state(
    tmp_path, monkeypatch,
) -> None:
    """Ctrl-C rolls back before the CLI can reuse the backend connection."""
    with _store(tmp_path) as store:
        ids = _seed(store)
    before = _durable_state(tmp_path)

    with _store(tmp_path) as store:
        original = store.backend._enqueue_projection_core

        def interrupt(*args, **kwargs):
            original(*args, **kwargs)
            raise KeyboardInterrupt

        monkeypatch.setattr(store.backend, '_enqueue_projection_core', interrupt)
        with pytest.raises(KeyboardInterrupt):
            store.apply_facet_restamps(_changes(ids), now=RESTAMP_AT)

        # The command catches Ctrl-C. If this handle still owns the interrupted
        # transaction, its next bare event commit would also commit the partial
        # record batch that the interruption was supposed to discard.
        assert store.backend._connection().in_transaction is False
        store.append_event_type(
            ids[0], MemoryEventType.RECALLED,
            created_at=RESTAMP_AT + timedelta(seconds=1),
            reason='live-handle rollback probe',
        )

    after = _durable_state(tmp_path)
    assert after['records'] == before['records']
    assert after['outbox'] == before['outbox']
    assert after['events'][:-1] == before['events']
    assert after['events'][-1]['event_type'] == MemoryEventType.RECALLED.value


# ---------------------------------------------------------------------------
# The successful path.
# ---------------------------------------------------------------------------


def test_a_restamp_changes_only_classifier_owned_fields(tmp_path) -> None:
    with _store(tmp_path) as store:
        ids = _seed(store)
    before = _durable_state(tmp_path)['records']

    with _store(tmp_path) as store:
        assert store.apply_facet_restamps(
            _changes(ids, facet='decision'), now=RESTAMP_AT,
        ) == len(ids)

    after = _durable_state(tmp_path)['records']
    assert set(after) == set(before)
    for record_id in ids:
        changed = {
            field
            for field in set(before[record_id]) | set(after[record_id])
            if before[record_id].get(field) != after[record_id].get(field)
        }
        assert changed == RESTAMP_OWNED_FIELDS
        assert after[record_id]['content_types'] == ['decision']
        assert after[record_id]['classifier_version'] == 'clf-v9'
        assert after[record_id]['tau_version'] == 'tau-v9'


def test_a_restamp_does_not_move_lifecycle_state_of_a_dormant_record(
    tmp_path,
) -> None:
    """Re-stamping is semantic evidence, never lifecycle evidence.

    ``RESTAMPED`` is not a qualifying event, so rematerializing the derived
    lifecycle during a re-stamp could flip an overdue record's attention as a
    side effect of a classifier swap. It must not.
    """
    from tests._helpers.memory_state import seed_exact_state
    from tests._helpers.records import make_record

    stale = make_record(
        'A long-dormant durable observation.',
        tier_mode=TierMode.AUTO,
        created_at=NOW - timedelta(days=400),
        updated_at=NOW - timedelta(days=400),
        observed_at=NOW - timedelta(days=400),
        dormant_at=NOW - timedelta(days=370),
        dormancy_basis_event_type=MemoryEventType.CREATED.value,
        dormancy_basis_event_at=NOW - timedelta(days=400),
    )
    with _store(tmp_path) as store:
        seed_exact_state(store, [stale])
    before = _durable_state(tmp_path)['records'][stale.id]

    with _store(tmp_path) as store:
        assert store.apply_facet_restamps(
            _changes([stale.id]), now=RESTAMP_AT,
        ) == 1

    after = _durable_state(tmp_path)['records'][stale.id]
    for field in (
        'tier_mode',
        'dormant_at',
        'auto_long_until',
        'dormancy_basis_event_id',
        'dormancy_basis_event_type',
        'dormancy_basis_event_at',
        'lifecycle_policy_id',
    ):
        assert after[field] == before[field], field


def test_a_restamp_emits_one_event_and_one_obligation_per_record(
    tmp_path,
) -> None:
    with _store(tmp_path) as store:
        ids = _seed(store)
        store.apply_facet_restamps(_changes(ids), now=RESTAMP_AT)
        # Creation plus two re-stamps must still leave ONE obligation per
        # record: the outbox coalesces, so an undrained projection worker sees
        # each record once rather than once per write.
        store.apply_facet_restamps(_changes(ids), now=RESTAMP_AT)

    durable = _durable_state(tmp_path)
    restamped = [
        event for event in durable['events']
        if event['event_type'] == MemoryEventType.RESTAMPED.value
    ]
    assert sorted(event['record_id'] for event in restamped) == sorted(ids * 2)
    assert sorted(durable['outbox']) == sorted((rid, 'upsert') for rid in ids)


def test_a_topology_fault_rolls_back_the_assessment_that_carried_it(
    tmp_path, monkeypatch,
) -> None:
    """The other user of the shared transaction: record + event + edges.

    A coactivated assessment replaces the topology inside the same commit, so
    a failure there must not leave the record's linked ids or its event behind.
    """
    with _store(tmp_path) as store:
        ids = _seed(store, count=2)
    before = _durable_state(tmp_path)

    with _store(tmp_path) as store:
        def fault(_conn, _edges):
            raise RuntimeError('injected topology failure')

        monkeypatch.setattr(store.backend, '_write_edges_core', fault)
        with pytest.raises(RuntimeError, match='injected topology failure'):
            store.record_assessment(
                ids[0],
                MemoryEventType.VALIDATED,
                now=RESTAMP_AT,
                operator_attributed=True,
                coactivated_ids=[ids[1]],
            )

    assert _durable_state(tmp_path) == before
    with _store(tmp_path) as reopened:
        assert reopened.list_edges() == []


def test_a_restamp_refuses_when_a_requested_record_is_unavailable(tmp_path) -> None:
    with _store(tmp_path) as store:
        ids = _seed(store, count=2)
    before = _durable_state(tmp_path)

    with _store(tmp_path) as store:
        with pytest.raises(ValueError, match='became unavailable'):
            store.apply_facet_restamps(
                _changes([*ids, 'mem_absent0000000000']), now=RESTAMP_AT,
            )

    assert _durable_state(tmp_path) == before


def test_an_invalid_stored_row_is_held_before_restamping(tmp_path) -> None:
    with _store(tmp_path) as store:
        invalid_id, valid_id = _seed(store, count=2)
        conn = store.backend._connection()
        row = conn.execute(
            'SELECT payload FROM records WHERE id = ?', (invalid_id,),
        ).fetchone()
        payload = json.loads(row['payload'])
        payload['correction_revision_identity'] = 'not-a-sha256'
        conn.execute(
            'UPDATE records SET payload = ? WHERE id = ?',
            (json.dumps(payload, sort_keys=True), invalid_id),
        )
        conn.commit()

        records = store.list_records(include_inactive=True)
        assert [record.id for record in records] == [valid_id]
        assert conn.execute(
            'SELECT COUNT(*) FROM record_holds WHERE record_id = ?',
            (invalid_id,),
        ).fetchone()[0] == 1
        with pytest.raises(ValueError, match='became unavailable'):
            store.apply_facet_restamps(_changes([invalid_id]), now=RESTAMP_AT)
        assert restamp_records(
            store, records, classifier=_StubClassifier(),
        ) == 1

    assert _durable_state(tmp_path)['records'][valid_id][
        'classifier_version'
    ] == 'clf-v9'


def test_exact_state_update_preserves_pending_projection_work(tmp_path) -> None:
    with _store(tmp_path) as store:
        first_id, second_id = _seed(store, count=2)
        store.backend.enqueue_projection(first_id, 'delete')
        pending = {item.record_id: item for item in store.backend.pending_projection()}
        store.backend.complete_projection(pending[second_id].seq)
        preserved = pending[first_id]
        second = store.get(second_id)
        assert second is not None
        second.dormant_at = NOW - timedelta(days=1)

        set_exact_record_state(store, [second])

        after = {item.record_id: item for item in store.backend.pending_projection()}
        assert after[first_id] == preserved
        assert after[second_id].op == 'upsert'


def test_a_restamp_refuses_duplicate_changes_for_one_record(tmp_path) -> None:
    with _store(tmp_path) as store:
        ids = _seed(store, count=1)
        with pytest.raises(ValueError, match='duplicate re-stamp'):
            store.apply_facet_restamps(
                _changes(ids) + _changes(ids), now=RESTAMP_AT,
            )


# ---------------------------------------------------------------------------
# The restamp_records seam: inference outside the lock, one batch, one commit.
# ---------------------------------------------------------------------------


def test_restamp_records_classifies_once_outside_the_writer_lock(
    tmp_path, monkeypatch,
) -> None:
    with _store(tmp_path) as store:
        _seed(store)
        classifier = _StubClassifier('decision')
        observed_depth: list[int] = []
        original = type(store)._locked

        @contextmanager
        def watching_lock(self):
            with original(self):
                observed_depth.append(self._lock_depth)
                yield

        monkeypatch.setattr(type(store), '_locked', watching_lock)

        def classify_batch(contents, on_progress=None):
            # Classification must not run while the writer lock is held.
            assert store._lock_depth == 0
            return _StubClassifier('decision').classify_batch(
                contents, on_progress=on_progress,
            )

        classifier.classify_batch = classify_batch
        applied = restamp_records(
            store, store.list_records(include_inactive=True),
            classifier=classifier,
        )

    assert applied == 3
    # One acquisition for the whole batch, never one per record.
    assert observed_depth == [1]
    durable = _durable_state(tmp_path)
    assert sum(
        event['event_type'] == MemoryEventType.RESTAMPED.value
        for event in durable['events']
    ) == 3


def test_restamp_records_reports_progress_over_the_whole_batch(tmp_path) -> None:
    seen: list[int] = []
    with _store(tmp_path) as store:
        _seed(store)
        restamp_records(
            store,
            store.list_records(include_inactive=True),
            classifier=_StubClassifier(),
            on_progress=seen.append,
        )
    assert seen == sorted(seen)
    assert seen[-1] == 3


def test_a_facet_restamp_value_requires_complete_classifier_identity() -> None:
    with pytest.raises(ValueError, match='classifier and threshold identities'):
        FacetRestamp(
            record_id='mem_x',
            content_types=('mechanism',),
            posteriors={'mechanism': 0.9},
            classifier_version='',
            tau_version='tau-v9',
        )
    with pytest.raises(ValueError, match='no content types'):
        FacetRestamp(
            record_id='mem_x', content_types=(),
            posteriors={'mechanism': 0.9},
            classifier_version='clf-v9', tau_version='tau-v9',
        )


def test_a_facet_restamp_copies_and_freezes_its_posterior_evidence() -> None:
    posteriors = {'mechanism': 0.9}
    change = FacetRestamp(
        record_id='mem_x', content_types=('mechanism',),
        posteriors=posteriors, classifier_version='clf-v9', tau_version='tau-v9',
    )
    posteriors['mechanism'] = 0.1
    assert change.posteriors['mechanism'] == 0.9
    with pytest.raises(TypeError):
        change.posteriors['mechanism'] = 0.2
