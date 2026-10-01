"""Current owned-memory lifecycle authority and evidence rules."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory import Attention, MemoryTier
from daecore.memory.correction import annotate_record
from daecore.memory.records.lifecycle import LONG_DORMANCY, TierMode
from daecore.memory.records.validation import RecordValidationError, validate_record
from daecore.memory.store import MemoryStore
from tests._helpers.records import make_record

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

NOW = datetime(2026, 6, 24, tzinfo=UTC)


def test_annotation_changes_neither_lifecycle_nor_classifier_evidence(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    record = store.remember(
        'Annotations add context without changing lifecycle or classifier output.',
        content_types=['constraint'],
        facet_posteriors={'constraint': 0.73},
        classifier_version='classifier-v1',
        tau_version='tau-v1',
        now=NOW - timedelta(days=1),
    ).record
    before = record.dormant_at

    annotate_record(
        store,
        record.id,
        content='Verified against the source.',
        now=NOW,
    )
    annotated = store.get(record.id)

    assert annotated is not None
    assert annotated.attention_state(NOW) is Attention.ACTIVE
    assert annotated.dormancy_basis_event_type == 'created'
    assert annotated.dormant_at == before
    assert annotated.facet_confidence == 0.73
    assert annotated.facet_posteriors == {'constraint': 0.73}
    assert annotated.classifier_version == 'classifier-v1'


def test_tier_change_recomputes_from_lifecycle_evidence_not_annotation(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    record = store.remember('a durable claim', now=NOW - timedelta(days=1)).record
    annotate_record(
        store,
        record.id,
        content='Context added before the tier change.',
        now=NOW,
    )
    for item in store.backend.pending_projection():
        store.backend.complete_projection(item.seq)

    pinned = store.set_tier_mode(record.id, TierMode.PINNED_LONG, now=NOW)

    assert pinned.tier_mode is TierMode.PINNED_LONG
    assert pinned.effective_tier(NOW) is MemoryTier.LONG
    assert pinned.dormant_at == record.created_at + LONG_DORMANCY
    assert store.backend.pending_projection() == []


def test_tier_change_uses_exact_record_and_event_indexes_not_a_store_scan(
    tmp_path, monkeypatch,
) -> None:
    store = MemoryStore(tmp_path)
    target = store.remember('bounded exact tier target', now=NOW).record
    for index in range(8):
        store.remember(f'unrelated tier record {index}', now=NOW)
    monkeypatch.setattr(
        store.backend,
        'read_records',
        lambda: (_ for _ in ()).throw(
            AssertionError('tier change performed a full-store record scan')
        ),
    )

    changed = store.set_tier_mode(target.id, TierMode.PINNED_LONG, now=NOW)

    assert changed.id == target.id
    assert changed.tier_mode is TierMode.PINNED_LONG


def test_repeating_the_same_tier_mode_is_an_event_free_no_op(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    record = store.remember('idempotent automatic tier').record
    before = store.list_events()

    unchanged = store.set_tier_mode(
        record.id,
        TierMode.AUTO,
        now=record.created_at,
    )

    assert unchanged.to_dict() == record.to_dict()
    assert store.list_events() == before


def test_same_tier_mode_repairs_stale_materialization_without_a_new_event(
    tmp_path,
) -> None:
    from tests._helpers.memory_state import set_exact_record_state

    store = MemoryStore(tmp_path)
    record = store.remember(
        'automatic tier recomputes its durable projection',
        now=NOW - timedelta(days=1),
    ).record
    authoritative_deadline = record.dormant_at
    record.dormant_at = NOW + timedelta(days=100)
    set_exact_record_state(store, [record])
    for item in store.backend.pending_projection():
        store.backend.complete_projection(item.seq)
    before_events = store.list_events()

    repaired = store.set_tier_mode(record.id, TierMode.AUTO, now=NOW)

    assert repaired.tier_mode is TierMode.AUTO
    assert repaired.dormant_at == authoritative_deadline
    assert repaired.updated_at == record.updated_at
    assert store.list_events() == before_events
    assert store.backend.pending_projection() == []


def test_owned_record_requires_current_lifecycle_policy_identity() -> None:
    record = make_record('current lifecycle identity')
    record.lifecycle_policy_id = 'owned-lifecycle.v1'

    with pytest.raises(RecordValidationError, match='current lifecycle policy'):
        validate_record(record)


def test_owned_record_rejects_a_noncurrent_lifecycle_basis_type() -> None:
    record = make_record('current lifecycle basis vocabulary')
    record.dormancy_basis_event_type = 'unknown_event'

    with pytest.raises(RecordValidationError, match='current event type'):
        validate_record(record)
