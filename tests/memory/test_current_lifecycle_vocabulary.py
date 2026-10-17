"""Current owned-memory lifecycle authority and evidence rules."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.correction import annotate_record
from daecore.memory.records.lifecycle import Attention
from daecore.memory.records.validation import RecordValidationError, validate_record
from daecore.memory.store import MemoryStore
from tests._helpers.memory_store import store_config
from tests._helpers.records import make_record

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

NOW = datetime(2026, 6, 24, tzinfo=UTC)


def test_annotation_changes_neither_lifecycle_nor_classifier_evidence(tmp_path) -> None:
    store = MemoryStore(store_config(tmp_path))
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
