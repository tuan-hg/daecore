"""Current owned-memory lifecycle authority and evidence rules."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory import Attention, MemoryTier
from daecore.memory.correction import annotate_record
from daecore.memory.lifecycle import LONG_DORMANCY, TierMode
from daecore.memory.store import MemoryStore
from daecore.memory.validation import RecordValidationError, validate_record
from tests._helpers.records import make_record

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

NOW = datetime(2026, 6, 24, tzinfo=UTC)


def test_confirmation_qualifies_without_rewriting_classifier_evidence(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    record = store.remember(
        'Confirmed use changes lifecycle evidence, not classifier output.',
        content_types=['constraint'],
        facet_posteriors={'constraint': 0.73},
        classifier_version='classifier-v1',
        tau_version='tau-v1',
        now=NOW - timedelta(days=1),
    )
    before = record.dormant_at

    annotate_record(
        store,
        record.id,
        annotation_class='confirmed',
        content='Verified against the source.',
        now=NOW,
    )
    confirmed = store.get(record.id)

    assert confirmed is not None
    assert confirmed.attention_state(NOW) is Attention.ACTIVE
    assert confirmed.dormancy_basis_event_type == 'annotated'
    assert confirmed.dormant_at > before
    assert confirmed.facet_confidence == 0.73
    assert confirmed.facet_posteriors == {'constraint': 0.73}
    assert confirmed.classifier_version == 'classifier-v1'


def test_tier_change_recomputes_from_latest_confirmation(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    record = store.remember('a durable claim', now=NOW - timedelta(days=1))
    annotate_record(
        store,
        record.id,
        annotation_class='confirmed',
        content='Confirmed before the tier change.',
        now=NOW,
    )

    pinned = store.set_tier_mode(record.id, TierMode.PINNED_LONG, now=NOW)

    assert pinned.tier_mode is TierMode.PINNED_LONG
    assert pinned.effective_tier(NOW) is MemoryTier.LONG
    assert pinned.dormant_at == NOW + LONG_DORMANCY


def test_owned_record_requires_current_lifecycle_policy_identity() -> None:
    record = make_record('current lifecycle identity')
    record.lifecycle_policy_id = 'owned-lifecycle.v1'

    with pytest.raises(RecordValidationError, match='current lifecycle policy'):
        validate_record(record)
