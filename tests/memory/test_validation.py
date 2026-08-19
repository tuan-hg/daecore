"""Behavioural tests for validate_record cross-field schema enforcement."""
from __future__ import annotations

from datetime import UTC, datetime

import pytest

from daecore.memory.coordinates import Origin
from daecore.memory.schema import MemoryRecord, TierMode
from daecore.memory.validation import RecordValidationError, validate_record
from tests._helpers.records import make_record


def _base() -> MemoryRecord:
    return make_record(
        'c', tier_mode=TierMode.PINNED_LONG, content_types=['trap'], id='mem_test', zone='api',
    )


def test_valid_record_passes() -> None:
    validate_record(_base())  # no raise


def test_unknown_content_type_raises() -> None:
    rec = _base()
    rec.content_type = 'unknown_type'
    with pytest.raises(RecordValidationError, match='ContentType'):
        validate_record(rec)


def test_unknown_tier_mode_raises() -> None:
    # Attention is no longer a stored field to validate; the stored lifecycle
    # input is the tier MODE, and an unrecognized one must fail loud rather
    # than derive a tier from a token nothing owns.
    rec = _base()
    rec.tier_mode = 'limbo'
    with pytest.raises(RecordValidationError, match='TierMode'):
        validate_record(rec)


def test_owned_memory_requires_its_materialized_lifecycle() -> None:
    for field_name in (
        'dormant_at',
        'dormancy_basis_event_type',
        'dormancy_basis_event_at',
        'lifecycle_policy_id',
    ):
        rec = _base()
        assert rec.is_owned
        setattr(rec, field_name, None)
        with pytest.raises(RecordValidationError, match='owned memory requires'):
            validate_record(rec)


def test_unknown_origin_raises() -> None:
    rec = _base()
    rec.origin = 'summoned'
    with pytest.raises(RecordValidationError, match='Origin'):
        validate_record(rec)


def test_open_origin_without_subtype_raises() -> None:
    # authored / imported are open-subtype origins; a null subtype is invalid.
    rec = _base()
    rec.origin_subtype = None
    with pytest.raises(RecordValidationError, match='subtype'):
        validate_record(rec)


def test_declared_origin_with_subtype_raises() -> None:
    # The pairing rule from the other side: declared carries no subtype.
    rec = _base()
    rec.origin = Origin.DECLARED
    rec.origin_subtype = 'claude'
    with pytest.raises(RecordValidationError, match='subtype'):
        validate_record(rec)


def test_types_outside_routing_facets_raise() -> None:
    # Construction folds/diverts unknown declared labels, so only a direct
    # mutation can produce a non-facet routing list — validation rejects it.
    rec = _base()
    rec.content_types = ['nonsense']
    with pytest.raises(RecordValidationError, match='routing facets'):
        validate_record(rec)


def test_facet_confidence_must_match_the_stamp() -> None:
    # facet_confidence is derived classifier metadata; a free-standing value
    # with no complete stamp behind it is rejected.
    rec = _base()
    rec.facet_confidence = 0.9
    with pytest.raises(RecordValidationError, match='facet_confidence'):
        validate_record(rec)


def test_missing_valid_at_raises() -> None:
    # valid_at / observed_at are required on current records.
    rec = _base()
    rec.valid_at = None
    with pytest.raises(RecordValidationError, match='valid_at'):
        validate_record(rec)


def test_invalid_at_before_valid_at_raises() -> None:
    rec = _base()
    rec.valid_at = datetime(2026, 5, 1, tzinfo=UTC)
    rec.invalid_at = datetime(2026, 4, 1, tzinfo=UTC)  # before valid_at
    with pytest.raises(RecordValidationError, match='invalid_at'):
        validate_record(rec)


def test_invalid_at_equal_to_valid_at_is_valid() -> None:
    # Equal timestamps allowed — instant transition
    rec = _base()
    now = datetime(2026, 5, 1, tzinfo=UTC)
    rec.valid_at = now
    rec.invalid_at = now
    validate_record(rec)  # no raise


def test_superseded_by_requires_superseded_at() -> None:
    # Construction auto-stamps superseded_at; only a direct mutation can split
    # the pair, and validation enforces it.
    rec = _base()
    rec.superseded_by = 'mem_other'
    with pytest.raises(RecordValidationError, match='superseded'):
        validate_record(rec)


def test_correction_revision_identity_must_be_sha256_hex() -> None:
    rec = _base()
    rec.correction_revision_identity = 'not-a-digest'
    with pytest.raises(RecordValidationError, match='correction_revision_identity'):
        validate_record(rec)


def test_null_optional_fields_are_valid() -> None:
    # The fields that remain nullable on a current record. valid_at,
    # observed_at, and content_type are required and no longer in this set.
    rec = _base()
    rec.invalid_at = None
    rec.facet_posteriors = None
    rec.classifier_version = None
    rec.tau_version = None
    rec.declared_types = None
    rec.workspace_id = None
    rec.last_activated_at = None
    validate_record(rec)  # no raise — optional fields permitted nullable
