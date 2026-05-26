"""Behavioural tests for validate_record cross-field schema enforcement."""
from __future__ import annotations

from datetime import UTC, datetime

import pytest

from daecore.memory.schema import MemoryRecord, MemoryTier
from daecore.memory.validation import RecordValidationError, validate_record


def _base() -> MemoryRecord:
    return MemoryRecord(
        id='mem_test',
        content='c',
        tier=MemoryTier.LONG,
        types=['trap'],
        content_type='trap',
        epistemic_class='observed_runtime',
        lifecycle_state='active',
        validation_status='empirically_validated',
        action_vector='guard',
        memory_kind='semantic',
        zone='api',
    )


def test_valid_record_passes() -> None:
    validate_record(_base())  # no raise


def test_unknown_content_type_raises() -> None:
    rec = _base()
    rec.content_type = 'unknown_type'
    with pytest.raises(RecordValidationError, match='content_type'):
        validate_record(rec)


def test_unknown_epistemic_class_raises() -> None:
    rec = _base()
    rec.epistemic_class = 'invalid_epistemic'
    with pytest.raises(RecordValidationError, match='epistemic_class'):
        validate_record(rec)


def test_unknown_lifecycle_state_raises() -> None:
    rec = _base()
    rec.lifecycle_state = 'invalid_lifecycle'
    with pytest.raises(RecordValidationError, match='lifecycle_state'):
        validate_record(rec)


def test_unknown_validation_status_raises() -> None:
    rec = _base()
    rec.validation_status = 'wishful'
    with pytest.raises(RecordValidationError, match='validation_status'):
        validate_record(rec)


def test_unknown_action_vector_raises() -> None:
    rec = _base()
    rec.action_vector = 'plead'
    with pytest.raises(RecordValidationError, match='action_vector'):
        validate_record(rec)


def test_unknown_memory_kind_raises() -> None:
    rec = _base()
    rec.memory_kind = 'invalid_kind'
    with pytest.raises(RecordValidationError, match='memory_kind'):
        validate_record(rec)


def test_refuted_lifecycle_state_is_valid() -> None:
    # refuted belongs on lifecycle_state, not epistemic_class.
    rec = _base()
    rec.lifecycle_state = 'refuted'
    validate_record(rec)  # no raise


def test_epistemic_class_refuted_is_rejected() -> None:
    # refuted is not part of the EpistemicClass enum.
    rec = _base()
    rec.epistemic_class = 'refuted'
    with pytest.raises(RecordValidationError, match='epistemic_class'):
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


def test_procedural_memory_kind_is_accepted_in_slot_12() -> None:
    # +PM v1 (Slot 14.5) layers trigger_condition payload checks; Slot 12 only enforces enum membership
    rec = _base()
    rec.memory_kind = 'procedural'
    validate_record(rec)  # no raise


def test_null_optional_fields_are_valid() -> None:
    rec = _base()
    rec.content_type = None
    rec.epistemic_class = None
    rec.action_vector = None
    rec.memory_kind = None
    rec.valid_at = None
    rec.invalid_at = None
    validate_record(rec)  # no raise — optional fields permitted nullable
