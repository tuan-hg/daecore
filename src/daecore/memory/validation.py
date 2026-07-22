"""Cross-field schema validator for multi-axis MemoryRecord.

The validator enforces invariants that the dataclass type annotations alone
do not catch — enum-membership on str-valued fields and temporal ordering
between valid_at / invalid_at.
"""
from __future__ import annotations

from typing import Any

from daecore.memory.coordinates import (
    ActionVector,
    ContentType,
    EpistemicClass,
    LifecycleState,
    MemoryKind,
    ValidationStatus,
)
from daecore.memory.schema import MemoryRecord, derive_facet_confidence


class RecordValidationError(ValueError):
    """Raised when a MemoryRecord violates a cross-field schema invariant."""


def _check_enum_value(value: str | None, enum_cls: Any, field_name: str) -> None:
    """Raise if `value` is non-None but not a valid member value of `enum_cls`."""
    if value is None:
        return
    valid = {m.value for m in enum_cls}
    if value not in valid:
        raise RecordValidationError(
            f'{field_name}={value!r} is not a valid {enum_cls.__name__}; '
            f'expected one of {sorted(valid)}'
        )


def validate_record(rec: MemoryRecord) -> None:
    """Raise RecordValidationError if `rec` violates a cross-field schema rule.

    This is the WRITE-side contract: it rejects invalid records. Readers use
    `coerce_record_for_read` first so persisted data written under an older
    taxonomy never trips these checks (see that function's docstring)."""
    _check_enum_value(rec.content_type, ContentType, 'content_type')
    _check_enum_value(rec.epistemic_class, EpistemicClass, 'epistemic_class')
    _check_enum_value(rec.lifecycle_state, LifecycleState, 'lifecycle_state')
    _check_enum_value(rec.validation_status, ValidationStatus, 'validation_status')
    _check_enum_value(rec.action_vector, ActionVector, 'action_vector')
    _check_enum_value(rec.memory_kind, MemoryKind, 'memory_kind')

    try:
        expected_facet_confidence = derive_facet_confidence(
            rec.types,
            rec.facet_posteriors,
            rec.classifier_version,
            rec.tau_version,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise RecordValidationError(str(exc)) from exc
    if rec.facet_confidence != expected_facet_confidence:
        raise RecordValidationError(
            'facet_confidence must equal the primary facet posterior from '
            'the complete classifier/tau stamp'
        )

    if rec.valid_at and rec.invalid_at and rec.invalid_at < rec.valid_at:
        raise RecordValidationError(
            f'invalid_at ({rec.invalid_at.isoformat()}) is earlier than '
            f'valid_at ({rec.valid_at.isoformat()})'
        )


# The value each enum field snaps to when a record persisted under an OLDER
# schema carries a value that field's enum has since retired. Each target is
# the lowest-risk member: OBSERVATION is the content-type residual;
# DERIVED_SYNTHESIS is the LOWEST-trust epistemic class, so a coerced record
# can never inherit unearned trust; ACTIVE / UNVERIFIED / INFORM are the
# neutral lifecycle / validation / action defaults; memory_kind is nullable.
_READ_ENUM_COERCION: tuple[tuple[str, Any, str | None], ...] = (
    ('content_type', ContentType, ContentType.OBSERVATION.value),
    ('epistemic_class', EpistemicClass, EpistemicClass.DERIVED_SYNTHESIS.value),
    ('lifecycle_state', LifecycleState, LifecycleState.ACTIVE.value),
    ('validation_status', ValidationStatus, ValidationStatus.UNVERIFIED.value),
    ('action_vector', ActionVector, ActionVector.INFORM.value),
    ('memory_kind', MemoryKind, None),
)


def coerce_record_for_read(rec: MemoryRecord) -> list[str]:
    """Repair, IN PLACE, every field a persisted record carries that a later
    schema would now reject, so a record written under an older taxonomy stays
    readable. Returns the names of the fields it repaired.

    `MemoryRecord.from_dict` runs on EVERY stored row (read_records() rebuilds
    the whole store), so a single record `validate_record` would reject makes
    the ENTIRE store unreadable (recall, reclassify, forget, list all crash).
    This covers BOTH halves of `validate_record`:

      1. Enum fields carrying a value a migration retired — the pre-5-facet
         content_type ``'design'`` / epistemic_class ``'refuted'`` are the
         known cases — snapped to the lowest-risk member.
      2. The temporal invariant ``invalid_at < valid_at`` — repaired by
         dropping the malformed interval end (an OPEN bi-temporal interval, the
         conservative default), because one such row would poison every read
         exactly like a retired enum, and coercion can't touch timestamps.

    `reclassify --all` re-stamps coerced facets; the temporal repair sticks on
    the next write. The WRITE path is unaffected — it constructs valid records
    and `validate_record` still enforces both invariants — so this only ever
    fires on older on-disk data, never masks a fresh write bug."""
    coerced: list[str] = []
    for field_name, enum_cls, safe_default in _READ_ENUM_COERCION:
        value = getattr(rec, field_name)
        if value is None:
            continue
        if value not in {member.value for member in enum_cls}:
            setattr(rec, field_name, safe_default)
            coerced.append(field_name)
    if rec.valid_at and rec.invalid_at and rec.invalid_at < rec.valid_at:
        rec.invalid_at = None
        coerced.append('invalid_at')
    return coerced


__all__ = [
    'RecordValidationError', 'validate_record', 'coerce_record_for_read',
]
