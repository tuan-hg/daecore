"""Cross-field schema validator for multi-axis MemoryRecord.

The validator enforces invariants that the dataclass type annotations alone
do not catch — enum-membership on str-valued fields, and temporal ordering
between valid_at / invalid_at.

Procedural memory_kind: this validator accepts records with
memory_kind='procedural' at the schema-validation tier. The trigger_condition
payload requirements ship later with the procedural-memory primitive.
"""
from __future__ import annotations

from daecore.memory.coordinates import (
    ActionVector,
    ContentType,
    EpistemicClass,
    LifecycleState,
    MemoryKind,
    ValidationStatus,
)
from daecore.memory.schema import MemoryRecord


class RecordValidationError(ValueError):
    """Raised when a MemoryRecord violates a cross-field schema invariant."""


def _check_enum_value(value: str | None, enum_cls, field_name: str) -> None:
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
    """Raise RecordValidationError if `rec` violates a cross-field schema rule."""
    _check_enum_value(rec.content_type, ContentType, 'content_type')
    _check_enum_value(rec.epistemic_class, EpistemicClass, 'epistemic_class')
    _check_enum_value(rec.lifecycle_state, LifecycleState, 'lifecycle_state')
    _check_enum_value(rec.validation_status, ValidationStatus, 'validation_status')
    _check_enum_value(rec.action_vector, ActionVector, 'action_vector')
    _check_enum_value(rec.memory_kind, MemoryKind, 'memory_kind')

    if rec.valid_at and rec.invalid_at and rec.invalid_at < rec.valid_at:
        raise RecordValidationError(
            f'invalid_at ({rec.invalid_at.isoformat()}) is earlier than '
            f'valid_at ({rec.valid_at.isoformat()})'
        )


__all__ = ['RecordValidationError', 'validate_record']
