"""Cross-field schema validator for multi-axis MemoryRecord.

The validator enforces invariants that the dataclass type annotations alone
do not catch — enum-membership on str-valued fields, temporal ordering between
valid_at / invalid_at, and trigger_condition shape for procedural records.

Trigger-condition validation applies only when memory_kind='procedural' and
trigger_condition is a non-None dict. For all other memory_kind values the
field is accepted as-is (shape enforcement is procedural-scoped by design).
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
from daecore.memory.schema import MemoryRecord


class RecordValidationError(ValueError):
    """Raised when a MemoryRecord violates a cross-field schema invariant."""


# v1 allowed keys for trigger_condition on procedural records.
# Each maps to a (type_check_callable, human_label) pair used for shape
# validation. Extending to v1.1 keys adds entries here; removal is a breaking
# change and requires a schema-version bump.
_TRIGGER_CONDITION_V1_KEYS: dict[str, tuple] = {
    'zone_match':             (list,  'list[str]'),
    'tool_match':             (list,  'list[str]'),
    'content_pattern':        (str,   'str'),
    'require_all':            (bool,  'bool'),
    'cooldown_seconds':       (int,   'int'),
    'max_fires_per_session':  (int,   'int'),
    'activation_threshold':   ((int, float), 'float'),
}

# Keys whose element type must be checked (only list[str] fields in v1).
_LIST_STR_KEYS = {'zone_match', 'tool_match'}

# Keys that must NOT be bool even though bool is a subclass of int.
_STRICT_INT_KEYS = {'cooldown_seconds', 'max_fires_per_session'}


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


def _validate_trigger_condition(tc: Any) -> None:
    """Raise RecordValidationError if `tc` violates the v1 trigger_condition shape.

    Called only when memory_kind='procedural' and tc is not None. Two error
    codes are embedded in the message text so callers can match on them:

    - ``unknown_trigger_field``: the dict contains a key not in the v1 schema.
    - ``trigger_shape_malformed``: a recognized key has the wrong type.
    """
    if not isinstance(tc, dict):
        raise RecordValidationError(
            f'trigger_shape_malformed: trigger_condition must be a dict or None, '
            f'got {type(tc).__name__!r}'
        )

    unknown = set(tc.keys()) - set(_TRIGGER_CONDITION_V1_KEYS.keys())
    if unknown:
        raise RecordValidationError(
            f'unknown_trigger_field: unrecognized trigger_condition key(s) '
            f'{sorted(unknown)!r}; v1 allowed keys are '
            f'{sorted(_TRIGGER_CONDITION_V1_KEYS.keys())!r}'
        )

    for key, value in tc.items():
        expected_types, label = _TRIGGER_CONDITION_V1_KEYS[key]

        # bool is a subclass of int — reject bool explicitly for int-only fields.
        if key in _STRICT_INT_KEYS and isinstance(value, bool):
            raise RecordValidationError(
                f'trigger_shape_malformed: {key!r} must be {label}, '
                f'got bool (True/False are not valid integers here)'
            )

        if not isinstance(value, expected_types):
            raise RecordValidationError(
                f'trigger_shape_malformed: {key!r} must be {label}, '
                f'got {type(value).__name__!r}'
            )

        # List fields: every element must be a str.
        if key in _LIST_STR_KEYS:
            for i, elem in enumerate(value):
                if not isinstance(elem, str):
                    raise RecordValidationError(
                        f'trigger_shape_malformed: {key!r}[{i}] must be str, '
                        f'got {type(elem).__name__!r}'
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

    if rec.memory_kind == 'procedural' and rec.trigger_condition is not None:
        _validate_trigger_condition(rec.trigger_condition)


__all__ = ['RecordValidationError', 'validate_record']
