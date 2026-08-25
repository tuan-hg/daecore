"""Strict validation for the current generated-memory record schema."""

from __future__ import annotations

import re

from daecore.memory.coordinates import (
    ContentType,
    Origin,
    TierMode,
    normalize_origin_subtype,
)
from daecore.memory.lifecycle import LIFECYCLE_POLICY_ID
from daecore.memory.schema import (
    MemoryRecord,
    derive_facet_confidence,
    validate_content_types,
)


class RecordValidationError(ValueError):
    """A current record violates a durable coordinate invariant."""


def validate_record(record: MemoryRecord) -> None:
    """Validate one current record without coercion or legacy fallbacks."""

    try:
        origin = Origin(record.origin)
        normalize_origin_subtype(
            origin,
            record.origin_subtype,
            allow_reserved=(origin is Origin.AUTHORED),
        )
        ContentType(str(record.content_type))
        validate_content_types(record.content_types)
    except ValueError as exc:
        raise RecordValidationError(str(exc)) from exc
    try:
        expected = derive_facet_confidence(
            record.content_types,
            record.facet_posteriors,
            record.classifier_version,
            record.tau_version,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise RecordValidationError(str(exc)) from exc
    if record.facet_confidence != expected:
        raise RecordValidationError(
            'facet_confidence must equal the primary facet posterior from '
            'the complete classifier stamp'
        )
    if record.valid_at is None or record.observed_at is None:
        raise RecordValidationError('valid_at and observed_at are required')
    if record.invalid_at is not None and record.invalid_at < record.valid_at:
        raise RecordValidationError('invalid_at cannot precede valid_at')
    if (record.superseded_by is None) != (record.superseded_at is None):
        raise RecordValidationError(
            'superseded_by and superseded_at must be present together'
        )
    if re.fullmatch(r'[0-9a-f]{64}', str(record.correction_revision_identity or '')) is None:
        raise RecordValidationError(
            'correction_revision_identity must be a SHA-256 hex digest'
        )
    if record.is_owned:
        try:
            TierMode(record.tier_mode)
        except ValueError as exc:
            raise RecordValidationError(str(exc)) from exc
        if record.dormant_at is None:
            raise RecordValidationError(
                'owned memory requires a materialized dormancy deadline'
            )
        if not record.dormancy_basis_event_type:
            raise RecordValidationError(
                'owned memory requires its dormancy basis event type'
            )
        if record.dormancy_basis_event_at is None:
            raise RecordValidationError(
                'owned memory requires its dormancy basis event timestamp'
            )
        if record.lifecycle_policy_id != LIFECYCLE_POLICY_ID:
            raise RecordValidationError(
                'owned memory requires the current lifecycle policy identity '
                f'{LIFECYCLE_POLICY_ID!r}'
            )
    else:
        # Mirrored content carries no Daecore lifecycle; the schema layer
        # strips these on construction, so any survivor is a producer bug.
        for field_name in (
            'tier_mode',
            'dormant_at',
            'auto_long_until',
            'dormancy_basis_event_id',
            'dormancy_basis_event_type',
            'dormancy_basis_event_at',
            'lifecycle_policy_id',
        ):
            if getattr(record, field_name) is not None:
                raise RecordValidationError(
                    'mirrored memory must not carry owned lifecycle field '
                    f'{field_name!r}'
                )


__all__ = ['RecordValidationError', 'validate_record']
