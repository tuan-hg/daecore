"""Pure payload conversion for the records-store schema migration.

This module does not open or mutate a store.  It is the payload transform
intended for the later fenced store cutover; portable import is its only
current runtime consumer. Ordinary record deserialization never treats the
overloaded legacy value as evidence.
"""
from __future__ import annotations

from typing import Any

from daecore.memory.schema import (
    MEMORY_SCHEMA_VERSION,
    MemoryRecord,
    derive_facet_confidence,
)


def migrate_facet_confidence_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Return one target-schema payload without copying legacy confidence.

    The target value is recomputed from the primary stamped facet only when
    both classifier and threshold-table identities are present. A complete
    observation-residual stamp intentionally derives ``None`` without being
    pending; incomplete stamps derive ``None`` and require reclassification.
    The input mapping is never mutated.
    """
    schema_version = int(payload.get('schema_version', 1))
    if schema_version > MEMORY_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported memory record schema_version {schema_version}; "
            f"this runtime supports <= {MEMORY_SCHEMA_VERSION}"
        )

    migrated = dict(payload)
    if isinstance(payload.get('types'), list):
        record_types = list(payload['types']) or ['observation']
    else:
        record_types = [payload.get('type', payload.get('kind', 'observation'))]
    posteriors = (
        {str(key): float(value) for key, value in payload['facet_posteriors'].items()}
        if isinstance(payload.get('facet_posteriors'), dict)
        else None
    )
    migrated.pop('confidence', None)
    migrated['facet_confidence'] = derive_facet_confidence(
        record_types,
        posteriors,
        payload.get('classifier_version'),
        payload.get('tau_version'),
    )
    migrated['schema_version'] = MEMORY_SCHEMA_VERSION
    return migrated


def read_migrating_record(payload: dict[str, Any]) -> MemoryRecord:
    """Deserialize one legacy/current payload through the explicit boundary."""
    return MemoryRecord.from_dict(migrate_facet_confidence_payload(payload))


__all__ = ['migrate_facet_confidence_payload', 'read_migrating_record']
