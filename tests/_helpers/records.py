"""Canonical current-schema MemoryRecord builder for tests."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from daecore.memory.coordinate_runtime import IMPORTED_SOURCE_UID_KEY
from daecore.memory.lifecycle import TierMode
from daecore.memory.schema import (
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    memory_id,
)
from daecore.time_utils import utc_now
from tests._helpers.evidence_ids import imp_ref


def make_record(
    content: str = "a durable observation",
    *,
    tier_mode: TierMode = TierMode.AUTO,
    content_types: list[str] | None = None,
    **overrides: Any,
) -> MemoryRecord:
    """Build one valid current-schema record; ``overrides`` set any field.

    Tier and attention are derived, so a record is described by its tier MODE
    and its construction stamps the deadlines the derivation would. A test
    that needs a dormant record sets ``dormant_at`` in the past through
    ``overrides``.
    """

    origin = overrides.get('origin')
    imported = getattr(origin, 'value', origin) == 'imported'
    if imported:
        metadata = dict(overrides.pop('metadata', {}) or {})
        metadata.setdefault(
            IMPORTED_SOURCE_UID_KEY,
            f'daecore.test-fixture/imp/{content}',
        )
        metadata.setdefault(
            '_daecore_source_consent_key',
            'imported:codex',
        )
        metadata.setdefault('_daecore_source_kind', 'codex')
        overrides['metadata'] = metadata
    default_id = (
        imp_ref(content)
        if imported
        else memory_id(content)
    )
    return MemoryRecord(
        id=overrides.pop("id", default_id),
        content=content,
        tier_mode=tier_mode,
        content_types=content_types if content_types is not None else ["observation"],
        **overrides,
    )


def make_created_event(
    record_id: str,
    *,
    at: datetime | None = None,
    reason: str = 'seeded',
) -> MemoryEvent:
    """Build the creation event paired with an exact test record."""
    return MemoryEvent(
        record_id=record_id,
        event_type=MemoryEventType.CREATED,
        created_at=at or utc_now(),
        reason=reason,
    )


def remember_long(store, content: str, *, now=None, **kwargs):
    """Create through ``remember``, then apply the real long-retention action."""
    record = store.remember(content, now=now, **kwargs).record
    return store.set_tier_mode(
        record.id,
        TierMode.PINNED_LONG,
        now=now,
        reason='test fixture long-retention pin',
    )


def commit_test_records(backend, records) -> None:
    """Persist test records through the ordinary atomic transaction."""
    values = list(records.values() if isinstance(records, dict) else records)
    events = [
        make_created_event(record.id, at=record.updated_at)
        for record in values
    ]
    backend.commit_record_events(values, events)


__all__ = [
    "commit_test_records",
    "make_created_event",
    "make_record",
    "remember_long",
]
