"""Canonical current-schema MemoryRecord builder for tests."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from daecore.memory.lifecycle import TierMode
from daecore.memory.schema import (
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    memory_id,
)
from daecore.time_utils import utc_now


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

    return MemoryRecord(
        id=overrides.pop("id", memory_id(content)),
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


def record_coactivation(store, record_id: str, peer_ids, *, now=None):
    """Create coactivation topology through the real assessment operation."""
    return store.record_assessment(
        record_id,
        MemoryEventType.USED,
        coactivated_ids=list(peer_ids),
        operator_attributed=True,
        now=now,
    )


def commit_test_records(backend, records, *, edges=None) -> None:
    """Persist test records through the ordinary atomic transaction."""
    values = list(records.values() if isinstance(records, dict) else records)
    events = [
        make_created_event(record.id, at=record.updated_at)
        for record in values
    ]
    backend.commit_record_events(values, events, edges=edges)


__all__ = [
    "commit_test_records",
    "make_created_event",
    "make_record",
    "record_coactivation",
]
