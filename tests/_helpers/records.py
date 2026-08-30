"""Canonical current-schema MemoryRecord builder for tests."""

from __future__ import annotations

from datetime import datetime
from itertools import combinations
from typing import Any

from daecore.memory.coordinate_runtime import IMPORTED_SOURCE_UID_KEY
from daecore.memory.lifecycle import TierMode
from daecore.memory.schema import (
    MemoryEdge,
    MemoryEdgeType,
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    memory_edge_id,
    memory_id,
)
from daecore.time_utils import utc_now
from tests._helpers.evidence_ids import imp_ref
from tests._helpers.operation_authority import offline_store_operation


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


def seed_coactivation_edges(store, record_id: str, peer_ids, *, now=None):
    """Install exact coactivation topology for a behavior test.

    The retired assessment command was the only current edge producer. Tests
    that exercise retained graph behavior still need an exact historical
    topology, so this fixture writes only that table under snapshot-replacement
    authority. It does not invent an assessment event or mutate a record.
    """
    at = now or utc_now()
    ids = sorted({record_id, *peer_ids})
    with offline_store_operation('daecore.cli.store.restore'), store._locked():
        edges = store.backend._read_edges()
        for source_id, target_id in combinations(ids, 2):
            edge_id = memory_edge_id(
                source_id,
                target_id,
                MemoryEdgeType.COACTIVATED,
            )
            edge = edges.get(edge_id)
            if edge is None:
                edge = MemoryEdge(
                    id=edge_id,
                    source_id=source_id,
                    target_id=target_id,
                    weight=1.0,
                    activation_count=1,
                    created_at=at,
                    updated_at=at,
                    last_activated_at=at,
                )
            else:
                edge.weight += 1.0
                edge.activation_count += 1
                edge.updated_at = at
                edge.last_activated_at = at
            edges[edge.id] = edge
        conn = store.backend._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            store.backend._write_edges_core(conn, edges)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
    return [edges[memory_edge_id(left, right)] for left, right in combinations(ids, 2)]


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
    "remember_long",
    "seed_coactivation_edges",
]
