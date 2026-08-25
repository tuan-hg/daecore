"""Seed an isolated test store with exact historical owned-memory state.

Production has no general record writer: every path that changes a record
commits its lifecycle event in the same transaction. That is the right
product contract and the wrong tool for building a fixture that must be
dormant, superseded, mirrored, fixed-id, or stamped at a chosen time.

This helper is the one place a test may install such a state. It goes through
the same atomic snapshot-replacement transaction the forget protocol and
portable import use, so a seeded store is a state the product could hold —
not a half-written one no code path can produce.

It is fixture construction, never evidence. A test that claims product
behavior must still cross ``MemoryStore``'s interface after setup.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from daecore.memory.schema import MemoryEdge, MemoryEvent, MemoryRecord
from tests._helpers.operation_authority import offline_store_operation


def _store_replacement_authority():
    """One admitted fenced-phase capability for exact fixture state."""
    return offline_store_operation('daecore.cli.store.restore')


def seed_exact_state(
    store,
    records: Iterable[MemoryRecord],
    *,
    events: Sequence[MemoryEvent] = (),
    edges: Iterable[MemoryEdge] = (),
) -> None:
    """Replace ``store``'s complete owned state with exactly what is given.

    Everything the snapshot owns is replaced, so anything omitted is gone:
    pass the full intended record set, not a delta. Projection obligations are
    rebuilt from the complete replacement. Use ``set_exact_record_state`` when
    pending obligations must remain intact.
    """
    by_id = {record.id: record for record in records}
    edge_map = {edge.id: edge for edge in edges}
    with _store_replacement_authority():
        store.backend.replace_snapshot_contents(
            records=by_id,
            events=list(events),
            edges=edge_map,
            bindings=None,
        )


def set_exact_record_state(store, updated: Iterable[MemoryRecord]) -> None:
    """Install exact record state over what ``store`` already holds.

    Keeps existing events, topology, and pending projection obligations while
    replacing (or adding) only the given records. A changed record with no
    pending obligation receives an upsert. Use this only to construct a shape
    no product verb produces on demand, then exercise the claimed behavior
    through ``MemoryStore``.
    """
    from daecore.memory.validation import validate_record

    records = list(updated)
    if len({record.id for record in records}) != len(records):
        raise ValueError('exact-state fixture contains duplicate record ids')
    for record in records:
        validate_record(record)
    with _store_replacement_authority(), store._locked():
        conn = store.backend._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            for record in records:
                pending = conn.execute(
                    'SELECT 1 FROM projection_outbox WHERE record_id = ?',
                    (record.id,),
                ).fetchone()
                store.backend._upsert_record_core(conn, record)
                if pending is None:
                    store.backend._enqueue_projection_core(
                        conn, record.id, 'upsert',
                    )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise


def append_historical_events(
    store,
    events: Sequence[MemoryEvent],
) -> None:
    """Add immutable historical events while constructing a test fixture.

    This is deliberately a snapshot replacement, not a product event writer.
    Existing records, events, and topology are preserved; projection
    obligations are rebuilt exactly as :func:`seed_exact_state` documents.
    """
    seed_exact_state(
        store,
        store.list_records(include_inactive=True),
        events=[*store.list_events(), *events],
        edges=store.list_edges(),
    )


__all__ = [
    'append_historical_events',
    'seed_exact_state',
    'set_exact_record_state',
]
