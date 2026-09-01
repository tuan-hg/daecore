"""Seed an isolated test store with exact historical owned-memory state.

Production has no general record writer: every path that changes a record
commits its lifecycle event in the same transaction. That is the right
product contract and the wrong tool for building a fixture that must be
dormant, superseded, mirrored, fixed-id, or stamped at a chosen time.

This helper is the one place a test may install such a state. Its low-level
replacement SQL stays in tests rather than creating a general product writer.
The operation is one crash-atomic transaction with projection obligations
rebuilt from the result, so the seeded store is a state the product could hold.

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


def _rebuild_projection_outbox(
    backend,
    conn,
    *,
    old_ids: set[str],
    remaining_ids: set[str],
) -> None:
    """Rebuild obligations from the exact post-replacement store state.

    Held rows remain in ``records`` for recovery but are not readable or
    projectable, so they need a delete obligation after a full outbox reset;
    omitting them can leave pre-hold content served forever.
    """
    held_ids = {
        str(row['record_id'])
        for row in conn.execute(
            'SELECT h.record_id FROM record_holds AS h '
            'JOIN records AS r ON r.id = h.record_id'
        ).fetchall()
    }
    conn.execute('DELETE FROM projection_outbox')
    for record_id in sorted(old_ids - remaining_ids):
        backend._enqueue_projection_core(conn, record_id, 'delete')
    for record_id in sorted(remaining_ids):
        backend._enqueue_projection_core(
            conn,
            record_id,
            'delete' if record_id in held_ids else 'upsert',
        )


def _replace_records_for_fixture(backend, conn, records: dict[str, MemoryRecord]) -> None:
    from daecore.memory.reference_cleanup import owned_record_references
    from daecore.memory.sqlcipher_backend import _RECORD_INSERT_SQL, _record_row
    from daecore.memory.validation import validate_record

    ordered = sorted(records.values(), key=lambda record: (record.created_at, record.id))
    for record in ordered:
        validate_record(record)
    payloads = [(record, record.to_dict()) for record in ordered]
    conn.execute(
        "DELETE FROM durable_reference_index WHERE owner_kind = 'record' "
        'AND owner_id NOT IN (SELECT record_id FROM record_holds)'
    )
    conn.execute(
        'DELETE FROM records WHERE id NOT IN (SELECT record_id FROM record_holds)'
    )
    conn.executemany(
        _RECORD_INSERT_SQL,
        (_record_row(record, payload=payload) for record, payload in payloads),
    )
    references = [
        ('record', record.id, target_id)
        for record, payload in payloads
        for target_id in sorted(owned_record_references(payload))
    ]
    if references:
        conn.executemany(
            'INSERT INTO durable_reference_index('
            'owner_kind, owner_id, target_id) VALUES (?, ?, ?)',
            references,
        )
    backend._invalidate_classifier_anchor_for_incomplete_records(conn, ordered)
    backend._advance_record_revision_core(conn)


def _replace_events_for_fixture(backend, conn, events: Sequence[MemoryEvent]) -> None:
    conn.execute("DELETE FROM durable_reference_index WHERE owner_kind = 'event'")
    conn.execute('DELETE FROM events')
    backend._insert_events_core(conn, list(events))


def seed_exact_state(
    store,
    records: Iterable[MemoryRecord],
    *,
    events: Sequence[MemoryEvent] = (),
    edges: Iterable[MemoryEdge] = (),
) -> None:
    """Replace ``store``'s complete owned state with exactly what is given.

    Everything is replaced, so anything omitted is gone: pass the full
    intended record set, not a delta. Projection obligations are rebuilt from
    the complete replacement, and delivered-query links naming a vanished
    record disappear with their final occurrence. Use
    ``set_exact_record_state`` when pending obligations must remain intact.
    """
    by_id = {record.id: record for record in records}
    edge_map = {edge.id: edge for edge in edges}
    backend = store.backend
    with _store_replacement_authority(), store._locked():
        conn = backend._connection()
        try:
            conn.execute('BEGIN IMMEDIATE')
            old_ids = {
                str(row['id'])
                for row in conn.execute('SELECT id FROM records').fetchall()
            }
            _replace_records_for_fixture(backend, conn, by_id)
            _replace_events_for_fixture(backend, conn, events)
            backend._write_edges_core(conn, edge_map)
            remaining_ids = {
                str(row['id'])
                for row in conn.execute('SELECT id FROM records').fetchall()
            }
            _rebuild_projection_outbox(
                backend,
                conn,
                old_ids=old_ids,
                remaining_ids=remaining_ids,
            )
            backend._delete_query_result_links_core(
                conn,
                memory_ids=sorted(old_ids - remaining_ids),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise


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
