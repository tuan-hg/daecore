"""Construct exact historical fixtures, then exercise the claimed public behavior.

The public correction transaction encodes records, events and derived metadata.
Fixture-only SQL removes prior state or restores deliberately pending obligations;
it creates no general product writer. Setup finishes before product assertions and
is not evidence of product atomicity.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Sequence

from daecore.classifier.inputs import input_digest, memory_input
from daecore.memory.canonical.store_schema import RECORD_COLUMNS
from daecore.memory.records.schema import MemoryEvent, MemoryRecord
from tests._helpers.operation_authority import offline_store_operation


def _store_replacement_authority():
    return offline_store_operation('daecore.cli.store.restore')


def seed_exact_state(store, records: Iterable[MemoryRecord], *, events: Sequence[MemoryEvent] = ()) -> None:
    """Replace the store's readable records and all events with exactly what is given.

    Anything omitted is gone, so pass the full intended set, not a delta. Quarantined
    rows and their holds stay. Projection obligations are rebuilt and query links naming
    a removed record are dropped; use ``set_exact_record_state`` to keep pending work.
    """
    from daecore.memory.records.validation import validate_record

    by_id = {record.id: record for record in records}
    for record in by_id.values():
        validate_record(record)
    database = store.database
    with _store_replacement_authority(), store._locked():
        conn = database._connection()
        old_ids = {str(row[0]) for row in conn.execute('SELECT id FROM records')}
        try:
            conn.execute('BEGIN IMMEDIATE')
            conn.execute("DELETE FROM durable_reference_index WHERE owner_kind = 'record' "
                         'AND owner_id NOT IN (SELECT record_id FROM record_holds)')
            conn.execute('DELETE FROM records WHERE id NOT IN (SELECT record_id FROM record_holds)')
            conn.execute("DELETE FROM durable_reference_index WHERE owner_kind = 'event'")
            conn.execute('DELETE FROM events')
            conn.execute('DELETE FROM projection_outbox')
            # Clearing an empty fixture must also invalidate earlier readers.
            conn.executemany(
                'INSERT INTO runtime_state(key, value) VALUES (?, ?) '
                'ON CONFLICT(key) DO UPDATE SET value = CAST(runtime_state.value AS INTEGER) + 1',
                [('record_revision', '1'), ('query_revision', '1')],
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        database.commit_correction([by_id[key] for key in sorted(by_id)], list(events))
        remaining = {str(row[0]) for row in conn.execute('SELECT id FROM records')}
        held = {str(row[0]) for row in conn.execute('SELECT record_id FROM record_holds')}
        for record_id in sorted((old_ids - remaining) | (held & remaining)):
            database.enqueue_projection(record_id, 'delete')
        database.commit_query_result_link_removal(sorted(old_ids - remaining))


def set_exact_record_state(store, updated: Iterable[MemoryRecord]) -> None:
    """Replace fixture records while preserving their existing pending work."""
    from daecore.memory.records.validation import validate_record

    records = list(updated)
    if len({record.id for record in records}) != len(records):
        raise ValueError('exact-state fixture contains duplicate record ids')
    for record in records:
        validate_record(record)
    with _store_replacement_authority(), store._locked():
        database = store.database
        conn = database._connection()
        pending = {
            record.id: conn.execute('SELECT * FROM projection_outbox WHERE record_id=?', (record.id,)).fetchone()
            for record in records
        }
        database.commit_correction(records, [], enqueue_projection=False)
        for record in records:
            row = pending[record.id]
            if row is None:
                database.enqueue_projection(record.id)
                continue
            columns = tuple(row.keys())
            try:
                conn.execute('BEGIN IMMEDIATE')
                conn.execute('DELETE FROM projection_outbox WHERE record_id=?', (record.id,))
                conn.execute('INSERT INTO projection_outbox (' + ','.join(columns) + ') VALUES ('
                             + ','.join('?' for _ in columns) + ')', tuple(row))
                conn.commit()
            except BaseException:
                conn.rollback()
                raise


def seed_installed_memory(content: str) -> str:
    """Write one memory into the configured home's store, as an accepted write would."""
    from daecore.config import load_config
    from daecore.memory.records.contracts import memory_id
    from daecore.memory.store import MemoryStore

    record_id = memory_id(content)
    store = MemoryStore(load_config())
    try:
        set_exact_record_state(store, [MemoryRecord(id=record_id, content=content)])
    finally:
        store.close()
    return record_id


def read_installed_memory(record_id: str) -> MemoryRecord | None:
    """Read one memory back from the configured home's store."""
    from daecore.config import load_config
    from daecore.memory.store import MemoryStore

    store = MemoryStore(load_config(), create=False)
    try:
        return store.get(record_id)
    finally:
        store.close()


def append_historical_events(store, events: Sequence[MemoryEvent]) -> None:
    """Add historical evidence while constructing an exact fixture."""
    with _store_replacement_authority(), store._locked():
        store.database.commit_correction([], list(events))


def raw_record_values(record: MemoryRecord) -> tuple:
    """Current-format columns for tests that intentionally bypass normal admission."""
    payload = record.to_dict()
    route = record.succession
    document = {key: value for key, value in payload.items()
                if key not in ('invalid_at', 'closed_by', 'superseded_by', 'succession')}
    values = {**payload, 'payload': json.dumps(document, sort_keys=True), 'state_revision': 1,
              'route_state': route.state if route else None,
              'route_incarnation_id': route.target_incarnation_id if route else None,
              'classifier_input_digest': input_digest(memory_input(payload['content']))}
    return tuple(values.get(column) for column in RECORD_COLUMNS)


RAW_EVENT_INSERT_SQL = (
    'INSERT INTO events (event_id, record_id, event_type, created_at, reason, schema_version, payload) '
    'VALUES (?,?,?,?,?,?,?) RETURNING rowid'
)


def raw_event_values(event: MemoryEvent) -> tuple:
    """Current-format event columns for malformed or incomplete-store fixtures."""
    payload = event.to_dict()
    return (*[payload.get(key) for key in ('event_id', 'record_id', 'event_type', 'created_at', 'reason', 'schema_version')],
            json.dumps(payload, sort_keys=True))


def assert_retirements_match_decisions(store):
    """Every retained record agrees with the decisions in this fixture's canonical store."""
    identities = {record.id for record in store.list_records(include_inactive=True)}
    assert not store.database.retirement_conflicts(identities)
