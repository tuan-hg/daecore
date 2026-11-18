"""Coherent canonical transfer members and empty-store publication."""
from __future__ import annotations

import json
from typing import Any

from daecore.memory.canonical import (
    _rows,
)
from daecore.memory.canonical.correction_rows import bind_closing_operations
from daecore.memory.canonical.correction_schema import CORRECTION_TABLES
from daecore.memory.canonical.correction_transfer import admit_correction, correction_members
from daecore.memory.canonical.erasure_ledger import ERASURE_GENERATION_FLOOR_META_KEY
from daecore.memory.canonical.errors import (
    MemoryStoreIntegrityError,
)
from daecore.memory.canonical.query_projection import (
    padded_time_sql,
    refresh_retirement_activity,
)
from daecore.memory.canonical.reference_cleanup import (
    indexed_reference_rows,
)
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
)

# Labels are derived from text and travel with neither side's records, so the
# label tables are not part of a transfer's population.
EMPTY_TABLES = (
    *CORRECTION_TABLES,
    'records', 'events', 'record_holds',
    'projection_outbox', 'durable_reference_index', 'canonical_citations',
    'stamp_ledger', 'mirror_reconcile_state',
    'name_targets', 'name_observations', 'name_file_matches', 'name_coverage',
)


def population_is_empty(conn):
    'Check every canonical family this transfer would publish.'
    tables_empty = all(
        int(conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]) == 0
        for table in EMPTY_TABLES
    )
    if not tables_empty:
        return False
    memory_links = int(conn.execute(
        "SELECT COUNT(*) FROM query_result_links WHERE "
        "substr(memory_id, 1, 4) IN ('mem_', 'imp_')"
    ).fetchone()[0])
    return memory_links == 0


def members(conn, *, retained_event=None):
    'Yield validated transfer members from the enclosing read snapshot.'
    held_count = int(
        conn.execute('SELECT COUNT(*) FROM record_holds').fetchone()[0]
    )
    if held_count:
        raise MemoryStoreIntegrityError(
            f'complete memory read refused: {held_count} held record(s); '
            'run `daecore doctor -v`'
        )
    counts = {
        table: int(conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0])
        for table in ('records', 'events', 'correction_operations')
    }
    yield ('meta', {
        'record_count': counts['records'],
        'event_count': counts['events'],
        'correction_count': counts['correction_operations'],
    })
    for row in conn.execute(
        'SELECT id, document AS payload FROM records ORDER BY '
        f'{padded_time_sql("created_at")}, id'
    ):
        payload = _decode_transfer_member('record', row['id'], row['payload'], dict)
        if payload.get('id') != row['id']:
            raise MemoryStoreIntegrityError(
                f'record {row["id"]!r} payload names another identity'
            )
        yield ('record', _decode_transfer_member('record', row['id'], payload, MemoryRecord.from_dict))
    retained = []
    for row in conn.execute(
        'SELECT rowid, event_id, record_id, event_type, payload '
        'FROM events ORDER BY rowid ASC'
    ):
        event = _decode_transfer_member(
            'event', row['rowid'], row['payload'], MemoryEvent.from_dict,
        )
        if (
            event.event_id != row['event_id']
            or event.record_id != row['record_id']
            or event.event_type.value != row['event_type']
        ):
            raise MemoryStoreIntegrityError(
                f'event {row["event_id"]!r} payload disagrees with its indexed identity'
            )
        if counts['correction_operations'] and (retained_event is None or retained_event(event)):
            retained.append((row['rowid'], event.event_id))
        yield ('event', event)
    if counts['correction_operations']:
        for member in correction_members(conn, retained):
            yield ('correction', member)


def publish(conn, members, *, erasure_generation):
    'Validate emptiness and publish all received families without owning the transaction.'
    from daecore.memory.canonical._revisions import next_revision, rotate_publication_epoch
    from daecore.memory.records.validation import validate_record

    for table in EMPTY_TABLES:
        populated = int(
            conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
        )
        if populated:
            raise MemoryStoreIntegrityError(
                f'destination store is not empty: {table} holds {populated} row(s)'
            )
    memory_links = int(conn.execute(
        "SELECT COUNT(*) FROM query_result_links WHERE "
        "substr(memory_id, 1, 4) IN ('mem_', 'imp_')"
    ).fetchone()[0])
    if memory_links:
        raise MemoryStoreIntegrityError(
            'destination store is not empty: query_result_links holds '
            f'{memory_links} memory-valued row(s)'
        )
    counts = {'records': 0, 'events': 0, 'corrections': 0}
    for kind, item in members:
        if kind == 'record':
            validate_record(item)
            payload = item.to_dict()
            # Edit revisions are local to this publication, not transferred body state.
            _rows.write_record(conn, item, payload, state_revision=next_revision(None, changed=True))
            _rows.advance_links_revision(conn, (item.id,))
            _rows.replace_reference_index(
                conn,
                owner_kind='record',
                owner_id=item.id,
                references=indexed_reference_rows(payload),
            )
            _rows.enqueue_projection(
                conn, item.id, 'upsert' if item.is_current else 'delete',
            )
            counts['records'] += 1
        elif kind == 'event':
            _rows.insert_event(conn, item)
            counts['events'] += 1
        elif kind == 'correction':
            key = admit_correction(conn, item)
            refresh_retirement_activity(conn, (key,))
            counts['corrections'] += 1
        else:
            raise ValueError(f'unknown transfer member kind {kind!r}')
    bind_closing_operations(conn, None)
    _rows.advance_record_revision(conn)
    rotate_publication_epoch(conn)
    conn.execute(
        'INSERT INTO daecore_meta(key, value) VALUES (?, ?) '
        'ON CONFLICT(key) DO UPDATE SET value = excluded.value '
        'WHERE CAST(excluded.value AS INTEGER) > '
        'CAST(daecore_meta.value AS INTEGER)',
        (ERASURE_GENERATION_FLOOR_META_KEY, str(max(0, int(erasure_generation)))),
    )
    return counts


def _decode_transfer_member(kind: str, identity: Any, payload: Any, factory: Any) -> Any:
    """Decode one stored row for transfer, naming a malformed row as integrity damage.

    ``payload`` is the stored JSON text or an already-decoded object;
    ``factory`` is ``dict`` for the JSON step alone or a ``from_dict`` for the
    typed step. Transfer opens the source read-only, so a row that cannot be
    decoded is reported for repair rather than quarantined in place.
    """
    try:
        decoded = json.loads(payload) if isinstance(payload, str) else payload
        if not isinstance(decoded, dict):
            raise TypeError('payload is not an object')
        return decoded if factory is dict else factory(decoded)
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise MemoryStoreIntegrityError(
            f'{kind} {identity!r} payload is malformed; '
            'run `daecore doctor -v`'
        ) from exc

