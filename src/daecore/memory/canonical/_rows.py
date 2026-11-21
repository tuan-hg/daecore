"""Canonical row encoding and derived metadata inside an owned transaction."""
from __future__ import annotations

import json
from typing import Any

from daecore.classifier.inputs import input_digest, memory_input
from daecore.memory.canonical.citation_index import write_record_citations
from daecore.memory.canonical.errors import (
    MemoryStoreIntegrityError,
)
from daecore.memory.canonical.query_projection import (
    write_event_activity,
    write_record_query,
)
from daecore.memory.canonical.reference_cleanup import (
    indexed_reference_rows,
)
from daecore.memory.canonical.store_schema import (
    RECORD_COLUMNS,
)
from daecore.memory.records.contracts import (
    ACTIVITY_EVENT_TYPES,
    ASSERTION_EVENT_TYPES,
    MemoryEventType,
    assertion_credit,
)
from daecore.memory.records.origin_rights import recorded_time
from daecore.memory.records.revisions import semantic_state
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
    format_time,
    utc_now,
)


def replace_reference_index(
    conn: Any,
    *,
    owner_kind: str,
    owner_id: str,
    references: set[tuple[str, str, str]],
) -> None:
    conn.execute(
        'DELETE FROM durable_reference_index '
        'WHERE owner_kind = ? AND owner_id = ?',
        (owner_kind, owner_id),
    )
    if references:
        conn.executemany(
            'INSERT INTO durable_reference_index('
            'owner_kind, owner_id, owner, target_id, target_incarnation_id) VALUES (?, ?, ?, ?, ?)',
            [
                (owner_kind, owner_id, owner, target_id, incarnation)
                for owner, target_id, incarnation in sorted(references)
            ],
        )


def insert_event(conn: Any, event: MemoryEvent) -> None:
    if event.event_type in ASSERTION_EVENT_TYPES:
        assertion_credit(event.metadata)
    payload = event.to_dict()
    rowid = conn.execute(_EVENT_INSERT_SQL, event_row(event, payload=payload)).fetchone()[0]
    write_event_projections(conn, event, rowid, payload)
    if event.event_type in ASSERTION_EVENT_TYPES and not event.is_duplicate_arrival:
        # An intentional assertion is new authored work even when the body
        # and metadata stay equal. Delivery/classifier events do not do this.
        from daecore.memory.canonical import _name_history
        from daecore.memory.canonical._revisions import advance_record

        advance_record(conn, event.record_id)
        _name_history.assertion_changed(conn)


def write_event_projections(conn: Any, event: MemoryEvent, rowid: int, payload: dict) -> None:
    write_event_activity(conn, rowid, payload)
    if event.event_type in ACTIVITY_EVENT_TYPES:
        advanced = conn.execute(
            'INSERT INTO runtime_state(key, value) VALUES (?, ?) '
            'ON CONFLICT(key) DO UPDATE SET value=CAST(runtime_state.value AS INTEGER)+1 '
            "WHERE value<>'' AND value NOT GLOB '*[^0-9]*' "
            'AND CAST(value AS INTEGER)<9223372036854775807',
            (_ACTIVITY_REVISION_KEY, '1'),
        )
        if advanced.rowcount != 1:
            raise MemoryStoreIntegrityError('the canonical activity revision cannot advance')
    replace_reference_index(
        conn,
        owner_kind='event',
        owner_id=event.event_id,
        references=indexed_reference_rows(payload, event=True),
    )
    if event.event_type in (
        MemoryEventType.SUPERSEDED, MemoryEventType.HOLD_CREATED, MemoryEventType.HOLD_RELEASED,
    ):
        advance_links_revision(conn, (event.record_id,))


def insert_events(conn: Any, events: list[MemoryEvent]) -> None:
    for event in events:
        insert_event(conn, event)


def upsert_record(
    conn: Any, record: MemoryRecord, *, force_projection: bool = False, lifecycle_only: bool = False,
) -> None:
    from daecore.memory.records.validation import validate_record

    validate_record(record)
    held = conn.execute(
        'SELECT 1 FROM record_holds WHERE record_id = ?', (record.id,)
    ).fetchone()
    if held is not None:
        raise ValueError(f'record {record.id!r} is held and cannot be mutated')
    payload = record.to_dict()
    from daecore.memory.canonical._revisions import next_revision

    previous = conn.execute('SELECT document, state_revision FROM records WHERE id=?', (record.id,)).fetchone()
    new_semantic_state = semantic_state(payload)
    old_payload = None
    try:
        old_payload = json.loads(previous[0]) if previous is not None else None
        query_changed = query_state(old_payload) != query_state(payload)
        withdrawn = withdraws_evidence(old_payload, payload)
        links_moved = links_state(old_payload) != links_state(payload)
        state_changed = old_payload is None or semantic_state(old_payload) != new_semantic_state
    except (ValueError, TypeError, AttributeError):
        query_changed = links_moved = state_changed = True
        withdrawn = previous is not None
    if lifecycle_only:
        from daecore.memory.records.lifecycle import LIFECYCLE_RECORD_FIELDS

        allowed = {*LIFECYCLE_RECORD_FIELDS, 'updated_at'}
        if (not record.is_owned or not record.is_current or not isinstance(old_payload, dict)
                or {k: v for k, v in old_payload.items() if k not in allowed}
                != {k: v for k, v in payload.items() if k not in allowed}):
            raise ValueError('return credit can only update the lifecycle of an existing current owned memory')
    state_revision = next_revision(previous[1] if previous is not None else None, changed=state_changed)
    if query_changed or links_moved:
        advance_links_revision(conn, (record.id,))
    write_record(conn, record, payload, state_revision=state_revision, project_citations=query_changed or links_moved)
    if query_changed or links_moved:
        # The old scope was advanced before replacement. A newly created
        # record, or one arriving from another scope, advances its new one.
        old_scope = (old_payload or {}).get('metadata') or {}
        new_scope = payload.get('metadata') or {}
        if old_payload is None or (
            old_payload.get('origin'), old_scope.get('_daecore_source_id')
        ) != (payload.get('origin'), new_scope.get('_daecore_source_id')):
            advance_links_revision(conn, (record.id,))
    replace_reference_index(
        conn,
        owner_kind='record',
        owner_id=record.id,
        references=indexed_reference_rows(payload),
    )
    advance_record_revision(conn, query_changed=query_changed, withdrawn=withdrawn)
    # Callers may request a fresh publication, but cannot suppress an
    # obligation for changed text or eligibility. A revision counter alone
    # cannot repair an already stale projection when the next query begins.
    if query_changed or force_projection:
        enqueue_projection(conn, record.id, 'upsert')
    elif links_moved:
        # Citations and notes leave the text, its vector and every ranking
        # cache alone; only the record's links in the index follow them.
        enqueue_projection(conn, record.id, 'links')


def query_state(payload):
    """Fields affecting current eligibility, exact text, identity or historical validity.

    Lifecycle usage/attention and presentation-only annotations are a valid
    part of an earlier read snapshot; they do not require reranking it.
    """
    if payload is None:
        return None
    return (
        tuple(payload.get(field) for field in (
            'id', 'incarnation_id', 'content', 'origin', 'origin_subtype',
            'created_at', 'invalid_at', 'closed_by',
            'superseded_by', 'succession', 'pending_winner_for', 'correction_revision_identity',
        )),
        (payload.get('metadata') or {}).get('_daecore_source_consent_key'),
        (payload.get('metadata') or {}).get('_daecore_source_id'),
        recorded_time(payload['origin'], payload.get('created_at'), payload.get('metadata'))[0],
    )


def links_state(payload):
    """Fields the index's links of a record follow: its citations and its
    notes, whose text holds links too."""
    if payload is None:
        return None
    from daecore.memory.records.contracts import ANNOTATIONS_KEY

    return payload.get('citations'), (payload.get('metadata') or {}).get(ANNOTATIONS_KEY)


def withdraws_evidence(before, after) -> bool:
    """Whether replacing a row removes evidence a current reader could use."""
    if before is None:
        return False
    from daecore.memory.records.schema import revision_is_current

    def current(payload):
        return revision_is_current(invalid_at=payload.get('invalid_at'),
                                   superseded_by=payload.get('superseded_by'),
                                   pending_winner_for=payload.get('pending_winner_for'))

    def source(payload):
        metadata = payload.get('metadata') or {}
        return payload.get('origin'), metadata.get('_daecore_source_consent_key'), metadata.get('_daecore_source_id')

    return source(before) != source(after) or current(before) and (
        not current(after) or before.get('content') != after.get('content')
    )


def advance_record_revision(conn: Any, *, query_changed: bool = True, withdrawn: bool = False) -> None:
    """Advance record and, when relevant, query revisions in one transaction."""
    keys = (_RECORD_REVISION_KEY, _QUERY_REVISION_KEY) if query_changed else (_RECORD_REVISION_KEY,)
    conn.executemany(
        'INSERT INTO runtime_state(key, value) VALUES (?, ?) '
        'ON CONFLICT(key) DO UPDATE SET value = CAST(runtime_state.value AS INTEGER) + 1',
        [(key, '1') for key in keys],
    )
    if withdrawn:
        advanced = conn.execute(
            'INSERT INTO runtime_state(key,value) VALUES (?,?) '
            'ON CONFLICT(key) DO UPDATE SET value=CAST(runtime_state.value AS INTEGER)+1 '
            "WHERE value<>'' AND value NOT GLOB '*[^0-9]*' "
            'AND CAST(value AS INTEGER)<9223372036854775807', (_WITHDRAWAL_REVISION_KEY, '1'),
        )
        if advanced.rowcount != 1:
            raise MemoryStoreIntegrityError('the canonical withdrawal revision cannot advance')


def advance_links_revision(conn: Any, record_ids) -> None:
    """Advance only scopes containing changed records, in their transaction.

    The typed query projection retains scope for a quarantined payload;
    no decoding of that damaged payload is needed to hide or release it.
    """
    from daecore.storage.index.link_revisions import links_key

    scopes = conn.execute(
        "SELECT DISTINCT CASE WHEN origin = 'imported' THEN source_id END "
        'FROM record_queries WHERE id IN (SELECT value FROM json_each(?)) '
        "AND (origin <> 'imported' OR source_id IS NOT NULL)",
        (json.dumps(list(record_ids)),),
    ).fetchall()
    for (scope,) in scopes:
        advanced = conn.execute(
            'INSERT INTO runtime_state(key, value) VALUES (?, ?) '
            'ON CONFLICT(key) DO UPDATE SET value=CAST(runtime_state.value AS INTEGER)+1 '
            "WHERE value<>'' AND value NOT GLOB '*[^0-9]*' "
            'AND CAST(value AS INTEGER)<9223372036854775807',
            (links_key(scope), '1'),
        )
        if advanced.rowcount != 1:
            raise MemoryStoreIntegrityError('the canonical links revision cannot advance')


def links_revision(conn: Any, scopes, *, database: str = 'main') -> int:
    from daecore.storage.index.link_revisions import LINKS_MEMORY, links_scope

    keys = [LINKS_MEMORY, *(links_scope(scope) for scope in set(scopes))]
    values = [str(row[0]) for row in conn.execute(
        f'SELECT value FROM {database}.runtime_state WHERE key IN (SELECT value FROM json_each(?))',
        (json.dumps(keys),),
    )]
    if any(not value.isascii() or not value.isdecimal() for value in values):
        raise MemoryStoreIntegrityError('the canonical links revision is invalid')
    return sum(map(int, values))


def enqueue_projection(conn: Any, record_id: str, op: str) -> None:
    if op not in {'upsert', 'delete', 'links'}:
        raise ValueError(f'unsupported projection operation: {op!r}')
    if op == 'links':
        row = conn.execute(
            'SELECT op FROM projection_outbox WHERE record_id = ?', (record_id,),
        ).fetchone()
        queued = str(row['op']) if row is not None else None
        if queued == 'delete':
            # A removal takes the links away.
            return
        if queued == 'upsert':
            # A worker may be publishing the record as it was; a fresh
            # publication, which writes the links too, follows it.
            op = 'upsert'
    # One obligation per record: a newer one replaces what is queued.
    # Replace instead of updating in place so every newer obligation gets a
    # distinct acknowledgement token: a worker that already read the old
    # sequence may finish later, but deleting that old sequence can never
    # consume the replacement written concurrently.
    conn.execute(
        'DELETE FROM projection_outbox WHERE record_id = ?',
        (record_id,),
    )
    insert_projection(conn, record_id, op)
    if op == 'upsert':
        from daecore.memory.canonical import _imported_files

        # Only a file's publication puts its memories in its document, so a
        # memory back in search after it left, such as a released hold, rejoins.
        _imported_files.owe_member_publication(conn, record_id)


def insert_projection(conn, record_id, op) -> int:
    from daecore.memory.canonical.errors import ProjectionAlreadyPending

    row = conn.execute(
        'INSERT INTO projection_outbox(record_id, op, enqueued_at, attempts, last_error) '
        'VALUES (?, ?, ?, 0, NULL) ON CONFLICT(record_id) DO NOTHING RETURNING seq',
        (record_id, op, format_time(utc_now())),
    ).fetchone()
    if row is None:
        raise ProjectionAlreadyPending(f'a search update for an earlier instance of {record_id} is still pending')
    return row[0]


_RECORD_INSERT_SQL = (
    "INSERT INTO records ("
    + ", ".join(RECORD_COLUMNS)
    + ") VALUES ("
    + ", ".join("?" for _ in RECORD_COLUMNS)
    + ")"
)

_RECORD_UPSERT_SQL = (
    _RECORD_INSERT_SQL + " ON CONFLICT(id) DO UPDATE SET "
    + ", ".join(f"{column}=excluded.{column}" for column in RECORD_COLUMNS if column not in ('id', 'closing_operation_key'))
)


_EVENT_INSERT_SQL = (
    'INSERT INTO events ('
    'event_id, record_id, event_type, created_at, reason, '
    'schema_version, payload'
    ') VALUES (?,?,?,?,?,?,?) RETURNING rowid'
)


_RECORD_REVISION_KEY = 'record_revision'


_QUERY_REVISION_KEY = 'query_revision'

_WITHDRAWAL_REVISION_KEY = 'withdrawal_revision'


_ACTIVITY_REVISION_KEY = 'activity_event_revision'


def write_record(conn, record, payload, *, state_revision: int, project_citations=True, insert_only=False):
    from daecore.memory.canonical._name_history import replace_body

    replace_body(conn, record)
    sql = _RECORD_INSERT_SQL if insert_only else _RECORD_UPSERT_SQL
    rowid = conn.execute(sql + ' RETURNING rowid', record_row(record, payload=payload, state_revision=state_revision)).fetchone()[0]
    write_record_query(conn, rowid, record.id, payload)
    if project_citations:
        write_record_citations(conn, payload)


def write_held_payload(conn, record_id: str, raw_payload: str, columns: tuple) -> None:
    """Persist a held record's rewritten payload and its retirement columns, in ``HELD_COLUMNS`` order.

    A held payload does not decode as a record, so it cannot take ``write_record``'s path.
    """
    conn.execute(
        'UPDATE records SET payload=?, superseded_by=?, pending_winner_for=?, invalid_at=?,'
        ' route_state=?, route_incarnation_id=? WHERE id=?',
        (raw_payload, *columns, record_id),
    )


def stored_payload(document: dict) -> dict:
    """The part of a memory document stored as JSON. Retirement lives in the record columns."""
    from daecore.memory.records.retirement import RETIREMENT_FIELDS

    return {key: value for key, value in document.items() if key not in RETIREMENT_FIELDS}


def record_row(
    record: MemoryRecord,
    *,
    state_revision: int,
    payload: dict[str, Any] | None = None,
) -> tuple:
    """Split one logical memory document into its persisted columns and JSON payload."""
    d = record.to_dict() if payload is None else payload
    return (
        d['id'],
        d['incarnation_id'],
        state_revision,
        d['content'],
        d['origin'],
        d.get('origin_subtype'),
        d['created_at'],
        d['updated_at'],
        d.get('superseded_by'),
        d['correction_revision_identity'],
        input_digest(memory_input(d['content'])),
        d.get('invalid_at'),
        d['closed_by'],
        None,  # Assigned from the completed operation history inside the same transaction.
        record.succession.state if record.succession else None,
        record.succession.target_incarnation_id if record.succession else None,
        d.get('pending_winner_for'),
        d.get('tier_mode'),
        d.get('dormant_at'),
        d.get('auto_long_until'),
        int(d['schema_version']),
        json.dumps(stored_payload(d), sort_keys=True),
    )


def event_row(
    event: MemoryEvent,
    *,
    payload: dict[str, Any] | None = None,
) -> tuple:
    d = event.to_dict() if payload is None else payload
    return (
        d['event_id'],
        d['record_id'],
        d['event_type'],
        d['created_at'],
        d.get('reason'),
        int(d['schema_version']),
        json.dumps(d, sort_keys=True),
    )

