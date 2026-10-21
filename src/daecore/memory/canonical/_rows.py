"""Canonical row encoding and derived metadata inside an owned transaction."""
from __future__ import annotations

import json
from typing import Any

from daecore.memory.canonical.citation_index import write_event_citations, write_record_citations
from daecore.memory.canonical.errors import (
    MemoryStoreIntegrityError,
)
from daecore.memory.canonical.query_projection import (
    write_event_activity,
    write_record_query,
)
from daecore.memory.canonical.reference_cleanup import (
    event_reference_rows,
    record_reference_rows,
)
from daecore.memory.canonical.store_schema import (
    RECORD_COLUMNS,
)
from daecore.memory.records.contracts import (
    ACTIVITY_EVENT_TYPES,
    MemoryEventType,
)
from daecore.memory.records.origin_rights import recorded_time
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
    references: set[tuple[str, str]],
) -> None:
    conn.execute(
        'DELETE FROM durable_reference_index '
        'WHERE owner_kind = ? AND owner_id = ?',
        (owner_kind, owner_id),
    )
    if references:
        conn.executemany(
            'INSERT INTO durable_reference_index('
            'owner_kind, owner_id, owner, target_id) VALUES (?, ?, ?, ?)',
            [
                (owner_kind, owner_id, owner, target_id)
                for owner, target_id in sorted(references)
            ],
        )


def insert_event(conn: Any, event: MemoryEvent) -> None:
    payload = event.to_dict()
    rowid = conn.execute(_EVENT_INSERT_SQL, event_row(event, payload=payload)).fetchone()[0]
    write_event_projections(conn, event, rowid, payload)


def write_event_projections(conn: Any, event: MemoryEvent, rowid: int, payload: dict) -> None:
    write_event_activity(conn, rowid, payload)
    write_event_citations(conn, payload)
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
        references=event_reference_rows(payload),
    )
    if event.event_type in (
        MemoryEventType.SUPERSEDED, MemoryEventType.HOLD_CREATED, MemoryEventType.HOLD_RELEASED,
    ):
        advance_links_revision(conn, (event.record_id,))


def insert_events(conn: Any, events: list[MemoryEvent]) -> None:
    for event in events:
        insert_event(conn, event)


def upsert_record(
    conn: Any, record: MemoryRecord, *, force_projection: bool = False,
) -> None:
    from daecore.memory.records.validation import validate_record

    validate_record(record)
    held = conn.execute(
        'SELECT 1 FROM record_holds WHERE record_id = ?', (record.id,)
    ).fetchone()
    if held is not None:
        raise ValueError(f'record {record.id!r} is held and cannot be mutated')
    payload = record.to_dict()
    previous = conn.execute('SELECT payload FROM records WHERE id=?', (record.id,)).fetchone()
    try:
        old_payload = json.loads(previous[0]) if previous is not None else None
        query_changed = query_state(old_payload) != query_state(payload)
        links_moved = links_state(old_payload) != links_state(payload)
    except (ValueError, TypeError, AttributeError):
        query_changed = links_moved = True
    if query_changed or links_moved:
        advance_links_revision(conn, (record.id,))
    write_record(conn, record, payload, project_citations=query_changed or links_moved)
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
        references=record_reference_rows(payload),
    )
    advance_record_revision(conn, query_changed=query_changed)
    # Callers may request a restamp, but cannot suppress an obligation for
    # changed text or eligibility. A revision counter alone cannot repair
    # an already stale projection when the next query begins.
    if query_changed or force_projection:
        from daecore.memory.records.coordinates import has_complete_facet_stamp
        from daecore.memory.records.schema import classification_eligible

        enqueue_projection(
            conn, record.id, 'upsert',
            replace_classify=not classification_eligible(record) or has_complete_facet_stamp(
                record.content_types, record.facet_posteriors,
                record.classifier_version, record.tau_version,
            ),
        )
    elif links_moved:
        # Citations and notes leave the text, its vector and every ranking
        # cache alone; only the record's links in the index follow them.
        enqueue_projection(conn, record.id, 'links')
    # Decide after replacing any canceled classification stage. A retired
    # unstamped record no longer has a worker that can repair its stamp.
    invalidate_classifier_anchor_for_incomplete_records(conn, (record,))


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
            'created_at', 'invalid_at',
            'superseded_by', 'pending_winner_for', 'correction_revision_identity',
        )),
        (payload.get('metadata') or {}).get('_daecore_source_consent_key'),
        (payload.get('metadata') or {}).get('_daecore_source_id'),
        recorded_time(payload['origin'], payload.get('created_at'), payload.get('metadata'))[0],
    )


def links_state(payload):
    """Fields the index's links of a record follow: its citations and its
    active notes, whose text and citations are links too."""
    if payload is None:
        return None
    from daecore.memory.records.contracts import ANNOTATIONS_KEY

    return payload.get('citations'), (payload.get('metadata') or {}).get(ANNOTATIONS_KEY)


def invalidate_classifier_anchor_for_incomplete_records(
    conn: Any,
    records,
) -> None:
    """Make a readable incomplete write an explicit recovery obligation.

    A record whose classification stage is still queued is pending, not
    unrepaired: the stage's completion decides the anchor once it knows
    whether a stamp was available.
    """
    from daecore.memory.records.coordinates import has_complete_facet_stamp

    for record in records:
        if has_complete_facet_stamp(
            record.content_types,
            record.facet_posteriors,
            record.classifier_version,
            record.tau_version,
        ):
            continue
        queued = conn.execute(
            "SELECT 1 FROM projection_outbox WHERE record_id = ? AND op = 'classify'",
            (record.id,),
        ).fetchone()
        if queued is None:
            conn.execute(
                "DELETE FROM daecore_meta WHERE key = 'classifier_version'"
            )
            return


def advance_record_revision(conn: Any, *, query_changed: bool = True) -> None:
    """Advance record and, when relevant, query revisions in one transaction."""
    keys = (_RECORD_REVISION_KEY, _QUERY_REVISION_KEY) if query_changed else (_RECORD_REVISION_KEY,)
    conn.executemany(
        'INSERT INTO runtime_state(key, value) VALUES (?, ?) '
        'ON CONFLICT(key) DO UPDATE SET value = CAST(runtime_state.value AS INTEGER) + 1',
        [(key, '1') for key in keys],
    )


def advance_links_revision(conn: Any, record_ids) -> None:
    """Advance only scopes containing changed records, in their transaction.

    The typed query projection retains scope for a quarantined payload;
    no decoding of that damaged payload is needed to hide or release it.
    """
    from daecore.storage.index.document_state import links_key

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
    from daecore.storage.index.document_state import LINKS_MEMORY, links_scope

    keys = [LINKS_MEMORY, *(links_scope(scope) for scope in set(scopes))]
    values = [str(row[0]) for row in conn.execute(
        f'SELECT value FROM {database}.runtime_state WHERE key IN (SELECT value FROM json_each(?))',
        (json.dumps(keys),),
    )]
    if any(not value.isascii() or not value.isdecimal() for value in values):
        raise MemoryStoreIntegrityError('the canonical links revision is invalid')
    return sum(map(int, values))


def enqueue_projection(
    conn: Any,
    record_id: str,
    op: str,
    *,
    incarnation_id: str | None = None,
    content_revision: str | None = None,
    replace_classify: bool = False,
) -> None:
    if op not in {'upsert', 'delete', 'classify', 'links'}:
        raise ValueError(f'unsupported projection operation: {op!r}')
    queued = None
    if op == 'links' or (op == 'upsert' and not replace_classify):
        row = conn.execute(
            'SELECT op FROM projection_outbox WHERE record_id = ?', (record_id,),
        ).fetchone()
        queued = str(row['op']) if row is not None else None
    if op == 'links':
        if queued in ('classify', 'delete'):
            # A stage ends in a publication that writes the links; a
            # removal takes them away.
            return
        if queued == 'upsert':
            # A worker may be publishing the record as it was; a fresh
            # publication, which writes the links too, follows it.
            op = 'upsert'
    # One obligation per record, by precedence. A pending classification
    # already ends in publication, so a plain upsert arriving behind it
    # changes nothing while the record still awaits its stamp; a write
    # that stamped or retired the record makes the stage moot and publishes
    # directly. A stage that spent its budget has already become an
    # upsert. Anything else replaces what is queued. Replace instead of
    # updating in place so every newer obligation gets a distinct
    # acknowledgement token: a worker that already read the old
    # sequence may finish later, but deleting that old sequence can
    # never consume the replacement written concurrently.
    if op == 'upsert' and not replace_classify and queued == 'classify':
        return
    conn.execute(
        'DELETE FROM projection_outbox WHERE record_id = ?',
        (record_id,),
    )
    conn.execute(
        'INSERT INTO projection_outbox('
        'record_id, op, incarnation_id, content_revision, enqueued_at, attempts, last_error'
        ') VALUES (?, ?, ?, ?, ?, 0, NULL)',
        (record_id, op, incarnation_id, content_revision, format_time(utc_now())),
    )


def append_stamp(conn: Any, entry: dict[str, Any]) -> None:
    conn.execute(
        'INSERT INTO stamp_ledger(ts, record_id, payload) VALUES (?, ?, ?)',
        (
            str(entry.get('ts') or format_time(utc_now())),
            str(entry.get('record_id') or ''),
            json.dumps(entry, sort_keys=True),
        ),
    )


_RECORD_INSERT_SQL = (
    "INSERT INTO records ("
    + ", ".join(RECORD_COLUMNS)
    + ") VALUES ("
    + ", ".join("?" for _ in RECORD_COLUMNS)
    + ") ON CONFLICT(id) DO UPDATE SET "
    + ", ".join(f"{column}=excluded.{column}" for column in RECORD_COLUMNS if column != 'id')
    + " RETURNING rowid"
)


_EVENT_INSERT_SQL = (
    'INSERT INTO events ('
    'event_id, record_id, event_type, created_at, reason, '
    'schema_version, payload'
    ') VALUES (?,?,?,?,?,?,?) RETURNING rowid'
)


_RECORD_REVISION_KEY = 'record_revision'


_QUERY_REVISION_KEY = 'query_revision'


_ACTIVITY_REVISION_KEY = 'activity_event_revision'


def write_record(conn, record, payload, *, project_citations=True):
    rowid = conn.execute(_RECORD_INSERT_SQL, record_row(record, payload=payload)).fetchone()[0]
    write_record_query(conn, rowid, record.id, payload)
    if project_citations:
        write_record_citations(conn, payload)


def record_row(
    record: MemoryRecord,
    *,
    payload: dict[str, Any] | None = None,
) -> tuple:
    """Build the explicit-column tuple for the records INSERT.

    The payload column stores the full to_dict() JSON; explicit columns
    are a subset used for SQL filtering. read_records() always rehydrates
    from payload so any future field added to MemoryRecord without a
    column update still survives round-trip.
    """
    d = record.to_dict() if payload is None else payload
    return (
        d['id'],
        d['incarnation_id'],
        d['content'],
        d['origin'],
        d.get('origin_subtype'),
        d['created_at'],
        d['updated_at'],
        d.get('superseded_by'),
        d['correction_revision_identity'],
        d.get('content_type'),
        json.dumps(d['content_types'], sort_keys=True),
        (
            float(d['facet_confidence'])
            if d.get('facet_confidence') is not None else None
        ),
        d.get('invalid_at'),
        d.get('pending_winner_for'),
        d.get('tier_mode'),
        d.get('dormant_at'),
        d.get('auto_long_until'),
        int(d['schema_version']),
        json.dumps(d, sort_keys=True),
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

