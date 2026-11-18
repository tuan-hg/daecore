"""Indexed query metadata derived from canonical records, events and correction decisions.

Canonical payloads and table layouts stay independent of these rebuildable
tables. The database publishes each projection in the same transaction as
the canonical write. Serving accepts only the current store layout.
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

from daecore.evidence_identity import EvidenceKind, sql_reference_check
from daecore.memory.canonical.citation_index import CITATION_INDEX_DDL, CITATION_INDEXES

RECORD_QUERY_COLUMNS = (
    'timeline_at', 'content_sha256', 'source_consent_key', 'source_id', 'source_path',
    'origin', 'invalid_at', 'superseded_by', 'pending_winner_for', 'closed_by',
    'incarnation_id', 'successor_incarnation_id', 'successor_unavailable', 'noted_at',
)


def succession_join_sql(predecessor: str, successor: str) -> str:
    """The same exact-instance relation for every indexed forward/reverse walk."""
    return (f'{predecessor}.superseded_by={successor}.id '
            f'AND {predecessor}.successor_incarnation_id={successor}.incarnation_id')

def padded_time_sql(column: str) -> str:
    """One stored time as a fixed-precision SQL expression.

    Stored times come from one formatter that omits the fraction at a whole
    second, while projected times run through ``sortable_time`` and always
    carry it. Comparing the two forms directly succeeds only when the instant
    happens to have a fractional part, so every SQL comparison between them
    pads first. Triggers cannot call the formatter, so this is the read-side
    half of that contract.
    """
    return (
        f"CASE WHEN length({column}) = 20 "
        f"THEN substr({column}, 1, 19) || '.000000Z' ELSE {column} END"
    )


def record_query_values(values: Mapping) -> tuple:
    """Derive indexed fields from the same values written to the canonical row."""
    from daecore.memory.records.contracts import ANNOTATIONS_KEY
    from daecore.memory.records.origin_rights import recorded_time
    from daecore.time_utils import sortable_time

    metadata = values.get('metadata')
    metadata = metadata if isinstance(metadata, Mapping) else {}
    consent = metadata.get('_daecore_source_consent_key')
    source_id = metadata.get('_daecore_source_id')
    path = metadata.get('_daecore_source_path')
    succession = values.get('succession') or {}
    # A note records no event, so its write time is the record's note activity.
    noted_at = max((sortable_time(note['at']) for note in metadata.get(ANNOTATIONS_KEY) or ()), default=None)
    return (
        sortable_time(recorded_time(values['origin'], values.get('created_at'), metadata)[0]),
        hashlib.sha256(values['content'].encode('utf-8')).hexdigest(),
        consent if isinstance(consent, str) else None,
        source_id if isinstance(source_id, str) else None,
        path if isinstance(path, str) else None,
        values['origin'], values.get('invalid_at'), values.get('superseded_by'),
        values.get('pending_winner_for'), values.get('closed_by'),
        values['incarnation_id'], succession.get('target_incarnation_id'),
        int(succession.get('state') == 'unavailable'), noted_at,
    )


RECORDS_FTS_DDL = """CREATE VIRTUAL TABLE IF NOT EXISTS records_fts USING fts5(
    content, content='records', content_rowid='rowid', tokenize='unicode61'
)"""

# The words of a memory's notes, one row per memory that has any, under the
# record's rowid. It only chooses candidates: a reader confirms the words in
# one note of the stored record, so a phrase spanning two notes never matches.
NOTES_FTS_DDL = """CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
    content, tokenize='unicode61'
)"""


def records_phrase_query(text: str) -> str:
    """The query matching one exact word sequence in a record body.

    A quoted string is a phrase in this index, and an embedded quote is
    escaped by doubling it. Everything between the words is a separator, so
    the phrase matches the sequence rather than the original characters.
    """
    return '"' + text.replace('"', '""') + '"'


def records_word_query(words: Sequence[str], *, every: bool) -> str:
    """The query matching records carrying every word, or any one of them."""
    joiner = ' AND ' if every else ' OR '
    return joiner.join('"' + word.replace('"', '""') + '"' for word in sorted(set(words)))


RECORD_QUERIES_DDL = f"""CREATE TABLE IF NOT EXISTS record_queries (
    rowid INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    timeline_at TEXT,
    content_sha256 TEXT NOT NULL CHECK (
        length(content_sha256)=64 AND content_sha256 NOT GLOB '*[^0-9a-f]*'
    ),
    source_consent_key TEXT,
    source_id TEXT,
    source_path TEXT,
    origin TEXT NOT NULL CHECK (origin IN ('authored', 'imported')),
    invalid_at TEXT,
    superseded_by TEXT,
    pending_winner_for TEXT,
    closed_by TEXT CHECK (closed_by IS NULL OR (
        {sql_reference_check('closed_by', EvidenceKind.CORRECTION)}
    )),
    incarnation_id TEXT NOT NULL,
    successor_incarnation_id TEXT,
    successor_unavailable INTEGER NOT NULL CHECK (successor_unavailable IN (0,1)),
    noted_at TEXT
)"""


EVENT_ACTIVITY_DDL = """CREATE TABLE IF NOT EXISTS event_activity (
    rowid INTEGER PRIMARY KEY,
    activity_at TEXT NOT NULL,
    activity_record_id TEXT,
    activity_kind TEXT NOT NULL,
    source_record_id TEXT NOT NULL
)"""

QUERY_TRIGGERS = (
    """CREATE TRIGGER IF NOT EXISTS records_fts_insert AFTER INSERT ON records
        BEGIN INSERT INTO records_fts(rowid, content) VALUES (NEW.rowid, NEW.content); END""",
    """CREATE TRIGGER IF NOT EXISTS records_fts_delete AFTER DELETE ON records
        BEGIN
            DELETE FROM record_queries WHERE rowid=OLD.rowid;
            DELETE FROM notes_fts WHERE rowid=OLD.rowid;
            DELETE FROM canonical_citations WHERE holder_id=OLD.id;
            INSERT INTO records_fts(records_fts, rowid, content)
                VALUES ('delete', OLD.rowid, OLD.content);
        END""",
    """CREATE TRIGGER IF NOT EXISTS records_fts_update AFTER UPDATE OF content ON records
        WHEN OLD.content IS NOT NEW.content
        BEGIN
            INSERT INTO records_fts(records_fts, rowid, content)
                VALUES ('delete', OLD.rowid, OLD.content);
            INSERT INTO records_fts(rowid, content) VALUES (NEW.rowid, NEW.content);
        END""",
    """CREATE TRIGGER IF NOT EXISTS records_query_state_update
        AFTER UPDATE OF origin, invalid_at, superseded_by, pending_winner_for, closed_by, incarnation_id,
            route_incarnation_id, route_state ON records
        WHEN OLD.origin IS NOT NEW.origin OR OLD.invalid_at IS NOT NEW.invalid_at
            OR OLD.superseded_by IS NOT NEW.superseded_by
            OR OLD.pending_winner_for IS NOT NEW.pending_winner_for
            OR OLD.closed_by IS NOT NEW.closed_by
            OR OLD.incarnation_id IS NOT NEW.incarnation_id
            OR OLD.route_incarnation_id IS NOT NEW.route_incarnation_id OR OLD.route_state IS NOT NEW.route_state
        BEGIN UPDATE record_queries SET origin=NEW.origin, invalid_at=NEW.invalid_at,
            superseded_by=NEW.superseded_by, pending_winner_for=NEW.pending_winner_for, closed_by=NEW.closed_by,
            incarnation_id=NEW.incarnation_id,
            successor_incarnation_id=NEW.route_incarnation_id,
            successor_unavailable=CASE WHEN NEW.route_state='unavailable' THEN 1 ELSE 0 END
            WHERE rowid=NEW.rowid; END""",
    """CREATE TRIGGER IF NOT EXISTS events_activity_delete AFTER DELETE ON events
        BEGIN
            DELETE FROM event_activity WHERE rowid=OLD.rowid;
        END""",
)


QUERY_DDL = (RECORD_QUERIES_DDL, EVENT_ACTIVITY_DDL, CITATION_INDEX_DDL, RECORDS_FTS_DDL, NOTES_FTS_DDL,
             *QUERY_TRIGGERS)
QUERY_INDEX_DDL = (
    *CITATION_INDEXES,
    'CREATE INDEX IF NOT EXISTS idx_records_timeline ON record_queries(timeline_at, id)',
    'CREATE INDEX IF NOT EXISTS idx_records_consent ON record_queries(origin, source_consent_key, id)',
    'CREATE INDEX IF NOT EXISTS idx_records_successor_instance ON record_queries(superseded_by, successor_incarnation_id, id)',
    'CREATE INDEX IF NOT EXISTS idx_events_activity ON event_activity(activity_at DESC, activity_record_id DESC, rowid DESC)',
    'CREATE INDEX IF NOT EXISTS idx_events_activity_record ON event_activity(activity_record_id, activity_at DESC, rowid DESC)',
    'CREATE INDEX IF NOT EXISTS idx_records_noted ON record_queries(noted_at DESC, id DESC) WHERE noted_at IS NOT NULL',
    # Match one imported file without walking its provider's entire population.
    'CREATE INDEX IF NOT EXISTS idx_records_source_file ON record_queries(source_consent_key, source_path, id)',
)

QUERY_TABLES = frozenset({
    'record_queries', 'event_activity', 'canonical_citations', 'records_fts', 'notes_fts',
    *(f'records_fts_{suffix}' for suffix in ('data', 'idx', 'docsize', 'config')),
    *(f'notes_fts_{suffix}' for suffix in ('data', 'idx', 'content', 'docsize', 'config')),
})

_RECORD_INSERT_SQL = (
    'INSERT INTO record_queries(rowid, id, ' + ', '.join(RECORD_QUERY_COLUMNS) + ') VALUES ('
    + ', '.join('?' for _ in range(2 + len(RECORD_QUERY_COLUMNS)))
    + ') ON CONFLICT(rowid) DO UPDATE SET '
    + ', '.join(f'{column}=excluded.{column}' for column in ('id', *RECORD_QUERY_COLUMNS))
    + ' WHERE ' + ' OR '.join(f'{column} IS NOT excluded.{column}' for column in ('id', *RECORD_QUERY_COLUMNS))
)


def write_record_query(conn, rowid: int, record_id: str, values: Mapping) -> None:
    conn.execute(_RECORD_INSERT_SQL, (rowid, record_id, *record_query_values(values)))
    write_record_notes(conn, rowid, values)


def notes_text(values: Mapping) -> str | None:
    """The words of a record's notes as the note word index holds them, or None when it has none."""
    from daecore.memory.records.contracts import ANNOTATIONS_KEY

    metadata = values.get('metadata')
    notes = (metadata if isinstance(metadata, Mapping) else {}).get(ANNOTATIONS_KEY) or ()
    # A held record's damaged notes, or a damaged list of them, have no words to search.
    if not isinstance(notes, (list, tuple)):
        return None
    words = [note['content'] for note in notes
             if isinstance(note, Mapping) and isinstance(note.get('content'), str) and _storable(note['content'])]
    return '\n'.join(words) if words else None


def _storable(text: str) -> bool:
    """Whether the index can store this text: a lone surrogate a damaged payload decodes to has no UTF-8 form."""
    try:
        text.encode('utf-8')
    except UnicodeEncodeError:
        return False
    return True


def write_record_notes(conn, rowid: int, values: Mapping) -> None:
    """Keep the record's row of the note word index equal to its notes; an unchanged row is left alone."""
    text = notes_text(values)
    held = conn.execute('SELECT content FROM notes_fts WHERE rowid=?', (rowid,)).fetchone()
    if (held[0] if held is not None else None) == text:
        return
    if held is not None:
        conn.execute('DELETE FROM notes_fts WHERE rowid=?', (rowid,))
    if text is not None:
        conn.execute('INSERT INTO notes_fts(rowid, content) VALUES (?, ?)', (rowid, text))


def write_event_activity(conn, rowid: int, values: Mapping) -> None:
    """Publish activity for this event. Retirement activity is published when its decision is saved."""
    from daecore.memory.records.contracts import ACTIVITY_EVENT_TYPES, MemoryEventType
    from daecore.time_utils import sortable_time

    kind = values['event_type']
    if kind == MemoryEventType.CANCELED_CORRECTION.value:
        conn.execute('DELETE FROM event_activity WHERE rowid=?', (rowid,))
    elif kind != MemoryEventType.SUPERSEDED.value and kind in ACTIVITY_EVENT_TYPES:
        subject = values['record_id']
        conn.execute('INSERT OR REPLACE INTO event_activity VALUES (?,?,?,?,?)',
                     (rowid, sortable_time(values['created_at']), subject, kind, subject))


def refresh_retirement_activity(conn, operation_keys) -> None:
    """Publish retained retirement entries with the subject and kind their operation establishes.

    Keep each entry's rowid and time for equal-clock paging. Forgetting a replacement clears the
    activity subject, while a target's own retirement remains available under its source record.
    """
    import json

    keys = tuple(operation_keys)
    if keys:
        conn.execute(f"""
            INSERT OR REPLACE INTO event_activity(rowid,activity_at,activity_record_id,activity_kind,source_record_id)
            SELECT entry.rowid,{padded_time_sql('entry.created_at')},winner.memory_id,
                   CASE op.kind WHEN 'merge' THEN 'merged' ELSE 'corrected' END,entry.record_id
              FROM json_each(?) requested
              CROSS JOIN correction_operations op ON op.operation_key=requested.value
              JOIN correction_participants target ON target.operation_key=op.operation_key AND target.role='target'
              JOIN events entry ON entry.event_id=target.entry_id AND +entry.event_type='superseded'
              LEFT JOIN correction_participants winner ON winner.operation_key=op.operation_key AND winner.role='winner'
        """, (json.dumps(keys),))
