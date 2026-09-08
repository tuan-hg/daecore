"""Indexed query metadata derived from canonical records and events.

Canonical payloads and table layouts stay independent of these rebuildable
tables. The backend publishes each projection in its canonical transaction;
the updater builds them for a supported predecessor before reopening service.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

# The predecessor runtime remains a supported rollback target. This conversion
# and its read-only inspection boundary retire with that rollback contract.
PREDECESSOR_SCHEMA = 11
PROGRESS_KEY = 'query_projection_conversion'

RECORD_QUERY_COLUMNS = (
    'timeline_at', 'content_sha256', 'source_consent_key', 'source_path',
    'origin', 'invalid_at', 'superseded_by', 'superseded_at',
)
def record_query_values(values: Mapping) -> tuple:
    """Derive indexed fields from the same values written to the canonical row."""
    from daecore.time_utils import sortable_time

    metadata = values.get('metadata')
    metadata = metadata if isinstance(metadata, Mapping) else {}
    consent = metadata.get('_daecore_source_consent_key')
    path = metadata.get('_daecore_source_path')
    return (
        sortable_time(values.get('valid_at') or values.get('observed_at') or values.get('created_at')),
        hashlib.sha256(values['content'].encode('utf-8')).hexdigest(),
        consent if isinstance(consent, str) else None,
        path if isinstance(path, str) else None,
        values['origin'], values.get('invalid_at'), values.get('superseded_by'),
        sortable_time(values.get('superseded_at')),
    )


def event_query_values(values: Mapping) -> tuple:
    from daecore.memory.schema import ACTIVITY_EVENT_TYPES
    from daecore.time_utils import sortable_time

    if values['event_type'] not in {event.value for event in ACTIVITY_EVENT_TYPES}:
        return None, None, None, values['record_id']
    metadata = values.get('metadata')
    metadata = metadata if isinstance(metadata, Mapping) else {}
    subject, kind = values['record_id'], values['event_type']
    if kind == 'superseded':
        subject = metadata.get('winner_id')
        subject = subject if isinstance(subject, str) else None
        kind = 'merged' if metadata.get('merge') == 1 else 'corrected'
    return sortable_time(values['created_at']), subject, kind, values['record_id']


RECORDS_FTS_DDL = """CREATE VIRTUAL TABLE IF NOT EXISTS records_fts USING fts5(
    content, content='records', content_rowid='rowid', tokenize='unicode61'
)"""


RECORD_QUERIES_DDL = """CREATE TABLE IF NOT EXISTS record_queries (
    rowid INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    timeline_at TEXT,
    content_sha256 TEXT NOT NULL CHECK (
        length(content_sha256)=64 AND content_sha256 NOT GLOB '*[^0-9a-f]*'
    ),
    source_consent_key TEXT,
    source_path TEXT,
    origin TEXT NOT NULL CHECK (origin IN ('authored', 'imported', 'derived')),
    invalid_at TEXT,
    superseded_by TEXT,
    superseded_at TEXT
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
        AFTER UPDATE OF origin, invalid_at, superseded_by, superseded_at ON records
        WHEN OLD.origin IS NOT NEW.origin OR OLD.invalid_at IS NOT NEW.invalid_at
            OR OLD.superseded_by IS NOT NEW.superseded_by OR OLD.superseded_at IS NOT NEW.superseded_at
        BEGIN UPDATE record_queries SET origin=NEW.origin, invalid_at=NEW.invalid_at,
            superseded_by=NEW.superseded_by,
            superseded_at=CASE WHEN NEW.superseded_at IS NULL THEN NULL ELSE superseded_at END
            WHERE rowid=NEW.rowid; END""",
    """CREATE TRIGGER IF NOT EXISTS events_activity_delete AFTER DELETE ON events
        BEGIN DELETE FROM event_activity WHERE rowid=OLD.rowid; END""",
)


QUERY_DDL = (RECORD_QUERIES_DDL, EVENT_ACTIVITY_DDL, RECORDS_FTS_DDL, *QUERY_TRIGGERS)
QUERY_INDEX_DDL = (
    'CREATE INDEX IF NOT EXISTS idx_records_timeline ON record_queries(timeline_at, id)',
    'CREATE INDEX IF NOT EXISTS idx_records_consent ON record_queries(origin, source_consent_key, id)',
    'CREATE INDEX IF NOT EXISTS idx_events_activity ON event_activity(activity_at DESC, activity_record_id DESC, rowid DESC)',
    'CREATE INDEX IF NOT EXISTS idx_events_activity_record ON event_activity(activity_record_id, activity_at DESC, rowid DESC)',
)

QUERY_TABLES = frozenset({
    'record_queries', 'event_activity', 'records_fts',
    *(f'records_fts_{suffix}' for suffix in ('data', 'idx', 'docsize', 'config')),
})
QUERY_INDEXES = frozenset(statement.split(' ON ', 1)[0].rsplit(' ', 1)[-1] for statement in QUERY_INDEX_DDL)

_RECORD_INSERT_SQL = (
    'INSERT INTO record_queries(rowid, id, ' + ', '.join(RECORD_QUERY_COLUMNS) + ') VALUES ('
    + ', '.join('?' for _ in range(2 + len(RECORD_QUERY_COLUMNS)))
    + ') ON CONFLICT(rowid) DO UPDATE SET '
    + ', '.join(f'{column}=excluded.{column}' for column in ('id', *RECORD_QUERY_COLUMNS))
    + ' WHERE ' + ' OR '.join(f'{column} IS NOT excluded.{column}' for column in ('id', *RECORD_QUERY_COLUMNS))
)


def write_record_query(conn, rowid: int, record_id: str, values: Mapping) -> None:
    conn.execute(_RECORD_INSERT_SQL, (rowid, record_id, *record_query_values(values)))


def write_event_activity(conn, rowid: int, values: Mapping) -> None:
    activity = event_query_values(values)
    if activity[0] is not None:
        conn.execute('INSERT INTO event_activity VALUES (?,?,?,?,?)', (rowid, *activity))


def _progress(conn, value: dict) -> None:
    conn.execute(
        'INSERT INTO daecore_meta(key, value) VALUES (?,?) '
        'ON CONFLICT(key) DO UPDATE SET value=excluded.value',
        (PROGRESS_KEY, json.dumps(value, sort_keys=True)),
    )


def _payload_metadata(payload) -> Mapping:
    # A held or malformed payload is still canonical evidence. Conversion
    # preserves its bytes; it cannot confer imported-source consent on it.
    try:
        value = json.loads(payload)
    except (ValueError, TypeError):
        return {}
    return value.get('metadata', {}) if isinstance(value, Mapping) else {}


def upgrade_queries(conn, *, batch_size: int = 256, after_batch=None) -> None:
    """Build query tables in durable batches under the caller's update fence.

    Records/events keep their exact table definitions, rowids and payloads.
    Ordinary store open never calls this function or serves partial results.
    """
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.storage.encrypted_schema import (
        ENCRYPTED_SCHEMA_VERSION, validate_checkpoint_schema, validate_encrypted_schema,
    )

    require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
    if type(batch_size) is not int or batch_size < 1 or batch_size > 1024:
        raise ValueError('query conversion batch size must be between 1 and 1024')
    if conn.in_transaction:
        raise RuntimeError('query conversion must own its batch transactions')
    version = conn.execute("SELECT value FROM daecore_meta WHERE key='encrypted_schema_version'").fetchone()
    if version is not None and str(version[0]) == str(ENCRYPTED_SCHEMA_VERSION):
        validate_encrypted_schema(conn)
        return
    validate_checkpoint_schema(conn)
    if version is None or str(version[0]) != str(PREDECESSOR_SCHEMA):
        raise RuntimeError('query conversion requires the supported predecessor store')
    row = conn.execute('SELECT value FROM daecore_meta WHERE key=?', (PROGRESS_KEY,)).fetchone()
    if row is None:
        state = {'version': 1, 'phase': 'records', 'after': None}
        with conn:
            # A connection context commits existing transactions; it does not
            # start one for DDL. Publish the layout and progress atomically.
            conn.execute('BEGIN IMMEDIATE')
            for statement in (*QUERY_DDL, *QUERY_INDEX_DDL):
                conn.execute(statement)
            _progress(conn, state)
    else:
        state = json.loads(row[0])
        if (not isinstance(state, dict) or set(state) != {'version', 'phase', 'after'}
                or type(state['version']) is not int or state['version'] != 1
                or state['phase'] not in ('records', 'events', 'ready')
                or (state['after'] is not None and type(state['after']) is not int)):
            raise RuntimeError('query conversion progress is invalid')
    while state['phase'] != 'ready':
        table = 'records' if state['phase'] == 'records' else 'events'
        where = '' if state['after'] is None else 'WHERE rowid>? '
        parameters = () if state['after'] is None else (state['after'],)
        rows = conn.execute(
            f'SELECT rowid AS canonical_rowid, * FROM {table} '
            + where + 'ORDER BY rowid LIMIT ?', (*parameters, batch_size),
        ).fetchall()
        with conn:
            if not rows:
                state = {'version': 1, 'phase': 'events' if table == 'records' else 'ready', 'after': None}
            else:
                for row in rows:
                    values = dict(row)
                    values['metadata'] = _payload_metadata(values['payload'])
                    rowid = int(values['canonical_rowid'])
                    if table == 'records':
                        write_record_query(conn, rowid, values['id'], values)
                        conn.execute('INSERT INTO records_fts(rowid, content) VALUES (?,?)',
                                     (rowid, values['content']))
                    else:
                        write_event_activity(conn, rowid, values)
                state = {'version': 1, 'phase': table, 'after': int(rows[-1]['canonical_rowid'])}
            _progress(conn, state)
        if after_batch is not None:
            after_batch(dict(state))
    with conn:
        count = conn.execute('SELECT count(*) FROM records').fetchone()[0]
        if conn.execute('SELECT count(*) FROM record_queries').fetchone()[0] != count:
            raise RuntimeError('query conversion did not cover every canonical record')
        conn.execute("INSERT INTO records_fts(records_fts, rank) VALUES ('integrity-check', 1)")
        conn.execute("UPDATE daecore_meta SET value=? WHERE key='encrypted_schema_version'",
                     (str(ENCRYPTED_SCHEMA_VERSION),))
        conn.execute('DELETE FROM daecore_meta WHERE key=?', (PROGRESS_KEY,))
        validate_encrypted_schema(conn)


def restore_predecessor_queries(conn) -> None:
    """Remove only derived query state, preserving post-update canonical writes."""
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.sqlite_identity import sql_contract_tokens
    from daecore.storage.encrypted_schema import validate_checkpoint_schema

    require_operation_authority(Authority.CANONICAL_STORE, Effect.MUTATE)
    if conn.in_transaction:
        raise RuntimeError('query rollback must own its transaction')
    validate_checkpoint_schema(conn)
    with conn:
        conn.execute('BEGIN IMMEDIATE')
        for statement in QUERY_TRIGGERS:
            name = sql_contract_tokens(statement.replace('IF NOT EXISTS ', '', 1))[2]
            conn.execute(f'DROP TRIGGER IF EXISTS {name}')
        for table in ('records_fts', 'record_queries', 'event_activity'):
            conn.execute(f'DROP TABLE IF EXISTS {table}')
        conn.execute('DELETE FROM daecore_meta WHERE key=?', (PROGRESS_KEY,))
        conn.execute("UPDATE daecore_meta SET value=? WHERE key='encrypted_schema_version'", (str(PREDECESSOR_SCHEMA),))
        validate_checkpoint_schema(conn)
