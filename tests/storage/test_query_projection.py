"""Native chronology conversion preserves canonical evidence and crash progress."""
from __future__ import annotations

import os
import json
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.sqlcipher_backend import SqlcipherBackend
from daecore.storage.encrypted import open_encrypted_db
from daecore.storage.encrypted_schema import (
    EncryptedSchemaMismatchError, validate_checkpoint_schema, validate_encrypted_schema,
)
from daecore.storage.query_projection import (
    PROGRESS_KEY, QUERY_TABLES, restore_predecessor_queries, upgrade_queries,
)
from tests._helpers.records import commit_test_records, make_record
from tests._helpers.predecessor_store import SCHEMA_11_CATALOG, catalog_digest, make_schema_11

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
KEY = b'q' * 32


def _canonical_rows(conn):
    result = {}
    for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
        if name in QUERY_TABLES:
            continue
        values = [tuple(row) for row in conn.execute(f'SELECT * FROM "{name}"')]
        if name == 'daecore_meta':
            values = [(key, '11' if key == 'encrypted_schema_version' else value)
                      for key, value in values if key != PROGRESS_KEY]
        result[name] = values
    return result


@pytest.fixture
def predecessor(tmp_path):
    backend = SqlcipherBackend(tmp_path / 'memory', KEY)
    records = [make_record(f'anchor résumé {index}', valid_at=datetime(2026, 9, 1, tzinfo=UTC)
                           + timedelta(microseconds=index)) for index in range(7)]
    commit_test_records(backend, records)
    conn = backend._connection()
    make_schema_11(conn)
    path = backend.store_path
    backend.close()
    reader = open_encrypted_db(path, KEY)
    yield reader, path, records
    reader.close()


def test_conversion_preserves_rows_and_indexes_microsecond_chronology(predecessor):
    conn, _, records = predecessor
    before = _canonical_rows(conn)
    validate_checkpoint_schema(conn)
    with pytest.raises(EncryptedSchemaMismatchError):
        validate_encrypted_schema(conn)

    upgrade_queries(conn, batch_size=2)

    assert _canonical_rows(conn) == before
    validate_encrypted_schema(conn)
    assert [row[0] for row in conn.execute('SELECT id FROM record_queries ORDER BY timeline_at, id')] == [r.id for r in records]
    assert conn.execute("SELECT count(*) FROM records_fts WHERE records_fts MATCH 'resume'").fetchone()[0] == len(records)
    assert conn.execute('SELECT count(*) FROM event_activity').fetchone()[0] == len(records)
    assert conn.execute('SELECT value FROM daecore_meta WHERE key=?', (PROGRESS_KEY,)).fetchone() is None
    after = _canonical_rows(conn)
    upgrade_queries(conn)
    assert _canonical_rows(conn) == after


@pytest.mark.parametrize('stop_phase', ['records', 'events', 'ready'])
def test_interruption_resumes_after_the_committed_batch(predecessor, stop_phase):
    conn, path, _ = predecessor
    before = _canonical_rows(conn)

    def fail(state):
        if state['phase'] == stop_phase:
            raise RuntimeError('interrupted after commit')

    with pytest.raises(RuntimeError, match='interrupted'):
        upgrade_queries(conn, batch_size=2, after_batch=fail)
    assert _canonical_rows(conn) == before
    validate_checkpoint_schema(conn)
    with pytest.raises(EncryptedSchemaMismatchError):
        validate_encrypted_schema(conn)
    with open_encrypted_db(path, KEY) as resumed:
        upgrade_queries(resumed, batch_size=2)
        validate_encrypted_schema(resumed)
        assert _canonical_rows(resumed) == before
        assert resumed.execute('SELECT count(*) FROM records_fts_docsize').fetchone()[0] == 7
    resumed.close()


def test_rollback_keeps_new_writes_and_erasure(predecessor):
    from daecore.memory.schema import MemoryEvent, MemoryEventType

    conn, path, records = predecessor
    upgrade_queries(conn)
    backend = SqlcipherBackend(path.parent, KEY)
    new = make_record('anchor created after the update')
    commit_test_records(backend, [new])
    previous = records[1]
    previous.superseded_at = previous.invalid_at = datetime(2026, 9, 2, tzinfo=UTC)
    previous.superseded_by = new.id
    backend.commit_correction([previous], [MemoryEvent(
        record_id=previous.id, event_type=MemoryEventType.SUPERSEDED,
        created_at=previous.superseded_at, metadata={'winner_id': new.id},
    )])
    counts = backend.commit_erasure({records[0].id: records[0].incarnation_id})
    assert counts.records_deleted == 1
    assert backend._connection().execute('SELECT 1 FROM record_queries WHERE id=?', (records[0].id,)).fetchone() is None
    after_writes = _canonical_rows(backend._connection())
    backend.close()

    restore_predecessor_queries(conn)

    assert catalog_digest(conn) == SCHEMA_11_CATALOG
    assert _canonical_rows(conn) == after_writes
    assert conn.execute('SELECT content FROM records WHERE id=?', (new.id,)).fetchone()[0] == new.content
    assert conn.execute('SELECT 1 FROM records WHERE id=?', (records[0].id,)).fetchone() is None
    assert conn.execute('SELECT superseded_by FROM records WHERE id=?', (previous.id,)).fetchone()[0] == new.id
    validate_checkpoint_schema(conn)


def test_wrong_query_index_definition_is_refused(predecessor):
    conn, _, _ = predecessor
    upgrade_queries(conn)
    conn.execute('DROP INDEX idx_records_timeline')
    conn.execute('CREATE INDEX idx_records_timeline ON record_queries(id)')
    with pytest.raises(EncryptedSchemaMismatchError, match='index differs'):
        validate_encrypted_schema(conn)


def test_conversion_preserves_a_malformed_event_without_indexing_a_false_target(predecessor):
    conn, _, records = predecessor
    row = conn.execute('SELECT event_id, payload FROM events WHERE record_id=?', (records[0].id,)).fetchone()
    payload = json.loads(row['payload'])
    payload['metadata'] = {'winner_id': ['not', 'a', 'record']}
    conn.execute("UPDATE events SET event_type='superseded', payload=? WHERE event_id=?",
                 (json.dumps(payload), row['event_id']))
    conn.commit()
    before = _canonical_rows(conn)
    upgrade_queries(conn)
    assert _canonical_rows(conn) == before
    assert conn.execute('SELECT activity_record_id FROM event_activity WHERE source_record_id=?',
                        (records[0].id,)).fetchone()[0] is None


@pytest.mark.parametrize('reverse', [False, True])
def test_layout_failure_rolls_back_all_ddl(predecessor, reverse):
    from daecore.storage.encrypted import _sqlcipher

    conn, _, _ = predecessor
    if reverse:
        upgrade_queries(conn)
    before = catalog_digest(conn), _canonical_rows(conn)

    def refuse(action, name, *_):
        stopped = (action == sqlite3.SQLITE_DROP_TABLE and name == 'record_queries') if reverse else (
            action == sqlite3.SQLITE_CREATE_INDEX and name == 'idx_records_timeline'
        )
        return sqlite3.SQLITE_DENY if stopped else sqlite3.SQLITE_OK

    conn.set_authorizer(refuse)
    try:
        with pytest.raises(_sqlcipher.DatabaseError, match='authorized'):
            (restore_predecessor_queries if reverse else upgrade_queries)(conn)
    finally:
        conn.set_authorizer(None)
    assert (catalog_digest(conn), _canonical_rows(conn)) == before
    assert not conn.in_transaction


@pytest.mark.parametrize('phase', ['records', 'events', 'ready'])
def test_process_death_keeps_committed_progress_and_resumes(predecessor, phase):
    conn, path, records = predecessor
    before = _canonical_rows(conn)
    script = '''
import os, sys
from pathlib import Path
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
from daecore.storage.encrypted import open_encrypted_db
from daecore.storage.query_projection import upgrade_queries
with operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL):
    conn = open_encrypted_db(Path(sys.argv[1]), b'q' * 32)
    upgrade_queries(conn, batch_size=2, after_batch=lambda state: os._exit(73) if state['phase'] == sys.argv[2] else None)
'''
    result = subprocess.run([sys.executable, '-c', script, str(path), phase],
                            env=dict(os.environ), capture_output=True, timeout=45)
    assert result.returncode == 73, result.stderr.decode(errors='replace')
    validate_checkpoint_schema(conn)
    with pytest.raises(EncryptedSchemaMismatchError):
        validate_encrypted_schema(conn)
    upgrade_queries(conn, batch_size=2)
    assert _canonical_rows(conn) == before
    assert conn.execute('SELECT count(*) FROM record_queries').fetchone()[0] == len(records)
    assert conn.execute('SELECT count(*) FROM event_activity').fetchone()[0] == len(records)
