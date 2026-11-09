"""Count snapshots survive additions and retire when evidence is withdrawn."""
from __future__ import annotations

from contextlib import closing, nullcontext
from dataclasses import replace

import pytest

from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.canonical.errors import MemoryQueryChanged, MemoryStoreIntegrityError
from daecore.memory.canonical.record_holds import PayloadFailure, create_hold, runtime_identity
from daecore.memory.records.schema import utc_now
from tests._helpers.records import commit_test_records, make_record

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.fixture
def database(tmp_path):
    with closing(CanonicalDatabase(tmp_path / 'memory', b'w' * 32)) as writer:
        writer.read_records()
        yield writer


@pytest.mark.parametrize('change', ['add', 'metadata', 'retire', 'hold', 'erase', 'import_remove',
                                  'import_withdraw', 'import_rewrite'])
def test_the_change_decides_whether_a_count_snapshot_is_retired(database, change):
    imported = change.startswith('import_')
    record = make_record('Evidence before the count.', origin='imported' if imported else 'authored')
    commit_test_records(database, [record])
    before = database.withdrawal_revision()
    withdrawn = change not in ('add', 'metadata')
    with pytest.raises(MemoryQueryChanged) if withdrawn else nullcontext():
        with database.query_snapshot(withdrawals_only=True) as reader:
            assert reader.get_record(record.id).content == record.content
            if change == 'add':
                commit_test_records(database, [make_record('Evidence arriving during the count.')])
            elif change == 'metadata':
                database.commit_correction([replace(record, evidence={'annotation': 'metadata only'})], [])
            elif change in ('retire', 'import_withdraw'):
                updated = replace(record, invalid_at=utc_now())
                if imported:
                    database.commit_mirror_reconciliation(records=[updated], events=[], states={})
                else:
                    commit_test_records(database, [updated])
            elif change == 'hold':
                conn = database._connection()
                payload = conn.execute('SELECT payload FROM records WHERE id=?', (record.id,)).fetchone()[0]
                create_hold(conn, record_id=record.id, raw_payload=payload,
                            failure=PayloadFailure('payload_schema_invalid', record.schema_version),
                            current_runtime_identity=runtime_identity())
                conn.commit()
            elif change == 'erase':
                database.commit_erasure({record.id: record.incarnation_id})
            elif change == 'import_remove':
                database.commit_native_mirror_removal('imported:codex', {record.id})
            else:
                updated = make_record('Rewritten imported evidence.', id=record.id, origin='imported',
                                      metadata=record.metadata)
                database.commit_mirror_reconciliation(records=[updated], events=[], states={})
            # The ongoing transaction remains coherent even before its close
            # check decides whether this view may be published.
            assert reader.get_record(record.id).content == record.content
    assert (database.withdrawal_revision() > before) is withdrawn


def test_an_ordinary_relevance_snapshot_still_retires_after_an_addition(database):
    commit_test_records(database, [make_record('Existing evidence.')])
    with pytest.raises(MemoryQueryChanged), database.query_snapshot():
        commit_test_records(database, [make_record('New evidence.')])


@pytest.mark.parametrize('invalid', ['', '-1', 'broken', '\u0661', '9223372036854775807'])
def test_an_invalid_or_exhausted_counter_cannot_hide_a_withdrawal(database, invalid):
    record = make_record('Evidence whose withdrawal must be counted.')
    commit_test_records(database, [record])
    conn = database._connection()
    conn.execute('INSERT INTO runtime_state(key,value) VALUES (?,?)', ('withdrawal_revision', invalid))
    conn.commit()
    with pytest.raises(MemoryStoreIntegrityError):
        database.commit_erasure({record.id: record.incarnation_id})
    assert database.get_record(record.id) is not None
