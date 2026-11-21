"""Count snapshots survive additions and retire when evidence is withdrawn."""
from __future__ import annotations

from contextlib import closing, nullcontext
from dataclasses import replace

import pytest

from daecore.memory.canonical.errors import MemoryQueryChanged, MemoryStoreIntegrityError
from daecore.memory.canonical.record_holds import PayloadFailure, create_hold, runtime_identity
from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.store import MemoryStore
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_store import store_config
from tests._helpers.records import commit_test_records, make_record

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.fixture
def store(tmp_path):
    with closing(MemoryStore(store_config(tmp_path), encryption_key=b'w' * 32)) as memory:
        yield memory


@pytest.fixture
def database(store):
    return store.database


@pytest.mark.parametrize('change', ['add', 'metadata', 'retire', 'hold', 'erase', 'import_remove',
                                  'import_withdraw', 'import_rewrite'])
def test_the_change_decides_whether_a_count_snapshot_is_retired(database, store, change):
    imported = change.startswith('import_')
    record = make_record('Evidence before the count.', origin='imported' if imported else 'authored')
    commit_test_records(database, [record])
    if change == 'retire':
        request = CorrectionRequest(reason='Withdraw the counted evidence.',
                                    expected_revisions=reviewed_revisions(store, record.id))
    before = database.withdrawal_revision()
    withdrawn = change not in ('add', 'metadata')
    with pytest.raises(MemoryQueryChanged) if withdrawn else nullcontext():
        with database.query_snapshot(withdrawals_only=True) as reader:
            assert reader.get_record(record.id).content == record.content
            if change == 'add':
                commit_test_records(database, [make_record('Evidence arriving during the count.')])
            elif change == 'metadata':
                database.commit_correction([replace(record, evidence={'annotation': 'metadata only'})], [])
            elif change == 'retire':
                supersede_record(store, record.id, request)
            elif change == 'import_withdraw':
                database.commit_mirror_reconciliation(withdrawn={record.id}, states={})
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
                database.commit_native_mirror_removal('imported:codex', {record.id},
                                                      record.metadata.get('_daecore_source_id') or 'src_removed')
            else:
                database.commit_correction([make_record('Rewritten imported evidence.', id=record.id,
                                                        origin='imported', metadata=record.metadata)], [])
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
