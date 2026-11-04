"""Inventory counts use canonical eligibility without loading memory bodies."""
from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.consent import imported_record_is_eligible
from daecore.memory.records.schema import MemoryRecord
from tests._helpers.crypto import TEST_KEY
from tests._helpers.records import commit_test_records, make_record, source_id_fixture


def test_counts_match_recall_eligibility_and_keep_history_separate(tmp_path, canonical_store_authority, monkeypatch):
    now = datetime(2026, 10, 11, tzinfo=UTC)
    winner = make_record('replacement')
    records = [
        winner,
        make_record('dormant but searchable', dormant_at=now - timedelta(days=1)),
        make_record('older wording', invalid_at=now, successor=winner),
        make_record('pending correction', pending_winner_for=winner.id),
        make_record('connected import', origin='imported', origin_subtype='codex'),
        make_record('wrong source identity', origin='imported', origin_subtype='codex',
                    metadata={'_daecore_source_id': 'src_' + 'a' * 32}),
    ]
    consent = {'imported:codex': {'enabled': True, 'kind': 'codex', 'lifecycle': 'current',
                                 'source_id': source_id_fixture()}}
    monkeypatch.setattr('daecore.memory.consent.consent_state', lambda: consent)
    expected = [
        record for record in records
        if record.is_current and imported_record_is_eligible(record, consent)
    ]
    with closing(CanonicalDatabase(tmp_path / 'store', TEST_KEY)) as writer:
        commit_test_records(writer, records)
        with closing(CanonicalDatabase(writer.memory_dir, TEST_KEY, mode='recovery-ro')) as reader:
            def no_hydration(*args, **kwargs):
                pytest.fail('counting must not hydrate a memory record')

            monkeypatch.setattr(MemoryRecord, 'from_dict', no_hydration)
            result = reader.inventory_counts(consent=consent, now=now)
            assert result['usable'] == len(expected) == 3
            assert result['saved']['current'] == 2
            assert result['saved']['dormant'] == 1
            assert result['retired'] == 2
            assert result['imported'] == {'current': 2, 'retained': 2, 'usable': 1, 'withheld': 1}
            assert result['providers']['codex']['usable'] == 1
            consent['imported:codex']['enabled'] = False
            disconnected = reader.inventory_counts(consent=consent, now=now)
            assert disconnected['usable'] == 2
            assert disconnected['imported']['withheld'] == 2
            assert disconnected['imported']['retained'] == 2
            consent['imported:codex']['enabled'] = True
            assert reader.inventory_counts(consent=consent, now=now)['usable'] == 3


def test_inventory_is_one_read_only_snapshot_and_reuses_admission(tmp_path, canonical_store_authority, monkeypatch):
    from daecore import sqlite_identity
    from daecore.storage.database import DB_OPERATIONAL_ERRORS
    from daecore.time_utils import utc_now

    with closing(CanonicalDatabase(tmp_path / 'store', TEST_KEY)) as writer:
        commit_test_records(writer, [make_record('before')])
        original = sqlite_identity.require_database_integrity
        admissions = []

        def admitted(connection):
            original(connection)
            admissions.append(connection.in_transaction)
            with pytest.raises(DB_OPERATIONAL_ERRORS, match='readonly|read-only'):
                connection.execute('DELETE FROM records')
            commit_test_records(writer, [make_record('during the pinned read')])

        monkeypatch.setattr(sqlite_identity, 'require_database_integrity', admitted)
        with closing(CanonicalDatabase(writer.memory_dir, TEST_KEY, mode='recovery-ro')) as reader:
            first = reader.inventory_counts(consent={}, now=utc_now())
            second = reader.inventory_counts(consent={}, now=utc_now())
        assert first['usable'] == 1
        assert second['usable'] == 2
        assert admissions == [True]


def test_inventory_deadline_refuses_instead_of_returning_partial_counts(tmp_path, canonical_store_authority):
    from daecore.time_utils import utc_now

    with closing(CanonicalDatabase(tmp_path / 'store', TEST_KEY)) as writer:
        commit_test_records(writer, [make_record(f'memory {n}') for n in range(100)])
        with closing(CanonicalDatabase(writer.memory_dir, TEST_KEY, mode='recovery-ro')) as reader:
            with pytest.raises(TimeoutError, match='encrypted database deadline expired'):
                reader.inventory_counts(consent={}, now=utc_now(), timeout_seconds=0)
            assert reader.inventory_counts(consent={}, now=utc_now())['usable'] == 100


def test_missing_query_metadata_is_unavailable_then_recovers(tmp_path, canonical_store_authority):
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.canonical.query_projection import write_record_query
    from daecore.time_utils import utc_now

    record = make_record('retained import', origin='imported', origin_subtype='codex')
    consent = {'imported:codex': {'enabled': True, 'kind': 'codex', 'lifecycle': 'current',
                                 'source_id': source_id_fixture()}}
    with closing(CanonicalDatabase(tmp_path / 'store', TEST_KEY)) as writer:
        commit_test_records(writer, [record])
        with closing(CanonicalDatabase(writer.memory_dir, TEST_KEY, mode='recovery-ro')) as reader:
            assert reader.inventory_counts(consent=consent, now=utc_now())['usable'] == 1
            conn = writer._connection()
            conn.execute('DELETE FROM record_queries WHERE id = ?', (record.id,))
            conn.commit()
            with pytest.raises(MemoryStoreIntegrityError, match='query metadata'):
                reader.inventory_counts(consent=consent, now=utc_now())
            rowid = conn.execute('SELECT rowid FROM records WHERE id = ?', (record.id,)).fetchone()[0]
            write_record_query(conn, rowid, record.id, record.to_dict())
            conn.commit()
            assert reader.inventory_counts(consent=consent, now=utc_now())['usable'] == 1

@pytest.mark.parametrize('origin', ['authored', 'imported'])
def test_held_memory_stays_retained_without_becoming_usable_or_fictitious_history(
    tmp_path, canonical_store_authority, origin,
):
    from daecore.memory.canonical.query_projection import write_record_query
    from daecore.memory.canonical.record_holds import (
        PayloadFailure,
        create_hold,
        payload_sha256,
        release_hold,
        runtime_identity,
    )
    from daecore.time_utils import utc_now

    now = utc_now()
    record = make_record('temporarily held', origin=origin, origin_subtype='codex' if origin == 'imported' else 'pytest')
    older = make_record('another retired memory', invalid_at=now)
    consent = {'imported:codex': {'enabled': True, 'kind': 'codex', 'lifecycle': 'current',
                                 'source_id': source_id_fixture()}}
    with closing(CanonicalDatabase(tmp_path / 'store', TEST_KEY)) as writer:
        commit_test_records(writer, [record, older])
        with closing(CanonicalDatabase(writer.memory_dir, TEST_KEY, mode='recovery-ro')) as reader:
            before = reader.inventory_counts(consent=consent, now=now)
            assert before['usable'] == before['retired'] == 1
            conn = writer._connection()
            row = conn.execute('SELECT rowid, payload FROM records WHERE id=?', (record.id,)).fetchone()
            identity = runtime_identity()
            create_hold(conn, record_id=record.id, raw_payload=row['payload'],
                        failure=PayloadFailure('payload_schema_invalid', record.to_dict()['schema_version']),
                        current_runtime_identity=identity)
            conn.commit()
            assert record.id not in writer.read_records()
            held = reader.inventory_counts(consent=consent, now=now)
            assert held['usable'] == 0 and held['held'] == held['retired'] == 1
            assert held['saved']['retained'] + held['imported']['retained'] == 2
            assert held['saved']['current'] == held['saved']['active'] == held['imported']['usable'] == 0
            conn.execute('DELETE FROM record_queries WHERE id=?', (record.id,))
            conn.commit()
            assert reader.inventory_counts(consent=consent, now=now) == held
            write_record_query(conn, row['rowid'], record.id, record.to_dict())
            release_hold(conn, record_id=record.id, raw_hash=payload_sha256(row['payload']),
                         current_runtime_identity=identity)
            conn.commit()
            assert reader.inventory_counts(consent=consent, now=now) == before


def test_counts_split_saved_memory_by_tier_and_count_the_last_days_saves(tmp_path, canonical_store_authority):
    from daecore.memory.records.schema import format_time
    from daecore.time_utils import utc_now
    from tests._helpers.annotations import make_annotation

    now = utc_now()
    # Notes leave no event: the count reads each current note's last write.
    notes = [make_annotation('Written today.', at=format_time(now - timedelta(hours=1))),
             make_annotation('Written earlier.', at=format_time(now - timedelta(days=2)))]
    records = [
        make_record('promoted', auto_long_until=now + timedelta(days=30)),
        make_record('promotion lapsed', auto_long_until=now - timedelta(days=1)),
        make_record('short and recent'),
        make_record('saved long ago', created_at=now - timedelta(days=3), updated_at=now - timedelta(days=3),
                    metadata={'annotations': notes}),
    ]
    with closing(CanonicalDatabase(tmp_path / 'store', TEST_KEY)) as writer:
        commit_test_records(writer, records)
        with closing(CanonicalDatabase(writer.memory_dir, TEST_KEY, mode='recovery-ro')) as reader:
            result = reader.inventory_counts(consent={}, now=now)
    assert (result['saved']['long_term'], result['saved']['short_term']) == (1, 3)
    assert result['changes_24h'] == {'saved': 3, 'corrected': 0, 'annotated': 1, 'readopted': 0}
