"""Transactional closure between delivered queries and their result links."""

from __future__ import annotations

from datetime import timedelta

import pytest

from daecore.memory.canonical.record_holds import payload_sha256
from daecore.memory.records.coordinates import Origin
from daecore.memory.store import MemoryStore
from daecore.time_utils import format_time
from tests._helpers.memory_store import store_config
from tests._helpers.records import make_created_event, make_record, source_id_fixture

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _remember(store: MemoryStore, content: str):
    return store.remember(content).record


def _record_return(store: MemoryStore, occurrence_id: str, records, *, confident=False) -> None:
    at = records[0].created_at + timedelta(seconds=1)
    store.record_return(
        response_id=f'response-{occurrence_id}',
        occurrence={
            'schema_version': 1,
            'occurrence_id': occurrence_id,
            'created_at': format_time(at),
        },
        links=[
            {
                'memory_id': record.id,
                'revision_identity': record.correction_revision_identity,
                'incarnation_id': record.incarnation_id,
                'kind': (
                    'source_projection'
                    if record.id.startswith('imp_')
                    else 'owned_memory'
                ),
                'final_rank': rank,
                'score_kind': 'hybrid_fused',
                'selection_confident': confident,
            }
            for rank, record in enumerate(records, start=1)
        ],
        now=at,
    )


def _erase(store: MemoryStore, records) -> None:
    store.database.commit_erasure({
        record.id: record.incarnation_id for record in records
    })


def test_occurrence_survives_until_its_final_result_link_is_deleted(tmp_path) -> None:
    store = MemoryStore(store_config(tmp_path))
    first = _remember(store, 'first delivered memory')
    second = _remember(store, 'second delivered memory')
    _record_return(store, 'occ-shared', [first, second, second], confident=True)
    expected = {'last_returned_by_recall': format_time(first.created_at + timedelta(seconds=1)),
                'times_returned_by_recall': 1, 'distinct_returns': 1}
    assert store.database.recall_return_facts([first.id, second.id]) == {first.id: expected, second.id: expected}

    _erase(store, [first])
    occurrence = store.delivered_query('occ-shared')
    assert occurrence is not None
    assert [link['memory_id'] for link in occurrence['links']] == [second.id, second.id]
    assert store.database.recall_return_facts([second.id]) == {second.id: expected}

    _erase(store, [second])
    assert store.delivered_query('occ-shared') is None
    # Retrying an already-completed removal changes nothing and does not fail.
    _erase(store, [second])
    assert store.delivered_query('occ-shared') is None


def test_historical_corpus_link_preserves_its_delivered_occurrence(tmp_path) -> None:
    store = MemoryStore(store_config(tmp_path))
    record = _remember(store, 'owned result delivered beside corpus evidence')
    at = record.created_at + timedelta(seconds=1)
    corpus_id = 'corp_' + 'a' * 64
    store.record_return(
        response_id='response-occ-corpus-history',
        occurrence={
            'schema_version': 1,
            'occurrence_id': 'occ-corpus-history',
            'created_at': format_time(at),
        },
        links=[
            {
                'memory_id': record.id,
                'revision_identity': record.correction_revision_identity,
                'incarnation_id': record.incarnation_id,
                'kind': 'owned_memory',
                'final_rank': 1,
                'score_kind': 'hybrid_fused',
                'selection_confident': False,
            },
            {
                'memory_id': corpus_id,
                'revision_identity': None,
                'kind': 'source_projection',
                'final_rank': 2,
                'score_kind': 'hybrid_fused',
            },
        ],
        now=at,
    )

    _erase(store, [record])

    occurrence = store.delivered_query('occ-corpus-history')
    assert occurrence is not None
    assert occurrence['occurrence_id'] == 'occ-corpus-history'
    assert [link['memory_id'] for link in occurrence['links']] == [corpus_id]

    store.database.commit_query_result_link_removal([corpus_id])
    assert store.delivered_query('occ-corpus-history') is None
    # Source publication retries can repeat the exact withdrawal safely.
    store.database.commit_query_result_link_removal([corpus_id])
    assert store.delivered_query('occ-corpus-history') is None


def test_source_withdrawal_link_and_occurrence_roll_back_together(tmp_path) -> None:
    store = MemoryStore(store_config(tmp_path))
    corpus_id = 'corp_' + 'b' * 64
    at = _remember(store, 'clock source for corpus occurrence').created_at
    store.record_return(
        response_id='response-source-rollback',
        occurrence={
            'schema_version': 1,
            'occurrence_id': 'occ-source-rollback',
            'created_at': format_time(at),
        },
        links=[{
            'memory_id': corpus_id,
            'revision_identity': None,
            'kind': 'source_projection',
            'final_rank': 1,
            'score_kind': 'hybrid_fused',
        }],
        now=at,
    )
    conn = store.database._connection()
    conn.execute(
        "CREATE TRIGGER refuse_source_occurrence_delete "
        "BEFORE DELETE ON query_occurrences BEGIN "
        "SELECT RAISE(ABORT, 'injected source occurrence failure'); END"
    )
    conn.commit()

    with pytest.raises(Exception, match='injected source occurrence failure'):
        store.database.commit_query_result_link_removal([corpus_id])

    occurrence = store.delivered_query('occ-source-rollback')
    assert occurrence is not None
    assert [link['memory_id'] for link in occurrence['links']] == [corpus_id]

    conn.execute('DROP TRIGGER refuse_source_occurrence_delete')
    conn.commit()
    store.database.commit_query_result_link_removal([corpus_id])
    assert store.delivered_query('occ-source-rollback') is None


def test_link_and_final_occurrence_deletion_roll_back_together(tmp_path) -> None:
    store = MemoryStore(store_config(tmp_path))
    record = _remember(store, 'rollback keeps query evidence closed')
    _record_return(store, 'occ-rollback', [record])
    conn = store.database._connection()
    conn.execute(
        "CREATE TRIGGER refuse_occurrence_delete "
        "BEFORE DELETE ON query_occurrences BEGIN "
        "SELECT RAISE(ABORT, 'injected occurrence failure'); END"
    )
    conn.commit()

    with pytest.raises(Exception, match='injected occurrence failure'):
        _erase(store, [record])

    assert store.get(record.id) is not None
    occurrence = store.delivered_query('occ-rollback')
    assert occurrence is not None
    assert [link['memory_id'] for link in occurrence['links']] == [record.id]

    conn.execute('DROP TRIGGER refuse_occurrence_delete')
    conn.commit()
    _erase(store, [record])
    assert store.delivered_query('occ-rollback') is None


def test_reading_an_existing_orphan_never_performs_cleanup(tmp_path) -> None:
    store = MemoryStore(store_config(tmp_path))
    record = _remember(store, 'read-only query history remains read-only')
    _record_return(store, 'occ-read-only', [record])
    conn = store.database._connection()
    conn.execute(
        'DELETE FROM query_result_links WHERE occurrence_id = ?',
        ('occ-read-only',),
    )
    conn.commit()

    occurrence = store.delivered_query('occ-read-only')

    assert occurrence is not None
    assert occurrence['links'] == []
    assert conn.execute(
        'SELECT 1 FROM query_occurrences WHERE occurrence_id = ?',
        ('occ-read-only',),
    ).fetchone() is not None


@pytest.mark.parametrize('mutation', ['mirror_removal', 'erasure'])
def test_bulk_record_removals_share_the_same_occurrence_rule(tmp_path, mutation, monkeypatch) -> None:
    from daecore.memory import consent as memory_consent

    monkeypatch.setattr(memory_consent, 'consent_state', lambda: {
        'imported:codex': {'enabled': True, 'lifecycle': 'current', 'source_id': source_id_fixture()},
    })
    store = MemoryStore(store_config(tmp_path))
    survivor = _remember(store, f'{mutation} survivor record')
    if mutation == 'mirror_removal':
        removed = make_record(
            'native mirror removed record',
            origin=Origin.IMPORTED,
        )
        store.database.commit_record_events(
            [removed],
            [make_created_event(removed.id)],
        )
    else:
        removed = _remember(store, f'{mutation} removed record')
    _record_return(store, f'occ-{mutation}', [removed, survivor])
    assert len(store.delivered_query(f'occ-{mutation}')['links']) == 2

    if mutation == 'mirror_removal':
        store.database.commit_native_mirror_removal(
            'imported:codex',
            {removed.id},
            removed.metadata.get('_daecore_source_id') or 'src_removed',
        )
    else:
        store.database.commit_erasure({removed.id: removed.incarnation_id})

    occurrence = store.delivered_query(f'occ-{mutation}')
    assert occurrence is not None
    assert [link['memory_id'] for link in occurrence['links']] == [survivor.id]


def test_erasing_other_records_preserves_links_to_held_records_that_still_exist(
    tmp_path,
) -> None:
    store = MemoryStore(store_config(tmp_path))
    held = _remember(store, 'held record with delivered evidence')
    other = _remember(store, 'independently erased record')
    _record_return(store, 'occ-held', [held])
    conn = store.database._connection()
    raw_payload = conn.execute(
        'SELECT payload FROM records WHERE id = ?', (held.id,),
    ).fetchone()[0]
    conn.execute(
        'INSERT INTO record_holds ('
        'record_id, payload_sha256, hold_type, reason_code, '
        'runtime_identity, record_schema_version, '
        'created_at, last_checked_at'
        ") VALUES (?, ?, 'quarantined', 'test_hold', "
        "'test-runtime', 5, '2026-01-01T00:00:00Z', "
        "'2026-01-01T00:00:00Z')",
        (held.id, payload_sha256(raw_payload)),
    )
    conn.commit()

    store.database.commit_erasure({other.id: other.incarnation_id})

    assert conn.execute(
        'SELECT 1 FROM records WHERE id = ?', (held.id,),
    ).fetchone() is not None
    occurrence = store.delivered_query('occ-held')
    assert occurrence is not None
    assert [link['memory_id'] for link in occurrence['links']] == [held.id]
