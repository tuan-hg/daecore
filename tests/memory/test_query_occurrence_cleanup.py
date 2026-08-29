"""Transactional closure between delivered queries and their result links."""

from __future__ import annotations

from datetime import timedelta

import pytest

from daecore.memory.record_holds import payload_sha256
from daecore.memory.store import MemoryStore
from daecore.time_utils import format_time
from tests._helpers.operation_authority import offline_store_operation

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _remember(store: MemoryStore, content: str):
    return store.remember(content).record


def _settle(store: MemoryStore, occurrence_id: str, records) -> None:
    at = records[0].created_at + timedelta(seconds=1)
    store.settle_delivery(
        receipt_id=f'receipt-{occurrence_id}',
        occurrence={
            'schema_version': 1,
            'occurrence_id': occurrence_id,
            'created_at': format_time(at),
            'query': 'transactional occurrence cleanup',
        },
        links=[
            {
                'memory_id': record.id,
                'revision_identity': record.correction_revision_identity,
                'kind': 'owned_memory',
                'final_rank': rank,
                'score_kind': 'hybrid_fused',
            }
            for rank, record in enumerate(records, start=1)
        ],
        now=at,
    )


def _forget_backend_state(store: MemoryStore, survivors) -> None:
    store.backend.commit_forget_state(
        records={record.id: record for record in survivors},
        edges={},
    )


def test_occurrence_survives_until_its_final_result_link_is_deleted(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    first = _remember(store, 'first delivered memory')
    second = _remember(store, 'second delivered memory')
    _settle(store, 'occ-shared', [first, second])

    _forget_backend_state(store, [second])
    occurrence = store.delivered_query('occ-shared')
    assert occurrence is not None
    assert [link['memory_id'] for link in occurrence['links']] == [second.id]

    _forget_backend_state(store, [])
    assert store.delivered_query('occ-shared') is None
    # Retrying an already-completed removal changes nothing and does not fail.
    _forget_backend_state(store, [])
    assert store.delivered_query('occ-shared') is None


def test_historical_corpus_link_preserves_its_delivered_occurrence(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    record = _remember(store, 'owned result delivered beside corpus evidence')
    at = record.created_at + timedelta(seconds=1)
    corpus_id = 'corp_' + 'a' * 64
    store.settle_delivery(
        receipt_id='receipt-occ-corpus-history',
        occurrence={
            'schema_version': 1,
            'occurrence_id': 'occ-corpus-history',
            'created_at': format_time(at),
            'query': 'historical corpus delivery remains evidence',
        },
        links=[
            {
                'memory_id': record.id,
                'revision_identity': record.correction_revision_identity,
                'kind': 'owned_memory',
                'final_rank': 1,
                'score_kind': 'hybrid_fused',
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

    _forget_backend_state(store, [])

    occurrence = store.delivered_query('occ-corpus-history')
    assert occurrence is not None
    assert occurrence['query'] == 'historical corpus delivery remains evidence'
    assert [link['memory_id'] for link in occurrence['links']] == [corpus_id]

    store.backend.commit_query_result_link_removal([corpus_id])
    assert store.delivered_query('occ-corpus-history') is None
    # Source publication retries can repeat the exact withdrawal safely.
    store.backend.commit_query_result_link_removal([corpus_id])
    assert store.delivered_query('occ-corpus-history') is None


def test_source_withdrawal_link_and_occurrence_roll_back_together(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    corpus_id = 'corp_' + 'b' * 64
    at = _remember(store, 'clock source for corpus occurrence').created_at
    store.settle_delivery(
        receipt_id='receipt-source-rollback',
        occurrence={
            'schema_version': 1,
            'occurrence_id': 'occ-source-rollback',
            'created_at': format_time(at),
            'query': 'source withdrawal transaction rollback',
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
    conn = store.backend._connection()
    conn.execute(
        "CREATE TRIGGER refuse_source_occurrence_delete "
        "BEFORE DELETE ON query_occurrences BEGIN "
        "SELECT RAISE(ABORT, 'injected source occurrence failure'); END"
    )
    conn.commit()

    with pytest.raises(Exception, match='injected source occurrence failure'):
        store.backend.commit_query_result_link_removal([corpus_id])

    occurrence = store.delivered_query('occ-source-rollback')
    assert occurrence is not None
    assert [link['memory_id'] for link in occurrence['links']] == [corpus_id]

    conn.execute('DROP TRIGGER refuse_source_occurrence_delete')
    conn.commit()
    store.backend.commit_query_result_link_removal([corpus_id])
    assert store.delivered_query('occ-source-rollback') is None


def test_link_and_final_occurrence_deletion_roll_back_together(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    record = _remember(store, 'rollback keeps query evidence closed')
    _settle(store, 'occ-rollback', [record])
    conn = store.backend._connection()
    conn.execute(
        "CREATE TRIGGER refuse_occurrence_delete "
        "BEFORE DELETE ON query_occurrences BEGIN "
        "SELECT RAISE(ABORT, 'injected occurrence failure'); END"
    )
    conn.commit()

    with pytest.raises(Exception, match='injected occurrence failure'):
        _forget_backend_state(store, [])

    assert store.get(record.id) is not None
    occurrence = store.delivered_query('occ-rollback')
    assert occurrence is not None
    assert [link['memory_id'] for link in occurrence['links']] == [record.id]

    conn.execute('DROP TRIGGER refuse_occurrence_delete')
    conn.commit()
    _forget_backend_state(store, [])
    assert store.delivered_query('occ-rollback') is None


def test_reading_an_existing_orphan_never_performs_cleanup(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    record = _remember(store, 'read-only query history remains read-only')
    _settle(store, 'occ-read-only', [record])
    conn = store.backend._connection()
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


@pytest.mark.parametrize('mutation', ['detach', 'snapshot-replace', 'snapshot-restore'])
def test_bulk_record_removals_share_the_same_occurrence_rule(tmp_path, mutation) -> None:
    store = MemoryStore(tmp_path)
    removed = _remember(store, f'{mutation} removed record')
    survivor = _remember(store, f'{mutation} survivor record')
    _settle(store, f'occ-{mutation}', [removed, survivor])
    records = {survivor.id: survivor}

    if mutation == 'detach':
        store.backend.commit_import_detach({removed.id})
    elif mutation == 'snapshot-replace':
        with offline_store_operation('daecore.cli.store.restore'):
            store.backend.replace_snapshot_contents(
                records=records,
                events=[
                    event for event in store.list_events()
                    if event.record_id == survivor.id
                ],
                edges={},
                bindings=None,
            )
    else:
        with offline_store_operation('daecore.cli.store.restore'):
            store.backend.commit_snapshot_restore(
                records=records,
                events=[
                    event for event in store.list_events()
                    if event.record_id == survivor.id
                ],
                edges={},
                restored_ids={survivor.id},
            )

    occurrence = store.delivered_query(f'occ-{mutation}')
    assert occurrence is not None
    assert [link['memory_id'] for link in occurrence['links']] == [survivor.id]


def test_portable_replacement_clears_query_links_and_occurrences_together(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    record = _remember(store, 'portable replacement source record')
    _settle(store, 'occ-portable', [record])

    with offline_store_operation('daecore.cli.store.restore'):
        store.backend.commit_portable_import(
            records={record.id: record},
            events=store.list_events(),
            edges={},
            bindings=[],
            conversations=[],
        )

    assert store.delivered_query('occ-portable') is None


@pytest.mark.parametrize('mutation', ['snapshot-replace', 'snapshot-restore'])
def test_snapshot_mutation_preserves_links_to_held_records_that_still_exist(
    tmp_path, mutation,
) -> None:
    store = MemoryStore(tmp_path)
    held = _remember(store, f'{mutation} held record')
    survivor = _remember(store, f'{mutation} readable record')
    _settle(store, f'occ-held-{mutation}', [held])
    conn = store.backend._connection()
    raw_payload = conn.execute(
        'SELECT payload FROM records WHERE id = ?', (held.id,),
    ).fetchone()[0]
    conn.execute(
        'INSERT INTO record_holds ('
        'record_id, payload_sha256, hold_type, reason_code, '
        'validator_identity, runtime_identity, record_schema_version, '
        'created_at, last_checked_at'
        ") VALUES (?, ?, 'quarantined', 'test_hold', 'prior-validator', "
        "'test-runtime', 5, '2026-01-01T00:00:00Z', "
        "'2026-01-01T00:00:00Z')",
        (held.id, payload_sha256(raw_payload)),
    )
    conn.commit()
    records = {survivor.id: survivor}

    with offline_store_operation('daecore.cli.store.restore'):
        if mutation == 'snapshot-replace':
            store.backend.replace_snapshot_contents(
                records=records,
                events=store.list_events(),
                edges={},
                bindings=None,
            )
        else:
            store.backend.commit_snapshot_restore(
                records=records,
                events=None,
                edges={},
                restored_ids={survivor.id},
            )

    assert conn.execute(
        'SELECT 1 FROM records WHERE id = ?', (held.id,),
    ).fetchone() is not None
    occurrence = store.delivered_query(f'occ-held-{mutation}')
    assert occurrence is not None
    assert [link['memory_id'] for link in occurrence['links']] == [held.id]
