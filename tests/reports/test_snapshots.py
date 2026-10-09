from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.records.coordinates import Origin
from daecore.reports.snapshots import (
    ReportError,
    build_memory_snapshot,
    build_sources_snapshot,
    build_stats_snapshot,
    build_telemetry_snapshot,
)
from daecore.storage.index import chunk_projection, connections, ingestion_reports, metadata, schema
from daecore.storage.index.ingestion_reports import IngestionReportEntry
from tests._helpers.annotations import make_annotation
from tests._helpers.chunks import projected_chunk
from tests._helpers.evidence_ids import evt_ref
from tests._helpers.records import make_record


def _seed_index(path) -> None:
    connection = connections.open_db(path)
    try:
        chunk_projection.init_schema(connection, embed_dim=3)
        for index, workspace_id in enumerate(('ws-a', 'ws-b'), start=1):
            chunk_projection.insert_chunk(
                connection,
                chunk=projected_chunk(
                    f'workspace {index} evidence',
                    workspace_id=workspace_id,
                    source_path=f'docs/{index}.md',
                ),
                embedding=[0.1, 0.2, 0.3],
                now_epoch=index,
            )
        metadata.set_meta(connection, 'schema_version', str(schema.SCHEMA_VERSION))
        metadata.set_meta(connection, 'indexed_at', '2026-08-30T00:00:00Z')
        connection.commit()
    finally:
        connection.close()


@pytest.mark.parametrize('workspace_id', ['ws-a', 'ws-empty'])
def test_stats_totals_stay_global_while_details_follow_workspace(tmp_path, workspace_id) -> None:
    index = tmp_path / 'index.db'
    _seed_index(index)
    before = index.stat().st_mtime_ns

    payload = build_stats_snapshot(
        index,
        workspace_ids=(workspace_id,),
        workspace_labels={'ws-a': 'alpha', 'ws-empty': 'empty'},
        scope='workspace',
    )

    complete = build_stats_snapshot(
        index, workspace_ids=('ws-a', 'ws-empty'),
        workspace_labels={'ws-a': 'alpha', 'ws-empty': 'empty'}, scope='all',
    )
    assert payload['totals'] == complete['totals']
    assert payload['totals']['chunks'] == 2
    assert payload['totals']['workspaces'] == 3
    assert [row['workspace_id'] for row in payload['workspaces']] == [workspace_id]
    expected = next(row for row in complete['workspaces'] if row['workspace_id'] == workspace_id)
    assert payload['workspaces'] == [expected]
    assert expected['by_source'] == (
        [{'source': 'lessons', 'chunks': 1}] if workspace_id == 'ws-a' else []
    )
    assert index.stat().st_mtime_ns == before


def test_stats_all_keeps_indexed_and_registered_empty_workspaces_distinct(
    tmp_path,
) -> None:
    index = tmp_path / 'index.db'
    _seed_index(index)

    payload = build_stats_snapshot(
        index,
        workspace_ids=('ws-a', 'ws-empty'),
        workspace_labels={'ws-a': 'alpha', 'ws-empty': 'empty'},
        scope='all',
    )

    by_id = {row['workspace_id']: row for row in payload['workspaces']}
    assert by_id['ws-a']['chunks'] == 1
    assert by_id['ws-b']['chunks'] == 1
    assert by_id['ws-empty']['chunks'] == 0
    assert payload['totals']['chunks'] == 2


def test_sources_snapshot_verifies_one_workspace(tmp_path) -> None:
    index = tmp_path / 'index.db'
    connection = connections.open_db(index)
    try:
        chunk_projection.init_schema(connection, embed_dim=3)
        ingestion_reports.begin_ingestion_report(
            connection,
            workspace_id='ws-a',
            admission_snapshot_sha256=None,
            ignore_sha256=None,
            source_manifest_sha256='a' * 64,
            enumeration_complete=True,
            enumeration_error=None,
            directories_seen=1,
            files_seen=1,
            prototype_fingerprint=None,
            embedder_fingerprint='model',
        )
        ingestion_reports.upsert_ingestion_entries(connection, (
            IngestionReportEntry(
                workspace_id='ws-a',
                entry_kind='admission',
                source_name='docs',
                source_path='docs/guide.md',
                origin='declared',
                verdict='admit',
                stage='declared',
                reason='declared source',
                input_content_sha256='b' * 64,
            ),
            IngestionReportEntry(
                workspace_id='ws-a',
                entry_kind='parser',
                source_name='docs',
                source_path='docs/guide.md',
                origin='declared',
                reason='chunks_emitted',
                parser_name='auto',
                parser_disposition='parsed',
                input_content_sha256='b' * 64,
                input_bytes=100,
                chunk_count=2,
            ),
        ))
        ingestion_reports.finalize_ingestion_report(connection, 'ws-a')
        connection.commit()
    finally:
        connection.close()

    payload = build_sources_snapshot(
        index,
        workspace_id='ws-a',
        workspace_label='alpha',
        source_path='docs/guide.md',
    )

    assert payload['workspace'] == 'alpha'
    assert payload['entry_scope'] == 'path'
    assert len(payload['entries']) == 2


def test_sources_snapshot_refuses_tampered_stored_evidence(tmp_path) -> None:
    index = tmp_path / 'index.db'
    connection = connections.open_db(index)
    try:
        chunk_projection.init_schema(connection, embed_dim=3)
        ingestion_reports.begin_ingestion_report(
            connection,
            workspace_id='ws-a',
            admission_snapshot_sha256=None,
            ignore_sha256=None,
            source_manifest_sha256='a' * 64,
            enumeration_complete=True,
            enumeration_error=None,
            directories_seen=1,
            files_seen=1,
            prototype_fingerprint=None,
            embedder_fingerprint='model',
        )
        ingestion_reports.upsert_ingestion_entries(connection, (
            IngestionReportEntry(
                workspace_id='ws-a',
                entry_kind='admission',
                source_name='docs',
                source_path='docs/guide.md',
                origin='declared',
                verdict='admit',
                stage='declared',
                reason='declared source',
                input_content_sha256='b' * 64,
            ),
            IngestionReportEntry(
                workspace_id='ws-a',
                entry_kind='parser',
                source_name='docs',
                source_path='docs/guide.md',
                origin='declared',
                reason='chunks_emitted',
                parser_name='auto',
                parser_disposition='parsed',
                input_content_sha256='b' * 64,
                input_bytes=100,
                chunk_count=1,
            ),
        ))
        ingestion_reports.finalize_ingestion_report(connection, 'ws-a')
        connection.execute(
            "UPDATE ingestion_report_entries SET reason = 'tampered' "
            "WHERE workspace_id = 'ws-a'",
        )
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(ReportError, match='could not be verified'):
        build_sources_snapshot(
            index,
            workspace_id='ws-a',
            workspace_label='alpha',
        )


@pytest.mark.parametrize('source_path', ['../outside.md', 'C:/outside.md', '/tmp/x'])
def test_sources_snapshot_rejects_non_relative_paths(tmp_path, source_path) -> None:
    with pytest.raises(ReportError, match='repository-relative'):
        build_sources_snapshot(
            tmp_path / 'missing.db',
            workspace_id='ws-a',
            workspace_label='alpha',
            source_path=source_path,
        )


def test_sources_snapshot_names_an_unrecorded_exact_path(tmp_path) -> None:
    index = tmp_path / 'index.db'
    connection = connections.open_db(index)
    try:
        chunk_projection.init_schema(connection, embed_dim=3)
        ingestion_reports.begin_ingestion_report(
            connection,
            workspace_id='ws-a',
            admission_snapshot_sha256=None,
            ignore_sha256=None,
            source_manifest_sha256='a' * 64,
            enumeration_complete=True,
            enumeration_error=None,
            directories_seen=0,
            files_seen=0,
            prototype_fingerprint=None,
            embedder_fingerprint='model',
        )
        ingestion_reports.finalize_ingestion_report(connection, 'ws-a')
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(ReportError, match='no stored source decision'):
        build_sources_snapshot(
            index,
            workspace_id='ws-a',
            workspace_label='alpha',
            source_path='docs\\missing.md',
        )


def test_memory_snapshot_contains_counts_but_no_record_content(tmp_path, monkeypatch) -> None:
    record = make_record('private durable sentence')
    store = SimpleNamespace(
        backend=SimpleNamespace(
            preview_record_population=lambda: SimpleNamespace(
                records=(record,),
                held_count=0,
                records_requiring_hold=0,
            ),
            event_count=lambda: 1,
        ),
    )
    monkeypatch.setattr(
        'daecore.observability.query_log.summarize_retrieval_activity',
        lambda **_kwargs: {
            'window_days': 30,
            'calls': 0,
            'generated_memory': {'delivered_rows': 0},
            'corpus': {'delivered_rows': 0},
        },
    )

    payload = build_memory_snapshot(
        store,
        index_path=tmp_path / 'missing.db',
        store_path=None,
    )

    assert payload['owned']['current'] == 1
    assert payload['history']['events'] == 1
    assert 'relationships' not in payload
    assert 'private durable sentence' not in repr(payload)


def test_memory_snapshot_counts_only_its_published_facts_in_one_pass(
    tmp_path,
    monkeypatch,
) -> None:
    now = datetime(2026, 8, 30, tzinfo=UTC)
    active = make_record(
        'active owned memory',
        content_types=['decision'],
        facet_posteriors={'decision': 0.99},
        classifier_version='classifier',
        tau_version='tau',
        facet_confidence=0.99,
        metadata={
            'annotations': [make_annotation(
                'A bounded additive note.', event_id=evt_ref('report annotation'), at='2026-08-30T00:00:00Z',
            )],
            'content_budget': {'truncated': True},
        },
    )
    dormant = make_record(
        'dormant owned memory',
        dormant_at=now - timedelta(days=1),
    )
    retired = make_record(
        'retired owned memory',
        superseded_by=active.id,
        invalid_at=now,
    )
    imported = make_record('withheld imported memory', origin=Origin.IMPORTED)
    records = (active, dormant, retired, imported)
    store = SimpleNamespace(
        backend=SimpleNamespace(
            preview_record_population=lambda: SimpleNamespace(
                records=records,
                held_count=2,
                records_requiring_hold=1,
            ),
            event_count=lambda: 7,
        ),
    )
    monkeypatch.setattr('daecore.time_utils.utc_now', lambda: now)
    monkeypatch.setattr(
        'daecore.memory.consent.filter_consent_eligible_records',
        lambda _records: [active, dormant, retired],
    )
    monkeypatch.setattr(
        'daecore.observability.query_log.summarize_retrieval_activity',
        lambda **_kwargs: {
            'window_days': 30,
            'calls': 0,
            'generated_memory': {'delivered_rows': 0},
            'corpus': {'delivered_rows': 0},
        },
    )
    store_path = tmp_path / 'store.enc'
    store_path.write_bytes(b'enc')

    payload = build_memory_snapshot(
        store,
        index_path=tmp_path / 'missing.db',
        store_path=store_path,
    )

    assert payload['owned'] == {
        'records': 3,
        'current': 2,
        'retired': 1,
        'active': 1,
        'dormant': 1,
    }
    assert payload['imported'] == {
        'records': 1,
        'current': 1,
        'retired': 0,
        'eligible_current': 0,
        'withheld_current': 1,
    }
    assert payload['history'] == {
        'events': 7,
        'retired_revisions': 1,
        'retired_with_successor': 1,
        'current_correction_results': 0,
        'annotated_records': 1,
    }
    assert payload['projection']['projectable_records'] == 2
    assert payload['safety'] == {
        'classification_pending': 2,
        'legacy_content_truncated': 1,
        'held_records': 2,
        'records_requiring_hold': 1,
    }
    assert payload['storage'] == {'name': 'store.enc', 'bytes': 3}


def test_memory_projection_facts_compare_identities_in_the_committed_wal(
    tmp_path, monkeypatch,
) -> None:
    from daecore.memory.index_projection import record_to_chunk

    index = tmp_path / 'index.db'
    connection = connections.open_db(index)
    try:
        chunk_projection.init_schema(connection, embed_dim=3)
        live = make_record('live projected memory')
        stale = make_record('stale projected memory')
        missing = make_record('missing projected memory')
        for ordinal, record in enumerate((live, stale), start=1):
            chunk_projection.upsert_memory_chunk(
                connection,
                chunk=record_to_chunk(record),
                embedding=[0.1, 0.2, 0.3],
                now_epoch=ordinal,
            )
        connection.commit()
        # The store projects the live and missing records; the index, still
        # open in its writer, holds the live and stale ones.
        store = SimpleNamespace(
            backend=SimpleNamespace(
                preview_record_population=lambda: SimpleNamespace(
                    records=(live, missing),
                    held_count=0,
                    records_requiring_hold=0,
                ),
                event_count=lambda: 0,
            ),
        )
        monkeypatch.setattr(
            'daecore.observability.query_log.summarize_retrieval_activity',
            lambda **_kwargs: {},
        )
        facts = build_memory_snapshot(store, index_path=index, store_path=None)
    finally:
        connection.close()

    assert facts['projection'] == {
        'projectable_records': 2,
        'indexed_rows': 2,
        'missing_from_index': 1,
        'extra_in_index': 1,
    }


def test_telemetry_defaults_to_a_read_only_thirty_day_window(monkeypatch) -> None:
    calls = {}

    def _read_entries(**kwargs):
        calls['read'] = kwargs
        return [], 0

    monkeypatch.setattr(
        'daecore.observability.query_log.read_entries',
        _read_entries,
    )
    monkeypatch.setattr(
        'daecore.observability.query_log.summarize_retrieval_activity',
        lambda _entries, **kwargs: {'window_days': kwargs['window_days']},
    )

    payload = build_telemetry_snapshot()

    assert payload['window'] == {'days': 30, 'all': False}
    assert calls['read']['include_archive'] is True


def test_telemetry_all_reads_archive_without_invoking_a_writer(monkeypatch) -> None:
    calls = {}

    def _read_entries(**kwargs):
        calls.update(kwargs)
        return [], 0

    monkeypatch.setattr(
        'daecore.observability.query_log.read_entries',
        _read_entries,
    )
    monkeypatch.setattr(
        'daecore.observability.query_log.summarize_retrieval_activity',
        lambda _entries, **kwargs: {'window_days': kwargs['window_days']},
    )

    payload = build_telemetry_snapshot(days=None)

    assert payload['window'] == {'days': None, 'all': True}
    assert calls == {'since': None, 'include_archive': True}


def test_telemetry_snapshot_never_publishes_raw_query_text(monkeypatch) -> None:
    secret = 'private exact query body'
    entries = [{
        'tool': 'recall',
        'query': secret,
        'ts': '2026-08-30T00:00:00Z',
        'recall_focus': 'general',
        'focus_explicit': False,
        'channel_status': {},
        'chunks': [],
    }]
    monkeypatch.setattr(
        'daecore.observability.query_log.read_entries',
        lambda **_kwargs: (entries, 1),
    )

    payload = build_telemetry_snapshot()

    assert secret not in repr(payload)
    assert payload['matching_calls'] == 1
    assert payload['routing']['total'] == 1
