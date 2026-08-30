from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore import storage
from daecore.memory.coordinates import Origin
from daecore.memory.graph import memory_graph_summary
from daecore.memory.schema import MemoryEdge, memory_edge_id
from daecore.reports import (
    ReportError,
    build_memory_snapshot,
    build_sources_snapshot,
    build_stats_snapshot,
    build_telemetry_snapshot,
)
from daecore.reports.snapshots import _index_memory_facts
from daecore.storage.ingestion_reports import IngestionReportEntry
from tests._helpers.chunks import projected_chunk
from tests._helpers.evidence_ids import evt_ref
from tests._helpers.records import make_record


def _seed_index(path) -> None:
    connection = storage.open_db(path)
    try:
        storage.init_schema(connection, embed_dim=3)
        for index, workspace_id in enumerate(('ws-a', 'ws-b'), start=1):
            storage.insert_chunk(
                connection,
                chunk=projected_chunk(
                    f'workspace {index} evidence',
                    workspace_id=workspace_id,
                    source_path=f'docs/{index}.md',
                ),
                embedding=[0.1, 0.2, 0.3],
                now_epoch=index,
            )
        storage.set_meta(connection, 'schema_version', str(storage.SCHEMA_VERSION))
        storage.set_meta(connection, 'indexed_at', '2026-08-30T00:00:00Z')
        connection.commit()
    finally:
        connection.close()


def test_stats_snapshot_scopes_one_workspace_without_mutating_index(tmp_path) -> None:
    index = tmp_path / 'index.db'
    _seed_index(index)
    before = index.stat().st_mtime_ns

    payload = build_stats_snapshot(
        index,
        workspace_ids=('ws-a',),
        workspace_labels={'ws-a': 'alpha'},
        scope='workspace',
    )

    assert payload['totals']['chunks'] == 1
    assert payload['workspaces'][0]['workspace'] == 'alpha'
    assert payload['workspaces'][0]['by_source'] == [
        {'source': 'lessons', 'chunks': 1},
    ]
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
    connection = storage.open_db(index)
    try:
        storage.init_schema(connection, embed_dim=3)
        storage.begin_ingestion_report(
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
        storage.upsert_ingestion_entries(connection, (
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
        storage.finalize_ingestion_report(connection, 'ws-a')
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
    connection = storage.open_db(index)
    try:
        storage.init_schema(connection, embed_dim=3)
        storage.begin_ingestion_report(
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
        storage.upsert_ingestion_entries(connection, (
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
        storage.finalize_ingestion_report(connection, 'ws-a')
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
    connection = storage.open_db(index)
    try:
        storage.init_schema(connection, embed_dim=3)
        storage.begin_ingestion_report(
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
        storage.finalize_ingestion_report(connection, 'ws-a')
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
        list_edges=lambda: [],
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
            'annotations': [{
                'event_id': evt_ref('report annotation'),
                'content': 'A bounded additive note.',
                'evidence_refs': [],
                'runtime': 'test',
                'at': '2026-08-30T00:00:00Z',
            }],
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
        superseded_at=now,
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
        list_edges=lambda: [],
    )
    monkeypatch.setattr('daecore.time_utils.utc_now', lambda: now)
    monkeypatch.setattr(
        'daecore.sync.consent.filter_consent_eligible_records',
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


def test_memory_graph_summary_counts_only_current_connected_records() -> None:
    first = make_record('first graph record')
    second = make_record('second graph record')
    third = make_record('third graph record')
    retired = make_record(
        'retired graph record',
        superseded_by=first.id,
        superseded_at=datetime(2026, 8, 30, tzinfo=UTC),
    )

    def edge(left, right, *, count=1):
        return MemoryEdge(
            id=memory_edge_id(left.id, right.id),
            source_id=left.id,
            target_id=right.id,
            activation_count=count,
        )

    summary = memory_graph_summary(
        (first, second, third, retired),
        (
            edge(first, second, count=2),
            edge(second, third),
            edge(first, retired, count=3),
        ),
        min_count=2,
    )

    assert summary == {'edges': 2, 'clusters': 1, 'largest_cluster': 2}


def test_memory_projection_facts_compare_identities_in_the_committed_wal(
    tmp_path,
) -> None:
    from daecore.memory.index_projection import record_to_chunk

    index = tmp_path / 'index.db'
    connection = storage.open_db(index)
    try:
        storage.init_schema(connection, embed_dim=3)
        live = make_record('live projected memory')
        stale = make_record('stale projected memory')
        missing = make_record('missing projected memory')
        for ordinal, record in enumerate((live, stale), start=1):
            storage.upsert_memory_chunk(
                connection,
                chunk=record_to_chunk(record),
                embedding=[0.1, 0.2, 0.3],
                now_epoch=ordinal,
            )
        connection.commit()

        facts = _index_memory_facts(
            index,
            projectable_ids={live.id, missing.id},
        )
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
