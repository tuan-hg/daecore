"""Query telemetry keeps delivery semantics and rotated history intact."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta


def _result(chunk_id: str, *, shown: str | None = None) -> dict:
    row = {
        'chunk_id': chunk_id,
        'source': 'generated_memory',
        'source_path': 'generated_memory',
        'score': 0.8,
    }
    if shown is not None:
        row['shown'] = shown
    return row


def test_chunk_count_excludes_computed_only_candidates() -> None:
    from daecore.observability.query_log import _build_entry

    entry = _build_entry(
        tool='recall_memory',
        query='deployment failure',
        results=[
            _result('delivered', shown='delivered'),
            _result('dropped', shown='computed_only'),
            _result('legacy-delivered'),
        ],
        duration_ms=1,
        cache_hit=False,
        max_results=5,
        channel_status={
            'corpus': {
                'attempted': False,
                'delivered_rows': 0,
                'computed_only_rows': 0,
                'degraded': False,
            },
            'memory': {
                'attempted': True,
                'delivered_rows': 2,
                'computed_only_rows': 1,
                'degraded': False,
            },
        },
    )

    assert entry['chunk_count'] == 2
    assert len(entry['chunks']) == 3
    assert all(chunk['shown'] for chunk in entry['chunks'])
    assert entry['result_schema_version'] == 2
    assert entry['channel_status']['memory']['delivered_rows'] == 2


def test_incomplete_writer_does_not_claim_query_schema_v2() -> None:
    from daecore.observability.query_log import _build_entry

    entry = _build_entry(
        tool='legacy_writer',
        query='only one channel is known',
        results=[_result('delivered')],
        duration_ms=1,
        cache_hit=False,
    )

    assert 'result_schema_version' not in entry
    assert 'channel_status' not in entry
    assert entry['chunks'][0]['shown'] == 'delivered'


def test_eval_candidate_signals_use_delivered_rows_only() -> None:
    from daecore.observability.eval_candidates import _build_eval_candidate

    entry = {
        'id': 'q-1',
        'ts': '2026-07-28T00:00:00.000Z',
        'tool': 'recall_memory',
        'query': 'deployment failure',
        'chunk_count': 1,
        'max_results': 5,
        'duration_ms': 1,
        'cache_hit': False,
        'chunks': [
            _result('delivered', shown='delivered'),
            _result('dropped', shown='computed_only'),
        ],
    }

    candidate = _build_eval_candidate(entry)

    assert candidate is not None
    assert [row['chunk_id'] for row in candidate['returned_chunks']] == ['delivered']
    underfilled = next(
        signal for signal in candidate['signals']
        if signal['reason'] == 'underfilled_results'
    )
    assert underfilled['value'] == 1


def test_read_entries_includes_rotated_history(tmp_path, monkeypatch) -> None:
    from daecore.observability import query_log

    path = tmp_path / 'queries.jsonl'
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(path))
    older = {
        'id': 'q-old',
        'ts': '2026-07-27T00:00:00.000Z',
        'tool': 'recall_memory',
        'query': 'old',
        'chunk_count': 0,
        'duration_ms': 1,
        'cache_hit': False,
        'chunks': [],
    }
    newer = {**older, 'id': 'q-new', 'ts': '2026-07-28T00:00:00.000Z', 'query': 'new'}
    path.with_suffix('.jsonl.1').write_text(json.dumps(older) + '\n', encoding='utf-8')
    path.write_text(json.dumps(newer) + '\n', encoding='utf-8')

    entries, total = query_log.read_entries()

    assert total == 2
    assert [entry['id'] for entry in entries] == ['q-new', 'q-old']


def test_query_and_candidate_readers_skip_non_object_json(
    tmp_path, monkeypatch,
) -> None:
    from daecore.observability import eval_candidates, query_log

    query_path = tmp_path / 'queries.jsonl'
    candidate_path = tmp_path / 'eval_candidates.jsonl'
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(query_path))
    monkeypatch.setenv('DAECORE_EVAL_CANDIDATES_PATH', str(candidate_path))
    valid_query = {
        'id': 'q-valid',
        'ts': '2026-07-28T00:00:00.000Z',
        'tool': 'recall_memory',
        'query': 'valid',
        'chunk_count': 0,
        'duration_ms': 1,
        'cache_hit': False,
        'chunks': [],
    }
    undated_query = {
        **valid_query,
        'id': 'q-undated',
        'ts': None,
    }
    valid_candidate = {
        'id': 'ec-valid',
        'state': 'candidate',
        'ts': '2026-07-28T00:00:00.000Z',
        'last_seen': '2026-07-28T01:00:00.000Z',
    }
    query_path.write_text(
        '[]\n' + json.dumps(undated_query) + '\n'
        + json.dumps(valid_query) + '\n',
        encoding='utf-8',
    )
    candidate_path.write_text(
        '"not-an-object"\n' + json.dumps(valid_candidate) + '\n',
        encoding='utf-8',
    )

    assert query_log.read_entries() == ([valid_query, undated_query], 2)
    assert eval_candidates.read_eval_candidates() == ([valid_candidate], 1)


def test_source_filter_uses_delivered_rows_only(tmp_path, monkeypatch) -> None:
    from daecore.observability import query_log

    path = tmp_path / 'queries.jsonl'
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(path))
    entry = {
        'id': 'q-1',
        'ts': '2026-07-28T00:00:00.000Z',
        'tool': 'recall_risks',
        'query': 'deployment failure',
        'chunk_count': 1,
        'duration_ms': 1,
        'cache_hit': False,
        'chunks': [
            {'chunk_id': 'shown', 'source': 'docs', 'shown': 'delivered'},
            {
                'chunk_id': 'cut',
                'source': 'generated_memory',
                'shown': 'computed_only',
            },
        ],
    }
    path.write_text(json.dumps(entry) + '\n', encoding='utf-8')

    assert query_log.read_entries(source='docs')[1] == 1
    assert query_log.read_entries(source='generated_memory') == ([], 0)


def test_eval_candidates_sort_by_last_observation(tmp_path, monkeypatch) -> None:
    from daecore.observability import eval_candidates

    path = tmp_path / 'eval_candidates.jsonl'
    monkeypatch.setenv('DAECORE_EVAL_CANDIDATES_PATH', str(path))
    recurrent = {
        'id': 'ec-recurrent',
        'state': 'candidate',
        'ts': '2026-07-01T00:00:00.000Z',
        'last_seen': '2026-07-28T02:00:00.000Z',
    }
    newly_created = {
        'id': 'ec-new',
        'state': 'candidate',
        'ts': '2026-07-27T00:00:00.000Z',
        'last_seen': '2026-07-27T00:00:00.000Z',
    }
    path.write_text(
        json.dumps(recurrent) + '\n' + json.dumps(newly_created) + '\n',
        encoding='utf-8',
    )

    entries, total = eval_candidates.read_eval_candidates()

    assert total == 2
    assert [entry['id'] for entry in entries] == ['ec-recurrent', 'ec-new']


def test_prune_and_truncate_cover_rotated_history(tmp_path, monkeypatch) -> None:
    from daecore.observability import query_log

    path = tmp_path / 'queries.jsonl'
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(path))
    now = datetime.now(UTC)
    old = {
        'id': 'q-old',
        'ts': (now - timedelta(days=60)).isoformat().replace('+00:00', 'Z'),
        'tool': 'recall_memory',
        'query': 'old',
        'chunk_count': 0,
        'duration_ms': 1,
        'cache_hit': False,
        'chunks': [],
    }
    recent = {
        **old,
        'id': 'q-recent',
        'ts': now.isoformat().replace('+00:00', 'Z'),
        'query': 'recent',
    }
    roll = path.with_suffix('.jsonl.1')
    roll.write_text(
        json.dumps(old) + '\n' + json.dumps(recent) + '\n',
        encoding='utf-8',
    )
    path.write_text('', encoding='utf-8')

    assert query_log.prune_stale(retention_days=30) == 1
    entries, total = query_log.read_entries()
    assert total == 1
    assert entries[0]['id'] == 'q-recent'

    assert query_log.truncate() is True
    assert query_log.read_entries() == ([], 0)
    assert not roll.exists()


def test_prune_treats_legacy_naive_timestamps_as_utc(
    tmp_path, monkeypatch,
) -> None:
    from daecore.observability import query_log

    path = tmp_path / 'queries.jsonl'
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(path))
    recent_naive = {
        'id': 'q-naive',
        'ts': datetime.now(UTC).replace(tzinfo=None).isoformat(),
        'tool': 'recall_memory',
        'query': 'legacy naive timestamp',
        'chunk_count': 0,
        'duration_ms': 1,
        'cache_hit': False,
        'chunks': [],
    }
    path.write_text(json.dumps(recent_naive) + '\n', encoding='utf-8')

    assert query_log.prune_stale(retention_days=30) == 0
    assert query_log.read_entries()[1] == 1


def test_retrieval_activity_summary_separates_delivery_and_coverage() -> None:
    from daecore.observability.query_log import summarize_retrieval_activity

    entries = [
        {
            'id': 'q-new',
            'ts': '2026-07-28T00:00:00.000Z',
            'result_schema_version': 2,
            'channel_status': {
                'corpus': {
                    'attempted': True,
                    'delivered_rows': 1,
                    'computed_only_rows': 0,
                    'degraded': True,
                },
                'memory': {
                    'attempted': True,
                    'delivered_rows': 1,
                    'computed_only_rows': 1,
                    'degraded': False,
                },
            },
            'chunks': [
                {
                    'chunk_id': 'm1',
                    'memory_id': 'm1',
                    'source': 'generated_memory',
                    'shown': 'delivered',
                },
                {
                    'chunk_id': 'm2',
                    'memory_id': 'm2',
                    'source': 'generated_memory',
                    'shown': 'computed_only',
                },
                {'chunk_id': 'c1', 'source': 'docs'},
            ],
        },
        {
            'id': 'q-legacy',
            'ts': '2026-07-27T00:00:00.000Z',
            'chunks': [
                {
                    'chunk_id': 'm1',
                    'memory_id': 'm1',
                    'source': 'generated_memory',
                },
            ],
        },
    ]

    summary = summarize_retrieval_activity(
        entries,
        window_days=30,
        now=datetime(2026, 7, 28, 12, tzinfo=UTC),
    )

    assert summary['calls'] == 2
    assert summary['complete_disposition_calls'] == 1
    assert summary['legacy_incomplete_calls'] == 1
    assert summary['generated_memory'] == {
        'delivered_rows': 2,
        'computed_only_rows': 1,
        'legacy_unlabeled_rows': 1,
        'distinct_delivered_records': 1,
        'calls_with_delivered_rows': 2,
    }
    assert summary['corpus']['delivered_rows'] == 1
    assert summary['channel_health'] == {
        'memory_attempted_calls': 1,
        'memory_degraded_calls': 0,
        'corpus_attempted_calls': 1,
        'corpus_degraded_calls': 1,
    }


def test_maintenance_summary_excludes_computed_only_rows(
    tmp_path, monkeypatch,
) -> None:
    from daecore.agentic.maintenance import _query_log_summary

    path = tmp_path / 'queries.jsonl'
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(path))
    entry = {
        'id': 'q-1',
        'ts': '2026-07-28T00:00:00.000Z',
        'tool': 'recall_risks',
        'query': 'deployment failure',
        'chunk_count': 1,
        'duration_ms': 1,
        'cache_hit': False,
        'chunks': [
            {
                'chunk_id': 'shown',
                'source': 'decisions',
                'source_path': 'docs/architecture.md',
                'shown': 'delivered',
            },
            {
                'chunk_id': 'cut',
                'source': 'generated_memory',
                'source_path': 'generated_memory',
                'shown': 'computed_only',
            },
        ],
    }
    path.write_text(json.dumps(entry) + '\n', encoding='utf-8')

    summary = _query_log_summary()

    assert summary['recalled_sources'] == {'decisions': 1}
