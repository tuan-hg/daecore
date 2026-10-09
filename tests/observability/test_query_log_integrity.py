"""Query telemetry keeps delivery semantics and rotated history intact."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

TEST_KEY = b'k' * 32


def _pin_key() -> bytes:
    from daecore.observability.telemetry_seal import configure_telemetry_key

    configure_telemetry_key(TEST_KEY)
    return TEST_KEY


def _sealed(*entries: object) -> str:
    from daecore.observability.telemetry_seal import seal_line

    return ''.join(
        seal_line(json.dumps(entry), TEST_KEY) + '\n' for entry in entries
    )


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


def _logged(tmp_path, monkeypatch, **fields) -> dict:
    """Write one recall through the public writer and read back its stored entry."""
    from daecore.observability import query_log

    _pin_key()
    monkeypatch.setenv('DAECORE_QUERY_LOG', '1')
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(tmp_path / 'queries.jsonl'))
    assert query_log.append_recall(**fields)
    (entry,), _total = query_log.read_entries()
    return entry


def test_chunk_count_excludes_computed_only_candidates(tmp_path, monkeypatch) -> None:
    entry = _logged(
        tmp_path, monkeypatch,
        tool='recall_memory',
        query='deployment failure',
        results=[
            _result('delivered', shown='delivered'),
            _result('dropped', shown='computed_only'),
            _result('legacy-delivered'),
        ],
        duration_ms=1,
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


def test_incomplete_writer_does_not_claim_query_schema_v2(tmp_path, monkeypatch) -> None:
    entry = _logged(
        tmp_path, monkeypatch,
        tool='legacy_writer',
        query='only one channel is known',
        results=[_result('delivered')],
        duration_ms=1,
    )

    assert 'result_schema_version' not in entry
    assert 'channel_status' not in entry
    assert entry['chunks'][0]['shown'] == 'delivered'


def test_read_entries_includes_rotated_history(tmp_path, monkeypatch) -> None:
    from daecore.observability import query_log

    _pin_key()
    path = tmp_path / 'queries.jsonl'
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(path))
    older = {
        'id': 'q-old',
        'ts': '2026-07-27T00:00:00.000Z',
        'tool': 'recall_memory',
        'query': 'old',
        'chunk_count': 0,
        'duration_ms': 1,
        'chunks': [],
    }
    newer = {**older, 'id': 'q-new', 'ts': '2026-07-28T00:00:00.000Z', 'query': 'new'}
    path.with_suffix('.jsonl.1').write_text(_sealed(older), encoding='utf-8')
    path.write_text(_sealed(newer), encoding='utf-8')

    entries, total = query_log.read_entries()

    assert total == 2
    assert [entry['id'] for entry in entries] == ['q-new', 'q-old']


def test_ring_readers_never_accept_plaintext_lines(tmp_path, monkeypatch) -> None:
    """Sealed-only reading: plaintext in the ring is unreadable, not legacy."""
    from daecore.observability import query_log

    _pin_key()
    path = tmp_path / 'queries.jsonl'
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(path))
    sealed_entry = {
        'id': 'q-sealed',
        'ts': '2026-07-28T00:00:00.000Z',
        'tool': 'recall_memory',
        'query': 'sealed',
        'chunk_count': 0,
        'duration_ms': 1,
        'chunks': [],
    }
    plaintext_entry = {**sealed_entry, 'id': 'q-plaintext', 'query': 'plaintext'}
    path.write_text(
        json.dumps(plaintext_entry) + '\n' + _sealed(sealed_entry),
        encoding='utf-8',
    )

    entries, total = query_log.read_entries()

    assert total == 1
    assert [entry['id'] for entry in entries] == ['q-sealed']


def test_query_reader_skips_non_object_json(tmp_path, monkeypatch) -> None:
    from daecore.observability import query_log

    _pin_key()
    query_path = tmp_path / 'queries.jsonl'
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(query_path))
    valid_query = {
        'id': 'q-valid',
        'ts': '2026-07-28T00:00:00.000Z',
        'tool': 'recall_memory',
        'query': 'valid',
        'chunk_count': 0,
        'duration_ms': 1,
        'chunks': [],
    }
    undated_query = {
        **valid_query,
        'id': 'q-undated',
        'ts': None,
    }
    query_path.write_text(
        _sealed([], undated_query, valid_query),
        encoding='utf-8',
    )

    assert query_log.read_entries() == ([valid_query, undated_query], 2)


def test_source_filter_uses_delivered_rows_only(tmp_path, monkeypatch) -> None:
    from daecore.observability import query_log

    _pin_key()
    path = tmp_path / 'queries.jsonl'
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(path))
    entry = {
        'id': 'q-1',
        'ts': '2026-07-28T00:00:00.000Z',
        'tool': 'recall_risks',
        'query': 'deployment failure',
        'chunk_count': 1,
        'duration_ms': 1,
        'chunks': [
            {'chunk_id': 'shown', 'source': 'docs', 'shown': 'delivered'},
            {
                'chunk_id': 'cut',
                'source': 'generated_memory',
                'shown': 'computed_only',
            },
        ],
    }
    path.write_text(_sealed(entry), encoding='utf-8')

    assert query_log.read_entries(source='docs')[1] == 1
    assert query_log.read_entries(source='generated_memory') == ([], 0)


def test_archive_holds_graduated_history_without_a_reset_path(
    tmp_path, monkeypatch,
) -> None:
    """Rotation graduates history and the read surface preserves both tiers."""
    from daecore.observability import query_log
    from daecore.observability.telemetry_seal import (
        archive_sealed_segment,
        archive_segment_paths,
    )

    _pin_key()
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
        'chunks': [],
    }
    recent = {
        **old,
        'id': 'q-recent',
        'ts': now.isoformat().replace('+00:00', 'Z'),
        'query': 'recent',
    }
    graduating_roll = tmp_path / 'graduating-roll.jsonl'
    graduating_roll.write_text(_sealed(old), encoding='utf-8')
    archive_sealed_segment(graduating_roll, base_path=path)
    path.write_text(_sealed(recent), encoding='utf-8')

    assert query_log.read_entries() == ([recent], 1)
    entries, total = query_log.read_entries(include_archive=True)
    assert total == 2
    assert [entry['id'] for entry in entries] == ['q-recent', 'q-old']

    assert query_log.read_entries(include_archive=True) == (entries, 2)
    assert len(archive_segment_paths(path)) == 1


def test_read_entries_treats_legacy_naive_timestamps_as_utc(
    tmp_path, monkeypatch,
) -> None:
    from daecore.observability import query_log

    _pin_key()
    path = tmp_path / 'queries.jsonl'
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(path))
    recent_naive = {
        'id': 'q-naive',
        'ts': datetime.now(UTC).replace(tzinfo=None).isoformat(),
        'tool': 'recall_memory',
        'query': 'legacy naive timestamp',
        'chunk_count': 0,
        'duration_ms': 1,
        'chunks': [],
    }
    path.write_text(_sealed(recent_naive), encoding='utf-8')

    since = datetime.now(UTC) - timedelta(days=30)
    assert query_log.read_entries(since=since)[1] == 1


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
