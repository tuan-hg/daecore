"""Query telemetry keeps delivery semantics and rotated history intact."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from tests._helpers.query_log import channel_status, read_query_entries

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


def _result(chunk_id: str, *, shown: str = 'delivered') -> dict:
    return {
        'chunk_id': chunk_id,
        'source': 'generated_memory',
        'source_path': 'generated_memory',
        'score': 0.8,
        'shown': shown,
    }


def _logged(tmp_path, monkeypatch, **fields) -> dict:
    """Write one recall through the public writer and read back its stored entry."""
    from daecore.observability import query_log

    _pin_key()
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(tmp_path / 'queries.jsonl'))
    assert query_log.append_recall(**fields)
    (entry,), _total = read_query_entries()
    return entry


def test_chunk_count_excludes_computed_only_candidates(tmp_path, monkeypatch) -> None:
    entry = _logged(
        tmp_path, monkeypatch,
        tool='recall_memory',
        query='deployment failure',
        results=[
            _result('delivered', shown='delivered'),
            _result('dropped', shown='computed_only'),
            _result('also-delivered'),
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


def test_read_entries_includes_rotated_history(tmp_path, monkeypatch) -> None:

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

    entries, total = read_query_entries()

    assert total == 2
    assert [entry['id'] for entry in entries] == ['q-new', 'q-old']


def test_a_live_log_turns_over_before_the_recurring_check_has_too_much_to_open(tmp_path, monkeypatch) -> None:
    """That check opens every live record each 15 minutes. A compressed log as large as the others may grow
    would hold about four times as many."""
    from daecore.observability import query_log
    from daecore.observability.rotate import DEFAULT_MAX_BYTES

    _pin_key()
    path = tmp_path / 'queries.jsonl'
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(path))
    line = _sealed({'id': 'q-old'})
    path.write_text(line * (DEFAULT_MAX_BYTES // 2 // len(line)), encoding='utf-8', newline='\n')

    assert query_log.append_recall(tool='recall', query='next', results=[], duration_ms=1, channel_status=channel_status())

    assert len(path.read_text(encoding='utf-8').splitlines()) == 1
    assert path.with_suffix('.jsonl.1').exists()


def test_archive_holds_graduated_history_without_a_reset_path(
    tmp_path, monkeypatch,
) -> None:
    """Rotation graduates history and the read surface preserves both tiers."""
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

    assert read_query_entries() == ([recent], 1)
    from daecore.observability.semconv import verify_event_logs

    for _ in range(2):
        report = verify_event_logs(tmp_path, include_query_archive=True)
        assert report.ok and report.records_checked == 2 and report.files_checked == 2
    assert len(archive_segment_paths(path)) == 1
