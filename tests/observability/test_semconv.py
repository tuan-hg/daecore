"""Semantic event convention tests."""
from __future__ import annotations

import json


def _rows(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]


def test_registry_covers_current_event_surfaces() -> None:
    from daecore.observability.semconv import is_known_event, known_event_names

    assert 'read_audit' in known_event_names('mcp_events')
    assert 'mcp_tool_timed_out' in known_event_names('mcp_events')
    assert 'upgrade.installed' in known_event_names('daemon_events')
    assert 'native_memory_sync' in known_event_names('reindex_events')
    assert is_known_event('queries', 'query_recorded')
    assert is_known_event('adoption_ledger', 'adoption_session')


def test_append_event_drops_unknown_names_for_known_logs(tmp_path) -> None:
    from daecore.observability.event_log import append_event

    path = tmp_path / 'mcp_events.jsonl'

    assert append_event(path, 'read_audit_typo', 'info') is False
    assert not path.exists()

    assert append_event(
        path,
        'read_audit',
        'info',
        tool='recall_learnings',
        records_read=2,
        duration_ms=12.5,
    ) is True

    rows = _rows(path)
    assert len(rows) == 1
    assert rows[0]['kind'] == 'read_audit'


def test_append_reindex_event_wrapper_uses_semconv(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

    from daecore.observability.event_log import append_reindex_event

    assert append_reindex_event(
        'watcher_failed',
        'error',
        inserted=0,
        deleted=0,
        unchanged=0,
        chunk_count=0,
        error='observer thread terminated',
    ) is True

    rows = _rows(tmp_path / 'reindex_events.jsonl')
    assert rows[0]['kind'] == 'watcher_failed'


def test_query_log_validates_entries_before_append(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(tmp_path / 'queries.jsonl'))
    monkeypatch.setenv('DAECORE_EVAL_CANDIDATES_PATH', str(tmp_path / 'candidates.jsonl'))

    from daecore.observability import query_log

    entry_id = query_log.append_recall(
        tool='prepare_brief',
        query='event schema drift',
        results=[],
        duration_ms=3,
        cache_hit=False,
        max_results=5,
        agent_runtime='codex-cli',
        agent_session='sess-1',
    )

    assert entry_id is not None
    rows = _rows(tmp_path / 'queries.jsonl')
    assert rows[0]['tool'] == 'prepare_brief'
    assert rows[0]['chunks'] == []


def test_verify_event_logs_reports_unknown_and_invalid_rows(tmp_path) -> None:
    from daecore.observability.semconv import verify_event_logs

    (tmp_path / 'mcp_events.jsonl').write_text(
        json.dumps({
            'timestamp': '2026-05-26T00:00:00+00:00',
            'kind': 'read_audit_typo',
            'level': 'info',
        }) + '\n',
        encoding='utf-8',
    )
    (tmp_path / 'queries.jsonl').write_text(
        json.dumps({
            'id': 'q-1',
            'ts': '2026-05-26T00:00:00.000Z',
            'tool': 'prepare_brief',
            'query': 'missing chunks',
            'chunk_count': 0,
            'duration_ms': 1,
            'cache_hit': False,
        }) + '\n',
        encoding='utf-8',
    )

    report = verify_event_logs(tmp_path)

    assert not report.ok
    assert report.records_checked == 2
    assert {issue.code for issue in report.issues} == {
        'unknown_event_name',
        'missing_field',
    }
    assert {issue.file for issue in report.issues} == {
        'mcp_events.jsonl',
        'queries.jsonl',
    }
