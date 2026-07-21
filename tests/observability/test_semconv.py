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
    from daecore.observability.semconv import LOG_SCHEMAS, is_known_event, known_event_names

    assert 'read_audit' in known_event_names('mcp_events')
    assert 'mcp_tool_timed_out' in known_event_names('mcp_events')
    assert 'update.installed' in known_event_names('daemon_events')
    assert {
        'maintenance.entered',
        'maintenance.fenced',
        'maintenance.cutover_started',
        'maintenance.rollback_started',
        'maintenance.recovery_adopted',
        'maintenance.recovery_blocked',
        'maintenance.verifying',
        'maintenance.reopened',
    } <= known_event_names('daemon_events')
    assert 'native_memory_sync' in known_event_names('reindex_events')
    assert is_known_event('queries', 'query_recorded')
    # The adoption ledger is a keyed materialized summary, not an event log.
    assert 'adoption_ledger' not in LOG_SCHEMAS


def test_maintenance_event_schema_requires_its_identity_fields() -> None:
    from daecore.observability.semconv import validate_event_record

    valid = {
        'timestamp': '2026-07-17T12:00:00Z',
        'kind': 'maintenance.fenced',
        'level': 'info',
        'operation': 'store restore',
        'posture': 'offline',
        'correlation_id': 'a' * 32,
        'frozen_identity_digest': 'b' * 64,
    }

    assert validate_event_record('daemon_events', valid) == []
    invalid = dict(valid)
    invalid.pop('frozen_identity_digest')
    assert [issue.code for issue in validate_event_record('daemon_events', invalid)] == [
        'missing_field'
    ]


def test_append_event_drops_unknown_names_for_known_logs(tmp_path) -> None:
    from daecore.observability.event_log import append_event

    path = tmp_path / 'mcp_events.jsonl'

    assert append_event(path, 'read_audit_typo', 'info') is False
    assert not path.exists()

    assert append_event(
        path,
        'read_audit',
        'info',
        tool='recall_risks',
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


def test_runtime_validation_rejects_retired_upgrade_name_even_before_cutover() -> None:
    from daecore.observability.semconv import validate_event_record

    issues = validate_event_record('daemon_events', {
        'timestamp': '2026-07-09T01:17:56Z',
        'kind': 'upgrade.installed',
        'level': 'info',
        'target_version': '0.1.0',
        'target_dir': '/opt/daecore/0.1.0',
    })

    assert [(issue.code, issue.event_name) for issue in issues] == [
        ('unknown_event_name', 'upgrade.installed'),
    ]


def test_verify_event_logs_tolerates_only_pre_cutover_upgrade_history(tmp_path) -> None:
    from daecore.observability.semconv import verify_event_logs

    rows = [
        {
            'timestamp': '2026-07-09T01:17:56Z',
            'kind': 'upgrade.installed',
            'level': 'info',
            'target_version': '0.1.0',
            'target_dir': '/opt/daecore/0.1.0',
        },
        {
            'timestamp': '2026-07-09T01:17:57Z',
            'kind': 'upgrade.installed',
            'level': 'info',
            'target_version': '0.1.0',
            'target_dir': '/opt/daecore/0.1.0',
        },
        {
            'timestamp': '2026-07-09T01:17:58Z',
            'kind': 'upgrade.installed',
            'level': 'info',
            'target_version': '0.1.0',
            'target_dir': '/opt/daecore/0.1.0',
        },
    ]
    (tmp_path / 'daemon_events.jsonl').write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )

    report = verify_event_logs(tmp_path)

    assert report.verified_at is not None
    assert [issue.event_timestamp for issue in report.issues] == [
        '2026-07-09T01:17:57Z',
        '2026-07-09T01:17:58Z',
    ]
    assert all(issue.code == 'unknown_event_name' for issue in report.issues)
    assert report.to_dict()['verified_at'] == report.verified_at


def test_verify_event_logs_does_not_tolerate_unprovable_upgrade_history(tmp_path) -> None:
    from daecore.observability.semconv import verify_event_logs

    rows = [
        {
            'kind': 'upgrade.installed',
            'level': 'info',
            'target_version': '0.1.0',
            'target_dir': '/opt/daecore/0.1.0',
        },
        {
            'timestamp': 'not-a-timestamp',
            'kind': 'upgrade.installed',
            'level': 'info',
            'target_version': '0.1.0',
            'target_dir': '/opt/daecore/0.1.0',
        },
    ]
    (tmp_path / 'daemon_events.jsonl').write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )

    report = verify_event_logs(tmp_path)

    assert [issue.code for issue in report.issues].count('unknown_event_name') == 2
    unknowns = [issue for issue in report.issues if issue.code == 'unknown_event_name']
    assert [issue.event_timestamp for issue in unknowns] == [None, 'not-a-timestamp']


def test_pre_cutover_upgrade_history_still_validates_payload(tmp_path) -> None:
    from daecore.observability.semconv import verify_event_logs

    (tmp_path / 'daemon_events.jsonl').write_text(
        json.dumps({
            'timestamp': '2026-07-09T01:17:56Z',
            'kind': 'upgrade.installed',
            'level': 'info',
            'target_version': '0.1.0',
        }) + '\n',
        encoding='utf-8',
    )

    report = verify_event_logs(tmp_path)

    assert [(issue.code, issue.field, issue.event_name) for issue in report.issues] == [
        ('missing_field', 'target_dir', 'upgrade.installed'),
    ]
