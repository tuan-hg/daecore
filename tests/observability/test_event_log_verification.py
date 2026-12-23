"""Reading whole event logs back: unknown, invalid, sealed, rotated and retained lines."""
from __future__ import annotations

import json

from tests._helpers.query_log import channel_status
from tests._helpers.sealed_logs import pin_telemetry_key, sealed_line


def test_current_event_writers_pass_whole_home_verification(
    tmp_path, monkeypatch,
) -> None:
    """The CI contract is non-empty and uses the real writers and verifier."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(tmp_path / 'queries.jsonl'))
    pin_telemetry_key()

    from daecore.observability.event_log import append_event, append_reindex_event
    from daecore.observability.query_log import append_recall
    from daecore.observability.semconv import verify_event_logs

    assert append_event(
        tmp_path / 'mcp_events.jsonl',
        'read_audit',
        'info',
        tool='recall',
        records_read=1,
        duration_ms=2.0,
    )
    assert append_recall(
        tool='recall',
        query='current event contract',
        results=[],
        duration_ms=3,
        max_results=5,
        agent_runtime='contract-test',
        agent_session='session-1',
        channel_status=channel_status(),
    )
    assert append_reindex_event(
        'watcher_failed',
        'error',
        inserted=0,
        deleted=0,
        unchanged=0,
        chunk_count=0,
        error='contract probe',
    )

    report = verify_event_logs(tmp_path)

    assert report.ok, report.issues
    assert report.files_checked == 3
    assert report.records_checked == 3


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
        sealed_line({
            'id': 'q-1',
            'ts': '2026-05-26T00:00:00.000Z',
            'tool': 'prepare_brief',
            'query': 'missing chunks',
            'chunk_count': 0,
            'duration_ms': 1,
        }),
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


def test_verify_event_logs_flags_unreadable_sealed_telemetry(tmp_path) -> None:
    """Plaintext in a sealed log is unreadable evidence, never quietly parsed;
    a missing key reports the whole file as unverified rather than invalid."""
    from daecore.observability.semconv import verify_event_logs
    from daecore.observability.telemetry_seal import configure_telemetry_key

    pin_telemetry_key()
    (tmp_path / 'queries.jsonl').write_text(
        json.dumps({'id': 'q-plaintext'}) + '\n',
        encoding='utf-8',
    )

    report = verify_event_logs(tmp_path)
    assert {issue.code for issue in report.issues} == {'unreadable_sealed_line'}

    configure_telemetry_key(None)
    report = verify_event_logs(tmp_path)
    assert {issue.code for issue in report.issues} == {'telemetry_key_unavailable'}
    assert report.records_checked == 0


def test_verify_event_logs_checks_rotated_segments(tmp_path) -> None:
    from daecore.observability.semconv import verify_event_logs

    (tmp_path / 'mcp_events.jsonl').write_text(
        json.dumps({
            'timestamp': '2026-07-28T00:00:01Z',
            'kind': 'read_audit',
            'level': 'info',
        }) + '\n',
        encoding='utf-8',
    )
    (tmp_path / 'mcp_events.jsonl.1').write_text(
        '{not-json}\n',
        encoding='utf-8',
    )

    report = verify_event_logs(tmp_path)

    assert report.files_checked == 2
    assert report.records_checked == 2
    assert [(issue.code, issue.file, issue.line) for issue in report.issues] == [
        ('invalid_json', 'mcp_events.jsonl.1', 1),
    ]


def test_verify_event_logs_rejects_retired_upgrade_history(tmp_path) -> None:
    from daecore.observability.semconv import verify_event_logs

    (tmp_path / 'daemon_events.jsonl').write_text(
        json.dumps({
            'timestamp': '2026-07-09T01:17:56Z',
            'kind': 'upgrade.installed',
            'level': 'info',
            'target_version': '0.1.0',
            'target_dir': '/opt/daecore/0.1.0',
        }) + '\n',
        encoding='utf-8',
    )

    report = verify_event_logs(tmp_path)

    assert [(issue.code, issue.event_name) for issue in report.issues] == [
        ('unknown_event_name', 'upgrade.installed'),
    ]


def test_retained_worker_busy_events_still_pass_log_verification(tmp_path):
    from daecore.observability.semconv import verify_event_logs

    row = {'timestamp': '2026-10-29T00:00:00Z', 'kind': 'mcp_tool_busy', 'level': 'error',
           'tool': 'recall', 'client_id': 'previous-runtime', 'active_timed_workers': 4}
    (tmp_path / 'mcp_events.jsonl.1').write_text(json.dumps(row) + '\n', encoding='utf-8')
    report = verify_event_logs(tmp_path)
    assert report.ok and report.records_checked == 1


def test_a_line_nested_too_deeply_to_decode_is_reported_and_the_next_one_still_checked(tmp_path):
    from daecore.observability.semconv import verify_event_logs
    from tests._helpers.deep_json import undecodable_nesting

    deep = '{"kind": "lifecycle.started", "x": ' + undecodable_nesting() + '}'
    row = {'timestamp': '2026-11-12T00:00:00Z', 'kind': 'code_references.round_unfinished', 'level': 'info',
           'reason': 'cancelled'}
    (tmp_path / 'daemon_events.jsonl').write_text(deep + '\n' + json.dumps(row) + '\n', encoding='utf-8')
    report = verify_event_logs(tmp_path)
    assert [(issue.code, issue.line) for issue in report.issues] == [('invalid_json', 1)]
    assert report.records_checked == 2
