from __future__ import annotations


def test_generic_event_logs_accept_optional_correlation_fields():
    from daecore.observability.semconv import validate_event_record

    issues = validate_event_record(
        "mcp_events",
        {
            "timestamp": "2026-05-26T00:00:00Z",
            "kind": "read_audit",
            "level": "info",
            "correlation_id": "corr-1",
            "causality_parent_event_id": "evt-0",
        },
    )

    assert issues == []


def test_generic_event_logs_reject_non_string_correlation_fields():
    from daecore.observability.semconv import validate_event_record

    issues = validate_event_record(
        "daemon_events",
        {
            "timestamp": "2026-05-26T00:00:00Z",
            "kind": "update.installed",
            "level": "info",
            "target_version": "0.1.0",
            "target_dir": "/tmp/daecore",
            "correlation_id": 123,
        },
    )

    assert any(issue.field == "correlation_id" and issue.code == "invalid_type" for issue in issues)
