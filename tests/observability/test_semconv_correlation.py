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
            "kind": "upgrade.installed",
            "level": "info",
            "target_version": "0.1.0",
            "target_dir": "/tmp/daecore",
            "correlation_id": 123,
        },
    )

    assert any(issue.field == "correlation_id" and issue.code == "invalid_type" for issue in issues)


def test_archon_schema_declares_correlation_fields():
    """F2: archon LogSchema must declare both correlation fields in base_optional.

    These fields are optional in v1 and become required when Archon
    ships LayerEvent per DEC-14.11.  The schema-membership
    assertion is the load-bearing check; validate_event_record alone cannot
    distinguish "field accepted as unknown extra" from "field declared optional".
    """
    from daecore.observability.semconv import LOG_SCHEMAS

    archon_optional = LOG_SCHEMAS["archon"].base_optional
    assert "correlation_id" in archon_optional, (
        "archon LogSchema missing 'correlation_id' in base_optional (F2 / DEC-14.11)"
    )
    assert "causality_parent_event_id" in archon_optional, (
        "archon LogSchema missing 'causality_parent_event_id' in base_optional (F2 / DEC-14.11)"
    )


def test_adoption_ledger_schema_declares_correlation_fields():
    """F2: adoption_ledger LogSchema must declare both correlation fields in base_optional.

    Mirrors the archon assertion; both schemas were missing the wiring that the
    other four log surfaces (mcp_events, daemon_events, reindex_events, queries)
    already had.
    """
    from daecore.observability.semconv import LOG_SCHEMAS

    al_optional = LOG_SCHEMAS["adoption_ledger"].base_optional
    assert "correlation_id" in al_optional, (
        "adoption_ledger LogSchema missing 'correlation_id' in base_optional (F2 / DEC-14.11)"
    )
    assert "causality_parent_event_id" in al_optional, (
        "adoption_ledger LogSchema missing 'causality_parent_event_id' in base_optional (F2 / DEC-14.11)"
    )


def test_archon_accepts_correlation_fields_at_runtime():
    """F2: runtime validation accepts optional correlation fields on archon records."""
    from daecore.observability.semconv import validate_event_record

    issues = validate_event_record(
        "archon",
        {
            "schema_version": 1,
            "kind": "inspect_invoked",
            "created_at": "2026-05-26T00:00:00Z",
            "subcommand": "forget",
            "args": {},
            "operator": "operator",
            "cwd": "/tmp",
            "correlation_id": "corr-archon-1",
            "causality_parent_event_id": "evt-parent-0",
        },
    )

    assert issues == []


def test_adoption_ledger_accepts_correlation_fields_at_runtime():
    """F2: runtime validation accepts optional correlation fields on adoption_ledger records."""
    from daecore.observability.semconv import validate_event_record

    issues = validate_event_record(
        "adoption_ledger",
        {
            "session_id": "sess-1",
            "ts": "2026-05-26T00:00:00Z",
            "total_tool_calls": 10,
            "edits": 2,
            "recall_calls": 3,
            "remember_calls": 1,
            "prepare_context_calls": 0,
            "correlation_id": "corr-ledger-1",
            "causality_parent_event_id": "evt-ledger-0",
        },
    )

    assert issues == []
