"""Semantic conventions for MCP continuity episodes."""
from __future__ import annotations

from daecore.observability.semconv import known_event_names, validate_event_record


def test_registry_covers_all_continuity_phases() -> None:
    assert {
        "mcp_continuity.detached",
        "mcp_continuity.outage",
        "mcp_continuity.planned",
        "mcp_continuity.recovered",
    } <= known_event_names("mcp_events")


def test_planned_event_requires_explicit_maintenance_lineage() -> None:
    valid = {
        "timestamp": "2026-08-14T12:00:00Z",
        "kind": "mcp_continuity.planned",
        "level": "info",
        "correlation_id": "outage-episode-1",
        "maintenance_correlation_id": "maintenance-1",
        "reason": "daemon_closed",
    }
    assert validate_event_record("mcp_events", valid) == []

    invalid = dict(valid)
    invalid.pop("maintenance_correlation_id")
    assert [issue.field for issue in validate_event_record("mcp_events", invalid)] == [
        "maintenance_correlation_id"
    ]
