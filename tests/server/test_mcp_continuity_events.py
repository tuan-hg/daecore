"""Durable MCP continuity events retain phase-specific identity."""
import json

import pytest

from daecore.observability.mcp_connections import ContinuityKind, record_continuity_event


def test_continuity_events_share_episode_identity(monkeypatch, tmp_path):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))

    assert record_continuity_event(
        ContinuityKind.PLANNED,
        correlation_id="episode-1",
        maintenance_correlation_id="maintenance-1",
        reason="daemon_closed",
    )
    assert record_continuity_event(
        ContinuityKind.RECOVERED,
        correlation_id="episode-1",
    )

    events = [
        json.loads(line)
        for line in (tmp_path / "mcp_events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [event["kind"] for event in events] == [
        "mcp_continuity.planned",
        "mcp_continuity.recovered",
    ]


def test_planned_event_rejects_missing_maintenance_identity(monkeypatch, tmp_path):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))

    with pytest.raises(ValueError, match="maintenance correlation"):
        record_continuity_event(
            ContinuityKind.PLANNED,
            correlation_id="episode-1",
            reason="daemon_closed",
        )

    assert not (tmp_path / "mcp_events.jsonl").exists()
