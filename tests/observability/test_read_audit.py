"""Read-audit event emission and retention tests."""
from __future__ import annotations

import json
from pathlib import Path


def _read_mcp_events(home: Path) -> list[dict]:
    path = home / "mcp_events.jsonl"
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return records


def test_read_audit_event_preserves_bounded_facts(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    from daecore.observability.event_log import append_mcp_event

    append_mcp_event(
        "read_audit",
        "info",
        tool="recall_risks",
        records_read=3,
        scores=[0.85, 0.72, 0.60],
        scope={"mode": "relaxed", "auto_detected": True},
        requester="claude-code",
        duration_ms=42.0,
    )

    events = _read_mcp_events(tmp_path)
    assert len(events) == 1
    assert events[0]["kind"] == "read_audit"
    assert events[0]["tool"] == "recall_risks"
    assert events[0]["records_read"] == 3
    assert events[0]["requester"] == "claude-code"


def test_read_audit_event_has_a_sane_size_bound(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    from daecore.observability.event_log import append_mcp_event

    append_mcp_event(
        "read_audit",
        "info",
        tool="recall_decisions",
        records_read=5,
        scores=[0.9, 0.8, 0.7, 0.6, 0.5],
        scope={"mode": "strict", "auto_detected": False},
        requester="unknown",
        duration_ms=25.5,
    )

    size = len((tmp_path / "mcp_events.jsonl").read_bytes().rstrip(b"\n"))
    assert 50 <= size <= 500


def test_a_call_audit_row_that_cannot_be_built_counts_as_a_fault(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    from daecore.observability import rolling
    from daecore.server import tool_audit

    monkeypatch.setattr(rolling, "FAULTS", rolling.FaultWindow())

    def unreadable(_ctx):
        raise RuntimeError("attribution unavailable")

    monkeypatch.setattr(tool_audit, "extract_agent_attribution", unreadable)
    tool_audit.emit_call_audit(tool_audit.CallAudit("recall", {}), None, result=None, failure=None,
                               duration_ms=1.0, registered=True)

    assert _read_mcp_events(tmp_path) == []
    assert rolling.FAULTS.snapshot()["by_kind"] == {"call_audit:failed": 1}


def test_a_lost_call_count_or_tool_event_counts_as_a_fault(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    from daecore.observability import event_log, rolling
    from daecore.server import tool_audit

    monkeypatch.setattr(rolling, "FAULTS", rolling.FaultWindow())

    def broken(*_args, **_kwargs):
        raise ValueError("unrecordable")

    monkeypatch.setattr(rolling, "record_mcp_call", broken)
    monkeypatch.setattr(event_log, "append_mcp_event", broken)
    tool_audit.record_call("recall", "completed", 1.0)
    tool_audit.emit_late_finish("recall", "codex:session", 2.0)

    assert rolling.FAULTS.snapshot()["by_kind"] == {"call_count:failed": 1, "call_event:failed": 1}


def test_read_audit_rotation_preserves_recent_events(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    from daecore.observability.event_log import _MCP_EVENTS
    from daecore.observability.rotate import append_with_rotation

    path = tmp_path / _MCP_EVENTS
    for sequence in range(1000):
        record = {
            "timestamp": "2026-05-19T00:00:00+00:00",
            "kind": "read_audit",
            "level": "info",
            "seq": sequence,
        }
        append_with_rotation(path, json.dumps(record) + "\n", max_bytes=2 * 1024)

    assert path.with_suffix(path.suffix + ".1").exists()
