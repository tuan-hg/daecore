from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta


def test_live_reindex_missing_watchdog_is_actionable_warning(monkeypatch):
    from daecore.doctor import checks

    monkeypatch.setattr(checks, "_WATCHDOG_AVAILABLE", False, raising=False)
    config = type("Cfg", (), {"live_reindex": type("Live", (), {"enabled": True})()})()

    _finding_1 = checks._check_live_reindex(config)
    name, status, message = _finding_1.name, _finding_1.status, _finding_1.message
    assert name == "live-reindex"
    assert status == "WARN"
    assert "daecore update --full" in message
    assert "daecore[live]" not in message


def test_event_log_errors_filters_stale_history(tmp_path, monkeypatch):
    from daecore.doctor import checks

    old = (datetime.now(UTC) - timedelta(days=14)).isoformat()
    path = tmp_path / "mcp_events.jsonl"
    path.write_text(
        "\n".join(
            json.dumps({"timestamp": old, "kind": "mcp_connection_failed", "level": "error", "connection_id": f"c{i}", "reason": "old", "error": "old"})
            for i in range(12)
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(checks, "home", lambda: tmp_path)

    assert checks._event_log_errors() == []


def test_mcp_rate_limit_message_has_action_hint(tmp_path, monkeypatch):
    from daecore.doctor import checks

    now = datetime.now(UTC).isoformat()
    rows = [
        {"timestamp": now, "kind": "rate_limited", "level": "warn", "tool": "recall_memory", "client_id": "codex:s", "limit_per_min": 10, "retry_after_ms": 100, "current_count": 11}
        for _ in range(10)
    ]
    (tmp_path / "mcp_events.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(checks, "home", lambda: tmp_path)

    _finding_2 = checks._check_mcp_rate_limit_anomaly(n_lines=20)
    name, status, message = _finding_2.name, _finding_2.status, _finding_2.message
    assert name == "mcp-rate-limit"
    assert status == "WARN"
    assert "runaway agent loop" in message
    assert "DAECORE_MCP_RATE_LIMIT_PER_MIN" in message
