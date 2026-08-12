from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta


def test_live_reindex_missing_watchdog_is_actionable_warning(monkeypatch):
    from daecore.daemon.sync_policy import SyncPolicy
    from daecore.doctor.checks import live_reindex
    monkeypatch.setattr(live_reindex, "_WATCHDOG_AVAILABLE", False)
    monkeypatch.setattr(
        'daecore.daemon.sync_policy.read_sync_policy',
        lambda: SyncPolicy(automatic=True, source='test'),
    )
    config = type("Cfg", (), {"live_reindex": type("Live", (), {})()})()

    _finding_1 = live_reindex._check_live_reindex_watcher(config)
    name, status, message = _finding_1.name, _finding_1.status, _finding_1.message
    assert name == "live-reindex-watcher"
    assert status == "WARN"
    assert "daecore update" in message
    assert "daecore[live]" not in message


def test_event_log_errors_filters_stale_history(tmp_path, monkeypatch):
    from daecore.doctor.checks import event_log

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
    monkeypatch.setattr(event_log, "home", lambda: tmp_path)

    assert event_log._event_log_errors() == []


def test_mcp_rate_limit_message_has_action_hint(tmp_path, monkeypatch):
    from daecore.doctor.checks import event_log

    now = datetime.now(UTC).isoformat()
    rows = [
        {"timestamp": now, "kind": "rate_limited", "level": "warn", "tool": "recall_memory", "client_id": "codex:s", "limit_per_min": 10, "retry_after_ms": 100, "current_count": 11}
        for _ in range(10)
    ]
    (tmp_path / "mcp_events.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(event_log, "home", lambda: tmp_path)

    snapshot = event_log._capture_mcp_traffic_snapshot(n_lines=20)
    _finding_2 = event_log._mcp_rate_limit_finding(snapshot)
    name, status, message = _finding_2.name, _finding_2.status, _finding_2.message
    assert name == "mcp-traffic"
    assert status == "WARN"
    assert "runaway agent loop" in message
    assert "DAECORE_MCP_RATE_LIMIT_PER_MIN" in message
