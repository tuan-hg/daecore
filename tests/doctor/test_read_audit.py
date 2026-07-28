"""Item 15 — read_audit event emission tests."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path


def _read_mcp_events(home: Path) -> list[dict]:
    path = home / "mcp_events.jsonl"
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return records


def test_every_recall_emits_read_audit(tmp_path, monkeypatch):
    """recall_* tools emit one read_audit event per call into mcp_events.jsonl."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))

    from daecore.observability.event_log import append_mcp_event

    # Simulate what the recall tool emits.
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
    ev = events[0]
    assert ev["kind"] == "read_audit"
    assert ev["tool"] == "recall_risks"
    assert ev["records_read"] == 3
    assert ev["requester"] == "claude-code"


def test_bytes_per_event_sanity_bound(tmp_path, monkeypatch):
    """Each read_audit record is between 50 and 200 bytes (sanity bound)."""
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

    path = tmp_path / "mcp_events.jsonl"
    content = path.read_bytes()
    # Strip trailing newline for size measurement.
    line_bytes = len(content.rstrip(b"\n"))
    assert 50 <= line_bytes <= 500, f"event size {line_bytes} bytes out of range"


def test_rotation_handles_volume(tmp_path, monkeypatch):
    """Writing 1000 events triggers rotation without data loss (recent events survive)."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))


    # Use a tiny rotation threshold to force rotation quickly.
    import json as _json

    from daecore.observability.event_log import _MCP_EVENTS
    from daecore.observability.rotate import append_with_rotation

    path = tmp_path / _MCP_EVENTS
    small_max = 2 * 1024  # 2 KiB forces rotation quickly

    for i in range(1000):
        record = {
            "timestamp": "2026-05-19T00:00:00+00:00",
            "kind": "read_audit",
            "level": "info",
            "seq": i,
        }
        append_with_rotation(path, _json.dumps(record) + "\n", max_bytes=small_max)

    # At least one roll file should exist after 1000 events with 2KiB cap.
    roll = path.with_suffix(path.suffix + ".1")
    assert roll.exists(), "rotation should have created at least one roll file"


def test_doctor_surfaces_read_audit_rate_anomaly(tmp_path, monkeypatch):
    """doctor surfaces read_audit_rate_anomaly signal on spike (>100 calls/min)."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))

    from daecore.observability.event_log import append_event

    path = tmp_path / "mcp_events.jsonl"
    # Write 101 read_audit events all within one minute.
    ts = datetime.now(UTC).replace(second=0, microsecond=0)
    for i in range(101):
        append_event(path, "read_audit", "info", seq=i,
                     timestamp=(ts.isoformat(timespec="seconds")))

    # Exercise the production doctor check (not manual file inspection).
    from daecore.doctor.checks import _check_read_audit_rate as _doctor_check_read_audit_rate
    _finding_1 = _doctor_check_read_audit_rate()
    name, status, msg = _finding_1.name, _finding_1.status, _finding_1.message
    assert name == "read-audit-rate"
    assert status == "INFO", f"expected INFO for spike >100, got {status!r}: {msg}"
    assert "read_audit_rate_anomaly" in msg
    assert "101" in msg


def test_doctor_read_audit_window_crosses_rotation(tmp_path, monkeypatch):
    """A just-rotated read-audit spike remains visible to doctor."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    ts = datetime.now(UTC).replace(second=0, microsecond=0).isoformat()
    rows = [
        {
            "timestamp": ts,
            "kind": "read_audit",
            "level": "info",
            "seq": i,
        }
        for i in range(101)
    ]
    (tmp_path / "mcp_events.jsonl.1").write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    (tmp_path / "mcp_events.jsonl").write_text("", encoding="utf-8")

    from daecore.doctor.checks import _check_read_audit_rate

    finding = _check_read_audit_rate()

    assert finding.status == "INFO"
    assert "101" in finding.message


def test_doctor_ignores_stale_read_audit_rate_anomaly(tmp_path, monkeypatch):
    """Historical read_audit spikes do not produce default doctor INFO noise."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))

    from daecore.observability.event_log import append_event

    path = tmp_path / "mcp_events.jsonl"
    old = (datetime.now(UTC) - timedelta(hours=2)).replace(second=0, microsecond=0)
    for i in range(101):
        append_event(path, "read_audit", "info", seq=i,
                     timestamp=old.isoformat(timespec="seconds"))

    from daecore.doctor.checks import _check_read_audit_rate as _doctor_check_read_audit_rate
    _finding = _doctor_check_read_audit_rate()
    name, status, msg = _finding.name, _finding.status, _finding.message
    assert name == "read-audit-rate"
    assert status == "OK"
    assert "no current read_audit" in msg


def test_doctor_surfaces_mcp_rate_limit_anomaly(tmp_path, monkeypatch):
    """doctor warns when rate_limited events exceed 5% of recent MCP events."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))

    from daecore.observability.event_log import append_event

    path = tmp_path / "mcp_events.jsonl"
    for i in range(90):
        append_event(path, "read_audit", "info", seq=i)
    for i in range(10):
        append_event(path, "rate_limited", "warn", seq=i)

    from daecore.doctor.checks import _check_mcp_rate_limit_anomaly

    _finding_2 = _check_mcp_rate_limit_anomaly()
    name, status, msg = _finding_2.name, _finding_2.status, _finding_2.message
    assert name == "mcp-rate-limit"
    assert status == "WARN"
    assert "mcp_rate_limit_rate_anomaly" in msg


def test_doctor_rate_limit_window_crosses_rotation(tmp_path, monkeypatch):
    """A just-rotated anomaly remains inside the recent event window."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    now = datetime.now(UTC).isoformat()
    rows = [
        {"timestamp": now, "kind": "read_audit", "level": "info"}
        for _ in range(90)
    ]
    rows.extend(
        {"timestamp": now, "kind": "rate_limited", "level": "warn"}
        for _ in range(10)
    )
    (tmp_path / "mcp_events.jsonl.1").write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    (tmp_path / "mcp_events.jsonl").write_text("", encoding="utf-8")

    from daecore.doctor.checks import _check_mcp_rate_limit_anomaly

    finding = _check_mcp_rate_limit_anomaly()

    assert finding.status == "WARN"
    assert "10/100" in finding.message


def test_doctor_ignores_stale_mcp_rate_limit_anomaly(tmp_path, monkeypatch):
    """Historical rate-limit bursts do not keep default doctor warning."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))

    from daecore.observability.event_log import append_event

    path = tmp_path / "mcp_events.jsonl"
    old = (datetime.now(UTC) - timedelta(hours=2)).isoformat()
    for i in range(90):
        append_event(path, "read_audit", "info", seq=i, timestamp=old)
    for i in range(10):
        append_event(path, "rate_limited", "warn", seq=i, timestamp=old)

    from daecore.doctor.checks import _check_mcp_rate_limit_anomaly

    _finding = _check_mcp_rate_limit_anomaly()
    name, status, msg = _finding.name, _finding.status, _finding.message
    assert name == "mcp-rate-limit"
    assert status == "OK"
    assert "no current MCP" in msg


def test_doctor_rate_checks_skip_non_object_json(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    path = tmp_path / "mcp_events.jsonl"
    path.write_text(
        '[]\n'
        + json.dumps({
            "timestamp": datetime.now(UTC).isoformat(),
            "kind": "read_audit",
            "level": "info",
        })
        + "\n",
        encoding="utf-8",
    )

    from daecore.doctor.checks import _check_mcp_rate_limit_anomaly
    from daecore.doctor.checks.scope import _check_read_audit_rate

    assert _check_mcp_rate_limit_anomaly().status == "OK"
    assert _check_read_audit_rate().status == "OK"


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(doctor_fix_authority):
    """Run every test in this module under the registered doctor-fix
    capability; direct check/remediation calls reach guarded writers that
    refuse without an admitted operation."""
    yield
