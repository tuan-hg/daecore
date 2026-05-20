"""Item 8 — doctor healthy-silent event log error filter tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest


def _write_events(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")


def test_healthy_silent_no_errors(tmp_path, monkeypatch):
    """When no error-level records exist, doctor returns OK (healthy = silent)."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    from daecore.doctor.checks import _check_event_log_errors as _doctor_check_event_log_errors

    # Write only info-level events.
    _write_events(tmp_path / "mcp_events.jsonl", [
        {"timestamp": "2026-05-19T00:00:00+00:00", "kind": "read_audit", "level": "info"},
        {"timestamp": "2026-05-19T00:01:00+00:00", "kind": "startup", "level": "debug"},
    ])

    name, status, msg = _doctor_check_event_log_errors()
    assert name == "event-log-errors"
    assert status == "OK"
    assert "no errors" in msg.lower()


def test_error_surfaces(tmp_path, monkeypatch):
    """An error-level record in an event log surfaces as WARN in doctor."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    from daecore.doctor.checks import _check_event_log_errors as _doctor_check_event_log_errors

    _write_events(tmp_path / "mcp_events.jsonl", [
        {"timestamp": "2026-05-19T00:00:00+00:00", "kind": "drainer_fail", "level": "error"},
    ])

    name, status, msg = _doctor_check_event_log_errors()
    assert status == "WARN"
    assert "drainer_fail" in msg or "1 error" in msg


def test_action_hint_round_trip(tmp_path, monkeypatch):
    """action_hint field in an error record is rendered in the doctor message."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    from daecore.doctor.checks import _check_event_log_errors as _doctor_check_event_log_errors

    _write_events(tmp_path / "daemon_events.jsonl", [
        {
            "timestamp": "2026-05-19T00:00:00+00:00",
            "kind": "index_corrupt",
            "level": "error",
            "action_hint": "run daecore refresh to rebuild",
        },
    ])

    name, status, msg = _doctor_check_event_log_errors()
    assert status == "WARN"
    assert "rebuild" in msg


def test_version_mismatch_surfaces(tmp_path, monkeypatch):
    """kind=version_mismatch error record is surfaced by doctor."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    from daecore.doctor.checks import _check_event_log_errors as _doctor_check_event_log_errors

    _write_events(tmp_path / "reindex_events.jsonl", [
        {
            "timestamp": "2026-05-19T00:00:00+00:00",
            "kind": "version_mismatch",
            "level": "error",
            "action_hint": "upgrade daecore",
        },
    ])

    name, status, msg = _doctor_check_event_log_errors()
    assert status == "WARN"
    assert "version_mismatch" in msg or "1 error" in msg
