"""Doctor event-log error check: recovery-aware suppression policy.

Latching faults (watcher_failed, update.install_failed) stay visible until a
matching recovery event clears them, with no age cutoff. Transient faults
(mcp_tool_*, mcp_connection_failed, reindex ``error``) age out of the default
view via the recency window. Unrecognised error kinds always stay visible.
"""
from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _old_iso(hours: int = 2) -> str:
    return (datetime.now(UTC) - timedelta(hours=hours)).isoformat()


def _write_events(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")


def _age_file(path: Path, hours: int = 2) -> None:
    old_epoch = (datetime.now(UTC) - timedelta(hours=hours)).timestamp()
    os.utime(path, (old_epoch, old_epoch))


def _check(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    from daecore.doctor.checks import _check_event_log_errors
    return _check_event_log_errors()


def test_healthy_silent_no_errors(tmp_path, monkeypatch):
    """When no error-level records exist, doctor returns OK (healthy = silent)."""
    _write_events(tmp_path / "mcp_events.jsonl", [
        {"timestamp": _now_iso(), "kind": "read_audit", "level": "info"},
        {"timestamp": _now_iso(), "kind": "startup", "level": "debug"},
    ])

    finding = _check(tmp_path, monkeypatch)
    assert finding.name == "event-log-errors"
    assert finding.status == "OK"
    assert "no errors" in finding.message.lower()


def test_recent_transient_error_surfaces(tmp_path, monkeypatch):
    """A recent transient error (mcp tool timeout) surfaces as WARN."""
    _write_events(tmp_path / "mcp_events.jsonl", [
        {"timestamp": _now_iso(), "kind": "mcp_tool_timed_out", "level": "error"},
    ])

    finding = _check(tmp_path, monkeypatch)
    assert finding.status == "WARN"
    assert "mcp_tool_timed_out" in finding.message or "1 error" in finding.message


def test_stale_transient_error_is_silent(tmp_path, monkeypatch):
    """An old transient error ages out of the default view (recency window)."""
    _write_events(tmp_path / "mcp_events.jsonl", [
        {"timestamp": _old_iso(), "kind": "mcp_connection_failed", "level": "error",
         "connection_id": "c1", "reason": "old", "error": "old"},
    ])

    finding = _check(tmp_path, monkeypatch)
    assert finding.name == "event-log-errors"
    assert finding.status == "OK"
    assert "no errors currently" in finding.message.lower()


def test_connection_closed_lifecycle_rows_never_surface_as_errors(tmp_path, monkeypatch):
    """Relay reconnect bookkeeping is history, not an actionable doctor fault."""
    _write_events(tmp_path / "mcp_events.jsonl", [
        {
            "timestamp": _now_iso(),
            "kind": "mcp_connection_closed",
            "level": "warn",
            "connection_id": "c1",
            "reason": "daemon_unreachable",
            "error": "relay closed the old session before reconnecting",
        },
    ])

    finding = _check(tmp_path, monkeypatch)
    assert finding.status == "OK"
    assert "no errors currently" in finding.message.lower()


def test_stale_tool_hard_exit_ages_out_after_launcher_recovery(tmp_path, monkeypatch):
    """A hard-exit event re-fires if current; old respawn history is not latched."""
    _write_events(tmp_path / "mcp_events.jsonl", [
        {
            "timestamp": _old_iso(),
            "kind": "mcp_tool_timeout_hard_exit",
            "level": "error",
            "tool": "brief",
            "client_id": "c1",
            "hard_exit_after_sec": 5.0,
            "exit_code": 70,
        },
    ])

    finding = _check(tmp_path, monkeypatch)
    assert finding.status == "OK"


def test_recent_tool_hard_exit_remains_actionable(tmp_path, monkeypatch):
    _write_events(tmp_path / "mcp_events.jsonl", [
        {
            "timestamp": _now_iso(),
            "kind": "mcp_tool_timeout_hard_exit",
            "level": "error",
            "tool": "brief",
            "client_id": "c1",
            "hard_exit_after_sec": 5.0,
            "exit_code": 70,
        },
    ])

    finding = _check(tmp_path, monkeypatch)
    assert finding.status == "WARN"
    assert "mcp_tool_timeout_hard_exit" in finding.message


def test_undated_reindex_error_uses_file_mtime(tmp_path, monkeypatch):
    """Undated transient reindex error falls back to old file mtime → silent."""
    path = tmp_path / "reindex_events.jsonl"
    _write_events(path, [
        {"kind": "error", "source_path": "docs/x.md", "error": "db locked"},
    ])
    _age_file(path)

    finding = _check(tmp_path, monkeypatch)
    assert finding.name == "event-log-errors"
    assert finding.status == "OK"


def test_action_hint_round_trip(tmp_path, monkeypatch):
    """action_hint on a surfaced error is rendered in the doctor message."""
    _write_events(tmp_path / "daemon_events.jsonl", [
        {
            "timestamp": _now_iso(),
            "kind": "update.install_failed",
            "level": "error",
            "action_hint": "run daecore doctor --fix and retry daecore update",
        },
    ])

    finding = _check(tmp_path, monkeypatch)
    assert finding.status == "WARN"
    assert "retry" in finding.message


def test_unknown_error_kind_stays_visible_even_when_old(tmp_path, monkeypatch):
    """An unrecognised error kind is never aged out (fail toward over-surfacing)."""
    path = tmp_path / "mcp_events.jsonl"
    _write_events(path, [
        {"timestamp": _old_iso(hours=72), "kind": "some_unmapped_fault", "level": "error"},
    ])
    _age_file(path, hours=72)

    finding = _check(tmp_path, monkeypatch)
    assert finding.status == "WARN"
    assert "some_unmapped_fault" in finding.message or "1 error" in finding.message


def test_latching_watcher_failed_without_recovery_stays_visible(tmp_path, monkeypatch):
    """Core regression: an old watcher_failed with no recovery must stay visible.

    The watcher does not self-restart, so an unresolved failure means live
    reindex is still down. The previous age-only filter wrongly aged it out.
    """
    path = tmp_path / "reindex_events.jsonl"
    _write_events(path, [
        {"kind": "watcher_failed", "error": "observer thread terminated"},
    ])
    _age_file(path)

    finding = _check(tmp_path, monkeypatch)
    assert finding.status == "WARN"
    assert "watcher_failed" in finding.message


def test_latching_watcher_failed_cleared_by_recovery(tmp_path, monkeypatch):
    """A watcher_failed followed by a watcher_started is resolved → silent."""
    path = tmp_path / "reindex_events.jsonl"
    _write_events(path, [
        {"kind": "watcher_failed", "error": "observer thread terminated"},
        {"kind": "watcher_started"},
    ])
    _age_file(path)

    finding = _check(tmp_path, monkeypatch)
    assert finding.status == "OK"


def test_latching_watcher_refailure_after_recovery_surfaces(tmp_path, monkeypatch):
    """error → recovery → error keeps the second failure visible (append order)."""
    path = tmp_path / "reindex_events.jsonl"
    _write_events(path, [
        {"kind": "watcher_failed", "error": "first death"},
        {"kind": "watcher_started"},
        {"kind": "watcher_failed", "error": "second death"},
    ])
    _age_file(path)

    finding = _check(tmp_path, monkeypatch)
    assert finding.status == "WARN"
    assert "watcher_failed" in finding.message


def test_latching_update_install_failed_without_recovery_stays_visible(tmp_path, monkeypatch):
    """An old install failure with no later update.installed stays visible."""
    path = tmp_path / "daemon_events.jsonl"
    _write_events(path, [
        {"timestamp": _old_iso(), "kind": "update.install_failed", "level": "error",
         "current_version": "1.0.0", "target_version": "1.1.0", "detail": "boom"},
    ])
    _age_file(path)

    finding = _check(tmp_path, monkeypatch)
    assert finding.status == "WARN"
    assert "update.install_failed" in finding.message or "1 error" in finding.message


def test_latching_update_install_failed_cleared_by_installed(tmp_path, monkeypatch):
    """A legacy-spelling `upgrade.install_failed` followed by a NEW
    `update.installed` is resolved → silent — pins the cross-spelling recovery
    map in doctor/checks/__init__.py (a pre-rename failure must still be
    clearable by a post-rename success)."""
    _write_events(tmp_path / "daemon_events.jsonl", [
        {"timestamp": _old_iso(), "kind": "upgrade.install_failed", "level": "error",
         "current_version": "1.0.0", "target_version": "1.1.0", "detail": "boom"},
        {"timestamp": _now_iso(), "kind": "update.installed", "level": "info",
         "target_version": "1.1.0", "target_dir": "/opt/daecore/1.1.0"},
    ])

    finding = _check(tmp_path, monkeypatch)
    assert finding.status == "OK"


def test_end_to_end_watcher_recovery_through_real_emit(tmp_path, monkeypatch):
    """Recovery clears through the real emit path, not just hand-built fixtures.

    Writes via ``_append_reindex_event`` (which runs semconv ``validate_event_record``
    and drops invalid events). If ``watcher_started`` ever failed validation, the
    failure would latch and the final OK assertion would break — pinning the
    write-side wiring the direct-fixture tests cannot see.
    """
    # conftest's autouse isolation points DAECORE_REINDEX_LOG_PATH at a path
    # separate from home(); align both so the real emit and the doctor read the
    # same reindex log (else the write lands elsewhere and doctor sees nothing).
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    monkeypatch.setenv("DAECORE_REINDEX_LOG_PATH", str(tmp_path / "reindex_events.jsonl"))
    from daecore.doctor.checks import _check_event_log_errors
    from daecore.server.watcher import _append_reindex_event

    _append_reindex_event({
        "kind": "watcher_failed", "inserted": 0, "deleted": 0,
        "unchanged": 0, "chunk_count": 0, "error": "observer thread terminated",
    })
    assert _check_event_log_errors().status == "WARN"

    _append_reindex_event({"kind": "watcher_started"})
    assert _check_event_log_errors().status == "OK"


def test_end_to_end_update_recovery_through_real_emit(tmp_path, monkeypatch):
    """update.install_failed → update.installed through the real daemon emit path.

    ``append_daemon_event`` validates and returns False on a dropped event, so the
    asserts pin both that the events survive validation and that the doctor pairs
    them.
    """
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    from daecore.doctor.checks import _check_event_log_errors
    from daecore.observability.event_log import append_daemon_event

    assert append_daemon_event(
        "update.install_failed", "error",
        current_version="1.0.0", target_version="1.1.0", detail="boom",
    )
    assert _check_event_log_errors().status == "WARN"

    assert append_daemon_event(
        "update.installed", "info",
        target_version="1.1.0", target_dir=str(tmp_path / "1.1.0"),
    )
    assert _check_event_log_errors().status == "OK"


def test_latching_error_beyond_tail_window_stays_visible(tmp_path, monkeypatch):
    """A latching fault buried under >n_lines later rows must still surface.

    Regression: latching errors are resolved against the FULL log, so a
    watcher_failed older than the tail window with no recovery is not silently
    aged out (a tail-only scan would miss it entirely and report a false OK).
    """
    rows = [{"kind": "watcher_failed", "error": "observer thread terminated"}]
    rows += [
        {"kind": "modified", "source_path": f"docs/f{i}.md",
         "inserted": 1, "deleted": 0, "unchanged": 0, "chunk_count": 1}
        for i in range(600)
    ]
    _write_events(tmp_path / "reindex_events.jsonl", rows)

    finding = _check(tmp_path, monkeypatch)
    assert finding.status == "WARN"
    assert "watcher_failed" in finding.message


def test_latching_error_in_rotated_segment_stays_visible(tmp_path, monkeypatch):
    _write_events(tmp_path / "reindex_events.jsonl.1", [
        {"kind": "watcher_failed", "error": "observer thread terminated"},
    ])
    _write_events(tmp_path / "reindex_events.jsonl", [
        {
            "kind": "modified",
            "source_path": "docs/a.md",
            "inserted": 1,
            "deleted": 0,
            "unchanged": 0,
            "chunk_count": 1,
        },
    ])

    finding = _check(tmp_path, monkeypatch)

    assert finding.status == "WARN"
    assert "watcher_failed" in finding.message


def test_latching_recovery_beyond_tail_window_clears(tmp_path, monkeypatch):
    """Recovery is matched over the full log too: an old failure cleared by an
    old recovery (both beyond the tail) stays silent."""
    rows = [
        {"kind": "watcher_failed", "error": "x"},
        {"kind": "watcher_started"},
    ]
    rows += [
        {"kind": "modified", "source_path": f"docs/f{i}.md",
         "inserted": 1, "deleted": 0, "unchanged": 0, "chunk_count": 1}
        for i in range(600)
    ]
    _write_events(tmp_path / "reindex_events.jsonl", rows)

    finding = _check(tmp_path, monkeypatch)
    assert finding.status == "OK"
