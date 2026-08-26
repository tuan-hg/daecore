"""Daemon runtime fields exposed by the status snapshot."""
from __future__ import annotations

import json
from io import StringIO

import pytest
from rich.console import Console

from daecore.daemon.status import build_snapshot, render_snapshot


def _snapshot(tmp_path, monkeypatch, health, *, now=1_700_000_100.0):
    record = {"pid": 9999, "host": "127.0.0.1", "port": 7424, "started_at": now - 10}
    (tmp_path / "daemon.pid").write_text(json.dumps(record), encoding="utf-8")
    (tmp_path / "daemon.last_seen").write_text(str(now - 1), encoding="utf-8")
    if health is not None:
        health = {'pid': 9999, 'version': 'test', 'drain': {}, **health}
    monkeypatch.setattr("daecore.daemon.status._fetch_health", lambda *_: health)
    return build_snapshot(daecore_home=tmp_path, now=now)


def _attachments(**overrides):
    base = {
        "keep_running": False,
        "attachments": {"conversation": 0},
        "active_requests": 0,
        "grace_remaining_sec": None,
        "shutdown_pending": False,
    }
    base.update(overrides)
    return base


def _rendered_row(snapshot, label):
    stream = StringIO()
    Console(file=stream, highlight=False, markup=False, width=200).print(render_snapshot(snapshot))
    for line in stream.getvalue().splitlines():
        cells = [cell.strip() for cell in line.split("│")]
        if len(cells) >= 3 and cells[1] == label:
            return cells[2]
    raise AssertionError(f"no rendered row for {label!r}")


def test_runtime_fields_are_unknown_without_daemon_health(tmp_path, monkeypatch):
    snapshot = _snapshot(tmp_path, monkeypatch, None)
    assert snapshot["models_warm"] is None
    assert snapshot["accelerator"] is None
    assert snapshot["attachments"] is None
    assert snapshot["readiness"] is None


def test_runtime_fields_are_derived_from_daemon_health(tmp_path, monkeypatch):
    health = {
        "models_warm": True,
        "accelerator": {"label": "DirectML", "providers": ["DmlExecutionProvider"]},
        "attachments": _attachments(attachments={"conversation": 1}),
        "readiness": {"phase": "ready", "posture": "full"},
        "uptime_sec": 50,
    }
    snapshot = _snapshot(tmp_path, monkeypatch, health)
    assert snapshot["models_warm"] is True
    assert snapshot["accelerator"]["label"] == "DirectML"
    assert snapshot["attachments"]["attachments"]["conversation"] == 1
    assert snapshot["readiness"]["phase"] == "ready"


@pytest.mark.parametrize(("models_warm", "expected"), [(True, "ready"), (False, "cold"), (None, "-")])
def test_recall_path_uses_three_state_runtime_evidence(tmp_path, models_warm, expected):
    snapshot = build_snapshot(daecore_home=tmp_path, now=1_000.0)
    snapshot["models_warm"] = models_warm
    assert _rendered_row(snapshot, "recall path") == expected


def test_runtime_rows_render_acceleration_and_lifetime(tmp_path):
    snapshot = build_snapshot(daecore_home=tmp_path, now=1_000.0)
    snapshot["accelerator"] = {"label": "DirectML", "providers": []}
    snapshot["attachments"] = _attachments(
        attachments={"conversation": 2}, active_requests=1,
    )
    assert _rendered_row(snapshot, "accelerator") == "DirectML"
    assert _rendered_row(snapshot, "attachments") == "conversation 2, requests 1"
    assert _rendered_row(snapshot, "lifetime") == "demand-held"


def test_lifetime_row_renders_grace_resident_and_idle_postures(tmp_path):
    snapshot = build_snapshot(daecore_home=tmp_path, now=1_000.0)
    snapshot["attachments"] = _attachments(grace_remaining_sec=12.0)
    assert _rendered_row(snapshot, "attachments") == "none"
    assert _rendered_row(snapshot, "lifetime") == "final-detach grace (12s remaining)"
    snapshot["attachments"]["grace_remaining_sec"] = None
    assert _rendered_row(snapshot, "lifetime") == "idle (grace arming)"
    snapshot["attachments"]["keep_running"] = True
    assert _rendered_row(snapshot, "lifetime") == "resident (keep_running)"
