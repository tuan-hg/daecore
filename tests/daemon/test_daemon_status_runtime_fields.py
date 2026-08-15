"""Daemon runtime fields exposed by the status snapshot."""
from __future__ import annotations

import json
from io import StringIO

import pytest
from rich.console import Console

from daecore.daemon.status import build_snapshot, render_snapshot


def _snapshot(tmp_path, monkeypatch, health: dict | None, *, now: float = 1_700_000_100.0):
    (tmp_path / "daemon.pid").write_text(
        json.dumps(
            {
                "pid": 9999,
                "host": "127.0.0.1",
                "port": 7424,
                "started_at": now - 10,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "daemon.last_seen").write_text(str(now - 1), encoding="utf-8")
    monkeypatch.setattr("daecore.daemon.status._fetch_health", lambda *_: health)
    return build_snapshot(daecore_home=tmp_path, now=now)


def _rendered_row(snapshot: dict, label: str) -> str:
    stream = StringIO()
    Console(file=stream, highlight=False, markup=False, width=200).print(
        render_snapshot(snapshot)
    )
    for line in stream.getvalue().splitlines():
        cells = [cell.strip() for cell in line.split("│")]
        if len(cells) >= 3 and cells[1] == label:
            return cells[2]
    raise AssertionError(f"no rendered row for {label!r}")


def test_runtime_fields_are_unknown_without_daemon_health(tmp_path, monkeypatch) -> None:
    snapshot = _snapshot(tmp_path, monkeypatch, None)

    assert snapshot["models_warm"] is None
    assert snapshot["accelerator"] is None
    assert snapshot["idle_countdown_sec"] is None


def test_runtime_fields_are_derived_from_daemon_health(tmp_path, monkeypatch) -> None:
    snapshot = _snapshot(
        tmp_path,
        monkeypatch,
        {
            "models_warm": True,
            "accelerator": {
                "label": "DirectML",
                "providers": ["DmlExecutionProvider"],
            },
            "last_request_at": 1_700_000_050.0,
            "idle_timeout_sec": 120,
            "uptime_sec": 50,
        },
    )

    assert snapshot["models_warm"] is True
    assert snapshot["accelerator"]["label"] == "DirectML"
    assert snapshot["idle_countdown_sec"] == 70


@pytest.mark.parametrize(
    ("models_warm", "expected"),
    [(True, "ready"), (False, "cold"), (None, "-")],
)
def test_recall_path_uses_three_state_runtime_evidence(
    tmp_path,
    models_warm,
    expected,
) -> None:
    snapshot = build_snapshot(daecore_home=tmp_path, now=1_000.0)
    snapshot["models_warm"] = models_warm

    assert _rendered_row(snapshot, "recall path") == expected


def test_runtime_rows_render_acceleration_and_idle_countdown(tmp_path) -> None:
    snapshot = build_snapshot(daecore_home=tmp_path, now=1_000.0)
    snapshot["accelerator"] = {"label": "DirectML", "providers": []}
    snapshot["idle_countdown_sec"] = 300

    assert _rendered_row(snapshot, "accelerator") == "DirectML"
    assert _rendered_row(snapshot, "idle shutdown in") == "5m 0s"
