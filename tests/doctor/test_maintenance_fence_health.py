from __future__ import annotations

from daecore.daemon.maintenance.status import MaintenanceStatus
from daecore.doctor.checks import maintenance as maintenance_checks
from daecore.doctor.three_state import partition_findings


def _status(**overrides) -> MaintenanceStatus:
    values = {
        "active": True,
        "integrity": "ok",
        "operation": "store restore",
        "posture": "offline",
        "daemon_was_running": True,
        "phase": "fenced",
        "frozen_at": "2026-07-17T12:00:00Z",
        "recovery_required": False,
        "age_seconds": 30,
        "detail": None,
    }
    values.update(overrides)
    return MaintenanceStatus(**values)


def test_open_maintenance_check_is_healthy(monkeypatch) -> None:
    monkeypatch.setattr(
        maintenance_checks,
        "read_maintenance_status",
        lambda: _status(active=False, phase="open", operation=None),
    )

    finding = maintenance_checks._check_maintenance_fence()

    assert finding.status == "OK"
    assert finding.payload["active"] is False


def test_valid_fence_is_visible_without_claiming_corruption(monkeypatch) -> None:
    monkeypatch.setattr(
        maintenance_checks,
        "read_maintenance_status",
        lambda: _status(),
    )

    finding = maintenance_checks._check_maintenance_fence()

    assert finding.status == "WARN"
    assert "store restore" in finding.message
    assert "fenced" in finding.message
    assert finding.payload["frozen_at"] == "2026-07-17T12:00:00Z"


def test_invalid_fence_is_fail_closed(monkeypatch) -> None:
    monkeypatch.setattr(
        maintenance_checks,
        "read_maintenance_status",
        lambda: _status(
            integrity="invalid",
            phase="unknown",
            detail="intent and manifest identities do not match",
        ),
    )

    finding = maintenance_checks._check_maintenance_fence()

    assert finding.status == "ACTIVATION"
    assert "identities do not match" in finding.message
    assert "clear" not in finding.message.lower()
    view = partition_findings([finding])
    assert view.activation == (finding,)
