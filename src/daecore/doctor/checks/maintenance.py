"""Read-only health check for the installation maintenance fence."""

from __future__ import annotations

from daecore.daemon.maintenance.status import read_maintenance_status
from daecore.doctor.signals import DoctorFinding


def _check_maintenance_fence() -> DoctorFinding:
    status = read_maintenance_status()
    payload = status.as_dict()
    if not status.active:
        return DoctorFinding(
            "maintenance-fence",
            "OK",
            "installation maintenance fence is open",
            payload=payload,
        )
    if status.integrity != "ok":
        return DoctorFinding(
            "maintenance-fence",
            "ACTIVATION",
            status.detail or "maintenance fence integrity is invalid",
            payload=payload,
        )
    parts = [
        status.operation or "unknown operation",
        status.posture or "posture pending",
        status.phase,
    ]
    if status.frozen_at:
        parts.append(f"frozen at {status.frozen_at}")
    if status.recovery_required:
        parts.append(
            "recovery required; preview with `daecore maintenance recover`"
        )
    return DoctorFinding(
        "maintenance-fence",
        "WARN",
        "; ".join(parts),
        payload=payload,
    )


__all__ = ["_check_maintenance_fence"]
