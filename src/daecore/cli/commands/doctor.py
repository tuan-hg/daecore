"""Public interface for the complete Doctor campaign."""
from __future__ import annotations

import sys
import time

from daecore import exit_codes, term
from daecore.cli import data
from daecore.doctor.contracts import (
    DOCTOR_JSON_SCHEMA_VERSION,
    DoctorVerdict,
)


def emit_failure(
    exc: BaseException,
    *,
    duration_ms: int,
    reason_code: str | None = None,
    owner: str | None = None,
    action: str | None = None,
) -> None:
    payload = {
        "schema_version": DOCTOR_JSON_SCHEMA_VERSION,
        "command": "doctor",
        "tier": "deep",
        "completed": False,
        "verdict": "failed",
        "evidence_persisted": False,
        "areas": [],
        "duration_ms": max(0, duration_ms),
        "error": str(exc),
    }
    if reason_code is not None or owner is not None or action is not None:
        payload["blocker"] = {
            "reason_code": reason_code,
            "owner": owner,
            "action": action,
        }
    # No scan identity exists before admission or assembly succeeds.
    payload["scan"] = {
        "scan_id": None,
        "completeness": "interrupted",
        "baseline_digest": None,
        "seal_digest": None,
        "providers": [],
        "started_at": None,
        "ended_at": None,
    }
    data.emit_json(payload, stream=sys.stdout)


def render_admission_refusal(args, refusal) -> int:
    """Render a diagnostic blocker that cannot resolve by waiting."""
    owner = refusal.blocked_by or "operation control"
    if bool(getattr(args, "json", False)):
        emit_failure(
            RuntimeError(refusal.reason),
            duration_ms=0,
            reason_code=refusal.code,
            owner=owner,
            action=refusal.recovery_action,
        )
    else:
        term.header("Daecore Doctor", stream=sys.stdout)
        term.step(
            "warn",
            "complete diagnosis is unavailable",
            detail=f"{refusal.reason}; owner: {owner}",
            stream=sys.stdout,
        )
        if refusal.recovery_action:
            term.step(
                "info",
                "action",
                detail=refusal.recovery_action,
                stream=sys.stdout,
            )
        term.summary("Diagnosis incomplete", ok=None, stream=sys.stdout)
    return exit_codes.FAILED


def cmd_doctor(args, *, config_override=None) -> int:
    """Run all applicable checks and render their one completed result."""
    from daecore.doctor.contracts import ScanCompleteness
    from daecore.doctor.render import render_human
    from daecore.doctor.session import run_doctor
    from daecore.status.snapshot import setup_absent

    machine = bool(getattr(args, 'json', False))
    if setup_absent():
        # Every check would only restate that setup has not run.
        missing = 'Daecore is not set up for this account yet'
        if machine:
            emit_failure(RuntimeError(missing), duration_ms=0, reason_code='not_set_up',
                         owner='setup', action='daecore setup')
        else:
            term.header('Daecore Doctor', stream=sys.stdout)
            term.precondition(missing, 'setup', stream=sys.stdout)
        return exit_codes.FAILED
    started = time.monotonic()
    try:
        result = run_doctor(config_override=config_override, show_progress=not machine)
    except Exception as exc:  # noqa: BLE001 - one truthful CLI result boundary
        duration_ms = round((time.monotonic() - started) * 1000)
        if machine:
            emit_failure(exc, duration_ms=duration_ms)
        else:
            term.header('Daecore Doctor', stream=sys.stdout)
            term.step('fail', 'diagnosis did not complete', detail=str(exc), stream=sys.stdout)
        return exit_codes.FAILED
    if machine:
        data.emit_json(result.as_dict(), stream=sys.stdout)
    else:
        render_human(result, verbose=bool(getattr(args, 'verbose', False)), stream=sys.stdout)
    if (result.scan.completeness is ScanCompleteness.INTERRUPTED and result.blocker
            and result.blocker['reason_code'] == 'operator_interrupted'):
        return exit_codes.INTERRUPTED
    return exit_codes.FAILED if result.verdict is DoctorVerdict.FAILED or not result.completed else exit_codes.OK


def waiting_notice():
    """Report a changed live blocker once; keep JSON stdout free of progress."""
    previous = None

    def report():
        nonlocal previous
        from daecore.daemon.maintenance.status import read_maintenance_status

        status = read_maintenance_status()
        owner = status.operation if status.active else 'active Daecore work'
        if owner != previous:
            previous = owner
            term.step('info', f'Waiting for {owner}', detail='Ctrl-C stops only Doctor', stream=sys.stderr)

    return report


__all__ = ['cmd_doctor', 'render_admission_refusal', 'waiting_notice']
