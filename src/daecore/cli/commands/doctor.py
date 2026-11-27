"""Public interface for the complete Doctor campaign."""
from __future__ import annotations

import sys
import time
from contextlib import nullcontext

from daecore import exit_codes, term
from daecore.cli import data
from daecore.cli.common import shown_error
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
        "completed": False,
        "verdict": "failed",
        "evidence_persisted": False,
        "areas": [],
        "duration_ms": max(0, duration_ms),
        "error": shown_error(exc, machine=True),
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
        from daecore.doctor.render import TITLE

        with term.lifecycle(TITLE, stream=sys.stdout) as flow:
            term.step(
                "warn",
                "Complete diagnosis is unavailable",
                detail=f"{refusal.reason}; owner: {owner}",
                fix=refusal.recovery_action,
                stream=sys.stdout,
            )
            flow.finish("partial", title="Diagnosis incomplete")
    return exit_codes.FAILED


def cmd_doctor(args, *, config_override=None) -> int:
    """Run all applicable checks and render their one completed result."""
    from daecore.doctor.contracts import ScanCompleteness
    from daecore.doctor.render import ANALYZING, TITLE, CheckProgress, render_human
    from daecore.doctor.session import run_doctor
    from daecore.status.snapshot import setup_absent

    machine = bool(getattr(args, 'json', False))
    # One flow carries the live check, each area's row and the counted verdict.
    with nullcontext() if machine else term.lifecycle(TITLE, stream=sys.stdout) as flow:
        if setup_absent():
            from _daecore_entry import NOT_SET_UP

            # Every check would only restate that setup has not run.
            if machine:
                emit_failure(RuntimeError(NOT_SET_UP), duration_ms=0, reason_code='not_set_up',
                             owner='setup', action='daecore setup')
            else:
                term.precondition(NOT_SET_UP, 'setup', stream=sys.stdout)
                flow.finish('failed', title='Nothing was checked')
            return exit_codes.FAILED
        started = time.monotonic()
        progress = None if machine else CheckProgress(sys.stdout)
        if progress is not None:
            # The loader carries the same label as the bar that replaces it.
            progress.phase(ANALYZING)
        try:
            result = run_doctor(config_override=config_override, progress_factory=progress)
        except Exception as exc:  # noqa: BLE001 - one truthful CLI result boundary
            from daecore._exclusive_lock import lock_fault

            if lock_fault(exc) is not None:
                raise  # A lock fault is the operator's to repair; the command boundary reports it.
            duration_ms = round((time.monotonic() - started) * 1000)
            if machine:
                emit_failure(exc, duration_ms=duration_ms)
            else:
                progress.phase(None)
                flow.finish('failed', title='Diagnosis did not complete', detail=shown_error(exc))
            return exit_codes.FAILED
        finally:
            if progress is not None:
                progress.phase(None)
        if machine:
            from daecore.doctor.contracts import DOCTOR_TIMES
            from daecore.time_utils import calendar, shown_times

            data.emit_json(shown_times(result.as_dict(), DOCTOR_TIMES, calendar()), stream=sys.stdout)
        else:
            render_human(result, flow=flow, verbose=bool(getattr(args, 'verbose', False)), stream=sys.stdout,
                         times=progress.times())
    if (result.scan.completeness is ScanCompleteness.INTERRUPTED and result.blocker
            and result.blocker['reason_code'] == 'operator_interrupted'):
        return exit_codes.INTERRUPTED
    if result.verdict is DoctorVerdict.FAILED or not result.completed:
        return exit_codes.FAILED
    if any(check.reason_code in {'workspace_files_need_attention', 'workspace_folders_overdue'}
           and check.verdict is DoctorVerdict.ATTENTION for area in result.areas for check in area.checks):
        return exit_codes.DRIFT
    return exit_codes.OK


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
