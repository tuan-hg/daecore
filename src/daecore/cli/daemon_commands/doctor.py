"""Public diagnosis-only routing for standard and Deep Doctor."""
from __future__ import annotations

import sys
import time

from daecore import term
from daecore.cli import data, exit_codes
from daecore.doctor.standard.contracts import (
    DOCTOR_JSON_SCHEMA_VERSION,
    DoctorVerdict,
)
from daecore.doctor.standard.render import render_connected, render_human, render_json
from daecore.doctor.standard.session import run_standard_doctor


def _emit_failed_json(
    exc: Exception,
    *,
    duration_ms: int,
    tier: str = "standard",
    reason_code: str | None = None,
    owner: str | None = None,
    action: str | None = None,
) -> None:
    payload = {
        "schema_version": DOCTOR_JSON_SCHEMA_VERSION,
        "command": "doctor",
        "tier": tier,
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
    if tier == "deep":
        # Admission and outer-boundary failures happen before a campaign can
        # mint a scan identity. Keep the schema-4 Deep shape stable while
        # representing that missing identity honestly instead of fabricating
        # a sealed DeepDoctorResult.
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


def render_deep_admission_refusal(args, refusal) -> int:
    """Render a busy Deep campaign as a typed immediate result."""
    owner = refusal.blocked_by or "operation control"
    if bool(getattr(args, "json", False)):
        _emit_failed_json(
            RuntimeError(refusal.reason),
            duration_ms=0,
            tier="deep",
            reason_code=refusal.code,
            owner=owner,
            action=refusal.recovery_action,
        )
    else:
        term.header("Daecore Doctor --deep", stream=sys.stdout)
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
        term.summary("Deep Doctor did not wait", ok=None, stream=sys.stdout)
    return exit_codes.FAILED


def cmd_doctor(args, *, config_override=None, connected: bool = False) -> int:
    """Run the fixed nine-area standard Doctor or one complete campaign."""
    deep = bool(getattr(args, "deep", False))

    if deep:
        from daecore.doctor.deep import render_human as render_deep_human
        from daecore.doctor.deep import render_json as render_deep_json
        from daecore.doctor.deep import run_deep_doctor

        started = time.monotonic()
        try:
            result = run_deep_doctor(
                config_override=config_override,
                show_progress=not bool(getattr(args, "json", False)),
            )
        except Exception as exc:  # noqa: BLE001 - preserve one valid CLI boundary
            duration_ms = round((time.monotonic() - started) * 1000)
            if bool(getattr(args, "json", False)):
                _emit_failed_json(exc, duration_ms=duration_ms, tier="deep")
            else:
                term.header("Daecore Doctor --deep", stream=sys.stdout)
                term.step("fail", "diagnosis did not complete", detail=str(exc), stream=sys.stdout)
            return exit_codes.FAILED
        if bool(getattr(args, "json", False)):
            render_deep_json(result, stream=sys.stdout)
        else:
            render_deep_human(
                result,
                verbose=bool(getattr(args, "verbose", False)),
                stream=sys.stdout,
            )
        return (
            exit_codes.FAILED
            if result.verdict is DoctorVerdict.FAILED or not result.completed
            else exit_codes.OK
        )

    started = time.monotonic()
    try:
        result = run_standard_doctor(
            config_override=config_override,
            workspace_root=getattr(args, "project_root", None),
        )
    except Exception as exc:  # noqa: BLE001 - preserve one valid CLI result boundary
        duration_ms = round((time.monotonic() - started) * 1000)
        if bool(getattr(args, "json", False)):
            _emit_failed_json(exc, duration_ms=duration_ms)
        elif connected:
            term.step(
                "fail",
                "doctor",
                detail=str(exc),
                stream=sys.stdout,
            )
        else:
            term.header("Daecore Doctor", stream=sys.stdout)
            term.step(
                "fail",
                "diagnosis did not complete",
                detail=str(exc),
                stream=sys.stdout,
            )
            term.summary(
                "Doctor could not produce a complete result",
                elapsed=term._fmt_secs(duration_ms / 1000),
                ok=False,
                stream=sys.stdout,
            )
        return exit_codes.FAILED

    if bool(getattr(args, "json", False)):
        render_json(result, stream=sys.stdout)
    elif connected:
        render_connected(result, stream=sys.stdout)
    else:
        render_human(
            result,
            verbose=bool(getattr(args, "verbose", False)),
            stream=sys.stdout,
        )
    return (
        exit_codes.FAILED
        if result.verdict is DoctorVerdict.FAILED or not result.completed
        else exit_codes.OK
    )


__all__ = ["cmd_doctor", "render_deep_admission_refusal"]
