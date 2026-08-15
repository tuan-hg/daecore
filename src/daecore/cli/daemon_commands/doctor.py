"""Public Doctor command routing for standard, repair, and Deep tiers."""
from __future__ import annotations

import sys
import time

from daecore import term
from daecore.cli import data, exit_codes, machine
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
) -> None:
    payload = {
        "schema_version": DOCTOR_JSON_SCHEMA_VERSION,
        "command": "doctor",
        "tier": tier,
        "completed": False,
        "verdict": "failed",
        "evidence_persisted": False,
        "areas": [],
        "repairs": [],
        "duration_ms": max(0, duration_ms),
        "error": str(exc),
    }
    data.emit_json(payload, stream=sys.stdout)


def cmd_doctor(args, *, config_override=None, connected: bool = False) -> int:
    """Run the fixed nine-area standard Doctor or the explicit repair inbox."""
    deep = bool(getattr(args, "deep", False))
    fix = bool(getattr(args, "fix", False))
    no_repair = bool(getattr(args, "no_repair", False))
    assume_yes = bool(getattr(args, "yes", False))
    dry_run = bool(getattr(args, "dry_run", False))
    usage_error = None
    if deep and fix:
        usage_error = "--deep cannot be combined with --fix"
    elif no_repair and not deep:
        usage_error = "--no-repair requires --deep"
    elif assume_yes and not fix:
        usage_error = "--yes requires --fix"
    elif dry_run and not fix:
        usage_error = "--dry-run requires --fix"
    if usage_error is not None:
        if bool(getattr(args, "json", False)):
            machine.emit_error(
                usage_error,
                schema_version=DOCTOR_JSON_SCHEMA_VERSION,
            )
        else:
            term.step("fail", usage_error, stream=sys.stderr)
        return exit_codes.USAGE

    if bool(getattr(args, "json", False)) and fix:
        machine.emit_error(
            "--fix cannot be combined with --json; run `daecore doctor --fix` "
            "without --json.",
            schema_version=DOCTOR_JSON_SCHEMA_VERSION,
        )
        return exit_codes.USAGE
    if fix:
        from daecore.doctor.repair import run_repair_inbox

        succeeded = run_repair_inbox(
            config_override=config_override,
            assume_yes=assume_yes,
            dry_run=dry_run,
        )
        return exit_codes.OK if succeeded else exit_codes.FAILED

    if deep:
        from daecore.doctor.deep import render_human as render_deep_human
        from daecore.doctor.deep import render_json as render_deep_json
        from daecore.doctor.deep import run_deep_doctor

        started = time.monotonic()
        try:
            result = run_deep_doctor(
                config_override=config_override,
                repair_admission_enabled=not no_repair,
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


__all__ = ["cmd_doctor"]
