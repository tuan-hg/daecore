"""Neutral audit and monitoring report commands."""
from __future__ import annotations

import json
import sys

from daecore import exit_codes, term
from daecore.assurance.access import AssuranceAuthorityError
from daecore.assurance.reporting import (
    ASSURANCE_REPORT_SCHEMA_VERSION,
    build_audit_report,
    build_monitoring_report,
)
from daecore.assurance_runtime.authority import open_assurance_authority
from daecore.assurance_runtime.builtin import build_builtin_catalog
from daecore.cli import data


def cmd_audit(args) -> int:
    try:
        with open_assurance_authority() as authority:
            report = build_audit_report(
                authority.ledger,
                authority.integrity.prove_consistency(),
                limit=None if bool(getattr(args, "complete", False)) else args.limit,
            )
    except (AssuranceAuthorityError, RuntimeError, ValueError) as exc:
        return _report_error("audit", exc, machine=args.format != "text")

    if args.format == "json":
        data.emit_json(report, stream=sys.stdout)
    elif args.format == "jsonl":
        for event in report["events"]:
            data.emit(json.dumps(event, separators=(",", ":")), stream=sys.stdout)
    else:
        term.header("Assurance audit", stream=sys.stdout)
        for event in report["events"]:
            term.step(
                "info",
                str(event["event"]).replace(".", " "),
                detail=f"{event['timestamp']} · sequence {event['sequence']}",
                stream=sys.stdout,
            )
        term.summary(
            f"{len(report['events'])} events shown",
            ok=True,
            stream=sys.stdout,
        )
    return exit_codes.OK


def cmd_monitoring(args) -> int:
    try:
        with open_assurance_authority() as authority:
            report = build_monitoring_report(
                authority.ledger,
                authority.integrity.prove_consistency(),
                catalog=build_builtin_catalog(),
            )
    except (AssuranceAuthorityError, RuntimeError, ValueError) as exc:
        return _report_error("monitoring", exc, machine=bool(args.json))

    if args.json:
        data.emit_json(report, stream=sys.stdout)
        return exit_codes.OK

    term.header("Assurance monitoring", stream=sys.stdout)
    for provider in report["providers"]:
        verdict = str(provider["verdict"])
        state = "ok" if verdict in {"pass", "not_applicable"} else "warn"
        term.step(
            state,
            str(provider["name"]),
            detail=(
                None
                if verdict == "pass"
                else str(provider.get("reason_code") or verdict).replace("_", " ")
            ),
            stream=sys.stdout,
        )
    counts = {
        key: len(report[key])
        for key in ("findings", "repairs", "breaches")
    }
    term.summary(
        f"{counts['findings']} findings · {counts['repairs']} active repairs · "
        f"{counts['breaches']} active breaches",
        ok=counts["breaches"] == 0,
        stream=sys.stdout,
    )
    return exit_codes.OK


def _report_error(report: str, exc: Exception, *, machine: bool) -> int:
    if machine:
        data.emit_json(
            {
                "schema_version": ASSURANCE_REPORT_SCHEMA_VERSION,
                "report": report,
                "completed": False,
                "error": str(exc),
            },
            stream=sys.stdout,
        )
    else:
        term.header(f"Assurance {report}", stream=sys.stdout)
        term.step("fail", "Report unavailable", detail=str(exc), stream=sys.stdout)
    return exit_codes.FAILED


__all__ = ["cmd_audit", "cmd_monitoring"]
