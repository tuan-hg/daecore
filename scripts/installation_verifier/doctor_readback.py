"""Read a Doctor campaign and decide whether its verdict holds."""
from __future__ import annotations

import json
import re
import time

from installation_verifier import (
    runner,
)

SHA256 = re.compile(r"^[0-9a-f]{64}$")


_UPDATE_ALLOWED_ATTENTION = {
    "models.acceleration.health": {"acceleration_not_active"},
    "models.inference.health": {"reranker_provider_unavailable"},
}


def _doctor_checks(payload: object) -> tuple[dict[str, object], ...] | None:
    """Validate the closed public Doctor envelope and return its checks."""
    # The supervisor has admitted its source support before driving commands.
    # Keep the candidate's schema and area order with their production owners.
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.contracts import DOCTOR_JSON_SCHEMA_VERSION

    if not isinstance(payload, dict) or any((
        type(payload.get('schema_version')) is not int,
        payload.get("schema_version") != DOCTOR_JSON_SCHEMA_VERSION,
        payload.get("command") != "doctor",
    )):
        return None
    areas = payload.get("areas")
    if not isinstance(areas, list) or tuple(
        area.get("name") if isinstance(area, dict) else None
        for area in areas
    ) != tuple(area.value for area in AssuranceArea):
        return None
    checks: list[dict[str, object]] = []
    for area in areas:
        area_checks = area.get("checks")
        if not isinstance(area_checks, list) or not area_checks:
            return None
        for check in area_checks:
            if (
                not isinstance(check, dict)
                or not str(check.get("id") or "").strip()
                or check.get("available") is not True
                or check.get("verdict") not in {
                    "pass", "attention", "failed", "not_applicable",
                }
            ):
                return None
            checks.append(check)
    return tuple(checks)


def _valid_digest(value: object) -> bool:
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def _attention_supported(row: dict) -> bool:
    """Whether one attention row is a limitation this sandbox run itself causes."""
    reason = row.get("reason_code")
    health_id = str(row.get("id") or row.get("health_id") or "")
    return reason in _UPDATE_ALLOWED_ATTENTION.get(health_id, set())


def _supported_update_attention(rows: object) -> bool:
    """Accept only the sandbox limitations this run is known to cause.

    Two model limitations of a processor-only sandbox on accelerator
    hardware.
    """
    if not isinstance(rows, list | tuple):
        return False
    return all(
        row.get("verdict") != "attention" or _attention_supported(row)
        for row in rows
        if isinstance(row, dict)
    )


#: A scheduled task retries 300 seconds after a failure, and the daemon then has to reach it.
PLANNED_RETRY_SECONDS = 360.0


def await_planned_retries(drive: runner.Runner, *, seconds: float = PLANNED_RETRY_SECONDS) -> None:
    """Let a failed background task's planned retry run before Doctor judges it.

    A failure stays on record until its retry, which can fall just after a fast
    update. A task that fails again is still reported, so no verdict changes.
    """
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        outcome = drive.run("status", "--json", timeout=60, accept=(0, 1, 4))
        try:
            failed = json.loads(outcome.stdout)["background_tasks"]["failed_tasks"]
        except (TypeError, ValueError, KeyError):
            return
        if not failed:
            return
        time.sleep(2)


def doctor_campaign_readback(
    drive: runner.Runner,
    *,
    require_no_failures: bool = False,
) -> tuple[runner.Outcome, bool, dict[str, object]]:
    """Run and parse one complete installed Doctor campaign."""
    outcome = drive.run(
        "doctor", "--json", timeout=2400, accept=(0, 1),
    )
    try:
        payload = json.loads(outcome.stdout)
    except (TypeError, ValueError):
        payload = None
    scan = payload.get("scan") if isinstance(payload, dict) else None
    providers = scan.get("providers") if isinstance(scan, dict) else None
    checks = _doctor_checks(payload)
    provider_evidence: dict[str, str] = {}
    allowed_provider_verdicts = (
        {"pass", "warn", "not_applicable"}
        if require_no_failures
        else {"pass", "warn", "fail", "not_applicable"}
    )
    providers_valid = isinstance(providers, list) and bool(providers)
    if providers_valid:
        for provider in providers:
            health_id = provider.get("health_id") if isinstance(provider, dict) else None
            evidence_digest = (
                provider.get("evidence_digest") if isinstance(provider, dict) else None
            )
            valid = bool(
                isinstance(health_id, str)
                and health_id.strip()
                and isinstance(provider.get("provider_id"), str)
                and str(provider["provider_id"]).strip()
                and provider.get("terminal") in {"observed", "not_applicable"}
                and provider.get("verdict") in allowed_provider_verdicts
                and _valid_digest(provider.get("identity_digest"))
                and _valid_digest(evidence_digest)
                and health_id not in provider_evidence
            ) if isinstance(provider, dict) else False
            if not valid:
                providers_valid = False
                break
            provider_evidence[health_id] = evidence_digest
    supported_attention = bool(
        checks is not None
        and _supported_update_attention(checks)
        and isinstance(providers, list)
        and all(
            provider.get("verdict") != "warn"
            or provider.get("reason_code") in _UPDATE_ALLOWED_ATTENTION.get(
                str(provider.get("health_id") or ""),
                set(),
            )
            for provider in providers
            if isinstance(provider, dict)
        )
    )
    completed = bool(
        outcome.accepted
        and isinstance(payload, dict)
        and payload.get("completed") is True
        and payload.get("evidence_persisted") is True
        and isinstance(scan, dict)
        and scan.get("completeness") == "complete"
        and checks is not None
        and providers_valid
        and isinstance(scan.get("scan_id"), str)
        and bool(str(scan["scan_id"]).strip())
        and _valid_digest(scan.get("baseline_digest"))
        and _valid_digest(scan.get("seal_digest"))
        and (
            not require_no_failures
            or (
                outcome.ok
                and payload.get("verdict") in {"pass", "attention"}
                and all(
                    check.get("verdict") in {
                        "pass", "attention", "not_applicable",
                    }
                    for check in checks
                )
                and supported_attention
            )
        )
    )
    return outcome, completed, {
        **outcome.receipt_evidence(operation="doctor"),
        "completed": payload.get("completed") if isinstance(payload, dict) else None,
        "verdict": payload.get("verdict") if isinstance(payload, dict) else None,
        "completeness": scan.get("completeness") if isinstance(scan, dict) else None,
        "evidence_persisted": (
            payload.get("evidence_persisted") if isinstance(payload, dict) else None
        ),
        "provider_count": len(providers) if isinstance(providers, list) else None,
        "provider_evidence": provider_evidence,
        "attention_checks": sorted(
            str(check["id"])
            for check in checks or ()
            if check.get("verdict") == "attention"
        ),
        "failed_checks": sorted(
            str(check["id"])
            for check in checks or ()
            if check.get("verdict") == "failed"
        ),
    }
