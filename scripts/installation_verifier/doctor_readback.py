"""Read a Doctor campaign and decide whether its verdict holds."""
from __future__ import annotations

import json
import re
import time

from installation_verifier import (
    runner,
)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


_UPDATE_ALLOWED_ATTENTION = {
    "models.acceleration.health": {"acceleration_not_active"},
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


def valid_digest(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _attention_supported(row: dict) -> bool:
    """Whether one attention row is a limitation this sandbox run itself causes."""
    reason = row.get("reason_code")
    health_id = str(row.get("id") or row.get("health_id") or "")
    return reason in _UPDATE_ALLOWED_ATTENTION.get(health_id, set())


def _supported_update_attention(rows: object) -> bool:
    """Accept only the sandbox limitations this run is known to cause.

    A processor-only sandbox can run inference on accelerator hardware.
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


def _read_providers(providers: object, *, require_no_failures: bool) -> tuple[dict[str, str], bool]:
    """The evidence digest of each provider up to the first bad row, and whether all held."""
    evidence: dict[str, str] = {}
    if not isinstance(providers, list) or not providers:
        return evidence, False
    allowed_verdicts = (
        {"pass", "warn", "not_applicable"}
        if require_no_failures
        else {"pass", "warn", "fail", "not_applicable"}
    )
    for provider in providers:
        if not isinstance(provider, dict):
            return evidence, False
        health_id = provider.get("health_id")
        evidence_digest = provider.get("evidence_digest")
        valid = bool(
            isinstance(health_id, str)
            and health_id.strip()
            and isinstance(provider.get("provider_id"), str)
            and str(provider["provider_id"]).strip()
            and provider.get("terminal") in {"observed", "not_applicable"}
            and provider.get("verdict") in allowed_verdicts
            and valid_digest(provider.get("identity_digest"))
            and valid_digest(evidence_digest)
            and health_id not in evidence
        )
        if not valid:
            return evidence, False
        evidence[health_id] = evidence_digest
    return evidence, True


def _attention_is_supported(checks: tuple | None, providers: object) -> bool:
    return bool(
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


def _campaign_sealed(outcome: runner.Outcome, payload: dict | None, scan: object) -> bool:
    """Whether Doctor finished and persisted one complete, identified scan."""
    return bool(
        outcome.accepted
        and payload is not None
        and payload.get("completed") is True
        and payload.get("evidence_persisted") is True
        and isinstance(scan, dict)
        and scan.get("completeness") == "complete"
        and isinstance(scan.get("scan_id"), str)
        and bool(str(scan["scan_id"]).strip())
        and valid_digest(scan.get("baseline_digest"))
        and valid_digest(scan.get("seal_digest"))
    )


def _nothing_failed(outcome: runner.Outcome, payload: dict, checks: tuple) -> bool:
    return bool(
        outcome.ok
        and payload.get("verdict") in {"pass", "attention"}
        and all(
            check.get("verdict") in {
                "pass", "attention", "not_applicable",
            }
            for check in checks
        )
    )


def _checks_with_verdict(checks: tuple | None, verdict: str) -> list[str]:
    return sorted(
        str(check["id"])
        for check in checks or ()
        if check.get("verdict") == verdict
    )


def _refused_for_now(payload: dict | None) -> bool:
    """Whether nothing failed but a model test that could not run for now, the rule that setup's last check has."""
    if payload is None or payload.get('evidence_persisted') is not True:
        return False
    failed = [check for area in payload.get('areas') or () for check in area.get('checks') or ()
              if check.get('verdict') == 'failed']
    return bool(failed) and all(
        check.get('available') is False and check.get('reason_code') == 'model_probe_unavailable' for check in failed)


def doctor_when_models_can_run(drive: runner.Runner) -> tuple[runner.Outcome, dict[str, object]]:
    """Full diagnostics, once more after setup's own wait when only a model test was refused, as when memory was short.

    The evidence names the refusal and the wait, and is empty when the first answer stands."""
    first = drive.run('doctor', '--json', timeout=2400)
    if first.accepted or not _refused_for_now(runner.json_object(first)):
        return first, {}
    waited = drive.probe_python(
        'from daecore.assurance_runtime.model_wait import wait_until_models_run\n'
        'from daecore.config import load_config\n'
        'wait_until_models_run(load_config())\n',
        timeout=900,
    )
    return drive.run('doctor', '--json', timeout=2400), {
        'refused_for_now': first.receipt_evidence(operation='doctor'),
        'model_wait': waited.receipt_evidence(operation='wait_until_models_run'),
    }


def doctor_campaign_readback(
    drive: runner.Runner,
    *,
    require_no_failures: bool = False,
    require_model_inference: bool = False,
) -> tuple[runner.Outcome, bool, dict[str, object]]:
    """Run and parse one complete installed Doctor campaign."""
    outcome = drive.run(
        "doctor", "--json", timeout=2400, accept=(0, 1),
    )
    payload = runner.json_object(outcome)
    scan = payload.get("scan") if payload is not None else None
    providers = scan.get("providers") if isinstance(scan, dict) else None
    checks = _doctor_checks(payload)
    model_verdict = next((row["verdict"] for row in checks or () if row["id"] == "models.inference.health"), None)
    provider_evidence, providers_valid = _read_providers(providers, require_no_failures=require_no_failures)
    inference_observed = providers_valid and any(
        row["health_id"] == "models.inference.health" and row["terminal"] == "observed" and row["verdict"] == "pass"
        for row in providers
    )
    supported_attention = _attention_is_supported(checks, providers)
    completed = bool(
        _campaign_sealed(outcome, payload, scan)
        and checks is not None
        and providers_valid
        and (not require_model_inference or (model_verdict == "pass" and inference_observed))
        and (
            not require_no_failures
            or (_nothing_failed(outcome, payload, checks) and supported_attention)
        )
    )
    return outcome, completed, {
        **outcome.receipt_evidence(operation="doctor"),
        "completed": payload.get("completed") if payload is not None else None,
        "verdict": payload.get("verdict") if payload is not None else None,
        "completeness": scan.get("completeness") if isinstance(scan, dict) else None,
        "evidence_persisted": payload.get("evidence_persisted") if payload is not None else None,
        "provider_count": len(providers) if isinstance(providers, list) else None,
        "provider_evidence": provider_evidence,
        "model_inference_verdict": model_verdict,
        "model_inference_observed": inference_observed,
        "attention_checks": _checks_with_verdict(checks, "attention"),
        "failed_checks": _checks_with_verdict(checks, "failed"),
    }
