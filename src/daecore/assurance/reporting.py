"""Neutral, content-free reports derived from the assurance ledger."""
from __future__ import annotations

import json
from typing import Any

from daecore.assurance.catalog import AssuranceCatalog
from daecore.assurance.integrity.proof import (
    IntegrityProof,
    IntegrityProofLevel,
)
from daecore.assurance.ledger import AssuranceLedgerEvent, LedgerIntegrityError

ASSURANCE_REPORT_SCHEMA_VERSION = 2


def _proof_row(proof: IntegrityProof) -> dict[str, Any]:
    return {
        "level": proof.level.value,
        "verdict": proof.verdict.value,
        "reason_code": proof.reason_code,
        "evidence_digest": proof.evidence_digest,
        "ledger_sequence": proof.ledger_sequence,
        "ledger_hash": proof.ledger_hash,
        "checkpoint_count": proof.checkpoint_count,
        "covered_sequence": proof.covered_sequence,
        "covered_root": proof.covered_root,
    }


def _require_proof(proof: IntegrityProof, level: IntegrityProofLevel) -> None:
    accepted = {level}
    if level is IntegrityProofLevel.CONSISTENCY:
        accepted.add(IntegrityProofLevel.FULL)
    if not isinstance(proof, IntegrityProof) or proof.level not in accepted:
        raise TypeError(f"the report requires one {level.value} integrity proof")
    if not proof.ok:
        raise LedgerIntegrityError(
            f"integrity proof failed: {proof.reason_code}"
        )
    if proof.ledger_sequence is None or proof.ledger_hash is None:
        raise LedgerIntegrityError("integrity proof has no ledger boundary")


def build_audit_report(
    ledger,
    proof: IntegrityProof,
    *,
    limit: int | None = 100,
) -> dict[str, Any]:
    _require_proof(proof, IntegrityProofLevel.CONSISTENCY)
    events = ledger.recent_events_at_boundary(
        sequence=proof.ledger_sequence,
        event_hash=proof.ledger_hash,
        limit=limit,
    )
    return {
        "schema_version": ASSURANCE_REPORT_SCHEMA_VERSION,
        "report": "audit",
        "completed": True,
        "ledger_head": {
            "sequence": proof.ledger_sequence,
            "event_hash": proof.ledger_hash,
        },
        "integrity": _proof_row(proof),
        "events": [_event_row(event) for event in events],
    }


def _event_row(event: AssuranceLedgerEvent) -> dict[str, Any]:
    return {
        "sequence": event.sequence,
        "timestamp": event.timestamp,
        "event": event.event_type.value,
        "scope": event.scope_ref,
        "payload": event.payload,
        "event_hash": event.event_hash,
    }


def build_monitoring_report(
    ledger, proof: IntegrityProof, *, catalog: AssuranceCatalog,
) -> dict[str, Any]:
    _require_proof(proof, IntegrityProofLevel.CONSISTENCY)
    snapshot = ledger.projection_snapshot_at_boundary(
        sequence=proof.ledger_sequence,
        event_hash=proof.ledger_hash,
        tables=(
            "assurance_monitor_state",
            "assurance_findings",
            "assurance_repairs",
            "assurance_breach_state",
            "assurance_scans",
        ),
    )
    names = {
        health_id: (contract.public_name, contract.area.value)
        for health_id, contract in catalog.health_contracts.items()
    }
    providers = []
    for row in sorted(
        snapshot["assurance_monitor_state"],
        key=lambda item: (str(item["health_id"]), str(item["scope_ref"])),
    ):
        name, area = names.get(
            str(row["health_id"]),
            (str(row["health_id"]), "Unmapped"),
        )
        payload = _payload(row, "provider")
        providers.append(
            {
                "health_id": str(row["health_id"]),
                "name": name,
                "area": area,
                "scope": str(row["scope_ref"]),
                "verdict": str(row["verdict"]),
                "reason_code": payload.get("reason_code"),
                "observed_at": str(row["observed_at"]),
                "evaluated_at": str(row["evaluated_at"]),
            }
        )
    finding_rows = sorted(
        (
            row
            for row in snapshot["assurance_findings"]
            if row["state"] != "resolved"
        ),
        key=lambda row: (
            int(row["last_event_sequence"]),
            str(row["issue_key"]),
            str(row["scope_ref"]),
        ),
    )[:256]
    findings = [
        _finding_row(row, names)
        for row in finding_rows
    ]
    repair_rows = sorted(
        (
            row
            for row in snapshot["assurance_repairs"]
            if row["state"] not in {"verified", "blocked", "failed"}
        ),
        key=lambda row: (
            int(row["last_event_sequence"]),
            str(row["work_id"]),
        ),
    )[:256]
    repairs = [
        _repair_row(row)
        for row in repair_rows
    ]
    breaches = [
        {
            "scope": str(row["scope_ref"]),
            "issue_key": str(row["issue_key"]),
            "state": str(row["state"]),
            "opened_at": str(row["opened_at"]),
            "updated_at": str(row["updated_at"]),
        }
        for row in snapshot["assurance_breach_state"]
    ]
    scans = sorted(
        snapshot["assurance_scans"],
        key=lambda row: int(row["last_event_sequence"]),
        reverse=True,
    )[:20]
    return {
        "schema_version": ASSURANCE_REPORT_SCHEMA_VERSION,
        "report": "monitoring",
        "completed": True,
        "catalog_digest": catalog.digest,
        "integrity": _proof_row(proof),
        "providers": providers,
        "findings": findings,
        "repairs": repairs,
        "breaches": breaches,
        "recent_campaigns": [
            {
                "scan_id": str(row["scan_id"]),
                "completeness": str(row["completeness"]),
                "started_at": str(row["started_at"]),
                "ended_at": (
                    None if row["ended_at"] is None else str(row["ended_at"])
                ),
            }
            for row in scans
        ],
    }


def _finding_row(row: dict[str, Any], names) -> dict[str, Any]:
    payload = _payload(row, "finding")
    health_id = str(row["health_id"])
    name, area = names.get(health_id, (health_id, "Unmapped"))
    return {
        "issue_key": str(row["issue_key"]),
        "health_id": health_id,
        "name": name,
        "area": area,
        "scope": str(row["scope_ref"]),
        "state": str(row["state"]),
        "reason_code": payload.get("reason_code"),
        "updated_at": str(row["updated_at"]),
    }


def _repair_row(row: dict[str, Any]) -> dict[str, Any]:
    payload = _payload(row, "repair")
    return {
        "recipe": str(row["recipe_id"]),
        "scope": str(row["scope_ref"]),
        "state": str(row["state"]),
        "reason_code": payload.get("reason_code"),
        "updated_at": str(row["updated_at"]),
    }


def _payload(row: dict[str, Any], kind: str) -> dict[str, Any]:
    try:
        payload = json.loads(row["payload"])
    except (KeyError, TypeError, ValueError) as exc:
        raise LedgerIntegrityError(f"{kind} report payload is malformed") from exc
    if not isinstance(payload, dict):
        raise LedgerIntegrityError(f"{kind} report payload is not an object")
    return payload


__all__ = [
    "ASSURANCE_REPORT_SCHEMA_VERSION",
    "build_audit_report",
    "build_monitoring_report",
]
