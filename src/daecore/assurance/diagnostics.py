"""Verified, content-free assurance context for Doctor."""
from __future__ import annotations

import json
from typing import Any

from daecore.assurance.catalog import AssuranceCatalog
from daecore.assurance.integrity.proof import (
    IntegrityProof,
    IntegrityProofLevel,
)
from daecore.assurance.ledger import LedgerIntegrityError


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


def _require_proof(proof: IntegrityProof) -> None:
    accepted = {IntegrityProofLevel.CONSISTENCY, IntegrityProofLevel.FULL}
    if not isinstance(proof, IntegrityProof) or proof.level not in accepted:
        raise TypeError("diagnostics require a consistency or full integrity proof")
    if not proof.ok:
        raise LedgerIntegrityError(
            f"integrity proof failed: {proof.reason_code}"
        )
    if proof.ledger_sequence is None or proof.ledger_hash is None:
        raise LedgerIntegrityError("integrity proof has no ledger boundary")


def build_diagnostics(
    ledger, proof: IntegrityProof, *, catalog: AssuranceCatalog,
) -> dict[str, Any]:
    _require_proof(proof)
    snapshot = ledger.projection_snapshot_at_boundary(
        sequence=proof.ledger_sequence,
        event_hash=proof.ledger_hash,
        tables=(
            "assurance_findings",
            "assurance_repairs",
            "assurance_breach_state",
        ),
    )
    names = {
        health_id: (contract.public_name, contract.area.value)
        for health_id, contract in catalog.health_contracts.items()
    }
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
    return {
        "integrity": _proof_row(proof),
        "findings": findings,
        "repairs": repairs,
        "breaches": breaches,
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


__all__ = ["build_diagnostics"]
