"""Neutral, content-free reports derived from the assurance ledger."""
from __future__ import annotations

import json
from typing import Any

from daecore.assurance.builtin import build_builtin_catalog
from daecore.assurance.ledger import AssuranceLedgerEvent, LedgerIntegrityError


def build_audit_report(ledger, *, limit: int | None = 100) -> dict[str, Any]:
    head = ledger.head()
    events = ledger.recent_events(limit=limit)
    return {
        "schema_version": 1,
        "report": "audit",
        "completed": True,
        "ledger_head": {
            "sequence": head.sequence,
            "event_hash": head.event_hash,
        },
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


def build_monitoring_report(ledger) -> dict[str, Any]:
    ledger.verify_integrity()
    ledger.verify_projection_consistency()
    catalog = build_builtin_catalog()
    names = {
        health_id: (contract.public_name, contract.area.value)
        for health_id, contract in catalog.health_contracts.items()
    }
    providers = []
    for row in sorted(
        ledger.monitor_states(),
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
    findings = [_finding_row(row, names) for row in ledger.active_findings()]
    repairs = [_repair_row(row) for row in ledger.active_repairs()]
    breaches = [
        {
            "scope": str(row["scope_ref"]),
            "issue_key": str(row["issue_key"]),
            "state": str(row["state"]),
            "opened_at": str(row["opened_at"]),
            "updated_at": str(row["updated_at"]),
        }
        for row in ledger.breach_states()
        if str(row["state"]) not in {"acknowledged", "closed", "resolved"}
    ]
    scans = sorted(
        ledger.scans(),
        key=lambda row: int(row["last_event_sequence"]),
        reverse=True,
    )[:20]
    return {
        "schema_version": 1,
        "report": "monitoring",
        "completed": True,
        "catalog_digest": catalog.digest,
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


__all__ = ["build_audit_report", "build_monitoring_report"]
