"""Bounded standard-Doctor evidence collection and post-seal repair routing."""
from __future__ import annotations

import json
import time
from typing import Any

from daecore.assurance.catalog import AssuranceCatalog
from daecore.assurance.contracts import HealthContract, StandardEvidencePolicy
from daecore.assurance.monitoring import AssuranceMonitor, HealthSnapshot
from daecore.doctor.standard.contracts import (
    CheckResult,
    DoctorResult,
    FindingResult,
    RepairResult,
    doctor_verdict,
)
from daecore.doctor.standard.engine import assemble_standard_result
from daecore.time_utils import format_time


class StandardDoctorRunner:
    """Execute bounded providers, seal the batch, then consider repair."""

    def __init__(
        self,
        catalog: AssuranceCatalog,
        monitor: AssuranceMonitor,
        ledger: Any,
        *,
        clock=time.monotonic,
    ) -> None:
        self._catalog = catalog
        self._monitor = monitor
        self._ledger = ledger
        self._clock = clock

    def run(self) -> DoctorResult:
        started = self._clock()
        observations: list[tuple[HealthContract, HealthSnapshot]] = []
        for health in self._ordered_health():
            if health.standard_evidence is StandardEvidencePolicy.LIVE_BOUNDED:
                snapshot = self._monitor.run_health(
                    health.health_id,
                    admit_repairs=False,
                )
            else:
                snapshot = self._monitor.reconcile_freshness(
                    health.health_id,
                    admit_repairs=False,
                )
            observations.append((health, snapshot))

        # Every observation/freshness transition above is durable before any
        # repair admission below can alter measured state.
        for _health, snapshot in observations:
            self._monitor.admit_automatic_repairs(snapshot)

        checks = tuple(
            self._check_result(health, snapshot)
            for health, snapshot in observations
        )
        return assemble_standard_result(
            checks,
            completed=True,
            evidence_persisted=True,
            duration_ms=max(0, round((self._clock() - started) * 1000)),
        )

    def _ordered_health(self) -> tuple[HealthContract, ...]:
        return self._catalog.ordered_health_contracts

    def _check_result(
        self,
        health: HealthContract,
        snapshot: HealthSnapshot,
    ) -> CheckResult:
        issue_key = f"{health.finding_policy.issue_namespace}:{snapshot.scope_ref}"
        finding_row = self._ledger.active_finding(issue_key, snapshot.scope_ref)
        findings: tuple[FindingResult, ...] = ()
        repairs: tuple[RepairResult, ...] = ()
        if finding_row is not None:
            payload = self._payload(finding_row)
            findings = (
                FindingResult(
                    state=str(finding_row["state"]),
                    reason_code=(
                        None
                        if payload.get("reason_code") is None
                        else str(payload["reason_code"])
                    ),
                ),
            )
            repair_rows = self._ledger.repairs_for_occurrence(
                str(finding_row["occurrence_id"]),
                snapshot.scope_ref,
            )
            repairs = tuple(
                RepairResult(str(row["recipe_id"]), str(row["state"]))
                for row in repair_rows
            )
        return CheckResult(
            check_id=health.health_id,
            name=health.public_name,
            area=health.area,
            verdict=doctor_verdict(snapshot.verdict),
            reason_code=snapshot.reason_code,
            evidence_digest=snapshot.evidence_digest,
            observed_at=format_time(snapshot.observed_at),
            counts=snapshot.counts,
            findings=findings,
            repairs=repairs,
        )

    @staticmethod
    def _payload(row: dict[str, Any]) -> dict[str, Any]:
        try:
            payload = json.loads(row["payload"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Doctor finding projection payload is malformed") from exc
        if not isinstance(payload, dict):
            raise ValueError("Doctor finding projection payload is not an object")
        return payload


__all__ = ["StandardDoctorRunner"]
