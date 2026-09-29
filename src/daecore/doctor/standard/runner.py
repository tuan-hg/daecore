"""Read-only standard Doctor over the latest bounded assurance evidence."""
from __future__ import annotations

import json
import time
from typing import Any

from daecore.assurance.catalog import AssuranceCatalog
from daecore.assurance.contracts import HealthContract
from daecore.assurance.monitoring import AssuranceMonitor, HealthSnapshot
from daecore.doctor.guidance import action_for_reason
from daecore.doctor.standard.contracts import (
    CheckResult,
    DoctorResult,
    FindingResult,
    doctor_verdict,
)
from daecore.doctor.standard.engine import assemble_standard_result
from daecore.time_utils import format_time


class StandardDoctorRunner:
    """Render the latest bounded observations without running or repairing."""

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
        with self._ledger.standard_projection_snapshot():
            observations = [
                (health, self._monitor.recorded_snapshot(health.health_id))
                for health in self._ordered_health()
            ]
            finding_rows = [
                self._active_finding(health, snapshot)
                for health, snapshot in observations
            ]
            self._ledger.verify_standard_projection_links(
                snapshots=tuple(snapshot for _health, snapshot in observations),
                findings=tuple(row for row in finding_rows if row is not None),
            )

        checks = tuple(
            self._check_result(health, snapshot, finding_row)
            for (health, snapshot), finding_row in zip(
                observations,
                finding_rows,
                strict=True,
            )
        )
        return assemble_standard_result(
            checks,
            completed=True,
            evidence_persisted=False,
            duration_ms=max(0, round((self._clock() - started) * 1000)),
        )

    def _ordered_health(self) -> tuple[HealthContract, ...]:
        return self._catalog.ordered_health_contracts

    def _check_result(
        self,
        health: HealthContract,
        snapshot: HealthSnapshot,
        finding_row: dict[str, Any] | None,
    ) -> CheckResult:
        snapshot = self._monitor.apply_freshness(snapshot)
        current = self._monitor.current_evidence(snapshot)
        if current is not snapshot:
            # The original observation and finding were verified above. They
            # describe the old subject, not the replacement awaiting a check.
            snapshot = current
            finding_row = None
        findings: tuple[FindingResult, ...] = ()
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
        return CheckResult(
            check_id=health.health_id,
            name=health.public_name,
            area=health.area,
            verdict=doctor_verdict(snapshot.verdict),
            reason_code=snapshot.reason_code,
            action=action_for_reason(snapshot.reason_code),
            evidence_digest=snapshot.evidence_digest,
            observed_at=format_time(snapshot.observed_at),
            counts=snapshot.counts,
            findings=findings,
        )

    def _active_finding(
        self,
        health: HealthContract,
        snapshot: HealthSnapshot,
    ) -> dict[str, Any] | None:
        issue_key = f"{health.finding_policy.issue_namespace}:{snapshot.scope_ref}"
        return self._ledger.active_finding(issue_key, snapshot.scope_ref)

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
