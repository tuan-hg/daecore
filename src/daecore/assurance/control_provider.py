"""Feature-owned provider for assurance integrity and repair readiness."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable

from daecore.assurance.contracts import HealthContract
from daecore.assurance.events import AssuranceEventType
from daecore.assurance.integrity.breach import BreachWatcher
from daecore.assurance.ledger import AssuranceLedger, LedgerIntegrityError
from daecore.assurance.providers import (
    ObservationVerdict,
    ProviderResult,
    digest_evidence,
)


class MonitoringRepairProvider:
    provider_id = "monitoring.repair.provider"
    provider_version = "1"

    def __init__(
        self,
        ledger: AssuranceLedger,
        *,
        breach_watcher: BreachWatcher,
        repair_ready: Callable[[], bool] = lambda: False,
    ) -> None:
        self._ledger = ledger
        self._breach = breach_watcher
        self._repair_ready = repair_ready

    def observe(self, _health: HealthContract) -> ProviderResult:
        counts = {"verified_integrity_heads": 0}
        try:
            self._ledger.verify_hot_integrity()
        except LedgerIntegrityError:
            return self._result(
                ObservationVerdict.FAIL,
                "assurance_integrity_failed",
                counts,
            )
        counts["verified_integrity_heads"] = 1
        active = self._breach.current_state()
        if active.active:
            return self._result(ObservationVerdict.FAIL, "breach_active", counts)
        if not self._repair_ready():
            return self._result(ObservationVerdict.FAIL, "repair_engine_not_ready", counts)
        return self._result(
            ObservationVerdict.PASS,
            "routine_integrity_verified",
            counts,
        )

    def reconcile_observation(self, result: ProviderResult) -> None:
        """Publish fail-closed breach state after the observation boundary."""
        if result.reason_code == "assurance_integrity_failed":
            self._breach.record_integrity_failure(result.reason_code)
        if result.reason_code in {"assurance_integrity_failed", "breach_active"}:
            self._record_breach(self._breach.current_state())

    def _record_breach(self, state) -> None:
        if not state.active or self._ledger.active_breach() is not None:
            return
        facts = {
            "kind": getattr(state, "kind", None),
            "stream": getattr(state, "stream", None),
            "row_index": getattr(state, "row_index", None),
            "detected_at": getattr(state, "detected_at", None),
        }
        evidence = hashlib.sha256(
            json.dumps(facts, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        identity = evidence[:40]
        self._ledger.append(
            AssuranceEventType.BREACH_OPENED,
            {
                "issue_key": "integrity.breach",
                "state": "open",
                "reason_code": "breach_active",
                "evidence_digest": evidence,
            },
            correlation_id=f"BR-{identity}",
            event_id=f"BE-{identity}",
        )

    def _result(
        self,
        verdict: ObservationVerdict,
        reason_code: str,
        counts: dict[str, int],
    ) -> ProviderResult:
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason_code, counts),
            reason_code=reason_code,
            counts=counts,
        )


__all__ = ["MonitoringRepairProvider"]
