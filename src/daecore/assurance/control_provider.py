"""Feature-owned adapter over the assurance integrity owner."""
from __future__ import annotations

from daecore.assurance.contracts import HealthContract
from daecore.assurance.integrity.proof import (
    AssuranceIntegrityOwner,
    IntegrityProofVerdict,
)
from daecore.assurance.providers import (
    ObservationVerdict,
    ProviderResult,
)


class MonitoringRepairProvider:
    provider_id = "monitoring.repair.provider"
    provider_version = "1"

    def __init__(
        self,
        integrity: AssuranceIntegrityOwner,
    ) -> None:
        self._integrity = integrity

    def observe(self, _health: HealthContract) -> ProviderResult:
        proof = self._integrity.prove_bounded()
        verdict = (
            ObservationVerdict.PASS
            if proof.verdict is IntegrityProofVerdict.PASS
            else ObservationVerdict.FAIL
        )
        return ProviderResult(
            verdict,
            proof.evidence_digest,
            reason_code=proof.reason_code,
            counts=proof.counts,
        )


__all__ = ["MonitoringRepairProvider"]
