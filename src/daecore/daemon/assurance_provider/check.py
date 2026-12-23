"""What every check here shares: whose contract it answers and how it words its answer."""
from __future__ import annotations

from collections.abc import Mapping

from daecore.assurance.contracts import HealthContract
from daecore.assurance.providers import ObservationVerdict, ProviderResult, digest_evidence
from daecore.time_utils import utc_now


class Check:
    provider_id: str
    provider_version: str

    def __init__(self, *, clock=utc_now) -> None:
        self._clock = clock

    def _require_own(self, health: HealthContract) -> None:
        if health.provider_id != self.provider_id:
            raise ValueError(f"{self.provider_id} received the wrong health contract")

    def _result(self, verdict: ObservationVerdict, reason: str, counts: Mapping[str, int],
                details: tuple[str, ...] = ()) -> ProviderResult:
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason, counts),
            reason_code=reason,
            counts=counts,
            observed_at=self._clock(),
            # Which items, for the reader; the counts are the health facts.
            details=tuple(row[:512] for row in details[:20] if row.isprintable()),
        )


__all__ = ["Check"]
