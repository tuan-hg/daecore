"""Assurance provider for durable recovery-checkpoint freshness."""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from daecore import file_probe
from daecore.assurance.campaign import (
    CampaignEstimate,
    CampaignWorkPlan,
    digest_identity,
    path_identity,
)
from daecore.assurance.events import AssuranceEventType
from daecore.assurance.ledger import AssuranceLedger
from daecore.assurance.providers import (
    DeferredAssuranceEvent,
    ObservationUnavailable,
    ObservationVerdict,
    ProviderResult,
    digest_evidence,
)
from daecore.backup.checkpoint.contracts import (
    RECOVERY_GRACE_AGE,
    RECOVERY_PASS_AGE,
    CheckpointError,
    CheckpointScratchUnavailable,
)
from daecore.time_utils import utc_now


class RecoveryCheckpointProvider:
    """Bind recorded verification to currently retained compatible checkpoints."""

    provider_id = "recovery.checkpoints.provider"
    provider_version = "2"

    def __init__(
        self,
        ledger: AssuranceLedger,
        engine: Any,
        *,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._ledger = ledger
        self._engine = engine
        self._clock = clock

    def _eligible(self, now: datetime):
        from daecore.backup.checkpoint.inventory import recovery_candidates

        return recovery_candidates(self._engine.managed_inventory(), now=now)

    def _result(
        self,
        verdict: ObservationVerdict,
        reason_code: str,
        *,
        verified_count: int,
        failed_count: int,
        now: datetime,
        evidence: object,
    ) -> ProviderResult:
        counts = {
            "verified_checkpoints": verified_count,
            "failed_attempts": failed_count,
        }
        return ProviderResult(
            verdict=verdict,
            reason_code=reason_code,
            counts=counts,
            evidence_digest=digest_identity({
                'provider_version': self.provider_version,
                'summary': digest_evidence(self.provider_id, verdict, reason_code, counts),
                'proof': evidence,
            }),
            observed_at=now,
        )

    def observe(self, health) -> ProviderResult:
        if health is not None and health.provider_id != self.provider_id:
            raise ValueError("recovery provider received the wrong health contract")
        now = self._clock()
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("recovery provider clock must be timezone-aware")
        candidates = self._eligible(now)
        status = self._ledger.checkpoint_status(
            {entry.checkpoint_id: entry.manifest_digest for entry in candidates})
        evidence = {
            'candidates': [(entry.checkpoint_id, entry.manifest_digest, entry.created_at.isoformat()) for entry in candidates],
            'verified_events': [event.event_hash for event in status.verified],
            'latest_failed': None if status.latest_failed is None else status.latest_failed.event_hash,
        }
        if not status.applicable:
            return self._result(
                ObservationVerdict.NOT_APPLICABLE,
                "recovery_not_yet_applicable",
                verified_count=0,
                failed_count=0,
                now=now,
                evidence=evidence,
            )

        latest = status.latest_verified
        if latest is None:
            return self._result(
                ObservationVerdict.FAIL,
                "recovery_checkpoint_attempt_failed" if status.latest_failed is not None else "recovery_checkpoint_missing",
                verified_count=0,
                failed_count=status.failed_count,
                now=now,
                evidence=evidence,
            )

        verified_ids = {event.payload['checkpoint_id'] for event in status.verified}
        # Rechecking an old backup does not make its captured data newer.
        latest_time = max(entry.created_at for entry in candidates if entry.checkpoint_id in verified_ids)
        if status.latest_failed is not None and status.latest_failed.sequence > latest.sequence:
            return self._result(
                ObservationVerdict.FAIL,
                "recovery_checkpoint_attempt_failed",
                verified_count=status.verified_count,
                failed_count=status.failed_count,
                now=now,
                evidence=evidence,
            )

        age = now - latest_time
        if age <= RECOVERY_PASS_AGE:
            verdict = ObservationVerdict.PASS
            reason = "recovery_checkpoint_fresh"
        elif age <= RECOVERY_GRACE_AGE:
            verdict = ObservationVerdict.WARN
            reason = "recovery_checkpoint_aging"
        else:
            verdict = ObservationVerdict.FAIL
            reason = "recovery_checkpoint_stale"
        return self._result(
            verdict,
            reason,
            verified_count=status.verified_count,
            failed_count=status.failed_count,
            now=now,
            evidence=evidence,
        )


class RecoverySemanticProvider(RecoveryCheckpointProvider):
    """Doctor-only semantic restore of the newest eligible checkpoint."""

    # It reads the caller's health records and backup engine, so Doctor runs it on its own thread.
    on_caller = True

    provider_id = RecoveryCheckpointProvider.provider_id
    provider_version = RecoveryCheckpointProvider.provider_version

    def __init__(
        self,
        ledger: AssuranceLedger,
        engine: Any,
        *,
        master_key: bytes,
        scratch_root: Path | str | None = None,
        verifier: Callable[..., Any] | None = None,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        super().__init__(ledger, engine, clock=clock)
        self._master_key = bytes(master_key)
        self._scratch_root = scratch_root
        if verifier is None:
            from daecore.backup.checkpoint.verify import verify_checkpoint

            verifier = verify_checkpoint
        self._verifier = verifier

    @staticmethod
    def _entry_subject(entry) -> tuple[int, str, int]:
        if entry.path is None or not file_probe.path_is_dir(entry.path):
            raise CheckpointError("managed checkpoint path is unavailable")
        facts: list[dict[str, object]] = []
        total = 0
        try:
            candidates = sorted(
                file_probe.path_rglob(entry.path, "*"),
                key=lambda item: item.relative_to(entry.path).as_posix(),
            )
        except OSError as exc:
            raise CheckpointError("managed checkpoint inventory is unreadable") from exc
        for candidate in candidates:
            identity = path_identity(candidate)
            if identity.get("state") == "unreadable":
                raise CheckpointError("managed checkpoint member is unreadable")
            if identity.get("state") == "file":
                total += int(identity.get("size", 0))
            facts.append(
                {
                    "member_ref": digest_identity(
                        candidate.relative_to(entry.path).as_posix()
                    ),
                    "identity": identity,
                }
            )
        return total, digest_identity(facts), len(facts)

    def _estimate(self, health) -> tuple[CampaignEstimate, Any | None]:
        if health.provider_id != self.provider_id:
            raise ValueError("recovery provider received the wrong health contract")
        self._ledger.reverify_integrity()
        latched = self._ledger.recovery_policy() is not None
        entries = self._eligible(self._clock()) if latched else ()
        entry = entries[0] if entries else None
        if entry is None:
            size, members_digest, member_count = 0, None, 0
        else:
            size, members_digest, member_count = self._entry_subject(entry)
        material: dict[str, object] = {
            "schema": "daecore.recovery-assurance-subject.v1",
            "latched": latched,
            "inventory_count": len(entries),
        }
        if entry is not None:
            material["checkpoint"] = {
                "checkpoint_id": entry.checkpoint_id,
                "manifest_digest": entry.manifest_digest,
                "source_digest": entry.source_digest,
                "member_count": member_count,
                "members_digest": members_digest,
                "total_bytes": size,
            }
        return (
            CampaignEstimate(
                identity_digest=digest_identity(material),
                work_units=max(1, size),
                work_unit="bytes",
                scratch_bytes=(max(1024 * 1024, size * 2) if entry else 0),
            ),
            entry,
        )

    def plan(self, health) -> CampaignWorkPlan:
        estimate, _entry = self._estimate(health)
        return CampaignWorkPlan(
            provider_id=self.provider_id,
            provider_version=self.provider_version,
            work_units=estimate.work_units,
            work_unit=estimate.work_unit,
            scratch_bytes=estimate.scratch_bytes,
            identity_digest=estimate.identity_digest,
        )

    def identity_digest(self, health) -> str:
        estimate, _entry = self._estimate(health)
        return estimate.identity_digest

    def observe_campaign(self, health, plan: CampaignWorkPlan, advance) -> ProviderResult:
        _estimate, entry = self._estimate(health)
        now = self._clock()
        if self._ledger.recovery_policy() is None:
            advance(plan.work_units)
            return self._result(
                ObservationVerdict.NOT_APPLICABLE,
                "recovery_not_yet_applicable",
                verified_count=0,
                failed_count=0,
                now=now,
                evidence=plan.identity_digest,
            )
        if entry is None or entry.path is None:
            advance(plan.work_units)
            return self._result(
                ObservationVerdict.FAIL,
                "recovery_checkpoint_missing",
                verified_count=0,
                failed_count=0,
                now=now,
                evidence=plan.identity_digest,
            )
        try:
            verified = self._verifier(
                entry.path,
                master_key=self._master_key,
                scratch_root=self._scratch_root,
            )
        except CheckpointScratchUnavailable as exc:
            # Space, contention or scratch custody says nothing about the checkpoint.
            raise ObservationUnavailable('checkpoint_scratch_unavailable', details=(str(exc),)) from exc
        except Exception:  # noqa: BLE001 - any verification failure is this provider's FAIL verdict
            advance(plan.work_units)
            result = self._result(
                ObservationVerdict.FAIL,
                "recovery_checkpoint_restore_failed",
                verified_count=0,
                failed_count=1,
                now=now,
                evidence=plan.identity_digest,
            )
            return ProviderResult(
                verdict=result.verdict,
                evidence_digest=result.evidence_digest,
                reason_code=result.reason_code,
                counts=result.counts,
                observed_at=result.observed_at,
                deferred_events=(
                    DeferredAssuranceEvent(
                        AssuranceEventType.CHECKPOINT_FAILED,
                        {
                            "checkpoint_id": entry.checkpoint_id,
                            "state": "failed",
                            "reason_code": "checkpoint_restore_failed",
                        },
                        correlation_id=f"checkpoint-{entry.checkpoint_id}",
                    ),
                ),
            )
        advance(plan.work_units)
        result = self._result(
            ObservationVerdict.PASS,
            "recovery_checkpoint_restored",
            verified_count=1,
            failed_count=0,
            now=now,
            evidence=(plan.identity_digest, entry.manifest_digest, verified.evidence_digest),
        )
        return ProviderResult(
            verdict=result.verdict,
            evidence_digest=result.evidence_digest,
            reason_code=result.reason_code,
            counts=result.counts,
            observed_at=result.observed_at,
            deferred_events=(
                DeferredAssuranceEvent(
                    AssuranceEventType.CHECKPOINT_VERIFIED,
                    {
                        "checkpoint_id": entry.checkpoint_id,
                        "state": "verified",
                        "manifest_digest": entry.manifest_digest,
                        "evidence_digest": str(verified.evidence_digest),
                    },
                    correlation_id=f"checkpoint-{entry.checkpoint_id}",
                ),
            ),
        )


__all__ = ["RecoveryCheckpointProvider", "RecoverySemanticProvider"]
