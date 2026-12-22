"""One-pass Doctor campaign orchestration over feature-owned providers."""
from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from daecore.assurance.intent import IntentRegistry, resolve_capability_intent
from daecore.assurance.providers import (
    ObservationVerdict,
    ProviderRegistry,
    ProviderResult,
    digest_evidence,
)
from daecore.doctor.campaign import Campaign
from daecore.doctor.checks import CHECK_WORKERS, PlannedCheck, run_checks
from daecore.doctor.contracts import (
    ASSURANCE_RECORD_CHANGED,
    DoctorResult,
    DoctorVerdict,
    ScanCompleteness,
    ScanResult,
    ScanTerminal,
)
from daecore.doctor.guidance import action_for_reason
from daecore.doctor.records import observed_record, unobserved_record
from daecore.doctor.results import summarize_checks
from daecore.time_utils import utc_now


@dataclass(frozen=True, slots=True)
class _IntentPlan:
    """The plan of a check that the user's intent answers without running it."""

    identity_digest: str
    provider_version: str = "1"
    work_units: int = 1
    work_unit: str = "checks"


def _blocker(reason_code: str, owner: str) -> dict[str, str | None]:
    return {"reason_code": reason_code, "owner": owner, "action": action_for_reason(reason_code)}


class CampaignRunner:
    """Estimate, observe, validate, and seal one immutable campaign."""

    def __init__(
        self,
        catalog,
        providers: ProviderRegistry,
        store,
        *,
        identity,
        intents: IntentRegistry | None = None,
        clock=utc_now,
        monotonic=time.monotonic,
        scan_id_factory=lambda: f"DS-{uuid.uuid4()}",
        scratch_capacity: Callable[[], int] | None = None,
        unavailable: dict[str, str] | None = None,
        blocker: dict[str, str | None] | None = None,
        workers: int = CHECK_WORKERS,
    ) -> None:
        self.catalog = catalog
        self.providers = providers
        self.store = store
        self.identity = identity
        self.intents = intents
        self.clock = clock
        self.monotonic = monotonic
        self.scan_id_factory = scan_id_factory
        self.scratch_capacity = scratch_capacity
        self.unavailable = unavailable or {}
        self.blocker = blocker
        self.workers = workers

    def run(self, *, progress_factory: Any | None = None) -> DoctorResult:
        campaign = self._begin()
        try:
            for health in campaign.ordered:
                self._plan(campaign, health)
            self._refuse_without_scratch(campaign)
            self._observe(campaign, progress_factory)
            campaign.ended_at = self._now()
            voided = self._what_voids(campaign)
            if voided is not None:
                return self._invalidated(campaign, *voided)
            campaign.validated = True
            if self.store is None or campaign.watermark is None:
                scan = campaign.scan(ScanCompleteness.PARTIAL)
                return self._result(campaign, scan, blocker=campaign.blocker)
            return self._publish(campaign)
        except KeyboardInterrupt:
            if campaign.sealed:
                raise
            return self._interrupted(campaign, "operator_interrupted", void=True)
        except Exception:
            if campaign.sealed:
                raise
            reason_code = "proof_persistence_failed" if campaign.validated else "subject_identity_unverified"
            return self._interrupted(campaign, reason_code, void=not campaign.validated)

    def _now(self) -> datetime:
        value = self.clock()
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Doctor campaign clock must be timezone-aware")
        return value

    def _begin(self) -> Campaign:
        started_monotonic = self.monotonic()
        started_at = self._now()
        scan_id = self.scan_id_factory()
        watermark, blocker = None, self.blocker
        if self.store is not None:
            try:
                watermark = self.store.begin(scan_id, self.catalog.digest)
            except Exception:  # noqa: BLE001 - continue independent observations, without publication
                blocker = _blocker("proof_persistence_failed", "assurance authority")
        return Campaign(
            scan_id=scan_id,
            started_at=started_at,
            started_monotonic=started_monotonic,
            watermark=watermark,
            blocker=blocker,
            baseline=self.identity.capture(),
            ordered=tuple(self.catalog.ordered_health_contracts),
        )

    def _intent_result(self, health, now: datetime) -> ProviderResult | None:
        if self.intents is None:
            return None
        capability = self.catalog.capabilities[health.capability_id]
        intent = resolve_capability_intent(capability, self.intents)
        if intent.valid and intent.applicable:
            return None
        verdict = (
            ObservationVerdict.NOT_APPLICABLE
            if intent.valid
            else ObservationVerdict.FAIL
        )
        return ProviderResult(
            verdict,
            digest_evidence(health.provider_id, verdict, intent.reason_code),
            reason_code=intent.reason_code,
            observed_at=now,
        )

    def _plan(self, campaign: Campaign, health) -> None:
        """Plan one check, or record why it will not run."""
        health_id = health.health_id
        answered = self._intent_result(health, campaign.started_at)
        if answered is not None:
            campaign.records[health_id] = observed_record(health, _IntentPlan(campaign.baseline), answered)
            campaign.results[health_id] = answered
            return
        provider = self.providers.get(health.provider_id)
        if provider is None:
            reason_code = self.unavailable.get(health.provider_id, "provider_missing")
            campaign.records[health_id] = unobserved_record(health, ScanTerminal.MISSING, reason_code)
            return
        try:
            plan = provider.plan(health)
            if plan.provider_id != health.provider_id:
                raise ValueError("provider plan identity differs from the catalog")
        except Exception:  # noqa: BLE001 - a provider that cannot plan is recorded as failed
            campaign.records[health_id] = unobserved_record(
                health, ScanTerminal.FAILED, "provider_planning_failed"
            )
            return
        campaign.planned[health_id] = PlannedCheck(health, provider, plan)

    def _refuse_without_scratch(self, campaign: Campaign) -> None:
        """Fail each check that needs more scratch space than there is."""
        if self.scratch_capacity is None:
            return
        needing = [check for check in campaign.planned.values() if check.plan.scratch_bytes]
        try:
            available = self.scratch_capacity()
            if isinstance(available, bool) or not isinstance(available, int) or available < 0:
                raise ValueError("scratch capacity must be non-negative")
            # Checks that need scratch take turns on the caller's thread and release it
            # before the next, so each needs room for itself and never for the sum.
            refused = [check for check in needing if check.plan.scratch_bytes > available]
            reason_code = "insufficient_scratch_space"
        except Exception:  # noqa: BLE001 - a failed preflight is recorded on every check that needs scratch
            refused, reason_code = needing, "scratch_preflight_failed"
        for check in refused:
            campaign.records[check.health.health_id] = check.unobserved(ScanTerminal.FAILED, reason_code)

    def _observe(self, campaign: Campaign, progress_factory) -> None:
        pending = campaign.unrecorded()
        # Progress is told how many checks will run; each reports its own work.
        progress_context = (
            progress_factory(len(pending))
            if progress_factory is not None and pending
            else nullcontext(None)
        )
        with progress_context as progress:
            run_checks(pending, progress, workers=self.workers, finished=campaign.finish)

    def _what_voids(self, campaign: Campaign) -> tuple[str, tuple[str, ...]] | None:
        """Why the observations no longer count and what moved, by name, or ``None``.

        The names can be empty: a subject can change without saying which part did.
        """
        try:
            current = self.identity.capture()
            if current != campaign.baseline:
                changed, moved = True, tuple(self.identity.changes(campaign.baseline, current))
            else:
                moved = campaign.first_moved()
                changed = bool(moved)
            if campaign.watermark is not None and not self.store.ledger_unchanged(campaign.watermark):
                changed, moved = True, (*moved, ASSURANCE_RECORD_CHANGED)
        except Exception:  # noqa: BLE001 - unreadable identity cannot validate the observations
            return "subject_identity_unverified", ()
        return ("subject_identity_changed", moved) if changed else None

    def _invalidated(self, campaign: Campaign, reason_code: str, moved: tuple[str, ...]) -> DoctorResult:
        campaign.void(ScanTerminal.INVALIDATED, reason_code)
        scan = campaign.scan(ScanCompleteness.INVALIDATED, changed=moved)
        if campaign.watermark is not None:
            self.store.seal_terminal(scan, reason_code=reason_code)
        campaign.sealed = True
        return self._result(campaign, scan)

    def _publish(self, campaign: Campaign) -> DoctorResult:
        """Store the observations, prove the record that now holds them, then seal the scan."""
        self._store_observations(campaign)
        try:
            self.store.anchor()
        except Exception:  # noqa: BLE001 - an unanchored scan is reported as interrupted
            return self._interrupted(campaign, "proof_checkpoint_failed")
        event_semantics = campaign.results.get("observability.event-schema.health")
        if event_semantics is None:
            return self._interrupted(campaign, "event_semantics_unverified")
        proof = self.store.verify_integrity(event_semantics)
        if not proof.ok:
            self._record_failed_integrity(campaign, proof)
            return self._interrupted(campaign, proof.reason_code)
        scan = campaign.scan(campaign.completeness(), seal=True)
        diagnostics = self.store.diagnostics(proof, self.catalog)
        self.store.seal_terminal(scan)
        campaign.sealed = True
        return self._result(campaign, scan, diagnostics=diagnostics)

    def _store_observations(self, campaign: Campaign) -> None:
        deferred_events = []
        for health in campaign.ordered:
            result = campaign.results.get(health.health_id)
            if result is None:
                continue
            self.store.seal_observation(health, result, campaign.records[health.health_id].provider_version)
            deferred_events.extend(result.deferred_events)
        self.store.seal_deferred(tuple(deferred_events))

    @staticmethod
    def _record_failed_integrity(campaign: Campaign, proof) -> None:
        """Let the final integrity proof replace the bounded monitor check, and only that one."""
        check = campaign.planned.get("monitoring.repair.health")
        if check is None:
            return
        failed = ProviderResult(
            ObservationVerdict.FAIL,
            proof.evidence_digest,
            reason_code=proof.reason_code,
            counts=proof.counts,
            observed_at=campaign.ended_at,
        )
        campaign.finish(check, (observed_record(check.health, check.plan, failed), failed))

    def _interrupted(self, campaign: Campaign, reason_code: str, *, void: bool = False) -> DoctorResult:
        """Report a run that stopped early; ``void`` also drops what it had observed."""
        if campaign.ended_at is None:
            try:
                campaign.ended_at = self._now()
            except Exception:  # noqa: BLE001 - an unreadable clock reuses the start time
                campaign.ended_at = campaign.started_at
        campaign.interrupt(reason_code)
        if void:
            campaign.void(ScanTerminal.INTERRUPTED, reason_code)
        scan = campaign.scan(ScanCompleteness.INTERRUPTED)
        try:
            if self.store is not None:
                self.store.seal_terminal(scan, reason_code=reason_code)
        except Exception:  # noqa: BLE001 - the returned result stays explicitly unsealed
            pass
        return self._result(campaign, scan, blocker=_blocker(reason_code, "Doctor evidence"))

    def _result(
        self,
        campaign: Campaign,
        scan: ScanResult,
        *,
        blocker: dict[str, str | None] | None = None,
        diagnostics: dict[str, object] | None = None,
    ) -> DoctorResult:
        summary = summarize_checks(campaign.checks())
        clean = scan.completeness is ScanCompleteness.COMPLETE and not blocker
        return DoctorResult(
            completed=scan.completeness in {ScanCompleteness.COMPLETE, ScanCompleteness.PARTIAL},
            verdict=summary.verdict if clean else DoctorVerdict.FAILED,
            evidence_persisted=scan.seal_digest is not None,
            areas=summary.areas,
            duration_ms=max(0, round((self.monotonic() - campaign.started_monotonic) * 1000)),
            scan=scan,
            blocker=blocker,
            diagnostics=diagnostics,
        )


__all__ = ["CampaignRunner"]
