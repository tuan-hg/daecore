"""One-pass Deep campaign orchestration over feature-owned providers."""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime
from typing import Any

from daecore.assurance.contracts import AssuranceArea
from daecore.assurance.intent import IntentRegistry, resolve_capability_intent
from daecore.assurance.providers import (
    ObservationVerdict,
    ProviderRegistry,
    ProviderResult,
    digest_evidence,
)
from daecore.doctor.deep.contracts import (
    DeepDoctorResult,
    DeepProviderRecord,
    DeepScanResult,
    PendingDeepProof,
    ScanCompleteness,
    ScanTerminal,
)
from daecore.doctor.standard.contracts import (
    CheckResult,
    DoctorVerdict,
    doctor_verdict,
)
from daecore.doctor.standard.engine import assemble_standard_result
from daecore.time_utils import format_time, utc_now


def _scan_digest(records: tuple[DeepProviderRecord, ...]) -> str:
    encoded = json.dumps(
        [record.as_dict() for record in records],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _failed_record(health, *, terminal: ScanTerminal, reason_code: str) -> DeepProviderRecord:
    return DeepProviderRecord(
        health_id=health.health_id,
        provider_id=health.provider_id,
        provider_version=None,
        terminal=terminal,
        verdict=None,
        work_units=0,
        completed_units=0,
        work_unit="units",
        identity_digest=None,
        evidence_digest=None,
        reason_code=reason_code,
    )


class DeepCampaignRunner:
    """Estimate, observe, validate, seal, then consider repair."""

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
        pending_proofs: tuple[PendingDeepProof, ...] = (),
        scratch_capacity: Callable[[], int] | None = None,
        before_repair: Callable[[], None] | None = None,
    ) -> None:
        self.catalog = catalog
        self.providers = providers
        self.store = store
        self.identity = identity
        self.intents = intents
        self.clock = clock
        self.monotonic = monotonic
        self.scan_id_factory = scan_id_factory
        self.pending_proofs = tuple(pending_proofs)
        self.scratch_capacity = scratch_capacity
        self.before_repair = before_repair
        pending_ids = tuple(proof.health_id for proof in self.pending_proofs)
        if len(pending_ids) != len(set(pending_ids)):
            raise ValueError("pending Deep proofs contain duplicate health ids")
        overlap = set(pending_ids) & set(self.catalog.health_contracts)
        if overlap:
            raise ValueError("pending Deep proof already exists in the live catalog")

    def _ordered_health(self):
        return self.catalog.ordered_health_contracts

    def _ordered_proofs(self):
        order = {area: index for index, area in enumerate(AssuranceArea)}
        return tuple(
            sorted(
                (*self._ordered_health(), *self.pending_proofs),
                key=lambda proof: (order[proof.area], proof.health_id),
            )
        )

    def _now(self) -> datetime:
        value = self.clock()
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Deep campaign clock must be timezone-aware")
        return value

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

    @staticmethod
    def _record_for_result(health, plan, result: ProviderResult) -> DeepProviderRecord:
        terminal = (
            ScanTerminal.NOT_APPLICABLE
            if result.verdict is ObservationVerdict.NOT_APPLICABLE
            else ScanTerminal.OBSERVED
        )
        return DeepProviderRecord(
            health_id=health.health_id,
            provider_id=health.provider_id,
            provider_version=plan.provider_version,
            terminal=terminal,
            verdict=result.verdict,
            work_units=plan.work_units,
            completed_units=plan.work_units,
            work_unit=plan.work_unit,
            identity_digest=plan.identity_digest,
            evidence_digest=result.evidence_digest,
            reason_code=result.reason_code,
            counts=result.counts,
        )

    @staticmethod
    def _check_for_record(
        health,
        record,
        result: ProviderResult | None,
        *,
        fallback_observed_at: datetime,
    ) -> CheckResult:
        if record.terminal in {ScanTerminal.OBSERVED, ScanTerminal.NOT_APPLICABLE}:
            assert result is not None
            verdict = doctor_verdict(result.verdict)
            observed_at = format_time(result.observed_at or fallback_observed_at)
            evidence_digest = result.evidence_digest
        else:
            verdict = DoctorVerdict.FAILED
            observed_at = None
            evidence_digest = None
        return CheckResult(
            check_id=health.health_id,
            name=health.public_name,
            area=health.area,
            verdict=verdict,
            reason_code=record.reason_code,
            evidence_digest=evidence_digest,
            observed_at=observed_at,
            counts={} if result is None else result.counts,
        )

    def _result(
        self,
        *,
        scan_id: str,
        completeness: ScanCompleteness,
        baseline: str,
        records: tuple[DeepProviderRecord, ...],
        results: dict[str, ProviderResult],
        started_at: datetime,
        ended_at: datetime,
        started_monotonic: float,
        repair_admission_enabled: bool,
        evidence_persisted: bool,
    ) -> DeepDoctorResult:
        checks = tuple(
            self._check_for_record(
                health,
                next(record for record in records if record.health_id == health.health_id),
                results.get(health.health_id),
                fallback_observed_at=ended_at,
            )
            for health in self._ordered_proofs()
        )
        standard = assemble_standard_result(
            checks,
            completed=True,
            evidence_persisted=evidence_persisted,
            duration_ms=max(0, round((self.monotonic() - started_monotonic) * 1000)),
        )
        valid_terminal = completeness in {
            ScanCompleteness.COMPLETE,
            ScanCompleteness.PARTIAL,
        }
        verdict = standard.verdict
        if completeness is not ScanCompleteness.COMPLETE:
            verdict = DoctorVerdict.FAILED
        scan = DeepScanResult(
            scan_id=scan_id,
            completeness=completeness,
            baseline_digest=baseline,
            seal_digest=_scan_digest(records) if evidence_persisted else None,
            providers=records,
            started_at=started_at,
            ended_at=ended_at,
            repair_admission_enabled=repair_admission_enabled,
        )
        return DeepDoctorResult(
            completed=valid_terminal,
            verdict=verdict,
            evidence_persisted=evidence_persisted,
            areas=standard.areas,
            repairs=standard.repairs,
            duration_ms=standard.duration_ms,
            scan=scan,
        )

    def _interrupted_result(
        self,
        *,
        scan_id: str,
        baseline: str,
        ordered,
        records: dict[str, DeepProviderRecord],
        plans: dict[str, Any],
        started_at: datetime,
        ended_at: datetime,
        started_monotonic: float,
        repair_admission_enabled: bool,
        reason_code: str,
    ) -> DeepDoctorResult:
        interrupted_records = []
        for proof in ordered:
            existing = records.get(proof.health_id)
            plan = plans.get(proof.health_id)
            if existing is None:
                existing = _failed_record(
                    proof,
                    terminal=ScanTerminal.INTERRUPTED,
                    reason_code=reason_code,
                )
                if plan is not None:
                    existing = replace(
                        existing,
                        provider_version=plan.provider_version,
                        work_units=plan.work_units,
                        work_unit=plan.work_unit,
                        identity_digest=plan.identity_digest,
                    )
            else:
                existing = replace(
                    existing,
                    terminal=ScanTerminal.INTERRUPTED,
                    verdict=None,
                    evidence_digest=None,
                    reason_code=reason_code,
                    counts={},
                )
            interrupted_records.append(existing)
        records_tuple = tuple(interrupted_records)
        scan = DeepScanResult(
            scan_id=scan_id,
            completeness=ScanCompleteness.INTERRUPTED,
            baseline_digest=baseline,
            seal_digest=None,
            providers=records_tuple,
            started_at=started_at,
            ended_at=ended_at,
            repair_admission_enabled=repair_admission_enabled,
        )
        try:
            self.store.seal_terminal(scan, reason_code=reason_code)
        except Exception:
            # The returned machine contract remains explicitly unsealed. A
            # second persistence failure must not be reshaped as completion.
            pass
        return self._result(
            scan_id=scan_id,
            completeness=ScanCompleteness.INTERRUPTED,
            baseline=baseline,
            records=records_tuple,
            results={},
            started_at=started_at,
            ended_at=ended_at,
            started_monotonic=started_monotonic,
            repair_admission_enabled=repair_admission_enabled,
            evidence_persisted=False,
        )

    def run(
        self,
        *,
        repair_admission_enabled: bool,
        progress_factory: Any | None = None,
    ) -> DeepDoctorResult:
        started_monotonic = self.monotonic()
        started_at = self._now()
        scan_id = self.scan_id_factory()
        watermark = self.store.begin(scan_id, self.catalog.digest)
        baseline = self.identity.capture()
        ordered_health = self._ordered_health()
        ordered = self._ordered_proofs()
        plans: dict[str, Any] = {}
        records: dict[str, DeepProviderRecord] = {}
        results: dict[str, ProviderResult] = {}
        providers: dict[str, Any] = {}
        terminal_sealed = False
        ended_at: datetime | None = None
        for proof in self.pending_proofs:
            records[proof.health_id] = _failed_record(
                proof,
                terminal=ScanTerminal.MISSING,
                reason_code=proof.reason_code,
            )
        try:
            for health in ordered_health:
                intent_result = self._intent_result(health, started_at)
                if intent_result is not None:
                    class _IntentPlan:
                        provider_version = "1"
                        work_units = 1
                        work_unit = "checks"
                        identity_digest = baseline

                    plan = _IntentPlan()
                    records[health.health_id] = self._record_for_result(
                        health, plan, intent_result
                    )
                    results[health.health_id] = intent_result
                    continue
                provider = self.providers.get(health.provider_id)
                if provider is None:
                    records[health.health_id] = _failed_record(
                        health,
                        terminal=ScanTerminal.MISSING,
                        reason_code="provider_missing",
                    )
                    continue
                providers[health.health_id] = provider
                try:
                    plan = provider.plan(health)
                    if plan.provider_id != health.provider_id:
                        raise ValueError("provider plan identity differs from the catalog")
                except Exception:
                    records[health.health_id] = _failed_record(
                        health,
                        terminal=ScanTerminal.FAILED,
                        reason_code="provider_planning_failed",
                    )
                    continue
                plans[health.health_id] = plan

            scratch_failure: str | None = None
            if self.scratch_capacity is not None:
                try:
                    available = self.scratch_capacity()
                    if (
                        isinstance(available, bool)
                        or not isinstance(available, int)
                        or available < 0
                    ):
                        raise ValueError("scratch capacity must be non-negative")
                    required = sum(plan.scratch_bytes for plan in plans.values())
                    if required > available:
                        scratch_failure = "insufficient_scratch_space"
                except Exception:
                    scratch_failure = "scratch_preflight_failed"
            if scratch_failure is not None:
                for health in ordered_health:
                    plan = plans.get(health.health_id)
                    if plan is None or health.health_id in records:
                        continue
                    records[health.health_id] = replace(
                        _failed_record(
                            health,
                            terminal=ScanTerminal.FAILED,
                            reason_code=scratch_failure,
                        ),
                        provider_version=plan.provider_version,
                        work_units=plan.work_units,
                        work_unit=plan.work_unit,
                        identity_digest=plan.identity_digest,
                    )

            total_work = sum(
                plan.work_units
                for health_id, plan in plans.items()
                if health_id not in records
            )
            progress_context = (
                progress_factory(total_work)
                if progress_factory is not None and total_work > 0
                else nullcontext(None)
            )
            completed_work = 0
            with progress_context as progress:
                for health in ordered_health:
                    if health.health_id in records:
                        continue
                    provider = providers[health.health_id]
                    plan = plans[health.health_id]
                    local_done = 0
                    if progress is not None:
                        progress.set_note(plan.action)

                    def advance(
                        done: int,
                        action: str | None = None,
                        *,
                        _work_units: int = plan.work_units,
                    ) -> None:
                        nonlocal completed_work, local_done
                        if isinstance(done, bool) or not isinstance(done, int):
                            raise ValueError("provider progress must use integer work units")
                        if done < local_done or done > _work_units:
                            raise ValueError("provider progress left its measured work bound")
                        completed_work += done - local_done
                        local_done = done
                        if progress is not None:
                            if action is not None:
                                progress.set_note(action)
                            progress.update(completed_work)

                    try:
                        result = provider.observe_deep(health, plan, advance)
                        if not isinstance(result, ProviderResult) or local_done != plan.work_units:
                            raise ValueError("provider returned incomplete or invalid evidence")
                    except TimeoutError:
                        records[health.health_id] = replace(
                            _failed_record(
                                health,
                                terminal=ScanTerminal.TIMED_OUT,
                                reason_code="provider_timed_out",
                            ),
                            provider_version=plan.provider_version,
                            work_units=plan.work_units,
                            completed_units=local_done,
                            work_unit=plan.work_unit,
                            identity_digest=plan.identity_digest,
                        )
                        continue
                    except Exception:
                        records[health.health_id] = replace(
                            _failed_record(
                                health,
                                terminal=ScanTerminal.FAILED,
                                reason_code="provider_crashed",
                            ),
                            provider_version=plan.provider_version,
                            work_units=plan.work_units,
                            completed_units=local_done,
                            work_unit=plan.work_unit,
                            identity_digest=plan.identity_digest,
                        )
                        continue
                    records[health.health_id] = self._record_for_result(health, plan, result)
                    results[health.health_id] = result

            ended_at = self._now()
            identity_changed = self.identity.capture() != baseline
            if not identity_changed:
                for health_id, plan in plans.items():
                    provider = providers[health_id]
                    health = self.catalog.health_contracts[health_id]
                    try:
                        current = provider.identity_digest(health)
                    except Exception:
                        identity_changed = True
                        break
                    if current != plan.identity_digest:
                        identity_changed = True
                        break
            if not self.store.ledger_unchanged(watermark):
                identity_changed = True

            ordered_records = tuple(records[proof.health_id] for proof in ordered)
            if identity_changed:
                invalidated = tuple(
                    replace(
                        record,
                        terminal=ScanTerminal.INVALIDATED,
                        verdict=None,
                        evidence_digest=None,
                        reason_code="subject_identity_changed",
                        counts={},
                    )
                    for record in ordered_records
                )
                scan = DeepScanResult(
                    scan_id=scan_id,
                    completeness=ScanCompleteness.INVALIDATED,
                    baseline_digest=baseline,
                    seal_digest=None,
                    providers=invalidated,
                    started_at=started_at,
                    ended_at=ended_at,
                    repair_admission_enabled=repair_admission_enabled,
                )
                self.store.seal_terminal(scan, reason_code="subject_identity_changed")
                terminal_sealed = True
                return self._result(
                    scan_id=scan_id,
                    completeness=ScanCompleteness.INVALIDATED,
                    baseline=baseline,
                    records=invalidated,
                    results={},
                    started_at=started_at,
                    ended_at=ended_at,
                    started_monotonic=started_monotonic,
                    repair_admission_enabled=repair_admission_enabled,
                    evidence_persisted=False,
                )

            snapshots = []
            deferred_events = []
            for health in ordered_health:
                result = results.get(health.health_id)
                if result is None:
                    continue
                snapshots.append(
                    self.store.seal_observation(
                        health,
                        result,
                        records[health.health_id].provider_version,
                    )
                )
                deferred_events.extend(result.deferred_events)
            self.store.seal_deferred(tuple(deferred_events))
            try:
                self.store.anchor()
            except Exception:
                return self._interrupted_result(
                    scan_id=scan_id,
                    baseline=baseline,
                    ordered=ordered,
                    records=records,
                    plans=plans,
                    started_at=started_at,
                    ended_at=ended_at,
                    started_monotonic=started_monotonic,
                    repair_admission_enabled=repair_admission_enabled,
                    reason_code="proof_checkpoint_failed",
                )

            completeness = (
                ScanCompleteness.PARTIAL
                if any(
                    record.terminal
                    in {
                        ScanTerminal.MISSING,
                        ScanTerminal.FAILED,
                        ScanTerminal.TIMED_OUT,
                    }
                    for record in ordered_records
                )
                else ScanCompleteness.COMPLETE
            )
            provisional = DeepScanResult(
                scan_id=scan_id,
                completeness=completeness,
                baseline_digest=baseline,
                seal_digest=_scan_digest(ordered_records),
                providers=ordered_records,
                started_at=started_at,
                ended_at=ended_at,
                repair_admission_enabled=repair_admission_enabled,
            )
            self.store.seal_terminal(provisional)
            terminal_sealed = True
            if self.before_repair is not None:
                self.before_repair()
            if repair_admission_enabled:
                for snapshot in snapshots:
                    self.store.admit_repairs(snapshot)
            return self._result(
                scan_id=scan_id,
                completeness=completeness,
                baseline=baseline,
                records=ordered_records,
                results=results,
                started_at=started_at,
                ended_at=ended_at,
                started_monotonic=started_monotonic,
                repair_admission_enabled=repair_admission_enabled,
                evidence_persisted=True,
            )
        except KeyboardInterrupt:
            if terminal_sealed:
                raise
            if ended_at is None:
                try:
                    ended_at = self._now()
                except Exception:
                    ended_at = started_at
            return self._interrupted_result(
                scan_id=scan_id,
                baseline=baseline,
                ordered=ordered,
                records=records,
                plans=plans,
                started_at=started_at,
                ended_at=ended_at,
                started_monotonic=started_monotonic,
                repair_admission_enabled=repair_admission_enabled,
                reason_code="operator_interrupted",
            )
        except Exception:
            if terminal_sealed:
                raise
            if ended_at is None:
                try:
                    ended_at = self._now()
                except Exception:
                    ended_at = started_at
            return self._interrupted_result(
                scan_id=scan_id,
                baseline=baseline,
                ordered=ordered,
                records=records,
                plans=plans,
                started_at=started_at,
                ended_at=ended_at,
                started_monotonic=started_monotonic,
                repair_admission_enabled=repair_admission_enabled,
                reason_code="proof_persistence_failed",
            )


__all__ = ["DeepCampaignRunner"]
