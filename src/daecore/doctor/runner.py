"""One-pass Doctor campaign orchestration over feature-owned providers."""
from __future__ import annotations

import contextvars
import hashlib
import json
import queue
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from typing import Any

from daecore._exclusive_lock import lock_fault
from daecore.assurance.intent import IntentRegistry, resolve_capability_intent
from daecore.assurance.providers import (
    ObservationUnavailable,
    ObservationVerdict,
    ProviderRegistry,
    ProviderResult,
    digest_evidence,
)
from daecore.assurance_runtime.builtin import NOTHING_ABSENT, AbsentFeatures
from daecore.doctor.contracts import (
    ASSURANCE_RECORD_CHANGED,
    CheckResult,
    DoctorResult,
    DoctorVerdict,
    ProviderRecord,
    ScanCompleteness,
    ScanResult,
    ScanTerminal,
    doctor_verdict,
)
from daecore.doctor.guidance import action_for_reason
from daecore.doctor.results import summarize_checks
from daecore.time_utils import format_time, utc_now


def _scan_digest(records: tuple[ProviderRecord, ...]) -> str:
    encoded = json.dumps(
        [record.as_dict() for record in records],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# How many checks run at the same time besides the caller's own.
CHECK_WORKERS = 4


@dataclass(frozen=True, slots=True)
class _Raised:
    error: BaseException


def _run_checks(
    tasks: Sequence[tuple[str, bool, Callable[[], Any]]],
    *,
    workers: int,
    finished: Callable[[str, Any], None],
) -> None:
    """Run each ``(key, on_caller, task)`` and report ``finished(key, outcome)`` on this thread.

    Tasks on the caller run here, one after another, so Ctrl-C reaches them
    as before. The rest run at once on up to ``workers`` daemon threads, each
    in a copy of this thread's context so its operation scope follows it; an
    interrupt here never waits for one still running, and none starts after
    it. With no workers, every task runs here in order.
    """
    if workers <= 0:
        for key, _on_caller, task in tasks:
            finished(key, task())
        return
    work: queue.SimpleQueue = queue.SimpleQueue()
    done: queue.SimpleQueue = queue.SimpleQueue()
    stop = threading.Event()

    def worker() -> None:
        while (item := work.get()) is not None:
            key, context, task = item
            if stop.is_set():
                continue
            try:
                outcome = context.run(task)
            except BaseException as exc:  # noqa: BLE001 - the caller's thread judges every failure
                outcome = _Raised(exc)
            done.put((key, outcome))

    pending = 0
    for key, on_caller, task in tasks:
        if not on_caller:
            work.put((key, contextvars.copy_context(), task))
            pending += 1
    threads = [threading.Thread(target=worker, name=f"daecore-doctor-check-{index}", daemon=True)
               for index in range(min(workers, pending))]
    for thread in threads:
        thread.start()
    try:
        for key, on_caller, task in tasks:
            if on_caller:
                finished(key, task())
        while pending:
            try:
                # Short waits keep Ctrl-C prompt on Windows, where a blocking wait ignores it.
                key, outcome = done.get(timeout=0.2)
            except queue.Empty:
                continue
            pending -= 1
            if isinstance(outcome, _Raised):
                raise outcome.error
            finished(key, outcome)
    finally:
        stop.set()
        for _thread in threads:
            work.put(None)


def _planned_bytes(plan) -> int:
    return plan.work_units if plan.work_unit == "bytes" else 0


def _failed_record(health, *, terminal: ScanTerminal, reason_code: str) -> ProviderRecord:
    return ProviderRecord(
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
        absent: AbsentFeatures = NOTHING_ABSENT,
    ) -> None:
        self.catalog = catalog
        # An optional feature this installation lacks: its checks are left out of the whole campaign.
        self.absent = absent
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

    def _ordered_health(self):
        return tuple(health for health in self.catalog.ordered_health_contracts
                     if health.health_id not in self.absent.checks)

    @staticmethod
    def _on_caller(provider, plan) -> bool:
        """Whether this check runs on the caller's thread: it asks to, or it needs scratch space."""
        return bool(getattr(provider, "on_caller", False) or plan.scratch_bytes)

    def _run_check(self, health, provider, plan, progress) -> tuple[ProviderRecord, ProviderResult | None]:
        """Run one check's full observation and record what it returned, or why it returned nothing."""
        local_done = 0
        timer = progress.begin(health, plan) if progress is not None else None

        def advance(done: int) -> None:
            nonlocal local_done
            if isinstance(done, bool) or not isinstance(done, int):
                raise ValueError("provider progress must use integer work units")
            if done < local_done or done > plan.work_units:
                raise ValueError("provider progress left its measured work bound")
            local_done = done
            if timer is not None:
                # Each check reports its own work, in its own unit.
                timer.update(done)

        def unfinished(terminal: ScanTerminal, reason_code: str, details=()) -> ProviderRecord:
            return replace(
                _failed_record(health, terminal=terminal, reason_code=reason_code),
                provider_version=plan.provider_version,
                work_units=plan.work_units,
                completed_units=local_done,
                work_unit=plan.work_unit,
                identity_digest=plan.identity_digest,
                details=details,
            )

        try:
            result = provider.observe_campaign(health, plan, advance)
            if not isinstance(result, ProviderResult) or local_done != plan.work_units:
                raise ValueError("provider returned incomplete or invalid evidence")
        except ObservationUnavailable as exc:
            return unfinished(ScanTerminal.MISSING, exc.reason_code, exc.details), None
        except TimeoutError:
            return unfinished(ScanTerminal.TIMED_OUT, "provider_timed_out"), None
        except Exception as exc:  # noqa: BLE001 - a crashing provider is recorded as failed
            fault = lock_fault(exc)
            # A failed lock is the operator's to repair, not a defect in the check.
            return unfinished(ScanTerminal.FAILED, fault.code if fault is not None else "provider_crashed"), None
        finally:
            if timer is not None:
                timer.end()
        return self._record_for_result(health, plan, result), result

    def _now(self) -> datetime:
        value = self.clock()
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Doctor campaign clock must be timezone-aware")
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
    def _record_for_result(health, plan, result: ProviderResult) -> ProviderRecord:
        terminal = (
            ScanTerminal.NOT_APPLICABLE
            if result.verdict is ObservationVerdict.NOT_APPLICABLE
            else ScanTerminal.OBSERVED
        )
        return ProviderRecord(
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
            details=result.details,
            measures=result.measures,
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
            action=action_for_reason(record.reason_code),
            evidence_digest=evidence_digest,
            observed_at=observed_at,
            counts={} if result is None else result.counts,
            available=record.terminal in {ScanTerminal.OBSERVED, ScanTerminal.NOT_APPLICABLE},
            details=record.details,
            measures={} if result is None else result.measures,
        )

    def _result(
        self,
        *,
        scan_id: str,
        completeness: ScanCompleteness,
        baseline: str,
        records: tuple[ProviderRecord, ...],
        results: dict[str, ProviderResult],
        started_at: datetime,
        ended_at: datetime,
        started_monotonic: float,
        evidence_persisted: bool,
        blocker: dict[str, str | None] | None = None,
        diagnostics: dict[str, object] | None = None,
        changed: tuple[str, ...] = (),
    ) -> DoctorResult:
        by_health = {record.health_id: record for record in records}
        checks = tuple(
            self._check_for_record(
                health,
                by_health[health.health_id],
                results.get(health.health_id),
                fallback_observed_at=ended_at,
            )
            for health in self._ordered_health()
        )
        summary = summarize_checks(checks)
        valid_terminal = completeness in {
            ScanCompleteness.COMPLETE,
            ScanCompleteness.PARTIAL,
        }
        verdict = summary.verdict
        if completeness is not ScanCompleteness.COMPLETE or blocker:
            verdict = DoctorVerdict.FAILED
        scan = ScanResult(
            scan_id=scan_id,
            completeness=completeness,
            baseline_digest=baseline,
            seal_digest=_scan_digest(records) if evidence_persisted else None,
            providers=records,
            started_at=started_at,
            ended_at=ended_at,
            changed=changed,
        )
        return DoctorResult(
            completed=valid_terminal,
            verdict=verdict,
            evidence_persisted=evidence_persisted,
            areas=summary.areas,
            duration_ms=max(0, round((self.monotonic() - started_monotonic) * 1000)),
            scan=scan,
            blocker=blocker,
            diagnostics=diagnostics,
        )

    def _interrupted_result(
        self,
        *,
        scan_id: str,
        baseline: str,
        ordered,
        records: dict[str, ProviderRecord],
        plans: dict[str, Any],
        started_at: datetime,
        ended_at: datetime,
        started_monotonic: float,
        reason_code: str,
        results: dict[str, ProviderResult],
        invalidate: bool = False,
    ) -> DoctorResult:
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
            elif invalidate:
                existing = replace(
                    existing,
                    terminal=ScanTerminal.INTERRUPTED,
                    verdict=None,
                    evidence_digest=None,
                    reason_code=reason_code,
                    counts={},
                    measures={},
                    details=(),
                )
            interrupted_records.append(existing)
        records_tuple = tuple(interrupted_records)
        scan = ScanResult(
            scan_id=scan_id,
            completeness=ScanCompleteness.INTERRUPTED,
            baseline_digest=baseline,
            seal_digest=None,
            providers=records_tuple,
            started_at=started_at,
            ended_at=ended_at,
        )
        try:
            if self.store is not None:
                self.store.seal_terminal(scan, reason_code=reason_code)
        except Exception:  # noqa: BLE001 - the returned result stays explicitly unsealed
            # The returned machine contract remains explicitly unsealed. A
            # second persistence failure must not be reshaped as completion.
            pass
        return self._result(
            scan_id=scan_id,
            completeness=ScanCompleteness.INTERRUPTED,
            baseline=baseline,
            records=records_tuple,
            results={} if invalidate else results,
            started_at=started_at,
            ended_at=ended_at,
            started_monotonic=started_monotonic,
            evidence_persisted=False,
            blocker={
                'reason_code': reason_code,
                'owner': 'Doctor evidence',
                'action': action_for_reason(reason_code),
            },
        )

    def run(
        self,
        *,
        progress_factory: Any | None = None,
    ) -> DoctorResult:
        started_monotonic = self.monotonic()
        started_at = self._now()
        scan_id = self.scan_id_factory()
        watermark = None
        blocker = self.blocker
        if self.store is not None:
            try:
                watermark = self.store.begin(scan_id, self.catalog.digest)
            except Exception:  # noqa: BLE001 - continue independent observations, without publication
                blocker = {'reason_code': 'proof_persistence_failed', 'owner': 'assurance authority',
                           'action': action_for_reason('proof_persistence_failed')}
        baseline = self.identity.capture()
        ordered = self._ordered_health()
        plans: dict[str, Any] = {}
        records: dict[str, ProviderRecord] = {}
        results: dict[str, ProviderResult] = {}
        providers: dict[str, Any] = {}
        terminal_sealed = False
        observations_validated = False
        ended_at: datetime | None = None
        try:
            for health in ordered:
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
                        reason_code=self.unavailable.get(health.provider_id, 'provider_missing'),
                    )
                    continue
                providers[health.health_id] = provider
                try:
                    plan = provider.plan(health)
                    if plan.provider_id != health.provider_id:
                        raise ValueError("provider plan identity differs from the catalog")
                except Exception:  # noqa: BLE001 - a provider that cannot plan is recorded as failed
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
                    # Checks that need scratch take turns on the caller's thread and
                    # release it before the next, so the peak is the maximum, not the sum.
                    required = max((plan.scratch_bytes for plan in plans.values()), default=0)
                    if required > available:
                        scratch_failure = "insufficient_scratch_space"
                except Exception:  # noqa: BLE001 - a failed preflight is recorded on every planned provider
                    scratch_failure = "scratch_preflight_failed"
            if scratch_failure is not None:
                for health in ordered:
                    plan = plans.get(health.health_id)
                    if plan is None or health.health_id in records or not plan.scratch_bytes:
                        continue
                    if scratch_failure == 'insufficient_scratch_space' and plan.scratch_bytes <= available:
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

            # Progress is told how many checks will run; each reports its own work.
            checks = sum(1 for health_id in plans if health_id not in records)
            progress_context = (
                progress_factory(checks)
                if progress_factory is not None and checks > 0
                else nullcontext(None)
            )
            with progress_context as progress:
                pending = [health for health in ordered if health.health_id not in records]
                # The largest planned reads start first, so the longest checks overlap the rest.
                pending.sort(key=lambda health: _planned_bytes(plans[health.health_id]), reverse=True)

                def finished(health_id: str, outcome: tuple[ProviderRecord, ProviderResult | None]) -> None:
                    records[health_id], result = outcome
                    if result is not None:
                        results[health_id] = result

                _run_checks(
                    [
                        (health.health_id,
                         self._on_caller(providers[health.health_id], plans[health.health_id]),
                         partial(self._run_check, health, providers[health.health_id],
                                 plans[health.health_id], progress))
                        for health in pending
                    ],
                    workers=self.workers,
                    finished=finished,
                )

            ended_at = self._now()
            identity_reason = "subject_identity_changed"
            # What moved, by name, so a voided scan can say why it was voided.
            moved: tuple[str, ...] = ()
            try:
                current = self.identity.capture()
                identity_changed = current != baseline
                if identity_changed:
                    moved = tuple(self.identity.changes(baseline, current))
                else:
                    for health_id, plan in plans.items():
                        if (providers[health_id].identity_digest(self.catalog.health_contracts[health_id])
                                != plan.identity_digest):
                            identity_changed, moved = True, (health_id,)
                            break
                if watermark is not None and not self.store.ledger_unchanged(watermark):
                    identity_changed, moved = True, (*moved, ASSURANCE_RECORD_CHANGED)
            except Exception:  # noqa: BLE001 - unreadable identity cannot validate the observations
                identity_changed = True
                identity_reason = "subject_identity_unverified"
                moved = ()

            ordered_records = tuple(records[proof.health_id] for proof in ordered)
            if identity_changed:
                invalidated = tuple(
                    replace(
                        record,
                        terminal=ScanTerminal.INVALIDATED,
                        verdict=None,
                        evidence_digest=None,
                        reason_code=identity_reason,
                        counts={},
                        measures={},
                        details=(),
                    )
                    for record in ordered_records
                )
                scan = ScanResult(
                    scan_id=scan_id,
                    completeness=ScanCompleteness.INVALIDATED,
                    baseline_digest=baseline,
                    seal_digest=None,
                    providers=invalidated,
                    started_at=started_at,
                    ended_at=ended_at,
                    changed=moved,
                )
                records = {record.health_id: record for record in invalidated}
                results.clear()
                if watermark is not None:
                    self.store.seal_terminal(scan, reason_code=identity_reason)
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
                    evidence_persisted=False,
                    changed=moved,
                )

            observations_validated = True
            if self.store is None or watermark is None:
                return self._result(
                    scan_id=scan_id, completeness=ScanCompleteness.PARTIAL,
                    baseline=baseline, records=ordered_records, results=results,
                    started_at=started_at, ended_at=ended_at,
                    started_monotonic=started_monotonic, evidence_persisted=False,
                    blocker=blocker,
                )

            deferred_events = []
            for health in ordered:
                result = results.get(health.health_id)
                if result is None:
                    continue
                self.store.seal_observation(
                    health,
                    result,
                    records[health.health_id].provider_version,
                )
                deferred_events.extend(result.deferred_events)
            self.store.seal_deferred(tuple(deferred_events))
            try:
                self.store.anchor()
            except Exception:  # noqa: BLE001 - an unanchored scan is reported as interrupted
                return self._interrupted_result(
                    scan_id=scan_id,
                    baseline=baseline,
                    ordered=ordered,
                    records=records,
                    plans=plans,
                    started_at=started_at,
                    ended_at=ended_at,
                    started_monotonic=started_monotonic,
                    reason_code="proof_checkpoint_failed",
                    results=results,
                )
            event_semantics = results.get("observability.event-schema.health")
            if event_semantics is None:
                return self._interrupted_result(
                    scan_id=scan_id,
                    baseline=baseline,
                    ordered=ordered,
                    records=records,
                    plans=plans,
                    started_at=started_at,
                    ended_at=ended_at,
                    started_monotonic=started_monotonic,
                    reason_code="event_semantics_unverified",
                    results=results,
                )
            integrity_proof = self.store.verify_integrity(event_semantics)
            if not integrity_proof.ok:
                # The final integrity proof supersedes the bounded monitor
                # observation. It does not erase independent package, model,
                # host or store observations that actually completed.
                health = self.catalog.health_contracts['monitoring.repair.health']
                plan = plans.get(health.health_id)
                if plan is not None:
                    failed_integrity = ProviderResult(
                        ObservationVerdict.FAIL, integrity_proof.evidence_digest,
                        reason_code=integrity_proof.reason_code, counts=integrity_proof.counts,
                        observed_at=ended_at,
                    )
                    results[health.health_id] = failed_integrity
                    records[health.health_id] = self._record_for_result(health, plan, failed_integrity)
                return self._interrupted_result(
                    scan_id=scan_id,
                    baseline=baseline,
                    ordered=ordered,
                    records=records,
                    plans=plans,
                    started_at=started_at,
                    ended_at=ended_at,
                    started_monotonic=started_monotonic,
                    reason_code=integrity_proof.reason_code,
                    results=results,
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
            provisional = ScanResult(
                scan_id=scan_id,
                completeness=completeness,
                baseline_digest=baseline,
                seal_digest=_scan_digest(ordered_records),
                providers=ordered_records,
                started_at=started_at,
                ended_at=ended_at,
            )
            diagnostics = self.store.diagnostics(integrity_proof, self.catalog, absent=self.absent)
            self.store.seal_terminal(provisional)
            terminal_sealed = True
            return self._result(
                scan_id=scan_id,
                completeness=completeness,
                baseline=baseline,
                records=ordered_records,
                results=results,
                started_at=started_at,
                ended_at=ended_at,
                started_monotonic=started_monotonic,
                evidence_persisted=True,
                diagnostics=diagnostics,
            )
        except KeyboardInterrupt:
            if terminal_sealed:
                raise
            if ended_at is None:
                try:
                    ended_at = self._now()
                except Exception:  # noqa: BLE001 - an unreadable clock reuses the start time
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
                reason_code="operator_interrupted",
                results=results,
                invalidate=True,
            )
        except Exception:
            if terminal_sealed:
                raise
            if ended_at is None:
                try:
                    ended_at = self._now()
                except Exception:  # noqa: BLE001 - an unreadable clock reuses the start time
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
                reason_code="proof_persistence_failed" if observations_validated else "subject_identity_unverified",
                results=results,
                invalidate=not observations_validated,
            )


__all__ = ["CampaignRunner"]
