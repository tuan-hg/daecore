"""Catalog-driven assurance scheduling, freshness, and finding lifecycle."""
from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from typing import Any

from daecore._exclusive_lock import lock_fault
from daecore.assurance.catalog import AssuranceCatalog
from daecore.assurance.contracts import HealthContract
from daecore.assurance.events import AssuranceEventType, observation_facts
from daecore.assurance.intent import (
    IntentRegistry,
    resolve_capability_intent,
)
from daecore.assurance.ledger import AssuranceLedger, LedgerIntegrityError
from daecore.assurance.providers import (
    ObservationVerdict,
    ProviderRegistry,
    ProviderResult,
    normalize_counts,
)
from daecore.assurance.repair.engine import RepairEngine
from daecore.time_utils import format_time, parse_time, utc_now

# The due time of a check never attempted: before any real one.
_NEVER_CHECKED = datetime.min.replace(tzinfo=UTC)
_STALE_REASONS = frozenset({"evidence_stale_grace", "evidence_stale"})
# Passes come every few seconds. A longer hole means nothing was watching: no service ran, the
# computer slept, or the monitor's own thread was making a checkpoint.
_UNWATCHED_SECONDS = 60.0


@dataclass(frozen=True, slots=True)
class HealthSnapshot:
    health_id: str
    provider_id: str
    scope_ref: str
    verdict: ObservationVerdict
    evidence_digest: str
    reason_code: str | None
    observed_at: datetime
    evaluated_at: datetime
    event_sequence: int
    counts: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "counts", normalize_counts(self.counts))


def _digest(*parts: str) -> str:
    material = json.dumps(parts, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _correlation_id() -> str:
    return f"AM-{uuid.uuid4()}"


class AssuranceMonitor:
    """Run feature providers and derive durable, bounded health truth."""

    def __init__(
        self,
        catalog: AssuranceCatalog,
        providers: ProviderRegistry,
        ledger: AssuranceLedger,
        *,
        intents: IntentRegistry | None = None,
        clock: Callable[[], datetime] = utc_now,
        repair_engine: RepairEngine | None = None,
        integrity_owner: Any | None = None,
    ) -> None:
        self._catalog = catalog
        self._providers = providers
        self._ledger = ledger
        self._intents = intents or IntentRegistry(0, {}, ())
        self._clock = clock
        self._repair_engine = repair_engine
        self._integrity_owner = integrity_owner
        self._last_attempt: dict[str, datetime] = {}
        # When this process last finished a pass over the due checks.
        self._watched_until: datetime | None = None
        self._last_due_was_recheck = False

    def _now(self) -> datetime:
        value = self._clock()
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("assurance monitor clock must be timezone-aware")
        return value.astimezone(UTC)

    def _health(self, health_id: str) -> HealthContract:
        try:
            return self._catalog.health_contracts[health_id]
        except KeyError as exc:
            raise KeyError(f"unknown assurance health contract: {health_id}") from exc

    def _monitor_row(self, health_id: str, scope_ref: str = "global") -> dict[str, Any] | None:
        return self._ledger.monitor_state(health_id, scope_ref)

    def _schedule_row(self, health_id: str, scope_ref: str = "global") -> dict[str, Any] | None:
        return self._ledger.schedule_state(health_id, scope_ref)

    @staticmethod
    def _payload(row: dict[str, Any]) -> dict[str, Any]:
        raw = row.get("payload")
        if not isinstance(raw, str):
            raise LedgerIntegrityError("assurance projection payload is not serialized JSON")
        try:
            payload = json.loads(raw)
        except (TypeError, ValueError) as exc:
            raise LedgerIntegrityError("assurance projection payload is malformed") from exc
        if not isinstance(payload, dict):
            raise LedgerIntegrityError("assurance projection payload is not an object")
        return payload

    @staticmethod
    def _time(value: Any, *, field: str) -> datetime:
        parsed = parse_time(value)
        if parsed is None:
            raise LedgerIntegrityError(f"assurance projection {field} is malformed")
        return parsed

    def _snapshot_from_row(self, row: dict[str, Any]) -> HealthSnapshot:
        payload = self._payload(row)
        try:
            verdict = ObservationVerdict(str(row["verdict"]))
        except ValueError as exc:
            raise LedgerIntegrityError("assurance projection verdict is unknown") from exc
        observed_at = self._time(row["observed_at"], field="observed_at")
        evaluated_at = self._time(row["evaluated_at"], field="evaluated_at")
        if observed_at > evaluated_at:
            raise LedgerIntegrityError("assurance evidence is dated after its evaluation")
        return HealthSnapshot(
            health_id=str(row["health_id"]),
            provider_id=str(row["provider_id"]),
            scope_ref=str(row["scope_ref"]),
            verdict=verdict,
            evidence_digest=str(row["evidence_digest"]),
            reason_code=(
                str(payload["reason_code"])
                if payload.get("reason_code") is not None
                else None
            ),
            observed_at=observed_at,
            evaluated_at=evaluated_at,
            event_sequence=int(row["last_event_sequence"]),
            counts=payload.get("counts", {}),
        )

    def _intent_status(self, health: HealthContract):
        capability = self._catalog.capabilities[health.capability_id]
        return resolve_capability_intent(capability, self._intents)

    def _synthetic_result(
        self,
        health: HealthContract,
        verdict: ObservationVerdict,
        reason_code: str,
        *,
        observed_at: datetime | None = None,
        counts: Mapping[str, int] | None = None,
    ) -> ProviderResult:
        normalized_counts = normalize_counts(counts)
        digest_parts = [health.health_id, verdict.value, reason_code]
        if normalized_counts:
            digest_parts.append(
                json.dumps(dict(normalized_counts), sort_keys=True, separators=(",", ":"))
            )
        return ProviderResult(
            verdict,
            _digest(*digest_parts),
            reason_code=reason_code,
            counts=normalized_counts,
            observed_at=observed_at or self._now(),
        )

    def _has_active_breach(self, scope_ref: str) -> bool:
        return self._ledger.has_active_breach(scope_ref)

    def recorded_snapshot(self, health_id: str, *, now: datetime | None = None) -> HealthSnapshot:
        """Read evidence before applying freshness or current-subject policy."""
        health = self._health(health_id)
        current_time = (now or self._now()).astimezone(UTC)
        intent = self._intent_status(health)
        if not intent.valid:
            return self._snapshot_for_result(
                health,
                self._synthetic_result(
                    health,
                    ObservationVerdict.FAIL,
                    intent.reason_code,
                    observed_at=current_time,
                ),
                current_time,
            )
        if not intent.applicable:
            return self._snapshot_for_result(
                health,
                self._synthetic_result(
                    health,
                    ObservationVerdict.NOT_APPLICABLE,
                    intent.reason_code,
                    observed_at=current_time,
                ),
                current_time,
            )
        if self._providers.get(health.provider_id) is None:
            return self._snapshot_for_result(
                health,
                self._synthetic_result(
                    health,
                    ObservationVerdict.FAIL,
                    "provider_missing",
                    observed_at=current_time,
                ),
                current_time,
            )
        row = self._monitor_row(health.health_id)
        if row is None:
            return self._snapshot_for_result(
                health,
                self._synthetic_result(
                    health,
                    ObservationVerdict.FAIL,
                    "evidence_missing",
                    observed_at=current_time,
                ),
                current_time,
            )
        return self._snapshot_from_row(row)

    def apply_freshness(
        self, current: HealthSnapshot, *, now: datetime | None = None,
    ) -> HealthSnapshot:
        """Apply age and breach policy without rereading the observation."""
        health = self._health(current.health_id)
        current_time = (now or self._now()).astimezone(UTC)
        if current.event_sequence == 0:
            return current
        if self._has_active_breach(current.scope_ref) and current.verdict in {
            ObservationVerdict.PASS,
            ObservationVerdict.WARN,
        }:
            return self._snapshot_for_result(
                health,
                self._synthetic_result(
                    health,
                    ObservationVerdict.FAIL,
                    "breach_active",
                    observed_at=current.observed_at,
                    counts=current.counts,
                ),
                current_time,
            )
        freshness_transition = current.reason_code in _STALE_REASONS
        if current.verdict is not ObservationVerdict.PASS and not freshness_transition:
            return current
        age = max(0.0, (current_time - current.observed_at).total_seconds())
        if age <= health.freshness.max_age_seconds:
            return current
        if age <= health.freshness.max_age_seconds + health.freshness.grace_seconds:
            verdict = ObservationVerdict.WARN
            reason = "evidence_stale_grace"
        else:
            verdict = ObservationVerdict.FAIL
            reason = "evidence_stale"
        return self._snapshot_for_result(
            health,
            self._synthetic_result(
                health,
                verdict,
                reason,
                observed_at=current.observed_at,
                counts=current.counts,
            ),
            current_time,
        )

    def snapshot(self, health_id: str, *, now: datetime | None = None) -> HealthSnapshot:
        current_time = (now or self._now()).astimezone(UTC)
        return self.apply_freshness(
            self.recorded_snapshot(health_id, now=current_time), now=current_time,
        )

    @staticmethod
    def _snapshot_for_result(
        health: HealthContract,
        result: ProviderResult,
        evaluated_at: datetime,
    ) -> HealthSnapshot:
        return HealthSnapshot(
            health_id=health.health_id,
            provider_id=health.provider_id,
            scope_ref=result.scope_ref,
            verdict=result.verdict,
            evidence_digest=result.evidence_digest,
            reason_code=result.reason_code,
            observed_at=result.observed_at or evaluated_at,
            evaluated_at=evaluated_at,
            event_sequence=0,
            counts=result.counts,
        )

    def current_evidence(
        self, snapshot: HealthSnapshot, *, now: datetime | None = None,
    ) -> HealthSnapshot:
        """Invalidate evidence for a replaced subject without observing or writing.

        An optional feature-owned ``evidence_changed_at(counts, reason_code)`` reads only
        bounded identity metadata: None means unchanged; an aware timestamp
        dates the replacement. Unreadable identity must raise, never pass.
        Callers must verify the original ledger projection before using this
        display overlay. Findings remain durable until a real observation.
        """
        provider = self._providers.get(snapshot.provider_id)
        changed_at = getattr(provider, "evidence_changed_at", None)
        if changed_at is None or self._has_active_breach(snapshot.scope_ref):
            return snapshot
        current_time = (now or self._now()).astimezone(UTC)
        health = self._health(snapshot.health_id)
        try:
            changed = changed_at(snapshot.counts, snapshot.reason_code)
            if changed is None:
                return snapshot
            if changed.tzinfo is None or changed.utcoffset() is None or changed > current_time:
                raise ValueError("invalid evidence subject change time")
            age = (current_time - changed).total_seconds()
            overdue = age > health.freshness.max_age_seconds + health.freshness.grace_seconds
            verdict = ObservationVerdict.FAIL if overdue else ObservationVerdict.WARN
            reason = "evidence_recheck_overdue" if overdue else "evidence_changed"
        except Exception:  # noqa: BLE001 - a subject that cannot be evaluated is a FAIL verdict
            verdict = ObservationVerdict.FAIL
            reason = "evidence_subject_unavailable"
        return replace(
            snapshot, verdict=verdict, reason_code=reason, counts={},
            evidence_digest=_digest(snapshot.evidence_digest, reason),
            evaluated_at=current_time, event_sequence=0,
        )

    def _due_checks(self, *, now: datetime | None = None) -> tuple[tuple[str, bool], ...]:
        current_time = (now or self._now()).astimezone(UTC)
        # Each due check with the time it fell due; one never checked fell due first.
        due: dict[str, datetime] = {}
        changed_subjects: set[str] = set()
        pending = {
            str(row["health_id"])
            for row in self._ledger.schedule_states()
            if row["state"] == "pending"
        }
        for health in self._catalog.health_contracts.values():
            policy = health.monitor_policy
            if policy is None:
                continue
            wait = policy.cadence_seconds
            row = self._monitor_row(health.health_id)
            if row is not None:
                snapshot = self._snapshot_from_row(row)
                if policy.retry_seconds is not None and snapshot.verdict is not ObservationVerdict.PASS:
                    wait = policy.retry_seconds
                if self.current_evidence(snapshot, now=current_time) is not snapshot:
                    changed_subjects.add(health.health_id)
            last_attempt = self._last_attempt.get(health.health_id)
            # A new process continues the saved timers, except for a check that asks to
            # run at start: what it judges may have changed while no service was running.
            if (
                last_attempt is None
                and not policy.recheck_on_start
                and row is not None
                and row["source_event_type"]
                in {
                    AssuranceEventType.OBSERVATION_RECORDED.value,
                    AssuranceEventType.OBSERVATION_HEARTBEAT.value,
                }
            ):
                last_attempt = self._time(row["evaluated_at"], field="evaluated_at")
            if last_attempt is None:
                due[health.health_id] = _NEVER_CHECKED
                continue
            scheduled = last_attempt + timedelta(seconds=wait)
            if health.health_id in pending or health.health_id in changed_subjects:
                due[health.health_id] = min(scheduled, current_time)
            elif scheduled <= current_time:
                due[health.health_id] = scheduled
        # Give a replacement the first available slot, but reserve the next
        # for ordinary due work if publications keep arriving. One churned
        # subject must not monopolize the daemon's passes. Otherwise the
        # check that fell due longest ago goes first, so when a pass cannot
        # run every due check, the ones it leaves are the ones checked most
        # recently, and none waits forever behind the others.
        ordered = sorted(due, key=lambda health_id: (
            (health_id in changed_subjects) == self._last_due_was_recheck,
            due[health_id],
            health_id,
        ))
        return tuple((health_id, health_id in changed_subjects) for health_id in ordered)

    def due_health_ids(self, *, now: datetime | None = None) -> tuple[str, ...]:
        return tuple(health_id for health_id, _changed in self._due_checks(now=now))

    def run_due(
        self,
        *,
        budget_seconds: float | None = None,
    ) -> tuple[HealthSnapshot, ...]:
        """Run the due checks, the one that fell due longest ago first.

        With a budget, the pass starts no further check once it has run for
        ``budget_seconds``. It always runs one, so a budget of 0 runs exactly
        one. Quick checks then share a pass, while a slow probe takes a pass
        to itself instead of joining others in one burst.
        """
        if budget_seconds is not None and (
            isinstance(budget_seconds, bool)
            or not isinstance(budget_seconds, int | float)
            or not budget_seconds >= 0
        ):
            raise ValueError("budget_seconds cannot be negative")
        started = self._now()
        results = []
        for health_id, changed in self._due_checks(now=started):
            if results and budget_seconds is not None and (
                (self._now() - started).total_seconds() >= budget_seconds
            ):
                break
            self._last_due_was_recheck = changed
            results.append(self.run_health(health_id))
        self._watched_until = self._now()
        return tuple(results)

    def catch_up(self) -> tuple[HealthSnapshot, ...]:
        """After a gap in watching, run the checks that went stale only because of it.

        Judging their age first would record each one as stale, open a finding for it and resolve
        both moments later. A result that repeats the facts from before the gap joins the heartbeat
        journal instead, and one event names the gap and the checks that came back unchanged. A
        changed result is recorded as always, its stale state first.
        """
        now = self._now()
        if self._watched_until is not None and (
            (now - self._watched_until).total_seconds() < _UNWATCHED_SECONDS
        ):
            return ()
        stale = [
            health_id for health_id, _changed in self._due_checks(now=now)
            if self.snapshot(health_id, now=now).reason_code in _STALE_REASONS
        ]
        if not stale:
            return ()
        # A new process dates the gap from the last result any check recorded, which a clock set back
        # since then would put ahead of now.
        since = min(now, self._watched_until or max(
            self._time(row["evaluated_at"], field="evaluated_at") for row in self._ledger.monitor_states()
        ))
        results = tuple(self.run_health(health_id, went_stale=True) for health_id in stale)
        unchanged = sorted(
            health_id for health_id in stale
            if self._monitor_row(health_id)["source_event_type"] == AssuranceEventType.OBSERVATION_HEARTBEAT.value
        )
        if unchanged:
            self._ledger.append(
                AssuranceEventType.MONITOR_RESUMED,
                {
                    "window_started_at": format_time(since),
                    "window_ended_at": format_time(now),
                    "health_ids": unchanged,
                },
                correlation_id=_correlation_id(),
            )
        return results

    def run_health(
        self,
        health_id: str,
        *,
        went_stale: bool = False,
    ) -> HealthSnapshot:
        """Run one check and record its result.

        ``went_stale`` says its evidence aged while nothing was watching: its stale state is then
        recorded only before a result that differs from the last one.
        """
        health = self._health(health_id)
        started_at = self._now()
        self._last_attempt[health_id] = started_at
        intent = self._intent_status(health)
        provider = self._providers.get(health.provider_id)
        if not intent.valid:
            result = self._synthetic_result(
                health,
                ObservationVerdict.FAIL,
                intent.reason_code,
                observed_at=started_at,
            )
        elif not intent.applicable:
            result = self._synthetic_result(
                health,
                ObservationVerdict.NOT_APPLICABLE,
                intent.reason_code,
                observed_at=started_at,
            )
        elif provider is None:
            result = self._synthetic_result(
                health,
                ObservationVerdict.FAIL,
                "provider_missing",
                observed_at=started_at,
            )
        else:
            try:
                result = provider.observe(health)
                if not isinstance(result, ProviderResult):
                    raise TypeError("provider returned an unsupported result")
            except Exception as exc:  # noqa: BLE001 - a crashing provider is a FAIL verdict
                fault = lock_fault(exc)
                result = self._synthetic_result(
                    health,
                    ObservationVerdict.FAIL,
                    # A failed lock is the operator's to repair, not a defect in the check.
                    fault.code if fault is not None else "provider_crashed",
                    observed_at=started_at,
                )
        evaluated_at = self._now()
        self._last_attempt[health_id] = evaluated_at
        if (
            result.observed_at is not None
            and result.observed_at.astimezone(UTC) > evaluated_at
        ):
            result = self._synthetic_result(
                health,
                ObservationVerdict.FAIL,
                "provider_invalid",
                observed_at=evaluated_at,
            )
        if self._has_active_breach(result.scope_ref) and result.verdict in {
            ObservationVerdict.PASS,
            ObservationVerdict.WARN,
        }:
            result = self._synthetic_result(
                health,
                ObservationVerdict.FAIL,
                "breach_active",
                observed_at=result.observed_at or evaluated_at,
            )
        try:
            if went_stale and not self._repeats_current(health, result, now=evaluated_at):
                self.reconcile_freshness(health_id, now=started_at)
            snapshot = self._persist_result(health, result, now=evaluated_at)
        except Exception:
            # Integrity detection must survive the encrypted authority being
            # the thing that failed. The owner writes its external sentinel
            # before attempting the best-effort ledger projection.
            self._reconcile_provider_state(health, result)
            raise
        finding = self._reconcile_finding(health, snapshot)
        self._reconcile_provider_state(health, result)
        self._route_automatic_repairs(snapshot, finding)
        self._clear_trigger(health)
        return snapshot

    def reconcile_freshness(
        self,
        health_id: str,
        *,
        now: datetime | None = None,
    ) -> HealthSnapshot:
        health = self._health(health_id)
        now = now or self._now()
        target = self.snapshot(health_id, now=now)
        current_row = self._monitor_row(health_id, target.scope_ref)
        current = self._snapshot_from_row(current_row) if current_row is not None else None
        if current is not None and (
            current.verdict,
            current.evidence_digest,
            current.reason_code,
        ) == (target.verdict, target.evidence_digest, target.reason_code):
            finding = self._reconcile_finding(health, current)
            self._route_automatic_repairs(current, finding)
            return current
        result = ProviderResult(
            target.verdict,
            target.evidence_digest,
            reason_code=target.reason_code,
            scope_ref=target.scope_ref,
            observed_at=target.observed_at,
            counts=target.counts,
        )
        persisted = self._persist_result(
            health,
            result,
            now=now,
            transition=True,
        )
        finding = self._reconcile_finding(health, persisted)
        self._route_automatic_repairs(persisted, finding)
        return persisted

    def seal_observation(
        self,
        health_id: str,
        result: ProviderResult,
        *,
        provider_version: str,
    ) -> HealthSnapshot:
        """Persist already-computed evidence without executing its provider.

        Doctor uses this boundary only after its subject and ledger watermarks
        have remained stable. It seals evidence without admitting automatic repairs;
        the monitor owns routine repair admission.
        """
        health = self._health(health_id)
        if not isinstance(result, ProviderResult):
            raise TypeError("precomputed observation has an unsupported result")
        now = self._now()
        if result.observed_at is not None and result.observed_at.astimezone(UTC) > now:
            raise ValueError("precomputed observation is future-dated")
        try:
            snapshot = self._persist_result(
                health,
                result,
                now=now,
                provider_version=provider_version,
            )
        except Exception:
            self._reconcile_provider_state(health, result)
            raise
        self._reconcile_finding(health, snapshot)
        self._reconcile_provider_state(health, result)
        self._clear_trigger(health)
        return snapshot

    def _reconcile_provider_state(
        self,
        health: HealthContract,
        result: ProviderResult,
    ) -> None:
        if self._integrity_owner is not None:
            self._integrity_owner.reconcile_observation(
                health_id=health.health_id,
                result=result,
            )

    def reconcile_all_freshness(self) -> tuple[HealthSnapshot, ...]:
        return tuple(
            self.reconcile_freshness(health_id)
            for health_id in sorted(self._catalog.health_contracts)
        )

    def _repeats_current(self, health: HealthContract, result: ProviderResult, *, now: datetime) -> bool:
        """Whether this result states the same health facts as the check's current record."""
        row = self._monitor_row(health.health_id, result.scope_ref)
        return row is not None and (
            observation_facts(self._payload(row))
            == observation_facts(self._observation_payload(health, result, now=now))
        )

    def _observation_payload(
        self,
        health: HealthContract,
        result: ProviderResult,
        *,
        now: datetime,
        provider_version: str | None = None,
    ) -> dict[str, Any]:
        provider = self._providers.get(health.provider_id)
        payload: dict[str, Any] = {
            "health_id": health.health_id,
            "provider_id": health.provider_id,
            "provider_version": (
                provider_version
                if provider_version is not None
                else provider.provider_version if provider is not None else "1"
            ),
            "verdict": result.verdict.value,
            "evidence_digest": result.evidence_digest,
            "observed_at": format_time(result.observed_at or now),
        }
        if result.reason_code is not None:
            payload["reason_code"] = result.reason_code
        if result.counts:
            payload["counts"] = dict(result.counts)
        return payload

    def _persist_result(
        self,
        health: HealthContract,
        result: ProviderResult,
        *,
        now: datetime,
        transition: bool = False,
        provider_version: str | None = None,
    ) -> HealthSnapshot:
        payload = self._observation_payload(health, result, now=now, provider_version=provider_version)
        current_row = self._monitor_row(health.health_id, result.scope_ref)
        same = False
        if current_row is not None:
            current_payload = self._payload(current_row)
            same = observation_facts(current_payload) == observation_facts(payload)
            elapsed = (now - self._time(current_row["evaluated_at"], field="evaluated_at")).total_seconds()
            if same and elapsed < health.freshness.heartbeat_seconds:
                return self._snapshot_from_row(current_row)
        if transition:
            event_type = AssuranceEventType.MONITOR_TRANSITION
        elif same:
            self._ledger.record_heartbeat(
                payload,
                scope_ref=result.scope_ref,
                timestamp=format_time(now),
            )
            row = self._monitor_row(health.health_id, result.scope_ref)
            if (
                row is None
                or row["evaluated_at"] != format_time(now)
                or row["source_event_type"]
                != AssuranceEventType.OBSERVATION_HEARTBEAT.value
            ):
                raise LedgerIntegrityError(
                    "assurance heartbeat projection did not advance"
                )
            return self._snapshot_from_row(row)
        else:
            event_type = AssuranceEventType.OBSERVATION_RECORDED
        event = self._ledger.append(
            event_type,
            payload,
            correlation_id=_correlation_id(),
            scope_ref=result.scope_ref,
            timestamp=format_time(now),
        )
        row = self._monitor_row(health.health_id, result.scope_ref)
        if row is None or int(row["last_event_sequence"]) != event.sequence:
            raise LedgerIntegrityError("assurance observation projection did not advance")
        return self._snapshot_from_row(row)

    def _active_finding(self, issue_key: str, scope_ref: str) -> dict[str, Any] | None:
        return self._ledger.active_finding(issue_key, scope_ref)

    def _reconcile_finding(
        self,
        health: HealthContract,
        snapshot: HealthSnapshot,
    ) -> dict[str, Any] | None:
        issue_key = f"{health.finding_policy.issue_namespace}:{snapshot.scope_ref}"
        active = self._active_finding(issue_key, snapshot.scope_ref)
        healthy = snapshot.verdict in {
            ObservationVerdict.PASS,
            ObservationVerdict.NOT_APPLICABLE,
        }
        if healthy:
            if active is None or self._has_active_breach(snapshot.scope_ref):
                return None
            payload = {
                "issue_key": issue_key,
                "occurrence_id": active["occurrence_id"],
                "health_id": health.health_id,
                "state": "resolved",
                "evidence_digest": snapshot.evidence_digest,
            }
            self._ledger.append(
                AssuranceEventType.FINDING_RESOLVED,
                payload,
                correlation_id=_correlation_id(),
                scope_ref=snapshot.scope_ref,
            )
            return None
        state = "warning" if snapshot.verdict is ObservationVerdict.WARN else "open"
        if active is None:
            event_type = AssuranceEventType.FINDING_OPENED
            occurrence_id = f"AO-{uuid.uuid4()}"
        else:
            occurrence_id = str(active["occurrence_id"])
            active_payload = self._payload(active)
            if (
                active["state"] == state
                and active_payload.get("evidence_digest") == snapshot.evidence_digest
                and active_payload.get("reason_code") == snapshot.reason_code
            ):
                return active
            event_type = AssuranceEventType.FINDING_CHANGED
        payload = {
            "issue_key": issue_key,
            "occurrence_id": occurrence_id,
            "health_id": health.health_id,
            "state": state,
            "evidence_digest": snapshot.evidence_digest,
        }
        if snapshot.reason_code is not None:
            payload["reason_code"] = snapshot.reason_code
        self._ledger.append(
            event_type,
            payload,
            correlation_id=_correlation_id(),
            scope_ref=snapshot.scope_ref,
        )
        persisted = self._active_finding(issue_key, snapshot.scope_ref)
        if persisted is None or persisted["occurrence_id"] != occurrence_id:
            raise LedgerIntegrityError("assurance finding projection did not advance")
        return persisted

    def _route_automatic_repairs(
        self,
        snapshot: HealthSnapshot,
        finding: dict[str, Any] | None,
    ) -> None:
        if self._repair_engine is None or finding is None:
            return
        payload = self._payload(finding)
        self._repair_engine.admit_automatic(
            issue_key=str(finding["issue_key"]),
            occurrence_id=str(finding["occurrence_id"]),
            health_id=snapshot.health_id,
            reason_code=(
                None
                if payload.get("reason_code") is None
                else str(payload["reason_code"])
            ),
            scope_ref=snapshot.scope_ref,
        )

    def record_event(self, event_name: str) -> tuple[str, ...]:
        matched: list[str] = []
        for health in self._catalog.health_contracts.values():
            policy = health.monitor_policy
            if policy is None or event_name not in policy.event_names:
                continue
            matched.append(health.health_id)
            current = self._schedule_row(health.health_id)
            if current is not None and current["state"] == "pending":
                continue
            self._ledger.append(
                AssuranceEventType.MONITOR_TRIGGERED,
                {
                    "health_id": health.health_id,
                    "provider_id": health.provider_id,
                    "trigger_name": event_name,
                    "state": "pending",
                },
                correlation_id=_correlation_id(),
            )
        return tuple(sorted(matched))

    def _clear_trigger(self, health: HealthContract) -> None:
        current = self._schedule_row(health.health_id)
        if current is None or current["state"] != "pending":
            return
        self._ledger.append(
            AssuranceEventType.MONITOR_TRIGGER_CLEARED,
            {
                "health_id": health.health_id,
                "provider_id": health.provider_id,
                "trigger_name": current["trigger_name"],
                "state": "idle",
            },
            correlation_id=_correlation_id(),
        )


__all__ = ["AssuranceMonitor", "HealthSnapshot"]
