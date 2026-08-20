"""Ledger-backed repair admission, execution, and crash recovery."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from daecore.assurance.events import (
    AssuranceEventType,
    validate_opaque_ref,
    validate_scope_ref,
)
from daecore.assurance.ledger import AssuranceLedger, LedgerIntegrityError
from daecore.assurance.repair.contracts import (
    RepairClassification,
    RepairRecovery,
    StepObservation,
    VerificationResult,
    VerificationVerdict,
)
from daecore.assurance.repair.registry import (
    RepairBinding,
    RepairInvocation,
    RepairRegistry,
)
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope

_TERMINAL_STATES = frozenset({"verified", "blocked", "failed"})
_STATE_EVENTS = {
    "admitted": AssuranceEventType.REPAIR_ADMITTED,
    "queued": AssuranceEventType.REPAIR_QUEUED,
    "retrying": AssuranceEventType.REPAIR_QUEUED,
    "running": AssuranceEventType.REPAIR_STARTED,
    "step-started": AssuranceEventType.REPAIR_STEP,
    "step-applied": AssuranceEventType.REPAIR_STEP,
    "rollback-started": AssuranceEventType.REPAIR_STEP,
    "rollback-applied": AssuranceEventType.REPAIR_STEP,
    "verifying": AssuranceEventType.REPAIR_VERIFYING,
    "verified": AssuranceEventType.REPAIR_VERIFIED,
    "blocked": AssuranceEventType.REPAIR_BLOCKED,
    "failed": AssuranceEventType.REPAIR_FAILED,
}
_ALLOWED_TRANSITIONS = {
    None: frozenset({"admitted"}),
    "admitted": frozenset({"queued", "blocked"}),
    "queued": frozenset({"running", "blocked"}),
    "retrying": frozenset({"running", "blocked"}),
    "running": frozenset({"step-started", "verifying", "blocked"}),
    "step-started": frozenset({"step-applied", "retrying", "blocked"}),
    "step-applied": frozenset({"step-started", "verifying", "blocked"}),
    "verifying": frozenset(
        {"verified", "retrying", "rollback-started", "blocked", "failed"}
    ),
    "rollback-started": frozenset({"rollback-applied", "blocked"}),
    "rollback-applied": frozenset(
        {"rollback-started", "retrying", "blocked", "failed"}
    ),
    "verified": frozenset(),
    "blocked": frozenset(),
    "failed": frozenset(),
}


class RepairSource(str, Enum):
    MONITOR = "monitor"
    STANDARD = "standard"
    DEEP = "deep"
    DOCTOR = "doctor"


class RepairAdmissionRefused(RuntimeError):
    def __init__(self, reason_code: str) -> None:
        super().__init__(reason_code)
        self.reason_code = reason_code


@dataclass(frozen=True, slots=True)
class RepairWork:
    work_id: str
    recipe_id: str
    issue_key: str
    occurrence_id: str
    scope_ref: str
    precondition_digest: str
    state: str
    attempt: int
    last_step: str | None
    reason_code: str | None


def _identity(prefix: str, *parts: str) -> str:
    material = "\x00".join(parts).encode("utf-8")
    return f"{prefix}-{hashlib.sha256(material).hexdigest()[:40]}"


def _is_digest(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


class RepairEngine:
    """Execute only registered recipes and derive all work state from the ledger."""

    def __init__(
        self,
        ledger: AssuranceLedger,
        registry: RepairRegistry,
        *,
        worker_lock_path: Path | None = None,
    ) -> None:
        self._ledger = ledger
        self._registry = registry
        if worker_lock_path is None:
            from daecore.daemon.lifecycle_gate import lifecycle_state_dir

            worker_lock_path = lifecycle_state_dir() / "assurance-repair-worker.lock"
        self._worker_lock_path = Path(worker_lock_path)

    def get(self, work_id: str) -> RepairWork:
        validate_opaque_ref(work_id, field="work_id")
        row = self._ledger.repair(work_id)
        if row is None:
            raise KeyError(work_id)
        return self._work_from_row(row)

    def list_work(self) -> tuple[RepairWork, ...]:
        return tuple(
            sorted(
                (self._work_from_row(row) for row in self._ledger.repairs()),
                key=lambda item: item.work_id,
            )
        )

    def list_active_work(self, *, limit: int = 256) -> tuple[RepairWork, ...]:
        return tuple(
            self._work_from_row(row)
            for row in self._ledger.active_repairs(limit=limit)
        )

    @staticmethod
    def _work_from_row(row: dict[str, Any]) -> RepairWork:
        try:
            payload = json.loads(row["payload"])
        except (KeyError, TypeError, ValueError) as exc:
            raise LedgerIntegrityError("repair projection payload is malformed") from exc
        if not isinstance(payload, dict):
            raise LedgerIntegrityError("repair projection payload is not an object")
        return RepairWork(
            work_id=str(row["work_id"]),
            recipe_id=str(row["recipe_id"]),
            issue_key=str(row["issue_key"]),
            occurrence_id=str(row["occurrence_id"]),
            scope_ref=str(row["scope_ref"]),
            precondition_digest=str(row["precondition_digest"]),
            state=str(row["state"]),
            attempt=int(row["attempt"]),
            last_step=None if row["last_step"] is None else str(row["last_step"]),
            reason_code=(
                None
                if payload.get("reason_code") is None
                else str(payload["reason_code"])
            ),
        )

    def admit(
        self,
        recipe_id: str,
        *,
        issue_key: str,
        occurrence_id: str,
        scope_ref: str,
        source: RepairSource,
        consent: bool = False,
    ) -> RepairWork:
        validate_opaque_ref(recipe_id, field="recipe_id")
        validate_opaque_ref(issue_key, field="issue_key")
        validate_opaque_ref(occurrence_id, field="occurrence_id")
        validate_scope_ref(scope_ref)
        if not isinstance(source, RepairSource):
            raise TypeError("repair source must be a RepairSource")

        binding = self._registry.get(recipe_id)
        if binding is None:
            self._refuse(occurrence_id, "recipe_unknown")
        assert binding is not None
        finding = self._finding(issue_key, occurrence_id, scope_ref)
        if finding is None:
            self._refuse(occurrence_id, "finding_not_active")
        assert finding is not None
        finding_payload = self._projection_payload(finding, "finding")
        if not binding.recipe.predicate.matches(
            issue_key=issue_key,
            health_id=str(finding["health_id"]),
            reason_code=finding_payload.get("reason_code"),
            scope_ref=scope_ref,
        ):
            self._refuse(occurrence_id, "finding_predicate_mismatch")

        automatic_sources = {
            RepairSource.MONITOR,
            RepairSource.STANDARD,
            RepairSource.DEEP,
        }
        classification = binding.recipe.classification
        if source in automatic_sources and classification is not RepairClassification.AUTOMATIC_SAFE:
            self._refuse(occurrence_id, "source_not_authorized")
        if classification is RepairClassification.MANUAL:
            self._refuse(occurrence_id, "manual_recipe")
        if (
            classification is RepairClassification.CONSENT_REQUIRED
            and (source is not RepairSource.DOCTOR or not consent)
        ):
            self._refuse(occurrence_id, "consent_required")

        work_id = _identity(
            "RW", recipe_id, issue_key, occurrence_id, scope_ref
        )
        try:
            existing = self.get(work_id)
        except KeyError:
            existing = None
        if existing is not None:
            if (
                existing.recipe_id,
                existing.issue_key,
                existing.occurrence_id,
                existing.scope_ref,
            ) != (recipe_id, issue_key, occurrence_id, scope_ref):
                raise LedgerIntegrityError("repair work identity collision")
            return existing

        from daecore.testing.crashpoints import crashpoint

        invocation = RepairInvocation(
            work_id,
            recipe_id,
            issue_key,
            occurrence_id,
            scope_ref,
            1,
        )
        try:
            precondition = binding.precondition.fingerprint(invocation)
        except Exception:
            self._refuse(occurrence_id, "precondition_unavailable")
        if not _is_digest(precondition):
            self._refuse(occurrence_id, "precondition_invalid")
        assert isinstance(precondition, str)

        admission_type = INTERNAL_OPERATION_TYPES["assurance-repair-admission"]
        with operation_scope(admission_type, initiator=Initiator.INTERNAL):
            self._append(
                binding,
                work_id=work_id,
                issue_key=issue_key,
                occurrence_id=occurrence_id,
                scope_ref=scope_ref,
                state="admitted",
                attempt=0,
                evidence_digest=precondition,
            )
            # Admission and queue publication are separate ledger commits.
            # Dying between them must leave a durable admission that recovery
            # queues exactly once, never a lost or twice-queued repair.
            crashpoint('repair-admitted-pre-queue')
            self._append(
                binding,
                work_id=work_id,
                issue_key=issue_key,
                occurrence_id=occurrence_id,
                scope_ref=scope_ref,
                state="queued",
                attempt=0,
            )
        return self.get(work_id)

    def _finding(
        self,
        issue_key: str,
        occurrence_id: str,
        scope_ref: str,
    ) -> dict[str, Any] | None:
        row = self._ledger.finding(issue_key, occurrence_id, scope_ref)
        if row is None or row["state"] == "resolved":
            return None
        return row

    @staticmethod
    def _projection_payload(row: dict[str, Any], kind: str) -> dict[str, Any]:
        try:
            payload = json.loads(row["payload"])
        except (KeyError, TypeError, ValueError) as exc:
            raise LedgerIntegrityError(f"{kind} projection payload is malformed") from exc
        if not isinstance(payload, dict):
            raise LedgerIntegrityError(f"{kind} projection payload is not an object")
        return payload

    def _refuse(self, target_ref: str, reason_code: str) -> None:
        admission_type = INTERNAL_OPERATION_TYPES["assurance-repair-admission"]
        with operation_scope(admission_type, initiator=Initiator.INTERNAL):
            self._ledger.append(
                AssuranceEventType.DECISION_COMMITTED,
                {
                    "decision_kind": "repair-admission",
                    "outcome": "refused",
                    "reason_code": reason_code,
                    "target_ref": target_ref,
                },
                correlation_id=_identity("RD", target_ref, reason_code),
            )
        raise RepairAdmissionRefused(reason_code)

    def run(self, work_id: str) -> RepairWork:
        validate_opaque_ref(work_id, field="work_id")
        from daecore.daemon.filelock import acquire_held_lock

        worker_lock = acquire_held_lock(self._worker_lock_path)
        if worker_lock is None:
            return self.get(work_id)
        with worker_lock:
            work = self.get(work_id)
            if work.state in _TERMINAL_STATES:
                return work
            binding = self._registry.get(work.recipe_id)
            if binding is None:
                return self._block_unavailable_recipe(work)
            with operation_scope(
                binding.recipe.operation_type,
                initiator=Initiator.INTERNAL,
                correlation_id=_identity("RR", work_id),
            ):
                return self._run_locked(binding, work)

    def admit_automatic(
        self,
        *,
        issue_key: str,
        occurrence_id: str,
        health_id: str,
        reason_code: str | None,
        scope_ref: str,
        source: RepairSource,
    ) -> tuple[RepairWork, ...]:
        """Admit every matching automatic-safe recipe after finding seal."""
        if source not in {
            RepairSource.MONITOR,
            RepairSource.STANDARD,
            RepairSource.DEEP,
        }:
            raise ValueError("automatic repair admission requires an automatic source")
        admitted: list[RepairWork] = []
        for binding in self._registry.matching(
            issue_key=issue_key,
            health_id=health_id,
            reason_code=reason_code,
            scope_ref=scope_ref,
        ):
            if (
                binding.recipe.classification
                is not RepairClassification.AUTOMATIC_SAFE
            ):
                continue
            try:
                admitted.append(
                    self.admit(
                        binding.recipe.recipe_id,
                        issue_key=issue_key,
                        occurrence_id=occurrence_id,
                        scope_ref=scope_ref,
                        source=source,
                    )
                )
            except RepairAdmissionRefused:
                # The refusal is already durable. One unavailable repair must
                # not prevent other exact matches from being considered.
                continue
        return tuple(admitted)

    def _block_unavailable_recipe(self, work: RepairWork) -> RepairWork:
        admission_type = INTERNAL_OPERATION_TYPES["assurance-repair-admission"]
        with operation_scope(admission_type, initiator=Initiator.INTERNAL):
            # The immutable recipe identity still comes from durable work; no
            # missing adapter is executed or granted authority.
            payload = {
                "work_id": work.work_id,
                "recipe_id": work.recipe_id,
                "issue_key": work.issue_key,
                "occurrence_id": work.occurrence_id,
                "state": "blocked",
                "attempt": work.attempt,
                "reason_code": "recipe_unavailable",
            }
            self._ledger.append(
                AssuranceEventType.REPAIR_BLOCKED,
                payload,
                correlation_id=_identity("RR", work.work_id),
                scope_ref=work.scope_ref,
                event_id=_identity("RE", work.work_id, "recipe-unavailable"),
            )
        return self.get(work.work_id)

    def _run_locked(self, binding: RepairBinding, work: RepairWork) -> RepairWork:
        recipe = binding.recipe
        if work.state == "admitted":
            # Admission and queue publication are separate ledger commits. A
            # process may disappear between them; the durable admission is
            # authoritative and can be queued exactly once on recovery.
            work = self._transition(binding, work, "queued")
        if work.state in {"queued", "retrying"}:
            attempt = 1 if work.attempt == 0 else work.attempt + 1
            if attempt > recipe.max_attempts:
                return self._transition(
                    binding, work, "blocked", reason_code="attempt_limit_reached"
                )
            invocation = self._invocation(work, attempt)
            try:
                current_precondition = binding.precondition.fingerprint(invocation)
            except Exception:
                return self._transition(
                    binding,
                    work,
                    "blocked",
                    attempt=attempt,
                    reason_code="precondition_unavailable",
                )
            if current_precondition != work.precondition_digest:
                return self._transition(
                    binding,
                    work,
                    "blocked",
                    attempt=attempt,
                    reason_code="precondition_changed",
                )
            work = self._transition(binding, work, "running", attempt=attempt)

        while work.state not in _TERMINAL_STATES | {"retrying"}:
            invocation = self._invocation(work, work.attempt)
            if work.state == "running":
                work = self._transition(
                    binding,
                    work,
                    "step-started",
                    step=recipe.steps[0].step_id,
                )
                continue
            if work.state == "step-started":
                work = self._run_step(binding, work, invocation)
                continue
            if work.state == "step-applied":
                current_index = self._step_index(binding, work.last_step)
                if current_index + 1 < len(recipe.steps):
                    work = self._transition(
                        binding,
                        work,
                        "step-started",
                        step=recipe.steps[current_index + 1].step_id,
                    )
                else:
                    work = self._transition(binding, work, "verifying")
                continue
            if work.state == "verifying":
                work = self._verify(binding, work, invocation)
                continue
            if work.state == "rollback-started":
                work = self._run_rollback(binding, work, invocation)
                continue
            if work.state == "rollback-applied":
                work = self._advance_rollback(binding, work, invocation)
                continue
            raise LedgerIntegrityError(f"repair work has an unknown state: {work.state}")
        return work

    @staticmethod
    def _invocation(work: RepairWork, attempt: int) -> RepairInvocation:
        return RepairInvocation(
            work.work_id,
            work.recipe_id,
            work.issue_key,
            work.occurrence_id,
            work.scope_ref,
            attempt,
        )

    def _run_step(
        self,
        binding: RepairBinding,
        work: RepairWork,
        invocation: RepairInvocation,
    ) -> RepairWork:
        from daecore.testing.crashpoints import crashpoint

        step_index = self._step_index(binding, work.last_step)
        step = binding.recipe.steps[step_index]
        adapter = binding.steps[step.step_id]
        observation = self._probe(adapter.probe, invocation)
        if observation is StepObservation.AMBIGUOUS:
            return self._transition(
                binding, work, "blocked", reason_code="step_state_ambiguous"
            )
        if observation is StepObservation.NOT_APPLIED:
            try:
                for claim in step.authorities:
                    require_operation_authority(claim.authority, claim.effect)
                adapter.apply(invocation)
            except Exception:
                observation = self._probe(adapter.probe, invocation)
                if observation is StepObservation.AMBIGUOUS:
                    return self._transition(
                        binding, work, "blocked", reason_code="step_state_ambiguous"
                    )
                if observation is StepObservation.NOT_APPLIED:
                    return self._retry_or_circuit(binding, work, "step_failed")
            else:
                observation = self._probe(adapter.probe, invocation)
            if observation is StepObservation.NOT_APPLIED:
                return self._retry_or_circuit(binding, work, "step_not_applied")
            if observation is StepObservation.AMBIGUOUS:
                return self._transition(
                    binding, work, "blocked", reason_code="step_state_ambiguous"
                )
        # The step's action has been applied and independently re-probed, but
        # the ledger does not say so yet. Dying here must converge through the
        # probe on the next run, without applying the action a second time.
        crashpoint('repair-step-applied-pre-commit')
        return self._transition(
            binding, work, "step-applied", step=step.step_id
        )

    @staticmethod
    def _probe(probe, invocation: RepairInvocation) -> StepObservation:
        try:
            observation = probe(invocation)
        except Exception:
            return StepObservation.AMBIGUOUS
        return (
            observation
            if isinstance(observation, StepObservation)
            else StepObservation.AMBIGUOUS
        )

    def _verify(
        self,
        binding: RepairBinding,
        work: RepairWork,
        invocation: RepairInvocation,
    ) -> RepairWork:
        try:
            result = binding.verifier.verify(invocation)
        except Exception:
            result = VerificationResult(
                VerificationVerdict.INCONCLUSIVE,
                hashlib.sha256(b"verifier-unavailable").hexdigest(),
                "verifier_unavailable",
            )
        if not isinstance(result, VerificationResult):
            result = VerificationResult(
                VerificationVerdict.INCONCLUSIVE,
                hashlib.sha256(b"verifier-invalid").hexdigest(),
                "verifier_invalid",
            )
        if result.verdict is VerificationVerdict.PASS:
            return self._transition(
                binding,
                work,
                "verified",
                reason_code=result.reason_code,
                evidence_digest=result.evidence_digest,
            )
        if (
            result.verdict is VerificationVerdict.FAIL
            and binding.recipe.recovery is RepairRecovery.ROLLBACK
        ):
            return self._transition(
                binding,
                work,
                "rollback-started",
                step=binding.recipe.steps[-1].step_id,
                reason_code=result.reason_code,
                evidence_digest=result.evidence_digest,
            )
        if work.attempt < binding.recipe.max_attempts:
            return self._transition(
                binding,
                work,
                "retrying",
                reason_code=result.reason_code,
                evidence_digest=result.evidence_digest,
            )
        terminal = (
            "failed"
            if result.verdict is VerificationVerdict.FAIL
            else "blocked"
        )
        return self._transition(
            binding,
            work,
            terminal,
            reason_code=result.reason_code,
            evidence_digest=result.evidence_digest,
        )

    def _run_rollback(
        self,
        binding: RepairBinding,
        work: RepairWork,
        invocation: RepairInvocation,
    ) -> RepairWork:
        step_index = self._step_index(binding, work.last_step)
        step = binding.recipe.steps[step_index]
        adapter = binding.steps[step.step_id]
        if adapter.rollback is None:
            return self._transition(
                binding, work, "blocked", reason_code="rollback_unavailable"
            )
        observation = self._probe(adapter.probe, invocation)
        if observation is StepObservation.AMBIGUOUS:
            return self._transition(
                binding, work, "blocked", reason_code="rollback_state_ambiguous"
            )
        if observation is StepObservation.APPLIED:
            try:
                for claim in step.authorities:
                    require_operation_authority(claim.authority, claim.effect)
                adapter.rollback(invocation)
            except Exception:
                return self._transition(
                    binding, work, "blocked", reason_code="rollback_failed"
                )
            observation = self._probe(adapter.probe, invocation)
        if observation is not StepObservation.NOT_APPLIED:
            return self._transition(
                binding, work, "blocked", reason_code="rollback_unverified"
            )
        return self._transition(
            binding, work, "rollback-applied", step=step.step_id
        )

    def _advance_rollback(
        self,
        binding: RepairBinding,
        work: RepairWork,
        invocation: RepairInvocation,
    ) -> RepairWork:
        step_index = self._step_index(binding, work.last_step)
        if step_index > 0:
            return self._transition(
                binding,
                work,
                "rollback-started",
                step=binding.recipe.steps[step_index - 1].step_id,
            )
        try:
            restored = binding.precondition.fingerprint(invocation)
        except Exception:
            return self._transition(
                binding,
                work,
                "blocked",
                reason_code="rollback_precondition_unavailable",
            )
        if restored != work.precondition_digest:
            return self._transition(
                binding,
                work,
                "blocked",
                reason_code="rollback_precondition_mismatch",
            )
        if work.attempt >= binding.recipe.max_attempts:
            return self._transition(
                binding, work, "failed", reason_code="verification_failed"
            )
        return self._transition(
            binding, work, "retrying", reason_code="rolled_back"
        )

    def _retry_or_circuit(
        self,
        binding: RepairBinding,
        work: RepairWork,
        reason_code: str,
    ) -> RepairWork:
        if work.attempt >= binding.recipe.max_attempts:
            return self._transition(
                binding,
                work,
                "blocked",
                reason_code="attempt_limit_reached",
            )
        return self._transition(
            binding, work, "retrying", reason_code=reason_code
        )

    @staticmethod
    def _step_index(binding: RepairBinding, step_id: str | None) -> int:
        for index, step in enumerate(binding.recipe.steps):
            if step.step_id == step_id:
                return index
        raise LedgerIntegrityError(f"repair projection names an unknown step: {step_id}")

    def _transition(
        self,
        binding: RepairBinding,
        work: RepairWork,
        state: str,
        *,
        attempt: int | None = None,
        step: str | None = None,
        reason_code: str | None = None,
        evidence_digest: str | None = None,
    ) -> RepairWork:
        if state not in _ALLOWED_TRANSITIONS.get(work.state, frozenset()):
            raise LedgerIntegrityError(
                f"invalid repair transition {work.state!r} -> {state!r}"
            )
        self._append(
            binding,
            work_id=work.work_id,
            issue_key=work.issue_key,
            occurrence_id=work.occurrence_id,
            scope_ref=work.scope_ref,
            state=state,
            attempt=work.attempt if attempt is None else attempt,
            step=step,
            reason_code=reason_code,
            evidence_digest=evidence_digest,
        )
        return self.get(work.work_id)

    def _append(
        self,
        binding: RepairBinding,
        *,
        work_id: str,
        issue_key: str,
        occurrence_id: str,
        scope_ref: str,
        state: str,
        attempt: int,
        step: str | None = None,
        reason_code: str | None = None,
        evidence_digest: str | None = None,
    ) -> None:
        event_type = _STATE_EVENTS[state]
        payload: dict[str, Any] = {
            "work_id": work_id,
            "recipe_id": binding.recipe.recipe_id,
            "issue_key": issue_key,
            "occurrence_id": occurrence_id,
            "state": state,
            "attempt": attempt,
        }
        if step is not None:
            payload["step"] = step
        if reason_code is not None:
            payload["reason_code"] = reason_code
        if evidence_digest is not None:
            payload["evidence_digest"] = evidence_digest
        self._ledger.append(
            event_type,
            payload,
            correlation_id=_identity("RR", work_id),
            scope_ref=scope_ref,
            event_id=_identity(
                "RE",
                work_id,
                str(attempt),
                state,
                step or "none",
            ),
        )

    def run_queued(self, *, limit: int = 16) -> tuple[RepairWork, ...]:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("repair queue limit must be a positive integer")
        candidates = [
            work
            for work in self.list_work()
            if work.state not in _TERMINAL_STATES
        ][:limit]
        return tuple(self.run(work.work_id) for work in candidates)


__all__ = [
    "RepairAdmissionRefused",
    "RepairEngine",
    "RepairSource",
    "RepairWork",
]
