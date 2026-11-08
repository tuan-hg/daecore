"""Journal-authorized recovery for installation maintenance."""

from __future__ import annotations

import time
from contextlib import ExitStack
from typing import Any

from daecore import exception_text
from daecore.daemon import fence
from daecore.daemon.fence import (
    MaintenanceFenceError,
    OfflineMaintenanceFence,
)
from daecore.daemon.maintenance.adjudication import adjudicate_maintenance_recovery
from daecore.daemon.maintenance.decisions import (
    MaintenanceRecoveryDecision,
    RecoveryDecisionKind,
    validate_recovery_decision,
)
from daecore.daemon.maintenance.events import emit_maintenance_event
from daecore.daemon.maintenance.intent import read_maintenance_intent
from daecore.daemon.maintenance.manifest import (
    abort_provisional_maintenance_recovery,
    adopt_maintenance_manifest,
    clear_intent_only_recovery,
    read_maintenance_manifest,
    restore_torn_records,
)
from daecore.daemon.maintenance.records import MaintenancePhase
from daecore.daemon.maintenance_client import daemon_lock_context, request_daemon_reopen
from daecore.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease
from daecore.operations.context import OperationContext, current_operation_context
from daecore.operations.contract import Initiator, Posture
from daecore.operations.recovery import (
    apply_operation_recovery,
    finalize_operation_recovery,
    verify_operation_recovery,
)
from daecore.operations.recovery_contracts import OperationRecoveryError


class _RecoverySession:
    """One recovery entry's admitted context, its leases and the durable records it acts on.

    Entering takes the lifecycle lease, or refuses while another lifecycle
    operation runs. Leaving releases whatever the session still holds, newest
    first, and reports a failure as a ``MaintenanceFenceError`` naming this
    entry.
    """

    def __init__(
        self,
        operation_context: OperationContext,
        *,
        context_refusal: str,
        failure: str,
        announce_block: bool = False,
    ) -> None:
        if (
            current_operation_context() is not operation_context
            or operation_context.initiator is not Initiator.RECOVERY
            or operation_context.effective_posture is not Posture.OFFLINE
        ):
            raise MaintenanceFenceError(context_refusal)
        self.context = operation_context
        self.intent = None
        self.manifest = None
        self._failure = failure
        self._announce_block = announce_block
        self._held = ExitStack()

    def __enter__(self) -> _RecoverySession:
        operation = self.context.descriptor.operation_type
        attempt = acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation=operation)
        if attempt.lease is None:
            owner = attempt.decision.operation or "another lifecycle operation"
            raise MaintenanceFenceError(
                f"{operation} recovery is blocked by {owner}; retry after it completes"
            )
        self.lease = attempt.lease
        self._held.callback(self.lease.release)
        restore_torn_records()
        return self

    def __exit__(self, _exc_type, exc, _tb) -> bool:
        failed = isinstance(exc, Exception)
        try:
            if failed and self._announce_block and self.intent is not None:
                emit_maintenance_event(
                    "maintenance.recovery_blocked",
                    "warn",
                    operation=self.intent.operation,
                    correlation_id=self.intent.correlation_id,
                    journal_phase="missing" if self.manifest is None else self.manifest.phase.value,
                    reason=exception_text.reason(exc),
                )
        finally:
            self._held.close()
        if failed and not isinstance(exc, MaintenanceFenceError):
            raise MaintenanceFenceError(f"{self._failure}: {exception_text.reason(exc)}") from exc
        return False

    def read_records(
        self,
        decision: MaintenanceRecoveryDecision,
        *,
        missing: str,
        manifest_required: bool = True,
    ) -> None:
        """Read the durable records and prove ``decision`` still matches them."""
        self.intent = read_maintenance_intent()
        self.manifest = read_maintenance_manifest()
        if self.intent is None or (manifest_required and self.manifest is None):
            raise MaintenanceFenceError(missing)
        validate_recovery_decision(decision, intent=self.intent, manifest=self.manifest)

    def hold_daemon_lock(self):
        daemon_lock = daemon_lock_context()
        daemon_lock.__enter__()
        self._held.callback(daemon_lock.__exit__, None, None, None)
        return daemon_lock

    def admit(self, *, timeout_sec: float) -> None:
        """Take exclusive admission, which leaving the session releases."""
        self._held.callback(self.context.release_admission_lease)
        if not self.context.acquire_exclusive_admission(timeout_sec=timeout_sec):
            raise MaintenanceFenceError(
                "active installation operations did not release recovery admission"
            )

    def detach(self) -> None:
        """Keep everything held past the session: a successful adoption's fence now owns it."""
        self._held.pop_all()


def adopt_offline_maintenance(
    config: Any,
    *,
    operation_context: OperationContext,
    decision: MaintenanceRecoveryDecision,
    timeout_sec: float = 30.0,
) -> OfflineMaintenanceFence:
    """Adopt a dead owner's fence after exact operation-journal adjudication."""
    session = _RecoverySession(
        operation_context,
        context_refusal="maintenance recovery requires its admitted recovery operation context",
        failure="offline maintenance recovery failed",
        announce_block=True,
    )
    started_at = time.monotonic()
    with session:
        session.read_records(
            decision,
            missing="maintenance recovery requires both intent and operation manifest",
        )
        if (
            decision.kind
            not in {
                RecoveryDecisionKind.SELECT_IDENTITY,
                RecoveryDecisionKind.APPLY_OPERATION_JOURNAL,
            }
            or decision.disposition is None
            or decision.resume_phase is None
            or decision.operation_journal_kind is None
            or decision.operation_journal_id is None
        ):
            raise MaintenanceFenceError(
                "maintenance recovery decision does not authorize adoption"
            )
        fence.quiesce_and_stop_daemon(session.intent, timeout_sec=timeout_sec)
        daemon_lock = session.hold_daemon_lock()
        session.admit(timeout_sec=max(0.0, timeout_sec - (time.monotonic() - started_at)))
        adopted = adopt_maintenance_manifest(
            lease=session.lease,
            decision=decision,
        )
        operation_context._set_offline_phase(adopted.phase.value)
        latest = adopted.recovery_lineage[-1]
        emit_maintenance_event(
            "maintenance.recovery_adopted",
            operation=adopted.operation,
            correlation_id=latest.correlation_id,
            original_owner_identity=adopted.original_owner_start_identity,
            adopting_owner_identity=latest.adopter_start_identity,
        )
        handle = OfflineMaintenanceFence(
            config=config,
            lease=session.lease,
            intent=session.intent,
            manifest=adopted,
            operation_context=operation_context,
            daemon_was_running=adopted.daemon_was_running,
            _daemon_lock=daemon_lock,
        )
        handle.prepare_completion(timeout_sec=max(0.0, timeout_sec - (time.monotonic() - started_at)))
        session.detach()
        return handle


def clear_intent_only_maintenance(
    *,
    operation_context: OperationContext,
    decision: MaintenanceRecoveryDecision,
) -> bool:
    """Clear the exact pre-manifest barrier under a newly acquired lease."""
    with _RecoverySession(
        operation_context,
        context_refusal="intent-only recovery requires its admitted recovery operation context",
        failure="intent-only maintenance recovery failed",
    ) as session:
        session.read_records(
            decision,
            missing="maintenance recovery intent is missing",
            manifest_required=False,
        )
        if decision.kind is not RecoveryDecisionKind.CLEAR_INTENT_ONLY:
            raise MaintenanceFenceError(
                "maintenance recovery decision does not authorize intent removal"
            )
        session.admit(timeout_sec=30.0)
        return clear_intent_only_recovery(
            lease=session.lease,
            decision=decision,
        )


def _reopen_provisionally_drained_daemon(*, intent, manifest) -> None:
    """Cancel a provisional drain on a daemon the dead coordinator left behind.

    Both phases that reach a provisional abort can have drained a daemon:
    ENTERING (the coordinator died mid-entry) and RECOVERY_REQUIRED (the
    entry failed after the daemon acknowledged quiescence and durably marked
    itself for recovery). Neither reached the frozen boundary — the
    adjudicated decision proves `frozen_identity is None` — so the drain was
    provisional in both. A daemon that was never drained treats the cancel
    as a no-op.
    """
    if (
        manifest.phase not in {
            MaintenancePhase.ENTERING,
            MaintenancePhase.RECOVERY_REQUIRED,
        }
        or manifest.frozen_identity is not None
        or not manifest.daemon_was_running
    ):
        return
    from daecore.daemon import trust

    _url, host, port, explicit_url = trust.resolve_endpoint()
    if not trust.daemon_trusted(
        host,
        port,
        explicit_url=explicit_url,
    ):
        return
    if not request_daemon_reopen(host, port, intent):
        raise MaintenanceFenceError(
            "a Daecore process from the interrupted maintenance entry is still serving "
            "but did not confirm provisional-drain reopen; restart Daecore "
            "and retry recovery"
        )


def abort_provisional_maintenance(
    *,
    operation_context: OperationContext,
    decision: MaintenanceRecoveryDecision,
    restart_daemon: bool = True,
) -> bool:
    """Clear an exact dead-owner entry that never reached frozen state.

    A caller that owns service startup passes ``restart_daemon=False``: a
    booting daemon is the service, and an update starts the service itself.
    """
    with _RecoverySession(
        operation_context,
        context_refusal="provisional-entry recovery requires its admitted recovery context",
        failure="provisional-entry maintenance recovery failed",
    ) as session:
        session.read_records(
            decision,
            missing="provisional-entry recovery requires intent and manifest",
        )
        if decision.kind is not RecoveryDecisionKind.ABORT_PROVISIONAL_ENTRY:
            raise MaintenanceFenceError(
                "maintenance recovery decision does not authorize entry abort"
            )
        session.admit(timeout_sec=30.0)
        # A coordinator that died between the daemon's quiesce
        # acknowledgement and termination leaves a live daemon whose drain
        # controller is terminally DRAINED — serving health but refusing
        # content. The reopen endpoint authorizes against the exact durable
        # artifacts, so the cancel must land BEFORE they are removed; after
        # removal no request can ever authorize it and the daemon stays
        # drained until a manual restart.
        _reopen_provisionally_drained_daemon(intent=session.intent, manifest=session.manifest)
        removed = abort_provisional_maintenance_recovery(
            lease=session.lease,
            decision=decision,
        )
    should_restart = (
        restart_daemon
        and session.manifest.daemon_was_running
        and not session.intent.preexisting_user_disabled
    )
    if should_restart and not fence.restart_daemon():
        from daecore.daemon.spawn_guard import user_disabled_spawn_refusal

        if user_disabled_spawn_refusal() is None:
            raise MaintenanceFenceError(
                "provisional maintenance entry was cleared, but the prior "
                "Daecore service did not restart"
            )
    return removed


def _sealed_operation_plan(decision: MaintenanceRecoveryDecision):
    """The plan adjudication sealed into an operation-journal decision; None for any other kind."""
    if decision.kind is not RecoveryDecisionKind.APPLY_OPERATION_JOURNAL:
        return None
    # Adjudication sealed the plan into the decision; adoption-time
    # validation binds it to the current durable manifest. The disk
    # snapshot is re-derived immediately before apply and before
    # finalize, so re-inspecting here would only repeat a full
    # snapshot digest without adding a guarantee.
    plan = decision.operation_plan
    if (
        plan is None
        or plan.evidence_sha256 != decision.evidence_sha256
        or plan.expected_identity_sha256 != decision.expected_identity_sha256
    ):
        raise MaintenanceFenceError(
            "operation-journal recovery decision lost its adjudicated plan"
        )
    return plan


def _resume_selected_identity(handle: OfflineMaintenanceFence, decision: MaintenanceRecoveryDecision) -> None:
    if (
        decision.expected_identity_sha256 is None
        or decision.operation_verification_sha256 is None
    ):
        raise MaintenanceFenceError(
            "maintenance recovery decision omitted verification identity"
        )
    handle.resume_recovery(
        expected_identity_sha256=decision.expected_identity_sha256,
        operation_verification_sha256=decision.operation_verification_sha256,
    )


def _apply_operation_plan(config: Any, handle: OfflineMaintenanceFence, plan, operation: OperationContext) -> None:
    handle.resume_recovery()
    try:
        apply_operation_recovery(
            config,
            plan,
            operation_context=operation,
            recovery_fence=handle,
        )
        verification = verify_operation_recovery(config, plan)
        handle.begin_verification(
            expected_identity_sha256=verification.expected_identity_sha256,
            operation_verification_sha256=verification.operation_verification_sha256,
        )
        finalize_operation_recovery(
            config,
            plan,
            operation_context=operation,
        )
    except OperationRecoveryError as exc:
        raise MaintenanceFenceError(str(exc)) from exc


def recover_offline_maintenance(
    config: Any,
    *,
    apply: bool,
    restart_daemon: bool = True,
) -> MaintenanceRecoveryDecision:
    """Plan or execute the one disposition proven by durable evidence."""
    intent = read_maintenance_intent()
    if intent is None:
        raise MaintenanceFenceError("no maintenance recovery intent is active")
    decision = adjudicate_maintenance_recovery(config, intent=intent)
    if not apply:
        return decision

    from daecore.operations.runtime import recovery_operation_scope

    allow_intent_only = decision.kind is RecoveryDecisionKind.CLEAR_INTENT_ONLY
    with recovery_operation_scope(
        decision.operation_type,
        expected_correlation_id=decision.expected_correlation_id,
        allow_intent_only=allow_intent_only,
    ) as operation:
        if allow_intent_only:
            clear_intent_only_maintenance(
                operation_context=operation,
                decision=decision,
            )
            return decision
        if decision.kind is RecoveryDecisionKind.ABORT_PROVISIONAL_ENTRY:
            abort_provisional_maintenance(
                operation_context=operation,
                decision=decision,
                restart_daemon=restart_daemon,
            )
            return decision
        operation_plan = _sealed_operation_plan(decision)
        handle = adopt_offline_maintenance(
            config,
            operation_context=operation,
            decision=decision,
        )
        handle.restart_on_reopen = restart_daemon
        with handle:
            if operation_plan is None:
                _resume_selected_identity(handle, decision)
            else:
                _apply_operation_plan(config, handle, operation_plan, operation)
            handle.reopen()
    return decision


__all__ = [
    "abort_provisional_maintenance",
    "adopt_offline_maintenance",
    "clear_intent_only_maintenance",
    "recover_offline_maintenance",
]
