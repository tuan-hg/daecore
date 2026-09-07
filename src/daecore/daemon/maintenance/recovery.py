"""Journal-authorized recovery for installation maintenance."""

from __future__ import annotations

import time
from typing import Any

from daecore.daemon.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease
from daecore.daemon.maintenance.adjudication import (
    MaintenanceRecoveryDecision,
    RecoveryDecisionKind,
    adjudicate_maintenance_recovery,
    validate_recovery_decision,
)
from daecore.daemon.maintenance.events import emit_maintenance_event
from daecore.daemon.maintenance.fence import (
    MaintenanceFenceError,
    OfflineMaintenanceFence,
    _daemon_lock_context,
    _quiesce_and_stop_daemon,
    _request_daemon_reopen,
    _restart_daemon,
)
from daecore.daemon.maintenance.intent import read_maintenance_intent
from daecore.daemon.maintenance.manifest import (
    MaintenancePhase,
    abort_provisional_maintenance_recovery,
    adopt_maintenance_manifest,
    clear_intent_only_recovery,
    read_maintenance_manifest,
)
from daecore.operations.context import OperationContext, current_operation_context
from daecore.operations.contract import Initiator, Posture
from daecore.operations.lease import acquire_operation_admission_lease
from daecore.operations.recovery import (
    OperationRecoveryError,
    apply_operation_recovery,
    finalize_operation_recovery,
    verify_operation_recovery,
)


def _recovery_lease(operation: str):
    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation=operation,
    )
    if attempt.lease is None:
        owner = attempt.decision.operation or "another lifecycle operation"
        raise MaintenanceFenceError(
            f"{operation} recovery is blocked by {owner}; retry after it completes"
        )
    return attempt.lease


def adopt_offline_maintenance(
    config: Any,
    *,
    operation_context: OperationContext,
    decision: MaintenanceRecoveryDecision,
    timeout_sec: float = 30.0,
) -> OfflineMaintenanceFence:
    """Adopt a dead owner's fence after exact operation-journal adjudication."""
    if (
        current_operation_context() is not operation_context
        or operation_context.initiator is not Initiator.RECOVERY
        or operation_context.effective_posture is not Posture.OFFLINE
    ):
        raise MaintenanceFenceError(
            "maintenance recovery requires its admitted recovery operation context"
        )
    operation = operation_context.descriptor.operation_type
    started_at = time.monotonic()
    lease = _recovery_lease(operation)
    daemon_lock = None
    intent = None
    manifest = None
    try:
        intent = read_maintenance_intent()
        manifest = read_maintenance_manifest()
        if intent is None or manifest is None:
            raise MaintenanceFenceError(
                "maintenance recovery requires both intent and operation manifest"
            )
        validate_recovery_decision(
            decision,
            intent=intent,
            manifest=manifest,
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
        _quiesce_and_stop_daemon(intent, timeout_sec=timeout_sec)
        daemon_lock = _daemon_lock_context()
        daemon_lock.__enter__()
        remaining = max(0.0, timeout_sec - (time.monotonic() - started_at))
        admission_lease = acquire_operation_admission_lease(
            exclusive=True,
            timeout_sec=remaining,
        )
        if admission_lease is None:
            raise MaintenanceFenceError(
                "active installation operations did not release recovery admission"
            )
        try:
            operation_context.bind_admission_lease(admission_lease)
        except Exception:
            admission_lease.release()
            raise
        adopted = adopt_maintenance_manifest(
            lease=lease,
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
        return OfflineMaintenanceFence(
            config=config,
            lease=lease,
            intent=intent,
            manifest=adopted,
            operation_context=operation_context,
            daemon_was_running=adopted.daemon_was_running,
            _daemon_lock=daemon_lock,
        )
    except Exception as exc:
        if intent is not None:
            emit_maintenance_event(
                "maintenance.recovery_blocked",
                "warn",
                operation=intent.operation,
                correlation_id=intent.correlation_id,
                journal_phase=(
                    "missing" if manifest is None else manifest.phase.value
                ),
                reason=f"{type(exc).__name__}: {exc}",
            )
        operation_context.release_admission_lease()
        if daemon_lock is not None:
            daemon_lock.__exit__(None, None, None)
        lease.release()
        if isinstance(exc, MaintenanceFenceError):
            raise
        raise MaintenanceFenceError(
            f"offline maintenance recovery failed: {type(exc).__name__}: {exc}"
        ) from exc


def clear_intent_only_maintenance(
    *,
    operation_context: OperationContext,
    decision: MaintenanceRecoveryDecision,
) -> bool:
    """Clear the exact pre-manifest barrier under a newly acquired lease."""
    if (
        current_operation_context() is not operation_context
        or operation_context.initiator is not Initiator.RECOVERY
        or operation_context.effective_posture is not Posture.OFFLINE
    ):
        raise MaintenanceFenceError(
            "intent-only recovery requires its admitted recovery operation context"
        )
    operation = operation_context.descriptor.operation_type
    lease = _recovery_lease(operation)
    try:
        intent = read_maintenance_intent()
        manifest = read_maintenance_manifest()
        if intent is None:
            raise MaintenanceFenceError("maintenance recovery intent is missing")
        validate_recovery_decision(decision, intent=intent, manifest=manifest)
        if decision.kind is not RecoveryDecisionKind.CLEAR_INTENT_ONLY:
            raise MaintenanceFenceError(
                "maintenance recovery decision does not authorize intent removal"
            )
        admission_lease = acquire_operation_admission_lease(
            exclusive=True,
            timeout_sec=30.0,
        )
        if admission_lease is None:
            raise MaintenanceFenceError(
                "active installation operations did not release recovery admission"
            )
        try:
            operation_context.bind_admission_lease(admission_lease)
        except Exception:
            admission_lease.release()
            raise
        return clear_intent_only_recovery(
            lease=lease,
            decision=decision,
        )
    except Exception as exc:
        if isinstance(exc, MaintenanceFenceError):
            raise
        raise MaintenanceFenceError(
            f"intent-only maintenance recovery failed: {type(exc).__name__}: {exc}"
        ) from exc
    finally:
        operation_context.release_admission_lease()
        lease.release()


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
    from daecore.scripts import mcp_launcher

    _url, host, port, explicit_url = mcp_launcher.resolve_daemon_endpoint()
    if not mcp_launcher.daemon_alive_and_trusted(
        host,
        port,
        explicit_url=explicit_url,
    ):
        return
    if not _request_daemon_reopen(host, port, intent):
        raise MaintenanceFenceError(
            "a daemon from the interrupted maintenance entry is still serving "
            "but did not confirm provisional-drain reopen; restart the daemon "
            "and retry recovery"
        )


def abort_provisional_maintenance(
    *,
    operation_context: OperationContext,
    decision: MaintenanceRecoveryDecision,
) -> bool:
    """Clear an exact dead-owner entry that never reached frozen state."""
    if (
        current_operation_context() is not operation_context
        or operation_context.initiator is not Initiator.RECOVERY
        or operation_context.effective_posture is not Posture.OFFLINE
    ):
        raise MaintenanceFenceError(
            "provisional-entry recovery requires its admitted recovery context"
        )
    operation = operation_context.descriptor.operation_type
    lease = _recovery_lease(operation)
    intent = None
    manifest = None
    try:
        intent = read_maintenance_intent()
        manifest = read_maintenance_manifest()
        if intent is None or manifest is None:
            raise MaintenanceFenceError(
                "provisional-entry recovery requires intent and manifest"
            )
        validate_recovery_decision(decision, intent=intent, manifest=manifest)
        if decision.kind is not RecoveryDecisionKind.ABORT_PROVISIONAL_ENTRY:
            raise MaintenanceFenceError(
                "maintenance recovery decision does not authorize entry abort"
            )
        admission_lease = acquire_operation_admission_lease(
            exclusive=True,
            timeout_sec=30.0,
        )
        if admission_lease is None:
            raise MaintenanceFenceError(
                "active installation operations did not release recovery admission"
            )
        try:
            operation_context.bind_admission_lease(admission_lease)
        except Exception:
            admission_lease.release()
            raise
        # A coordinator that died between the daemon's quiesce
        # acknowledgement and termination leaves a live daemon whose drain
        # controller is terminally DRAINED — serving health but refusing
        # content. The reopen endpoint authorizes against the exact durable
        # artifacts, so the cancel must land BEFORE they are removed; after
        # removal no request can ever authorize it and the daemon stays
        # drained until a manual restart.
        _reopen_provisionally_drained_daemon(intent=intent, manifest=manifest)
        removed = abort_provisional_maintenance_recovery(
            lease=lease,
            decision=decision,
        )
    except Exception as exc:
        if isinstance(exc, MaintenanceFenceError):
            raise
        raise MaintenanceFenceError(
            "provisional-entry maintenance recovery failed: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    finally:
        operation_context.release_admission_lease()
        lease.release()
    should_restart = (
        manifest.daemon_was_running
        and not intent.preexisting_user_disabled
    )
    if should_restart and not _restart_daemon():
        from daecore.daemon.spawn_guard import user_disabled_spawn_refusal

        if user_disabled_spawn_refusal() is None:
            raise MaintenanceFenceError(
                "provisional maintenance entry was cleared, but the prior "
                "daemon service did not restart"
            )
    return removed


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
            )
            return decision
        operation_plan = None
        if decision.kind is RecoveryDecisionKind.APPLY_OPERATION_JOURNAL:
            # Adjudication sealed the plan into the decision; adoption-time
            # validation binds it to the current durable manifest. The disk
            # snapshot is re-derived immediately before apply and before
            # finalize, so re-inspecting here would only repeat a full
            # snapshot digest without adding a guarantee.
            operation_plan = decision.operation_plan
            if (
                operation_plan is None
                or operation_plan.evidence_sha256 != decision.evidence_sha256
                or operation_plan.expected_identity_sha256
                != decision.expected_identity_sha256
            ):
                raise MaintenanceFenceError(
                    "operation-journal recovery decision lost its adjudicated plan"
                )

        handle = adopt_offline_maintenance(
            config,
            operation_context=operation,
            decision=decision,
        )
        handle.restart_on_reopen = restart_daemon
        with handle:
            if operation_plan is None:
                if (
                    decision.expected_identity_sha256 is None
                    or decision.operation_verification_sha256 is None
                ):
                    raise MaintenanceFenceError(
                        "maintenance recovery decision omitted verification identity"
                    )
                handle.resume_recovery(
                    expected_identity_sha256=decision.expected_identity_sha256,
                    operation_verification_sha256=(
                        decision.operation_verification_sha256
                    ),
                )
            else:
                handle.resume_recovery()
                try:
                    apply_operation_recovery(
                        config,
                        operation_plan,
                        operation_context=operation,
                        recovery_fence=handle,
                    )
                    verification = verify_operation_recovery(
                        config,
                        operation_plan,
                    )
                    handle.begin_verification(
                        expected_identity_sha256=(
                            verification.expected_identity_sha256
                        ),
                        operation_verification_sha256=(
                            verification.operation_verification_sha256
                        ),
                    )
                    finalize_operation_recovery(
                        config,
                        operation_plan,
                        operation_context=operation,
                    )
                except OperationRecoveryError as exc:
                    raise MaintenanceFenceError(str(exc)) from exc
            handle.reopen()
    return decision


__all__ = [
    "abort_provisional_maintenance",
    "adopt_offline_maintenance",
    "clear_intent_only_maintenance",
    "recover_offline_maintenance",
]
