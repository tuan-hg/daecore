"""Journal-authorized recovery for installation maintenance."""

from __future__ import annotations

from typing import Any

from daecore.daemon.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease
from daecore.daemon.maintenance.events import emit_maintenance_event
from daecore.daemon.maintenance.fence import (
    MaintenanceFenceError,
    OfflineMaintenanceFence,
    _daemon_lock_context,
    _quiesce_and_stop_daemon,
)
from daecore.daemon.maintenance.intent import read_maintenance_intent
from daecore.daemon.maintenance.manifest import (
    MaintenancePhase,
    RecoveryDisposition,
    adopt_maintenance_manifest,
    clear_intent_only_recovery,
    read_maintenance_manifest,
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
    operation: str,
    expected_intent_hash: str,
    expected_correlation_id: str,
    operation_journal_kind: str,
    operation_journal_id: str,
    disposition: RecoveryDisposition,
    resume_phase: MaintenancePhase,
    evidence_sha256: str,
    timeout_sec: float = 30.0,
) -> OfflineMaintenanceFence:
    """Adopt a dead owner's fence after exact operation-journal adjudication."""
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
        _quiesce_and_stop_daemon(intent, timeout_sec=timeout_sec)
        daemon_lock = _daemon_lock_context()
        daemon_lock.__enter__()
        adopted = adopt_maintenance_manifest(
            lease=lease,
            expected_intent_hash=expected_intent_hash,
            expected_correlation_id=expected_correlation_id,
            operation_journal_kind=operation_journal_kind,
            operation_journal_id=operation_journal_id,
            disposition=disposition,
            resume_phase=resume_phase,
            evidence_sha256=evidence_sha256,
        )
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
                reason=(
                    f"{type(exc).__name__}: recovery evidence did not authorize adoption"
                ),
            )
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
    operation: str,
    expected_intent_hash: str,
    expected_correlation_id: str,
) -> bool:
    """Clear the exact pre-manifest barrier under a newly acquired lease."""
    lease = _recovery_lease(operation)
    try:
        return clear_intent_only_recovery(
            lease=lease,
            expected_intent_hash=expected_intent_hash,
            expected_correlation_id=expected_correlation_id,
        )
    except Exception as exc:
        if isinstance(exc, MaintenanceFenceError):
            raise
        raise MaintenanceFenceError(
            f"intent-only maintenance recovery failed: {type(exc).__name__}: {exc}"
        ) from exc
    finally:
        lease.release()


__all__ = [
    "adopt_offline_maintenance",
    "clear_intent_only_maintenance",
]
