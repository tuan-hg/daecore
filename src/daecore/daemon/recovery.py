"""Journal-authorized recovery for installation maintenance."""

from __future__ import annotations

import heapq
import os
import stat
import time
from pathlib import Path
from typing import Any

from daecore import exception_text
from daecore.daemon import fence
from daecore.daemon.fence import (
    MaintenanceFenceError,
    OfflineMaintenanceFence,
    _daemon_lock_context,
    _request_daemon_reopen,
)
from daecore.daemon.maintenance.adjudication import adjudicate_maintenance_recovery
from daecore.daemon.maintenance.completion import MAINTENANCE_RELEASE_KIND, release_completed_work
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
)
from daecore.daemon.maintenance.records import MaintenancePhase
from daecore.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease
from daecore.operation_files import WorkArea, WorkError, WorkResult
from daecore.operations.context import OperationContext, current_operation_context
from daecore.operations.contract import Initiator, Posture
from daecore.operations.lease import acquire_operation_admission_lease
from daecore.operations.recovery import (
    apply_operation_recovery,
    finalize_operation_recovery,
    verify_operation_recovery,
)
from daecore.operations.recovery_contracts import OperationRecoveryError


def collect_completed_operation_work(home: Path) -> tuple[WorkResult, ...]:
    """Retry completed owners independently, with a bounded rotating census."""
    from daecore._atomic_file import publish_bytes
    from daecore._exclusive_lock import LockHeldError
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    owner = WorkArea(home)
    try:
        root_info = owner.root.lstat()
        if not stat.S_ISDIR(root_info.st_mode) or getattr(root_info, 'st_file_attributes', 0) & 0x400:
            raise WorkError('maintenance work root is linked or not a directory')
    except FileNotFoundError:
        return ()
    except (OSError, WorkError) as exc:
        return (WorkResult(owner.root, 'failed', str(exc)),)
    cursor_path = owner.root / '.maintenance-release-cursor'
    after = ''
    results = []
    try:
        info = cursor_path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or getattr(info, 'st_file_attributes', 0) & 0x400 or info.st_size > 8192):
            raise WorkError('maintenance cleanup cursor was replaced')
        after = cursor_path.read_text(encoding='utf-8')
    except FileNotFoundError:
        pass
    except (OSError, UnicodeError, WorkError) as exc:
        results.append(WorkResult(cursor_path, 'deferred', f'maintenance cleanup cursor unavailable: {exc}'))
    areas = [owner]
    try:
        areas.extend(owner.publication_areas())
    except (OSError, WorkError) as exc:
        results.append(WorkResult(owner.root, 'failed', f'external maintenance work could not be inspected: {exc}'))
    deadline = time.monotonic() + 2.0

    def candidates():
        for area in areas:
            try:
                info = area.root.lstat()
                if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                    raise WorkError('maintenance work root is linked or not a directory')
                with os.scandir(area.root) as children:
                    for child in children:
                        if time.monotonic() >= deadline:
                            results.append(WorkResult(area.root, 'deferred', 'maintenance cleanup census budget exhausted'))
                            return
                        suffix = child.name.removeprefix(MAINTENANCE_RELEASE_KIND + '-')
                        if (child.name.startswith(MAINTENANCE_RELEASE_KIND + '-') and len(suffix) == 32
                                and all(char in '0123456789abcdef' for char in suffix)):
                            yield area, area.root / child.name
            except FileNotFoundError:
                continue
            except (OSError, WorkError) as exc:
                results.append(WorkResult(area.root, 'failed', str(exc)))

    page = heapq.nsmallest(129, candidates(), key=lambda item: (str(item[1]) <= after, str(item[1])))
    deadline = time.monotonic() + 2.0
    visited = None
    for area, path in page[:128]:
        if time.monotonic() >= deadline:
            results.append(WorkResult(path, 'deferred', 'maintenance cleanup budget exhausted'))
            break
        visited = path
        try:
            if area.retention(path) == 'ready':
                results.append(area.collect_released(path, seconds=max(0, deadline - time.monotonic())))
                continue
            with area.open(path, timeout=0) as group:
                results.extend(release_completed_work(owner.home, group))
            if group.cleanup is not None:
                results.append(group.cleanup)
        except FileNotFoundError:
            results.append(WorkResult(path, 'absent', 'completed work was already removed'))
        except LockHeldError:
            results.append(WorkResult(path, 'deferred', 'the completed operation still has a live owner'))
        except Exception as exc:  # noqa: BLE001 - one failed path is reported and the rest continue
            results.append(WorkResult(path, 'failed', str(exc)))
    if len(page) > 128:
        results.append(WorkResult(owner.root, 'deferred', 'more completed operations await cleanup'))
    if visited is not None:
        try:
            publish_bytes(cursor_path, str(visited).encode('utf-8'), owner_home=owner.home)
        except OSError as exc:
            results.append(WorkResult(cursor_path, 'deferred', f'maintenance cleanup cursor pending: {exc}'))
    return tuple(results)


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
        fence.quiesce_and_stop_daemon(intent, timeout_sec=timeout_sec)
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
        handle = OfflineMaintenanceFence(
            config=config,
            lease=lease,
            intent=intent,
            manifest=adopted,
            operation_context=operation_context,
            daemon_was_running=adopted.daemon_was_running,
            _daemon_lock=daemon_lock,
        )
        handle.prepare_completion(timeout_sec=max(0.0, timeout_sec - (time.monotonic() - started_at)))
        return handle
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
                reason=exception_text.reason(exc),
            )
        operation_context.release_admission_lease()
        if daemon_lock is not None:
            daemon_lock.__exit__(None, None, None)
        lease.release()
        if isinstance(exc, MaintenanceFenceError):
            raise
        raise MaintenanceFenceError(
            f"offline maintenance recovery failed: {exception_text.reason(exc)}"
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
            f"intent-only maintenance recovery failed: {exception_text.reason(exc)}"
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
    from daecore.daemon import process_control as control

    _url, host, port, explicit_url = control.resolve_endpoint()
    if not control.daemon_trusted(
        host,
        port,
        explicit_url=explicit_url,
    ):
        return
    if not _request_daemon_reopen(host, port, intent):
        raise MaintenanceFenceError(
            "a Daecore process from the interrupted maintenance entry is still serving "
            "but did not confirm provisional-drain reopen; restart Daecore "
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
            f"{exception_text.reason(exc)}"
        ) from exc
    finally:
        operation_context.release_admission_lease()
        lease.release()
    should_restart = (
        manifest.daemon_was_running
        and not intent.preexisting_user_disabled
    )
    if should_restart and not fence.restart_daemon():
        from daecore.daemon.spawn_guard import user_disabled_spawn_refusal

        if user_disabled_spawn_refusal() is None:
            raise MaintenanceFenceError(
                "provisional maintenance entry was cleared, but the prior "
                "Daecore service did not restart"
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
    "collect_completed_operation_work",
    "abort_provisional_maintenance",
    "adopt_offline_maintenance",
    "clear_intent_only_maintenance",
    "recover_offline_maintenance",
]
