"""Pure admission decision and runtime-context minting."""
from __future__ import annotations

import time
import uuid
from collections.abc import Callable

from daecore.operations import barriers
from daecore.operations.barriers import InstallationBarriers
from daecore.operations.context import (
    OperationContext,
    _mint_operation_context,
    current_operation_context,
)
from daecore.operations.contract import Effect, Initiator, Posture
from daecore.operations.errors import OperationRefusal, OperationRefusedError
from daecore.operations.lease import acquire_operation_admission_lease
from daecore.operations.registry import UPDATE_OPERATION_TYPE, descriptor_for, registry_generation


def _refuse(
    code: str,
    requested_operation: str,
    *,
    initiator: Initiator,
    reason: str,
    blocked_by: str | None = None,
    posture: Posture = Posture.LIVE,
    retryable: bool = False,
    retry_after_class: str | None = None,
    recovery_action: str | None = None,
    correlation_id: str | None = None,
    trace: bool = True,
) -> OperationRefusedError:
    refusal = OperationRefusal(
        code=code,
        requested_operation=requested_operation,
        blocked_by=blocked_by,
        posture=posture.value,
        retryable=retryable,
        retry_after_class=retry_after_class,
        recovery_action=recovery_action,
        correlation_id=correlation_id,
        reason=reason,
    )
    if trace:
        from daecore.operations.trace import emit_operation_refusal

        emit_operation_refusal(refusal, initiator=initiator)
    return OperationRefusedError(refusal)


def _require_barriers(operation_type: str, *, initiator: Initiator) -> InstallationBarriers:
    """This process's barrier reader. An operation that must respect the installation barriers is refused
    in a process that installed none, so a process that skipped the installation runs no unguarded work."""
    reader = barriers.installed()
    if reader is None:
        raise _refuse(
            "operation.barriers_unavailable",
            operation_type,
            initiator=initiator,
            reason="this process did not install the maintenance and uninstall checks that admission reads",
            recovery_action="install the daemon side's operation hooks when this process starts",
        )
    return reader


def _maintenance_refusal(
    reader: InstallationBarriers,
    operation_type: str,
    *,
    initiator: Initiator,
    trace: bool = True,
    recovery_failure: str | None = None,
):
    # Durable fence artifacts are the only admission barrier: they are the
    # authority every surface already agrees on, and reading them costs no
    # lock. Consulting the lifecycle lease here instead would refuse an
    # operation's OWN child processes (`update` holds the lease across the
    # `setup`/`reconcile` children it spawns) and would put an
    # exclusive lock probe on every admission, where it can lose the
    # single-shot acquire that `update` and `uninstall` depend on.
    decision = reader.fence()
    if decision is None:
        return None
    if decision.cause is not None:
        # A control folder other accounts can change is not maintenance:
        # name the folder and the change that clears it.
        from daecore.private_files import custody_refusal

        problem, remedy = custody_refusal(decision.cause)
        return _refuse(
            "operation.control_unsafe",
            operation_type,
            initiator=initiator,
            reason=problem,
            blocked_by=decision.cause.path,
            posture=Posture.OFFLINE,
            recovery_action=f"{remedy}, then run the command again",
            trace=trace,
        )
    status_action = reader.maintenance_status().action
    if status_action is not None:
        recovery_action = status_action
    elif decision.retryable:
        recovery_action = "retry after the active maintenance owner finishes"
    else:
        recovery_action = (
            "preserve the maintenance artifacts and use the owning command "
            "with its original input"
        )
    if recovery_failure:
        # Why the automatic recovery this admission just tried stopped, not only who owns it.
        recovery_action = (
            f"{recovery_action.rstrip('.')}. Automatic recovery stopped: {recovery_failure.rstrip('.')}."
        )
    return _refuse(
        "operation.maintenance_active",
        operation_type,
        initiator=initiator,
        reason=decision.reason or "installation maintenance is active",
        blocked_by=decision.operation or "maintenance recovery",
        posture=Posture.OFFLINE,
        retryable=decision.retryable,
        retry_after_class="after-maintenance" if decision.retryable else None,
        recovery_action=recovery_action,
        correlation_id=decision.correlation_id,
        trace=trace,
    )


_UNINSTALL_OPERATION_TYPES = frozenset({
    "daecore.cli.uninstall.preview",
    "daecore.cli.uninstall.system",
})


def _uninstall_transaction_refusal(
    reader: InstallationBarriers,
    operation_type: str,
    *,
    initiator: Initiator,
    trace: bool = True,
):
    # A committed-but-incomplete uninstall means the installation is mid-
    # destruction (or was, when the coordinator died). Ordinary operations
    # must not run against a half-removed home; only the uninstall command
    # itself stays admissible so it can converge its own journal. The journal
    # file does not exist outside that window, so the common-path cost is one
    # stat miss.
    if operation_type in _UNINSTALL_OPERATION_TYPES:
        return None
    reason = reader.interrupted_uninstall()
    if reason is None:
        return None
    return _refuse(
        "operation.uninstall_pending",
        operation_type,
        initiator=initiator,
        reason=reason or "an interrupted uninstall requires convergence",
        blocked_by="uninstall",
        posture=Posture.OFFLINE,
        retryable=True,
        retry_after_class="after-maintenance",
        recovery_action=(
            "run `daecore uninstall --dry-run` to inspect the interrupted "
            "transaction, then `daecore uninstall` to converge it"
        ),
        trace=trace,
    )


def _current_barrier_refusal(
    reader: InstallationBarriers,
    operation_type: str,
    *,
    initiator: Initiator,
    trace: bool,
    recovery_failure: str | None = None,
):
    refusal = _maintenance_refusal(
        reader,
        operation_type,
        initiator=initiator,
        trace=trace,
        recovery_failure=recovery_failure,
    )
    if refusal is None:
        refusal = _uninstall_transaction_refusal(
            reader,
            operation_type,
            initiator=initiator,
            trace=trace,
        )
    return refusal


def _acquire_registered_lease(
    *,
    reader: InstallationBarriers,
    operation_type: str,
    initiator: Initiator,
    posture: Posture,
    timeout_sec: float | None,
    on_wait: Callable[[], None] | None,
    trace_expected_refusals: bool,
):
    exclusive = posture is Posture.RESTRICTED_READ
    # Foreground CLI work waits for a diagnostic writer pause. Request owners
    # pass their remaining deadline; cadence workers defer to their next turn.
    lease_timeout = timeout_sec if exclusive else (timeout_sec or 0.0)
    descriptor = descriptor_for(operation_type)

    def check_barrier():
        refusal = _current_barrier_refusal(reader, operation_type, initiator=initiator, trace=False)
        if refusal is not None:
            raise refusal

    lease = acquire_operation_admission_lease(
        exclusive=exclusive,
        timeout_sec=lease_timeout,
        on_wait=on_wait,
        observation=exclusive,
        wait_for_writes=initiator is Initiator.CLI and timeout_sec is None and not exclusive,
        read_only=descriptor.daemon_memory_only or all(claim.effect is Effect.OBSERVE for claim in descriptor.authorities),
        on_poll=check_barrier,
    )
    if lease is None:
        # Without published maintenance, the holder of the write pause is
        # usually Doctor, the one restricted-read operation; nothing records
        # which task holds it, so the refusal does not claim one.
        maintenance = not exclusive and _current_barrier_refusal(
            reader, operation_type, initiator=initiator, trace=False,
        ) is not None
        raise _refuse(
            "operation.admission_busy",
            operation_type,
            initiator=initiator,
            reason=(
                "another Daecore task remained active until the wait ended" if exclusive
                else "installation maintenance is still active" if maintenance
                else "another Daecore task, usually a Doctor check, pauses changes until it finishes"
            ),
            blocked_by="installation maintenance" if maintenance else "another active Daecore task",
            posture=Posture.OFFLINE if maintenance else Posture.RESTRICTED_READ,
            retryable=True,
            retry_after_class="after-maintenance" if maintenance else "after-active-operation",
            trace=trace_expected_refusals,
        )
    return lease


def _admit_operation_once(
    operation_type: str,
    *,
    initiator: Initiator,
    correlation_id: str | None = None,
    timeout_sec: float | None = None,
    on_wait: Callable[[], None] | None = None,
    trace_expected_refusals: bool = True,
) -> OperationContext:
    """Validate policy, acquire live exclusion, and mint one local context.

    Restricted-read operations bind the exclusive admission lease directly:
    they need a coherent observation window but do not publish maintenance
    intent, stop the daemon, or enter an offline mutation phase.

    Offline operations intentionally return before taking the exclusive
    admission lease. Their maintenance coordinator first publishes durable
    intent and drains existing shared holders, then binds the exclusive lease
    before frozen identity capture or authoritative mutation.
    """
    descriptor = descriptor_for(operation_type)
    if descriptor is None:
        raise _refuse(
            "operation.unknown",
            operation_type,
            initiator=initiator,
            reason="operation is not registered in this runtime",
            recovery_action="update the operation registry before invoking this entry point",
        )
    if initiator not in descriptor.initiators:
        raise _refuse(
            "operation.initiator_refused",
            operation_type,
            initiator=initiator,
            reason=(
                f"{initiator.value} is not an allowed initiator for "
                f"{operation_type}"
            ),
        )
    if timeout_sec is not None and timeout_sec < 0:
        raise ValueError("operation admission timeout must be non-negative")

    # An operation safe during maintenance never reads the barriers; any other needs this process's reader.
    reader = None if descriptor.safe_during_maintenance else _require_barriers(operation_type, initiator=initiator)
    recovery_failure = None
    if (
        initiator is not Initiator.RECOVERY
        and not descriptor.safe_during_maintenance
        and any(claim.effect is not Effect.OBSERVE for claim in descriptor.authorities)
        and descriptor.minimum_posture is not Posture.RESTRICTED_READ
    ):
        recovery_failure = reader.recover_maintenance(
            wait_for_update_recovery=operation_type == UPDATE_OPERATION_TYPE,
        )

    if not descriptor.safe_during_maintenance:
        refusal = _current_barrier_refusal(
            reader, operation_type, initiator=initiator,
            trace=trace_expected_refusals,
            recovery_failure=recovery_failure,
        )
        if refusal is not None:
            raise refusal

    normalized_correlation = str(correlation_id or uuid.uuid4()).strip()
    if not normalized_correlation:
        raise ValueError("operation correlation id must be non-empty")
    deadline = (
        None
        if descriptor.deadline_sec is None
        else time.monotonic() + descriptor.deadline_sec
    )
    context = _mint_operation_context(
        descriptor=descriptor,
        initiator=initiator,
        correlation_id=normalized_correlation,
        registry_generation=registry_generation(),
        effective_posture=descriptor.minimum_posture,
        deadline_monotonic=deadline,
    )

    if descriptor.safe_during_maintenance or descriptor.minimum_posture is Posture.OFFLINE:
        return context

    parent = current_operation_context()
    try:
        if (initiator is Initiator.INTERNAL and descriptor.minimum_posture is Posture.LIVE
                and parent is not None and parent.active and parent.has_admission_lease
                and parent.descriptor.minimum_posture is Posture.LIVE
                and not parent.descriptor.safe_during_maintenance and not parent.read_only):
            context.borrow_admission_lease(parent)
        else:
            lease = _acquire_registered_lease(
                reader=reader,
                operation_type=operation_type,
                initiator=initiator,
                posture=descriptor.minimum_posture,
                timeout_sec=timeout_sec,
                on_wait=on_wait,
                trace_expected_refusals=trace_expected_refusals,
            )
            try:
                context.bind_admission_lease(lease)
            except BaseException:
                lease.release()
                raise
    except BaseException:
        context.close()
        raise

    # The maintenance coordinator publishes intent before waiting for shared
    # holders. Rechecking under the shared lease closes check-to-lock races:
    # either this operation is counted as an existing holder or it withdraws.
    # The uninstall journal commits only AFTER the coordinator binds the
    # exclusive admission lease, so holding the shared lease here already
    # proves no committed destructive window is open — rechecking the
    # maintenance artifacts alone is sufficient.
    refusal = _maintenance_refusal(
        reader,
        operation_type,
        initiator=initiator,
        trace=trace_expected_refusals,
    )
    if refusal is not None:
        context.close()
        raise refusal
    return context


def admit_operation(
    operation_type: str,
    *,
    initiator: Initiator,
    correlation_id: str | None = None,
    timeout_sec: float | None = None,
    on_wait: Callable[[], None] | None = None,
    trace_expected_refusals: bool = True,
) -> OperationContext:
    """Wait for live work only when a complete diagnostic observation needs it.

    A durable fence alone is not proof of a live owner. Corrupt, orphaned or
    recovery-required state returns a refusal; Doctor never repairs it or
    waits indefinitely for a resource that cannot become available by itself.
    """
    descriptor = descriptor_for(operation_type)
    wait_for_owner = (descriptor is not None
                      and descriptor.minimum_posture is Posture.RESTRICTED_READ
                      and timeout_sec is None)
    while True:
        try:
            return _admit_operation_once(
                operation_type, initiator=initiator, correlation_id=correlation_id,
                timeout_sec=timeout_sec, on_wait=on_wait,
                trace_expected_refusals=trace_expected_refusals and not wait_for_owner,
            )
        except OperationRefusedError as exc:
            if not wait_for_owner:
                raise
            reader = barriers.installed()
            if reader is None:
                # Without the reader there is no maintenance owner to wait for.
                raise
            status = reader.maintenance_status()
            if (exc.refusal.code != 'operation.maintenance_active' or not status.active
                    or status.integrity != 'ok' or status.recovery_required):
                if trace_expected_refusals:
                    from daecore.operations.trace import emit_operation_refusal

                    emit_operation_refusal(exc.refusal, initiator=initiator)
                raise
            if on_wait is not None:
                on_wait()
            time.sleep(0.2)


def resume_operation_admission(
    context: OperationContext,
    *,
    timeout_sec: float | None = None,
    trace_expected_refusals: bool = True,
) -> None:
    """Re-admit a suspended live coordinator through the normal barriers."""
    if not context.admission_suspended:
        raise ValueError("operation context is not awaiting admission resumption")
    descriptor = context.descriptor
    if descriptor.safe_during_maintenance or descriptor.minimum_posture is not Posture.LIVE:
        raise ValueError("only an admitted live operation can resume a delegated lease")
    reader = _require_barriers(descriptor.operation_type, initiator=context.initiator)
    refusal = _current_barrier_refusal(
        reader,
        descriptor.operation_type,
        initiator=context.initiator,
        trace=trace_expected_refusals,
    )
    if refusal is not None:
        raise refusal
    lease = _acquire_registered_lease(
        reader=reader,
        operation_type=descriptor.operation_type,
        initiator=context.initiator,
        posture=descriptor.minimum_posture,
        timeout_sec=timeout_sec,
        on_wait=None,
        trace_expected_refusals=trace_expected_refusals,
    )
    try:
        context.bind_admission_lease(lease)
    except BaseException:
        lease.release()
        raise
    refusal = _maintenance_refusal(
        reader,
        descriptor.operation_type,
        initiator=context.initiator,
        trace=trace_expected_refusals,
    )
    if refusal is not None:
        context.suspend_admission_lease()
        raise refusal


def admit_recovery_operation(
    operation_type: str,
    *,
    expected_correlation_id: str,
    allow_intent_only: bool = False,
) -> OperationContext:
    """Mint recovery authority only for exact durable maintenance lineage."""
    descriptor = descriptor_for(operation_type)
    if (
        descriptor is None
        or Initiator.RECOVERY not in descriptor.initiators
        or descriptor.minimum_posture is not Posture.OFFLINE
    ):
        raise _refuse(
            "operation.recovery_unregistered",
            operation_type,
            initiator=Initiator.RECOVERY,
            reason="operation has no registered offline recovery contract",
        )
    intent, manifest = _require_barriers(operation_type, initiator=Initiator.RECOVERY).recovery_records()
    if intent is None:
        raise _refuse(
            "operation.recovery_lineage_mismatch",
            operation_type,
            initiator=Initiator.RECOVERY,
            reason="maintenance recovery intent is missing",
        )
    exact_intent = (
        intent.operation == operation_type
        and intent.correlation_id == expected_correlation_id
    )
    exact_manifest = (
        manifest is not None
        and manifest.operation_type == operation_type
        and manifest.intent_correlation_id == expected_correlation_id
        and manifest.intent_hash == intent.intent_hash
    )
    if not exact_intent or (manifest is None) != allow_intent_only or (
        manifest is not None and not exact_manifest
    ):
        raise _refuse(
            "operation.recovery_lineage_mismatch",
            operation_type,
            initiator=Initiator.RECOVERY,
            reason="requested recovery does not match the durable maintenance lineage",
            blocked_by=intent.operation,
            posture=Posture.OFFLINE,
            correlation_id=intent.correlation_id,
        )
    return _mint_operation_context(
        descriptor=descriptor,
        initiator=Initiator.RECOVERY,
        correlation_id=str(uuid.uuid4()),
        registry_generation=registry_generation(),
        effective_posture=Posture.OFFLINE,
        deadline_monotonic=None,
    )


__all__ = [
    "admit_operation",
    "admit_recovery_operation",
    "resume_operation_admission",
]
