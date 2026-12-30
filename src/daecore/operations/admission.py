"""Pure admission decision and runtime-context minting."""
from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from daecore.operations import barriers
from daecore.operations.barriers import InstallationBarriers
from daecore.operations.context import (
    OperationContext,
    _mint_operation_context,
    current_operation_context,
)
from daecore.operations.contract import Effect, Initiator, OperationDescriptor, Posture
from daecore.operations.errors import OperationRefusal, OperationRefusedError
from daecore.operations.lease import OperationAdmissionLease, acquire_operation_admission_lease
from daecore.operations.registry import UPDATE_OPERATION_TYPE, descriptor_for, registry_generation


@dataclass(frozen=True)
class _Request:
    """One admission request as it passes through the checks: the operation asked for, who asks, how long it may
    wait for the admission lease, and whether the refusals it should expect are written to the event log."""

    operation_type: str
    initiator: Initiator
    timeout_sec: float | None = None
    on_wait: Callable[[], None] | None = None
    trace_expected_refusals: bool = True

    def refusal(
        self,
        code: str,
        *,
        reason: str,
        blocked_by: str | None = None,
        posture: Posture = Posture.LIVE,
        retryable: bool = False,
        retry_after_class: str | None = None,
        recovery_action: str | None = None,
        correlation_id: str | None = None,
        trace: bool = True,
    ) -> OperationRefusedError:
        """This request's refusal, written to the event log unless TRACE is false."""
        refusal = OperationRefusal(
            code=code,
            requested_operation=self.operation_type,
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

            emit_operation_refusal(refusal, initiator=self.initiator)
        return OperationRefusedError(refusal)


def _refuse_a_set_aside_home(request: _Request) -> None:
    """Refuse every operation in a folder a move left behind, or one that never became a home.

    Nothing may be written there, this refusal included, so it never reaches that folder's event
    log. It answers before the barriers, because reading them can start a recovery that writes.
    """
    from daecore.home_pointer import set_aside_home

    marked = set_aside_home()
    if marked is not None:
        raise request.refusal(
            'operation.home_set_aside',
            reason=marked.problem,
            blocked_by=str(marked.home),
            posture=Posture.OFFLINE,
            recovery_action=marked.remedy,
            trace=False,
        )


def _observes_only(descriptor: OperationDescriptor) -> bool:
    return all(claim.effect is Effect.OBSERVE for claim in descriptor.authorities)


def _require_barriers(request: _Request) -> InstallationBarriers:
    """This process's barrier reader. An operation that must respect the installation barriers is refused
    in a process that installed none, so a process that skipped the installation runs no unguarded work."""
    reader = barriers.installed()
    if reader is None:
        raise request.refusal(
            "operation.barriers_unavailable",
            reason="this process did not install the maintenance and uninstall checks that admission reads",
            recovery_action="install the daemon side's operation hooks when this process starts",
        )
    return reader


def _maintenance_refusal(
    reader: InstallationBarriers,
    request: _Request,
    *,
    trace: bool,
    recovery_failure: str | None = None,
) -> OperationRefusedError | None:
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
        return request.refusal(
            "operation.control_unsafe",
            reason=problem,
            blocked_by=decision.cause.path,
            posture=Posture.OFFLINE,
            recovery_action=f"{remedy}, then run the command again",
            trace=trace,
        )
    return request.refusal(
        "operation.maintenance_active",
        reason=decision.reason or "installation maintenance is active",
        blocked_by=decision.operation or "maintenance recovery",
        posture=Posture.OFFLINE,
        retryable=decision.retryable,
        retry_after_class="after-maintenance" if decision.retryable else None,
        recovery_action=_maintenance_next_step(reader, decision, recovery_failure),
        correlation_id=decision.correlation_id,
        trace=trace,
    )


def _maintenance_next_step(reader: InstallationBarriers, decision, recovery_failure: str | None) -> str:
    """What a caller turned away by maintenance should do: the owner's own advice when it published one."""
    status_action = reader.maintenance_status().action
    if status_action is not None:
        action = status_action
    elif decision.retryable:
        action = "retry after the active maintenance owner finishes"
    else:
        action = "preserve the maintenance artifacts and use the owning command with its original input"
    if recovery_failure:
        # Why the automatic recovery this admission just tried stopped, not only who owns it.
        action = f"{action.rstrip('.')}. Automatic recovery stopped: {recovery_failure.rstrip('.')}."
    return action


_UNINSTALL_OPERATION_TYPES = frozenset({
    "daecore.cli.uninstall.preview",
    "daecore.cli.uninstall.system",
})


def _uninstall_transaction_refusal(
    reader: InstallationBarriers,
    request: _Request,
    *,
    trace: bool,
) -> OperationRefusedError | None:
    # Ordinary work must not run in a half-removed home. Only the uninstall command
    # can finish the removal. Without a record this costs one failed file lookup.
    if request.operation_type in _UNINSTALL_OPERATION_TYPES:
        return None
    reason = reader.interrupted_uninstall()
    if reason is None:
        return None
    return request.refusal(
        "operation.uninstall_pending",
        reason=reason,
        blocked_by="uninstall",
        posture=Posture.OFFLINE,
        recovery_action=(
            "run `daecore uninstall --dry-run` to see what is left to remove, "
            "then `daecore uninstall` to finish; neither deletes your memory"
        ),
        trace=trace,
    )


def _current_barrier_refusal(
    reader: InstallationBarriers,
    request: _Request,
    *,
    trace: bool,
    recovery_failure: str | None = None,
) -> OperationRefusedError | None:
    """What the installation barriers say to this request now: maintenance first, then an interrupted uninstall."""
    refusal = _maintenance_refusal(reader, request, trace=trace, recovery_failure=recovery_failure)
    if refusal is None:
        refusal = _uninstall_transaction_refusal(reader, request, trace=trace)
    return refusal


def _raise_if_refused(refusal: OperationRefusedError | None) -> None:
    if refusal is not None:
        raise refusal


def _acquire_registered_lease(
    reader: InstallationBarriers,
    request: _Request,
    descriptor: OperationDescriptor,
) -> OperationAdmissionLease:
    """Take the request's admission lease: exclusive for a restricted read, shared for live work."""
    exclusive = descriptor.minimum_posture is Posture.RESTRICTED_READ
    # Foreground CLI work waits for a diagnostic writer pause. Request owners
    # pass their remaining deadline; cadence workers defer to their next turn.
    lease_timeout = request.timeout_sec if exclusive else (request.timeout_sec or 0.0)

    lease = acquire_operation_admission_lease(
        exclusive=exclusive,
        timeout_sec=lease_timeout,
        on_wait=request.on_wait,
        observation=exclusive,
        wait_for_writes=request.initiator is Initiator.CLI and request.timeout_sec is None and not exclusive,
        read_only=descriptor.daemon_memory_only or _observes_only(descriptor),
        on_poll=lambda: _raise_if_refused(_current_barrier_refusal(reader, request, trace=False)),
    )
    if lease is None:
        raise _busy_refusal(reader, request, exclusive=exclusive)
    return lease


def _busy_refusal(reader: InstallationBarriers, request: _Request, *, exclusive: bool) -> OperationRefusedError:
    """The refusal of a request whose wait for the lease ended with another holder still in place."""
    # Without published maintenance, the holder of the write pause is
    # usually Doctor, the one restricted-read operation; nothing records
    # which task holds it, so the refusal does not claim one.
    maintenance = not exclusive and _current_barrier_refusal(reader, request, trace=False) is not None
    return request.refusal(
        "operation.admission_busy",
        reason=(
            "another Daecore task remained active until the wait ended" if exclusive
            else "installation maintenance is still active" if maintenance
            else "another Daecore task, usually a Doctor check, pauses changes until it finishes"
        ),
        blocked_by="installation maintenance" if maintenance else "another active Daecore task",
        posture=Posture.OFFLINE if maintenance else Posture.RESTRICTED_READ,
        retryable=True,
        retry_after_class="after-maintenance" if maintenance else "after-active-operation",
        trace=request.trace_expected_refusals,
    )


def _bind_lease(context: OperationContext, lease: OperationAdmissionLease) -> None:
    """Bind LEASE to CONTEXT, releasing the lease when the context refuses it."""
    try:
        context.bind_admission_lease(lease)
    except BaseException:
        lease.release()
        raise


def _registered_descriptor(request: _Request) -> OperationDescriptor:
    """The descriptor of the requested operation, refusing one this runtime does not know or this initiator may
    not start."""
    descriptor = descriptor_for(request.operation_type)
    if descriptor is None:
        raise request.refusal(
            "operation.unknown",
            reason="operation is not registered in this runtime",
            recovery_action="update the operation registry before invoking this entry point",
        )
    if request.initiator not in descriptor.initiators:
        raise request.refusal(
            "operation.initiator_refused",
            reason=f"{request.initiator.value} is not an allowed initiator for {request.operation_type}",
        )
    return descriptor


def _recovers_first(request: _Request, descriptor: OperationDescriptor) -> bool:
    """Whether admission first lets automatic recovery finish interrupted maintenance: for work that changes data,
    except recovery itself and the restricted read that diagnoses the installation without repairing it."""
    return (request.initiator is not Initiator.RECOVERY and not _observes_only(descriptor)
            and descriptor.minimum_posture is not Posture.RESTRICTED_READ)


def _refuse_at_the_barriers(reader: InstallationBarriers, request: _Request, descriptor: OperationDescriptor) -> None:
    """Refuse while maintenance or an interrupted uninstall stands in the way."""
    recovery_failure = None
    if _recovers_first(request, descriptor):
        recovery_failure = reader.recover_maintenance(
            wait_for_update_recovery=request.operation_type == UPDATE_OPERATION_TYPE,
        )
    _raise_if_refused(_current_barrier_refusal(
        reader, request, trace=request.trace_expected_refusals, recovery_failure=recovery_failure,
    ))


def _mint_context(
    descriptor: OperationDescriptor,
    initiator: Initiator,
    correlation_id: str | None,
) -> OperationContext:
    """A context for the admitted operation, under the caller's correlation id or a new one."""
    correlation = str(correlation_id or uuid.uuid4()).strip()
    if not correlation:
        raise ValueError("operation correlation id must be non-empty")
    deadline = None if descriptor.deadline_sec is None else time.monotonic() + descriptor.deadline_sec
    return _mint_operation_context(
        descriptor=descriptor,
        initiator=initiator,
        correlation_id=correlation,
        registry_generation=registry_generation(),
        effective_posture=descriptor.minimum_posture,
        deadline_monotonic=deadline,
    )


def _borrows_parent_lease(
    initiator: Initiator,
    descriptor: OperationDescriptor,
    parent: OperationContext | None,
) -> bool:
    """Whether internal live work runs under the current live operation's lease. A diagnostic queued for exclusive
    admission must let existing live work finish its internal steps."""
    return (initiator is Initiator.INTERNAL and descriptor.minimum_posture is Posture.LIVE
            and parent is not None and parent.active and parent.has_admission_lease
            and parent.descriptor.minimum_posture is Posture.LIVE
            and not parent.descriptor.safe_during_maintenance and not parent.read_only)


def _hold_admission_lease(
    context: OperationContext,
    reader: InstallationBarriers,
    request: _Request,
    descriptor: OperationDescriptor,
) -> None:
    """Bind CONTEXT to the current operation's lease or to a lease of its own; a failure closes CONTEXT."""
    parent = current_operation_context()
    try:
        if _borrows_parent_lease(request.initiator, descriptor, parent):
            context.borrow_admission_lease(parent)
        else:
            _bind_lease(context, _acquire_registered_lease(reader, request, descriptor))
    except BaseException:
        context.close()
        raise


def _admit_operation_once(request: _Request, correlation_id: str | None) -> OperationContext:
    """Validate policy, acquire live exclusion, and mint one local context.

    Restricted-read operations bind the exclusive admission lease directly:
    they need a coherent observation window but do not publish maintenance
    intent, stop the daemon, or enter an offline mutation phase.

    Offline operations intentionally return before taking the exclusive
    admission lease. Their maintenance coordinator first publishes durable
    intent and drains existing shared holders, then binds the exclusive lease
    before frozen identity capture or authoritative mutation.
    """
    descriptor = _registered_descriptor(request)
    if request.timeout_sec is not None and request.timeout_sec < 0:
        raise ValueError("operation admission timeout must be non-negative")
    # An operation safe during maintenance never reads the barriers; any other needs this process's reader.
    reader = None
    if not descriptor.safe_during_maintenance:
        reader = _require_barriers(request)
        _refuse_at_the_barriers(reader, request, descriptor)
    context = _mint_context(descriptor, request.initiator, correlation_id)
    if descriptor.safe_during_maintenance or descriptor.minimum_posture is Posture.OFFLINE:
        return context
    _hold_admission_lease(context, reader, request, descriptor)
    # The maintenance coordinator publishes intent before waiting for shared
    # holders. Rechecking under the shared lease closes check-to-lock races:
    # either this operation is counted as an existing holder or it withdraws.
    # The uninstall journal commits only AFTER the coordinator binds the
    # exclusive admission lease, so holding the shared lease here already
    # proves no committed destructive window is open — rechecking the
    # maintenance artifacts alone is sufficient.
    refusal = _maintenance_refusal(reader, request, trace=request.trace_expected_refusals)
    if refusal is not None:
        context.close()
        raise refusal
    return context


def _owner_still_working(refusal: OperationRefusal, status) -> bool:
    """Whether a restricted read waits out this refusal: maintenance turned it away, and that maintenance has a
    live owner whose record is sound and asks for no recovery."""
    return (refusal.code == 'operation.maintenance_active' and status.active
            and status.integrity == 'ok' and not status.recovery_required)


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
    wait_for_owner = timeout_sec is None and _is_restricted_read(operation_type)
    request = _Request(operation_type, initiator, timeout_sec, on_wait,
                       trace_expected_refusals=trace_expected_refusals and not wait_for_owner)
    _refuse_a_set_aside_home(request)
    if wait_for_owner:
        return _admit_after_the_owner(request, correlation_id, trace=trace_expected_refusals)
    return _admit_operation_once(request, correlation_id)


def _ends_the_wait(refusal: OperationRefusal, request: _Request, *, trace: bool) -> bool:
    """Whether waiting cannot change this refusal, which is then traced once."""
    reader = barriers.installed()
    if reader is None:
        return True  # Without the reader there is no maintenance owner to wait for.
    if _owner_still_working(refusal, reader.maintenance_status()):
        return False
    if trace:
        from daecore.operations.trace import emit_operation_refusal

        emit_operation_refusal(refusal, initiator=request.initiator)
    return True


def _is_restricted_read(operation_type: str) -> bool:
    descriptor = descriptor_for(operation_type)
    return descriptor is not None and descriptor.minimum_posture is Posture.RESTRICTED_READ


def _admit_after_the_owner(request: _Request, correlation_id: str | None, *, trace: bool) -> OperationContext:
    """Try again for as long as a live maintenance owner is the only thing in the way."""
    while True:
        try:
            return _admit_operation_once(request, correlation_id)
        except OperationRefusedError as exc:
            if _ends_the_wait(exc.refusal, request, trace=trace):
                raise
        if request.on_wait is not None:
            request.on_wait()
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
    request = _Request(descriptor.operation_type, context.initiator, timeout_sec,
                       trace_expected_refusals=trace_expected_refusals)
    reader = _require_barriers(request)
    _raise_if_refused(_current_barrier_refusal(reader, request, trace=trace_expected_refusals))
    _bind_lease(context, _acquire_registered_lease(reader, request, descriptor))
    refusal = _maintenance_refusal(reader, request, trace=trace_expected_refusals)
    if refusal is not None:
        context.suspend_admission_lease()
        raise refusal


def _offline_recovery_descriptor(request: _Request) -> OperationDescriptor:
    descriptor = descriptor_for(request.operation_type)
    if (descriptor is not None and Initiator.RECOVERY in descriptor.initiators
            and descriptor.minimum_posture is Posture.OFFLINE):
        return descriptor
    raise request.refusal(
        "operation.recovery_unregistered",
        reason="operation has no registered offline recovery contract",
    )


def _manifest_follows(manifest, intent, lineage: tuple[str, str]) -> bool:
    """Whether the manifest froze exactly this intent of this operation."""
    return ((manifest.operation_type, manifest.intent_correlation_id) == lineage
            and manifest.intent_hash == intent.intent_hash)


def admit_recovery_operation(
    operation_type: str,
    *,
    expected_correlation_id: str,
    allow_intent_only: bool = False,
) -> OperationContext:
    """Mint recovery authority only for exact durable maintenance lineage."""
    request = _Request(operation_type, Initiator.RECOVERY)
    descriptor = _offline_recovery_descriptor(request)
    intent, manifest = _require_barriers(request).recovery_records()
    if intent is None:
        raise request.refusal(
            "operation.recovery_lineage_mismatch",
            reason="maintenance recovery intent is missing",
        )
    lineage = (operation_type, expected_correlation_id)
    # Work that only published its intent has no manifest yet, and any other has one.
    sound = (_manifest_follows(manifest, intent, lineage) if manifest is not None and not allow_intent_only
             else manifest is None and allow_intent_only)
    if not sound or (intent.operation, intent.correlation_id) != lineage:
        raise request.refusal(
            "operation.recovery_lineage_mismatch",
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
