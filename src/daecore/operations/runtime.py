"""Execution wrapper for admitted operations."""
from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from daecore import exception_text
from daecore.operations.admission import (
    admit_operation,
    admit_recovery_operation,
    resume_operation_admission,
)
from daecore.operations.context import (
    OperationContext,
    activate_operation_context,
    current_operation_context,
)
from daecore.operations.contract import Authority, Effect, Initiator, Posture
from daecore.operations.errors import OperationAuthorityError
from daecore.operations.trace import command_reports, emit_operation_event


@dataclass(frozen=True)
class ActiveOperation:
    operation_type: str
    correlation_id: str
    initiator: str
    posture: str
    started_monotonic: float


_active_lock = threading.Lock()
_active_operations: dict[str, ActiveOperation] = {}


def active_operations_snapshot() -> tuple[ActiveOperation, ...]:
    with _active_lock:
        return tuple(sorted(
            _active_operations.values(),
            key=lambda item: (item.started_monotonic, item.correlation_id),
        ))


@contextmanager
def _activate_scope(
    context: OperationContext,
    *,
    trace_routine_lifecycle: bool = True,
    trace_failures: bool = True,
    trace_completion: Callable[[float], bool] | None = None,
    arrived: float | None = None,
) -> Iterator[OperationContext]:
    from daecore import read_posture

    # A reported duration runs from the request's arrival when the caller knows
    # it, so time spent waiting for a worker or for admission counts too.
    started = context.started_monotonic if arrived is None else min(arrived, context.started_monotonic)
    if context.read_only:
        # Readers under Doctor stay effect-free. Decide now: closing the
        # context releases the lease that marks it read-only.
        trace_routine_lifecycle = trace_failures = False
        trace_completion = None
    active = ActiveOperation(
        operation_type=context.descriptor.operation_type,
        correlation_id=context.correlation_id,
        initiator=context.initiator.value,
        posture=context.effective_posture.value,
        started_monotonic=context.started_monotonic,
    )
    with _active_lock:
        if context.correlation_id in _active_operations:
            context.close()
            raise RuntimeError("operation correlation id is already active")
        _active_operations[context.correlation_id] = active
    try:
        try:
            with (activate_operation_context(context), read_posture.observation_read(context.read_only),
                  command_reports(context)):
                if trace_routine_lifecycle:
                    emit_operation_event("operation.started", context)
                yield context
        finally:
            # Cleanup can change the command's result. Never publish success
            # before the admitted lifetime, including lease release, finishes.
            context.close()
    except BaseException as exc:
        duration_ms = round((time.monotonic() - started) * 1000, 1)
        successful_exit = isinstance(exc, SystemExit) and (exc.code is None or exc.code == 0)
        if trace_routine_lifecycle and successful_exit:
            emit_operation_event("operation.completed", context, duration_ms=duration_ms, outcome="help")
        elif trace_failures and not successful_exit:
            from daecore import exit_codes

            if isinstance(exc, KeyboardInterrupt):
                code = exit_codes.INTERRUPTED
            elif isinstance(exc, SystemExit) and type(exc.code) is int:
                code = exc.code
            else:
                code = exit_codes.FAILED
            emit_operation_event("operation.failed", context, level="error", duration_ms=duration_ms,
                                 error_type=exception_text.type_name(exc),
                                 **({'exit_code': code} if context.initiator is Initiator.CLI else {}))
        raise
    else:
        duration_ms = round((time.monotonic() - started) * 1000, 1)
        # A quiet call still reports its completion when the caller finds it
        # notable, such as a slow or refused routine call.
        try:
            notable = trace_completion is not None and bool(trace_completion(duration_ms))
        except Exception:  # noqa: BLE001 - observability must not change execution
            notable = False
        if trace_routine_lifecycle or notable:
            emit_operation_event("operation.completed", context,
                                 duration_ms=duration_ms,
                                 outcome="completed",
                                 **({'exit_code': context.cli_exit_code}
                                    if context.cli_exit_code is not None else {}))
    finally:
        with _active_lock:
            _active_operations.pop(context.correlation_id, None)


@contextmanager
def operation_scope(
    operation_type: str,
    *,
    initiator: Initiator,
    correlation_id: str | None = None,
    timeout_sec: float | None = None,
    on_wait: Callable[[], None] | None = None,
    trace_expected_refusals: bool = True,
    trace_routine_lifecycle: bool = True,
    trace_failures: bool = True,
    trace_completion: Callable[[float], bool] | None = None,
    arrived: float | None = None,
) -> Iterator[OperationContext]:
    """Admit, activate, trace, and release one operation.

    Cadence workers may omit routine start/completion events. Refusals and
    failures retain their independent controls and remain observable, and a
    quiet call still records its completion when ``trace_completion`` returns
    true for its duration in milliseconds. ``arrived``, a monotonic time,
    starts every reported duration where the request arrived.
    """
    context = admit_operation(
        operation_type,
        initiator=initiator,
        correlation_id=correlation_id,
        timeout_sec=timeout_sec,
        on_wait=on_wait,
        trace_expected_refusals=trace_expected_refusals,
    )
    with _activate_scope(
        context,
        trace_routine_lifecycle=trace_routine_lifecycle,
        trace_failures=trace_failures,
        trace_completion=trace_completion,
        arrived=arrived,
    ) as activated:
        yield activated


@contextmanager
def domain_operation_scope(operation_type: str) -> Iterator[OperationContext]:
    """Reuse an exact caller context or centrally admit a direct domain call."""
    current = current_operation_context()
    if current is not None:
        if current.descriptor.operation_type != operation_type:
            raise OperationAuthorityError(
                "domain operation cannot borrow authority from another operation"
            )
        yield current
        return
    with operation_scope(
        operation_type,
        initiator=Initiator.INTERNAL,
    ) as admitted:
        yield admitted


@contextmanager
def yield_operation_admission(
    *,
    resume_timeout_sec: float = 30.0,
) -> Iterator[None]:
    """Let a child process acquire its own stronger registered posture.

    Direct domain calls and active lease-free maintenance-safe contexts need
    no handoff. A parent yielding a shared lease is unusable for the entire
    child window and must pass the ordinary durable barriers before resuming.
    """
    current = current_operation_context()
    if current is None or (
        current.active
        and current.descriptor.safe_during_maintenance
        and not current.has_admission_lease
    ):
        yield
        return
    current.suspend_admission_lease()
    try:
        yield
    except BaseException as child_exc:
        try:
            resume_operation_admission(
                current,
                timeout_sec=resume_timeout_sec,
            )
        except BaseException as resume_exc:  # noqa: BLE001 - both failures are raised together below
            # A coordinator that could not regain admission must never remain
            # usable through a suspended context. Preserve both failures: the
            # child explains what happened, and the resumption failure explains
            # why the parent was invalidated.
            current.close()
            raise BaseExceptionGroup(
                'child operation failed and parent admission could not resume',
                [child_exc, resume_exc],
            ) from None
        raise
    else:
        try:
            resume_operation_admission(
                current,
                timeout_sec=resume_timeout_sec,
            )
        except BaseException:
            current.close()
            raise


@contextmanager
def domain_authority_scope(
    *,
    internal_operation_type: str,
    authority: Authority,
    effect: Effect,
) -> Iterator[OperationContext]:
    """Reuse caller authority or admit one registered direct coordinator."""
    current = current_operation_context()
    if current is not None and current.descriptor.permits(authority, effect):
        current.require(authority, effect)
        yield current
        return
    if current is not None and current.descriptor.minimum_posture is Posture.OFFLINE:
        current.require(authority, effect)
    with operation_scope(
        internal_operation_type,
        initiator=Initiator.INTERNAL,
    ) as admitted:
        admitted.require(authority, effect)
        yield admitted


@contextmanager
def recovery_operation_scope(
    operation_type: str,
    *,
    expected_correlation_id: str,
    allow_intent_only: bool = False,
) -> Iterator[OperationContext]:
    context = admit_recovery_operation(
        operation_type,
        expected_correlation_id=expected_correlation_id,
        allow_intent_only=allow_intent_only,
    )
    with _activate_scope(context) as activated:
        yield activated


__all__ = [
    "ActiveOperation",
    "active_operations_snapshot",
    "domain_operation_scope",
    "domain_authority_scope",
    "operation_scope",
    "recovery_operation_scope",
    "yield_operation_admission",
]
