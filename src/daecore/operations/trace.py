"""Content-free operation lifecycle telemetry."""
from __future__ import annotations

import contextvars
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from typing import Any

from daecore.operations.context import OperationContext
from daecore.operations.contract import Initiator
from daecore.operations.errors import OperationRefusal

# A command reports its own state; a raw logging note would only interrupt its
# output, including one from internal work the command starts. The daemon's own
# command is the exception: its stderr is the daemon log.
_COMMAND_REPORTS = contextvars.ContextVar('daecore_command_reports', default=False)

# The event log lives above this package. Each process installs its writer once at startup; without one an
# event is dropped, as it is when the log cannot be written.
_event_log: Callable[..., None] | None = None


def install_event_log(append: Callable[..., None]) -> None:
    """Install this process's event log writer, called as ``append(kind, level, **fields)``."""
    global _event_log
    _event_log = append


@contextmanager
def command_reports(context: OperationContext):
    """Hold trace notes for the rest of this operation when it is a command's."""
    token = _COMMAND_REPORTS.set(_COMMAND_REPORTS.get() or (
        context.initiator is Initiator.CLI and context.descriptor.operation_type != 'daecore.cli.serve'))
    try:
        yield
    finally:
        _COMMAND_REPORTS.reset(token)


def _held_notes(initiator: Initiator):
    from daecore.relay_support.diagnostics import suppress_notes

    return suppress_notes() if initiator is Initiator.CLI or _COMMAND_REPORTS.get() else nullcontext()


def _log_lock_timeout(initiator: Initiator) -> float:
    """A call being served gives up a row its log cannot take promptly; other work can wait."""
    from daecore import path_lock

    if initiator in (Initiator.MCP, Initiator.HTTP):
        return path_lock.SERVING_LOCK_TIMEOUT_SECONDS
    return path_lock.DEFAULT_LOCK_TIMEOUT_SECONDS


def emit_operation_event(
    kind: str,
    context: OperationContext,
    *,
    level: str = "info",
    **fields: Any,
) -> None:
    """Best-effort trace emission with identity-only fields."""
    allowed = {
        "duration_ms",
        "error_type",
        "refusal_code",
        "outcome",
        "exit_code",
    }
    safe_fields = {key: value for key, value in fields.items() if key in allowed}
    try:
        if _event_log is None:
            return
        if kind == 'operation.completed' and context.models_only:
            safe_fields['models_only'] = True
        if kind == 'operation.started' and context.initiator is Initiator.CLI:
            import os

            from daecore.lifecycle_gate import process_start_identity

            safe_fields['owner_pid'] = os.getpid()
            safe_fields['owner_start_identity'] = process_start_identity(os.getpid())

        with _held_notes(context.initiator):
            _event_log(
                kind,
                level,
                lock_timeout_seconds=_log_lock_timeout(context.initiator),
                operation_type=context.descriptor.operation_type,
                operation_correlation_id=context.correlation_id,
                operation_initiator=context.initiator.value,
                operation_posture=context.effective_posture.value,
                **safe_fields,
            )
    except Exception:  # noqa: BLE001 - observability must not change execution
        pass


def emit_operation_refusal(
    refusal: OperationRefusal,
    *,
    initiator: Initiator,
) -> None:
    """Record a content-free admission refusal before any context is minted."""
    fields: dict[str, Any] = {
        "operation_type": refusal.requested_operation,
        "operation_initiator": initiator.value,
        "operation_posture": refusal.posture,
        "refusal_code": refusal.code,
        "retryable": refusal.retryable,
    }
    if refusal.blocked_by:
        fields["blocked_by"] = refusal.blocked_by
    try:
        if _event_log is None:
            return
        with _held_notes(initiator):
            _event_log("operation.refused", "warn", lock_timeout_seconds=_log_lock_timeout(initiator), **fields)
    except Exception:  # noqa: BLE001 - observability must not change admission
        pass


__all__ = ["command_reports", "emit_operation_event", "emit_operation_refusal", "install_event_log"]
