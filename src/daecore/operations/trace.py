"""Content-free operation lifecycle telemetry."""
from __future__ import annotations

from typing import Any

from daecore.operations.context import OperationContext
from daecore.operations.contract import Initiator
from daecore.operations.errors import OperationRefusal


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
        from daecore.observability.event_log import append_daemon_event

        if kind == 'operation.started' and context.initiator is Initiator.CLI:
            import os

            from daecore.lifecycle_gate import process_start_identity

            safe_fields['owner_pid'] = os.getpid()
            safe_fields['owner_start_identity'] = process_start_identity(os.getpid())

        append_daemon_event(
            kind,
            level,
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
        from daecore.observability.event_log import append_daemon_event

        append_daemon_event("operation.refused", "warn", **fields)
    except Exception:  # noqa: BLE001 - observability must not change admission
        pass


__all__ = ["emit_operation_event", "emit_operation_refusal"]
