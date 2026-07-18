"""Transport-neutral operation admission failures."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class OperationRefusal:
    code: str
    requested_operation: str
    blocked_by: str | None
    posture: str
    retryable: bool
    retry_after_class: str | None
    recovery_action: str | None
    correlation_id: str | None
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "requested_operation": self.requested_operation,
            "blocked_by": self.blocked_by,
            "posture": self.posture,
            "retryable": self.retryable,
            "retry_after_class": self.retry_after_class,
            "recovery_action": self.recovery_action,
            "correlation_id": self.correlation_id,
            "reason": self.reason,
        }


class OperationRefusedError(RuntimeError):
    def __init__(self, refusal: OperationRefusal):
        super().__init__(refusal.reason)
        self.refusal = refusal


class OperationAuthorityError(RuntimeError):
    """An admitted context did not own a requested low-level authority."""


__all__ = ["OperationAuthorityError", "OperationRefusal", "OperationRefusedError"]
