"""What a home move plans and reports: the plan a person approves and the four-part result."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from daecore.daemon.relocation.state import RelocationResidual
from daecore.disk_capacity import CapacityAssessment

# What runs Daecore at the new folder once the move is recorded.
SERVICE_RUNNING = 'running'
SERVICE_ON_DEMAND = 'on_demand'  # It was not running; an agent app starts it when it needs it.
SERVICE_FAILED = 'failed'
_SERVICE_FINE = frozenset({SERVICE_RUNNING, SERVICE_ON_DEMAND})


@dataclass(frozen=True)
class RelocatePlan:
    source: Path | None  # None when a finished move's record, which names it, could not be read.
    target: Path
    allowed: bool
    reason: str
    action_hint: str
    residual: RelocationResidual | None = None
    capacity: CapacityAssessment | None = field(default=None, compare=False)
    # The bytes of the files the move carries, from the same walk as the capacity.
    payload_bytes: int | None = field(default=None, compare=False)
    # 'rename' on one filesystem when a program may rename the home, else 'copy'.
    method: str = 'copy'
    # The launcher waiting outside the home renames it, since this program runs from inside it.
    by_launcher: bool = False

    def can_attempt(self, *, dry_run: bool = False) -> bool:
        """Only a known space shortfall may be retried through approved cleanup."""
        return self.allowed or (not dry_run and self.capacity is not None and self.capacity.shortfall is not None)

    def to_dict(self) -> dict[str, object]:
        """The one shape both the human preview and ``--json`` render from."""
        return {
            "source": None if self.source is None else str(self.source),
            "target": str(self.target),
            "allowed": self.allowed,
            "reason": self.reason,
            "action_hint": self.action_hint,
            "capacity": self.capacity.to_dict() if self.capacity is not None else None,
            "payload_bytes": self.payload_bytes,
            "method": self.method,
            "by_launcher": self.by_launcher,
        }


@dataclass(frozen=True)
class RelocateResult:
    source: Path | None  # None as in its plan.
    target: Path
    # The copy is complete, verified and in place at the target.
    moved: bool
    dry_run: bool
    detail: str
    # The location record names the target: the move's commit point.
    activated: bool = False
    service: str | None = None
    recovery_required: bool = False
    plan: RelocatePlan | None = None
    # Why a planned rename could not happen, so the home was copied instead.
    rename_refused: str | None = None

    @property
    def storage_moved(self) -> bool:
        return self.moved and self.activated and not self.recovery_required

    @property
    def successful(self) -> bool:
        if self.dry_run:
            return self.plan is not None and self.plan.allowed
        return self.storage_moved and self.service in _SERVICE_FINE

    def to_dict(self, *, connections: tuple[Path, ...] = (), connections_error: str | None = None,
                old_copy: dict | None = None) -> dict[str, object]:
        """The four parts a move reports: storage and service from here, and from the command the
        agent app files someone edited to point inside a Daecore folder and the old copy's state.

        Connections that could not be checked read as null with the reason, never as an empty list.
        """
        return {
            "ok": self.successful,
            "dry_run": self.dry_run,
            "source": None if self.source is None else str(self.source),
            "target": str(self.target),
            "storage": "moved" if self.storage_moved else "not_moved",
            "method": None if self.plan is None else self.plan.method,
            "rename_refused": self.rename_refused,
            "service": self.service,
            "connections": None if connections_error is not None else [str(path) for path in connections],
            "connections_error": connections_error,
            "old_copy": old_copy,
            "recovery_required": self.recovery_required,
            "detail": self.detail,
            "plan": None if self.plan is None else self.plan.to_dict(),
        }
