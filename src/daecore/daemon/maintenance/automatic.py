"""Bounded automatic adoption of an abandoned maintenance barrier."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from daecore.daemon.maintenance.recovery import recover_offline_maintenance
from daecore.daemon.maintenance.status import read_maintenance_status


class AutomaticRecoveryState(str, Enum):
    NOT_NEEDED = "not_needed"
    LIVE_OWNER = "live_owner"
    RECOVERED = "recovered"
    BLOCKED = "blocked"


@dataclass(frozen=True, slots=True)
class AutomaticRecoveryResult:
    state: AutomaticRecoveryState
    operation: str | None = None
    reason: str | None = None
    action: str | None = None

    @property
    def recovered(self) -> bool:
        return self.state is AutomaticRecoveryState.RECOVERED


def _recovery_config(config_override: Any | None = None):
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest
    from daecore.operations.recovery import operation_recovery_config

    manifest = read_maintenance_manifest()
    if manifest is not None:
        special = operation_recovery_config(
            operation_type=manifest.operation_type,
            journal_kind=manifest.operation_journal_kind,
            journal_id=manifest.operation_journal_id,
        )
        if special is not None:
            return special
    if config_override is not None:
        return config_override
    from daecore.config.loader import load_config

    return load_config()


def attempt_automatic_maintenance_recovery(
    *,
    config_override: Any | None = None,
) -> AutomaticRecoveryResult:
    """Apply one journal-proven disposition, or leave the barrier closed."""
    status = read_maintenance_status()
    if not status.active:
        return AutomaticRecoveryResult(AutomaticRecoveryState.NOT_NEEDED)
    if not status.recovery_required:
        return AutomaticRecoveryResult(
            AutomaticRecoveryState.LIVE_OWNER,
            operation=status.operation,
            reason=status.detail or "maintenance is still owned by a live operation",
        )
    if status.integrity != "ok":
        return AutomaticRecoveryResult(
            AutomaticRecoveryState.BLOCKED,
            operation=status.operation,
            reason=status.detail or "maintenance evidence is invalid",
            action=status.action,
        )
    try:
        decision = recover_offline_maintenance(
            _recovery_config(config_override),
            apply=True,
        )
    except Exception as exc:  # exact domain errors vary by operation adapter
        return AutomaticRecoveryResult(
            AutomaticRecoveryState.BLOCKED,
            operation=status.operation,
            reason=f"{type(exc).__name__}: {exc}",
            action=status.action,
        )
    return AutomaticRecoveryResult(
        AutomaticRecoveryState.RECOVERED,
        operation=decision.operation_type,
        reason=decision.reason,
    )


__all__ = [
    "AutomaticRecoveryResult",
    "AutomaticRecoveryState",
    "attempt_automatic_maintenance_recovery",
]
