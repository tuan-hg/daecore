"""Bounded automatic adoption of an abandoned maintenance barrier."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from daecore import exception_text
from daecore.daemon.maintenance.status import read_maintenance_status
from daecore.daemon.recovery import recover_offline_maintenance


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
    from daecore.config import load_daemon_config
    from daecore.inference.memory_budget import pin_gpu_reserve_mb

    config = config_override if config_override is not None else load_daemon_config()
    pin_gpu_reserve_mb(config.resources.gpu_reserve_mb)
    return config


def attempt_automatic_maintenance_recovery(
    *,
    config_override: Any | None = None,
    restart_daemon: bool = True,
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
        from daecore.daemon.maintenance.manifest import read_maintenance_manifest

        manifest = read_maintenance_manifest()
        if manifest is not None and manifest.operation_journal_kind == 'runtime-update-v1':
            from daecore.daemon.update_journal import RESOLVED_RECOVERY
            from daecore.daemon.update_transaction import recover_pending

            outcome = recover_pending(restart_service=restart_daemon)
            if outcome is None or outcome.status not in RESOLVED_RECOVERY:
                raise RuntimeError(outcome.detail if outcome is not None else 'update request is missing')
            return AutomaticRecoveryResult(
                AutomaticRecoveryState.RECOVERED, operation=manifest.operation_type,
                reason=outcome.detail,
            )
        decision = recover_offline_maintenance(
            _recovery_config(config_override),
            apply=True,
            restart_daemon=restart_daemon,
        )
    except Exception as exc:  # noqa: BLE001 - any adapter failure blocks recovery with its reason
        return AutomaticRecoveryResult(
            AutomaticRecoveryState.BLOCKED,
            operation=status.operation,
            reason=exception_text.reason(exc),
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
