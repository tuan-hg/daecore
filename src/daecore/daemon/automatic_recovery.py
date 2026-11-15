"""Bounded automatic adoption of an abandoned maintenance barrier."""
from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from typing import Any

from daecore import exception_text
from daecore.daemon.maintenance.status import read_maintenance_status
from daecore.daemon.recovery import recover_offline_maintenance
from daecore.relay_support.home_location import HOME_ENV_VAR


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


def _someone_is_updating() -> bool:
    """Whether a live process holds the update lock, or a live candidate is executing an update."""
    from daecore.daemon.update.journal import executor_lock_path
    from daecore.daemon.update.ownership import lock_held_by_live_owner, update_lock_path

    return any(lock_held_by_live_owner(path) for path in (update_lock_path(), executor_lock_path()))


def _update_recovery_in_progress() -> bool:
    """Whether another process is finishing an interrupted update right now.

    The update's own process died, and a recovery has taken over its maintenance and is still
    running, or another process is starting or executing one. While the update's own process
    lives, it is a person's running update, and nothing ever waits for it here.
    """
    from daecore.daemon.maintenance.manifest import (
        MaintenanceManifestError,
        read_maintenance_manifest,
    )

    status = read_maintenance_status()
    if not status.active or status.integrity != "ok":
        return False
    try:
        manifest = read_maintenance_manifest()
    except (MaintenanceManifestError, OSError):
        return False
    if manifest is None or manifest.operation_journal_kind != 'runtime-update-v1':
        return False
    if not status.recovery_required:
        return bool(manifest.recovery_lineage)
    return _someone_is_updating()


def _wait_for_update_recovery() -> None:
    """Let another process finish the interrupted update before this one looks at it.

    Once a recovery is seen, the wait lasts until no process holds the update or its candidate,
    since the recovery still finishes the update after maintenance reopens.
    """
    import sys
    import time

    from daecore import term
    from daecore.daemon.update.ownership import recovery_holds_update_lock

    told = False
    while _update_recovery_in_progress() or recovery_holds_update_lock() or (told and _someone_is_updating()):
        if not told:
            term.step('info', 'Waiting for Daecore to finish the interrupted update',
                      detail='press Ctrl+C to stop waiting; nothing has started yet', stream=sys.stderr)
            told = True
        time.sleep(0.5)


def _recover_bound(config_override: Any | None, *, restart_daemon: bool):
    """Run one journal recovery, ending any binding to a home that its adapter set up.

    An adapter may bind this process to the home it reopens through ``DAECORE_HOME``, and
    nothing else here does, so only this call changes the variable back. Daemon threads pass
    through recovery admission on every operation; with no barrier to recover they never
    touch the environment, so a change another thread makes meanwhile is never undone.
    """
    bound = os.environ.get(HOME_ENV_VAR)
    try:
        return recover_offline_maintenance(_recovery_config(config_override), apply=True,
                                           restart_daemon=restart_daemon)
    finally:
        if os.environ.get(HOME_ENV_VAR) != bound:
            if bound is None:
                os.environ.pop(HOME_ENV_VAR, None)
            else:
                os.environ[HOME_ENV_VAR] = bound


def attempt_automatic_maintenance_recovery(
    *,
    config_override: Any | None = None,
    restart_daemon: bool = True,
    wait_for_update_recovery: bool = False,
) -> AutomaticRecoveryResult:
    """Apply one journal-proven disposition, or leave the barrier closed.

    With ``wait_for_update_recovery``, which only ``update`` asks for, a recovery another
    process is already running for an interrupted update is waited for, not refused.
    """
    if wait_for_update_recovery:
        _wait_for_update_recovery()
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
            from daecore.daemon.update.dispatch import recover_pending
            from daecore.daemon.update.journal import RESOLVED_RECOVERY

            outcome = recover_pending(restart_service=restart_daemon)
            if outcome is None or outcome.status not in RESOLVED_RECOVERY:
                raise RuntimeError(outcome.detail if outcome is not None else 'update request is missing')
            return AutomaticRecoveryResult(
                AutomaticRecoveryState.RECOVERED, operation=manifest.operation_type,
                reason=outcome.detail,
            )
        decision = _recover_bound(config_override, restart_daemon=restart_daemon)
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
