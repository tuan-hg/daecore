"""Shared advisory check for daemon-spawn callers.

The authoritative exclusion is the STARTUP lease acquired by ``daecore
serve``. Callers run this check immediately before creating a child process so
maintenance produces a structured refusal without even launching that child;
the serve-side lease closes the check-to-spawn race.
"""
from __future__ import annotations

import json
import sys
from typing import TextIO

from daecore.daemon.lifecycle_gate import (
    LifecycleGateError,
    LifecycleMode,
    MaintenanceDecision,
    read_lifecycle_decision,
)
from daecore.daemon.uninstall_transaction import (
    RecoveryResult,
    completed_uninstall_allows_install_start,
    recover_uninstall_transaction,
)


def daemon_spawn_refusal(
    *,
    install_transaction_id: str | None = None,
) -> MaintenanceDecision | RecoveryResult | None:
    """Return a durable-recovery or live-lease refusal before spawning."""
    recovery = uninstall_spawn_refusal(
        install_transaction_id=install_transaction_id,
    )
    if recovery is not None:
        return recovery
    maintenance = maintenance_artifact_spawn_refusal()
    if maintenance is not None:
        return maintenance
    disabled = user_disabled_spawn_refusal()
    if disabled is not None:
        return disabled
    try:
        decision = read_lifecycle_decision()
    except (LifecycleGateError, OSError) as exc:
        return MaintenanceDecision(
            active=True,
            retryable=True,
            reason=f'lifecycle control unavailable: {type(exc).__name__}: {exc}',
        )
    return decision if decision.active else None


def maintenance_artifact_spawn_refusal() -> MaintenanceDecision | None:
    """Return the durable barrier represented by either maintenance artifact."""
    from daecore.daemon.maintenance.intent import (
        MaintenanceIntentError,
        read_maintenance_intent,
    )
    from daecore.daemon.maintenance.manifest import (
        MaintenanceManifestError,
        read_maintenance_manifest,
    )

    try:
        intent = read_maintenance_intent()
    except (MaintenanceIntentError, OSError) as exc:
        return MaintenanceDecision(
            active=True,
            mode=LifecycleMode.MAINTENANCE,
            retryable=True,
            reason=(
                "maintenance intent unavailable: "
                f"{type(exc).__name__}: {exc}"
            ),
        )
    try:
        manifest = read_maintenance_manifest()
    except (MaintenanceManifestError, OSError) as exc:
        return MaintenanceDecision(
            active=True,
            mode=LifecycleMode.MAINTENANCE,
            retryable=True,
            reason=(
                "maintenance manifest unavailable: "
                f"{type(exc).__name__}: {exc}"
            ),
        )
    if intent is None and manifest is None:
        return None
    if intent is None:
        assert manifest is not None
        return MaintenanceDecision(
            active=True,
            mode=LifecycleMode.MAINTENANCE,
            operation=manifest.operation,
            retryable=True,
            owner_pid=manifest.original_owner_pid,
            owner_start_identity=manifest.original_owner_start_identity,
            correlation_id=manifest.intent_correlation_id,
            reason="durable maintenance manifest is orphaned from its intent",
        )
    if manifest is not None and (
        manifest.operation != intent.operation
        or manifest.intent_hash != intent.intent_hash
        or manifest.intent_correlation_id != intent.correlation_id
        or manifest.original_owner_pid != intent.owner_pid
        or manifest.original_owner_start_identity != intent.owner_start_identity
    ):
        return MaintenanceDecision(
            active=True,
            mode=LifecycleMode.MAINTENANCE,
            operation=intent.operation,
            retryable=True,
            owner_pid=intent.owner_pid,
            owner_start_identity=intent.owner_start_identity,
            correlation_id=intent.correlation_id,
            reason="durable maintenance intent and manifest conflict",
        )
    return MaintenanceDecision(
        active=True,
        mode=LifecycleMode.MAINTENANCE,
        operation=intent.operation,
        retryable=True,
        owner_pid=intent.owner_pid,
        owner_start_identity=intent.owner_start_identity,
        correlation_id=intent.correlation_id,
        reason="durable maintenance intent is active",
    )


def user_disabled_spawn_refusal() -> MaintenanceDecision | None:
    """Return the durable user-scope kill-switch as a spawn refusal.

    Indeterminate fails CLOSED, retryable: the daemon this guard admits
    serves mutation tools and runs entry-path forget sweeps, so a fence
    that cannot be ruled out refuses the spawn the same way an unreadable
    lifecycle control file does in :func:`daemon_spawn_refusal`. A transient
    I/O fault clears on retry; a durable one is an operator problem
    `daecore status` names.
    """
    from daecore.sentinel.lifecycle import sentinel_state

    state = sentinel_state(scope='user')
    if state == 'enabled':
        return None
    if state == 'disabled':
        return MaintenanceDecision(
            active=True,
            operation='disable',
            retryable=False,
            reason='Daecore is disabled user-wide; run `daecore enable` to restore it',
        )
    return MaintenanceDecision(
        active=True,
        operation='disable',
        retryable=True,
        reason=(
            'the user-scope disable sentinel could not be read — failing '
            'closed; run `daecore status` and check Daecore home permissions'
        ),
    )


def uninstall_spawn_refusal(
    *,
    install_transaction_id: str | None = None,
) -> RecoveryResult | None:
    """Return only the durable uninstall barrier, ignoring transient leases.

    Initial launcher dispatch uses this before any in-process mode or spawn
    lock. Keeping it separate from the live lifecycle decision preserves the
    normal peer-startup wait path while making completed purge an immediate,
    write-free refusal.
    """
    if install_transaction_id is not None:
        from daecore.paths import home

        if completed_uninstall_allows_install_start(
            install_transaction_id,
            require_home=home(),
        ):
            return None
    recovery = recover_uninstall_transaction()
    return recovery if not recovery.spawn_allowed else None


def render_daemon_spawn_refusal(
    decision: MaintenanceDecision | RecoveryResult,
    *,
    stream: TextIO | None = None,
) -> None:
    """Emit the stable machine-readable maintenance result."""
    target = sys.stderr if stream is None else stream
    payload = decision.as_dict()
    if isinstance(decision, MaintenanceDecision):
        payload = {
            'kind': (
                'daecore.lifecycle.disabled'
                if decision.operation == 'disable'
                else 'daecore.lifecycle.maintenance'
            ),
            **payload,
        }
    from daecore import term
    with term.suspend_live_output(stream=target):
        print(json.dumps(payload, sort_keys=True), file=target)


__all__ = [
    'daemon_spawn_refusal',
    'maintenance_artifact_spawn_refusal',
    'render_daemon_spawn_refusal',
    'uninstall_spawn_refusal',
    'user_disabled_spawn_refusal',
]
