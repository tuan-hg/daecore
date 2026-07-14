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
    try:
        decision = read_lifecycle_decision()
    except (LifecycleGateError, OSError) as exc:
        return MaintenanceDecision(
            active=True,
            retryable=True,
            reason=f'lifecycle control unavailable: {type(exc).__name__}: {exc}',
        )
    return decision if decision.active else None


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
            'kind': 'daecore.lifecycle.maintenance',
            **payload,
        }
    from daecore import term
    with term.suspend_live_output(stream=target):
        print(json.dumps(payload, sort_keys=True), file=target)


__all__ = [
    'daemon_spawn_refusal',
    'render_daemon_spawn_refusal',
    'uninstall_spawn_refusal',
]
