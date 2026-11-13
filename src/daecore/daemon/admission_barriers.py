"""The daemon's reader of the installation barriers that operation admission respects.

Admission sits below the daemon package and cannot import it. Every process entry calls `install` once at
startup; admission then reads the maintenance records, the uninstall journal and automatic recovery through
this reader, and refuses work that must respect them in a process that has not installed it.
"""
from __future__ import annotations

from daecore.operations import barriers


class _Barriers:
    """Reads the daemon's records when admission asks; imports nothing until then."""

    def fence(self):
        from daecore.daemon.spawn_guard import maintenance_artifact_spawn_refusal

        return maintenance_artifact_spawn_refusal()

    def maintenance_status(self):
        from daecore.daemon.maintenance.status import read_maintenance_status

        return read_maintenance_status()

    def interrupted_uninstall(self) -> str | None:
        from daecore.daemon.uninstall_transaction import (
            RecoveryStatus,
            inspect_uninstall_transaction,
        )

        result = inspect_uninstall_transaction()
        if result.status not in {RecoveryStatus.PENDING, RecoveryStatus.FAILED}:
            return None
        return result.reason or ''

    def recover_maintenance(self, *, wait_for_update_recovery: bool) -> str | None:
        from daecore.daemon.automatic_recovery import (
            AutomaticRecoveryState,
            attempt_automatic_maintenance_recovery,
        )

        recovery = attempt_automatic_maintenance_recovery(wait_for_update_recovery=wait_for_update_recovery)
        return recovery.reason if recovery.state is AutomaticRecoveryState.BLOCKED else None

    def recovery_records(self):
        from daecore.daemon.maintenance.intent import read_maintenance_intent
        from daecore.daemon.maintenance.manifest import read_maintenance_manifest

        intent = read_maintenance_intent()
        return intent, read_maintenance_manifest()


def install() -> None:
    """Install this reader for the process; each process entry calls this once at startup."""
    barriers.install(_Barriers())


__all__ = ['install']
