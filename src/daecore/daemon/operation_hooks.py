"""What the operations layer asks the daemon side for, installed once in every process.

Operations sits below the daemon package and cannot import it. Every process entry calls ``install`` once at
startup. Admission then reads the maintenance records, the uninstall journal and automatic recovery through the
barriers reader, and refuses work that must respect them in a process that has not installed it. Maintenance
recovery finds the adapter of the operation whose journal it recovers, and operations record their start, end
and refusals in the daemon's event log.
"""
from __future__ import annotations

import functools
import importlib

from daecore.operations import barriers, recovery, trace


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


# The mapping selects domain-owned adapters without importing their heavy modules
# until an interrupted operation actually needs recovery. Snapshot-owning
# operations bind a bespoke rollback adapter.
# Home relocation freezes identity under a synthetic config. Its external
# operation record locates the unchanged source before recovery adjudicates.
_RECOVERY_ADAPTERS: dict[tuple[str, str], tuple[str, str]] = {
    (
        'daecore.internal.runtime.update',
        'runtime-update-v1',
    ): ('daecore.daemon.update_transaction', 'UPDATE_RECOVERY_ADAPTER'),
    (
        "daecore.cli.store.restore",
        "store-restore-v1",
    ): ("daecore.backup.core", "STORE_RESTORE_RECOVERY_ADAPTER"),
    (
        "daecore.cli.store.relocate.apply",
        "home-relocation-v2",
    ): ("daecore.daemon.relocation.recovery", "HOME_RELOCATION_RECOVERY_ADAPTER"),
    (
        "daecore.internal.continuity.transfer.publication",
        "continuity-transfer-publication-v1",
    ): ("daecore.transfer.recovery", "TRANSFER_PUBLICATION_RECOVERY_ADAPTER"),
    # An interrupted resource-escalated refresh attests the current durable
    # index as its one proven continuation (the build kernel retains a
    # resumable candidate and never tears the serving pointer). Refresh writes
    # no generated-memory transaction, so its own thin attest-current adapter
    # owns this kind.
    (
        "daecore.cli.refresh.offline",
        "resource-escalated-refresh-v1",
    ): ("daecore.daemon.refresh_recovery", "RESOURCE_ESCALATED_REFRESH_RECOVERY_ADAPTER"),
}


def _recovery_adapter(operation_type: str, journal_kind: str):
    """The loader of the adapter that owns this journal, or None when this runtime has no owner for it."""
    spec = _RECOVERY_ADAPTERS.get((operation_type, journal_kind))
    return None if spec is None else functools.partial(_load_adapter, *spec)


def _load_adapter(module_name: str, attribute: str):
    return getattr(importlib.import_module(module_name), attribute)


def _append_event(kind: str, level: str, **fields) -> None:
    from daecore.observability.event_log import append_daemon_event

    append_daemon_event(kind, level, **fields)


def install() -> None:
    """Install the daemon side's hooks for this process; each process entry calls this once at startup."""
    barriers.install(_Barriers())
    recovery.install_adapters(_recovery_adapter)
    trace.install_event_log(_append_event)


__all__ = ['install']
