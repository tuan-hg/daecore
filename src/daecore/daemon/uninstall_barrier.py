"""What an uninstall's record allows: whether Daecore may start, and when setup may lift the block.

Everything here only reads the record, except the one removal after setup proved that Daecore works again.
Only ``daecore uninstall`` finishes an uninstall that stopped, because it asks first.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from daecore import file_probe
from daecore.daemon.uninstall_transaction import (
    TransactionIntegrityError,
    UninstallTransaction,
    read_uninstall_transaction,
    uninstall_journal_path,
)
from daecore.file_replace import sync_parent
from daecore.lifecycle_gate import (
    LifecycleMode,
    acquire_host_config_lease,
    acquire_lifecycle_lease,
)
from daecore.relay_support import uninstall_record

INSTALL_TRANSACTION_ENV_VAR = 'DAECORE_INSTALL_TRANSACTION_ID'
FINISH_COMMAND = 'daecore uninstall'


class UninstallState(str, Enum):
    NONE = 'none'
    PENDING = 'pending'
    UNINSTALLED = 'uninstalled'
    FAILED = 'failed'


@dataclass(frozen=True)
class UninstallBarrier:
    """``pending`` stands for an uninstall that runs or stopped, ``failed`` for a record nobody can follow."""

    status: UninstallState
    reason: str
    transaction_id: str | None = None
    disposition: str | None = None

    @property
    def spawn_allowed(self) -> bool:
        return self.status is UninstallState.NONE

    @property
    def unfinished(self) -> bool:
        """Whether only ``FINISH_COMMAND`` can go on from here."""
        return self.status in {UninstallState.PENDING, UninstallState.FAILED}

    def as_dict(self) -> dict[str, Any]:
        return uninstall_record.uninstall_recovery_refusal(
            status=self.status.value,
            spawn_allowed=self.spawn_allowed,
            reason=self.reason,
            transaction_id=self.transaction_id,
            disposition=self.disposition,
        )


def inspect_uninstall_transaction() -> UninstallBarrier:
    """Return journal state without acquiring leases or changing anything."""
    try:
        record = read_uninstall_transaction()
    except TransactionIntegrityError as exc:
        return UninstallBarrier(UninstallState.FAILED, str(exc))
    if record is not None and record.unfinished:
        return UninstallBarrier(UninstallState.PENDING, 'an uninstall is running or stopped before it finished',
                                record.transaction_id, record.disposition)
    if record is not None and record.disposition in {'uninstalled', 'purged'}:
        return UninstallBarrier(UninstallState.UNINSTALLED,
                                'Daecore is uninstalled; install must rebuild the home before startup',
                                record.transaction_id, record.disposition)
    return UninstallBarrier(UninstallState.NONE, 'no uninstall transaction is pending')


def uninstall_blocks_startup() -> bool:
    """Whether a finished uninstall stops Daecore from starting until full setup rebuilds it; read-only."""
    return inspect_uninstall_transaction().status is UninstallState.UNINSTALLED


def retained_home_conflict(record: UninstallTransaction | None, target: Path) -> bool:
    """A purge forgets the old location. A retained store must be reopened in its own home."""
    return record is not None and record.disposition == 'uninstalled' and target.resolve() != record.home


def completed_uninstall_allows_install_start(
    transaction_id: str | None,
    *,
    require_home: Path,
) -> bool:
    """True only for the rebuilt home and exact completed uninstall named.

    This is an install-scoped exception to the durable spawn fence, not a
    generic override.  The journal remains authoritative until live readiness
    succeeds; the child daemon receives only the matching transaction id and
    validates it before startup. Child builders forward it only to a serve
    successor that validates the journal again.
    """
    if not transaction_id or not transaction_id.strip():
        return False
    try:
        record = read_uninstall_transaction()
    except TransactionIntegrityError:
        return False
    return bool(
        record is not None
        and record.transaction_id == transaction_id
        and record.disposition in {'uninstalled', 'purged'}
        and file_probe.path_is_dir(require_home)
        and not retained_home_conflict(record, require_home)
    )


def clear_completed_uninstall(
    *,
    transaction_id: str,
    require_home: Path,
) -> bool:
    """Clear one exact tombstone after install has proved live readiness.

    Both external writer leases are acquired for the compare-and-unlink so a
    concurrent uninstall cannot replace the journal between validation and
    removal.
    """
    lifecycle_attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation='install-finalize',
    )
    lifecycle_lease = lifecycle_attempt.lease
    if lifecycle_lease is None:
        return False
    try:
        host_attempt = acquire_host_config_lease(operation='install-finalize')
        host_lease = host_attempt.lease
        if host_lease is None:
            return False
        try:
            if not completed_uninstall_allows_install_start(
                transaction_id,
                require_home=require_home,
            ):
                return False
            path = uninstall_journal_path()
            try:
                path.unlink()
            except OSError:
                return False
            sync_parent(path)
            return True
        finally:
            host_lease.release()
    finally:
        lifecycle_lease.release()


__all__ = [
    'FINISH_COMMAND',
    'INSTALL_TRANSACTION_ENV_VAR',
    'UninstallBarrier',
    'UninstallState',
    'clear_completed_uninstall',
    'completed_uninstall_allows_install_start',
    'inspect_uninstall_transaction',
    'retained_home_conflict',
    'uninstall_blocks_startup',
]
