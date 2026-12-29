"""What an uninstall's record allows: whether Daecore may start, and who may recover it or lift its block."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from daecore import exception_text, file_probe
from daecore._exclusive_lock import LockFault, lock_fault
from daecore.daemon.uninstall_transaction import (
    TransactionIntegrityError,
    UninstallTransaction,
    _load_matching,
    _publish_transition,
    complete_uninstall_transaction,
    fail_uninstall_transaction,
    mark_uninstall_step,
    read_uninstall_transaction,
    uninstall_journal_path,
)
from daecore.file_replace import sync_parent
from daecore.lifecycle_gate import (
    LifecycleMode,
    acquire_host_config_lease,
    acquire_lifecycle_lease,
)
from daecore.relay_support import protocol

INSTALL_TRANSACTION_ENV_VAR = 'DAECORE_INSTALL_TRANSACTION_ID'
_RECOVERABLE_PHASES = protocol.UNINSTALL_RECOVERABLE_PHASES


class RecoveryStatus(str, Enum):
    NONE = 'none'
    PENDING = 'pending'
    ROLLED_BACK = 'rolled_back'
    UNINSTALLED = 'uninstalled'
    FAILED = 'failed'


@dataclass(frozen=True)
class RecoveryResult:
    status: RecoveryStatus
    spawn_allowed: bool
    reason: str
    transaction_id: str | None = None
    disposition: str | None = None
    applied: bool = False
    # The lock fault that stopped recovery, which only the operator can repair; never serialized.
    fault: LockFault | None = field(default=None, compare=False)

    def as_dict(self) -> dict[str, Any]:
        return protocol.uninstall_recovery_refusal(
            status=self.status.value,
            spawn_allowed=self.spawn_allowed,
            reason=self.reason,
            transaction_id=self.transaction_id,
            disposition=self.disposition,
            applied=self.applied,
        )


RecoveryExecutor = Callable[
    [UninstallTransaction, Callable[[str], None]],
    tuple[int, str],
]


def _terminal_result(
    record: UninstallTransaction, *, applied: bool = False,
) -> RecoveryResult:
    if record.disposition in {'uninstalled', 'purged'}:
        return RecoveryResult(
            RecoveryStatus.UNINSTALLED,
            False,
            'Daecore is uninstalled; install must rebuild the home before startup',
            record.transaction_id,
            record.disposition,
            applied,
        )
    if record.disposition == 'rolled_back':
        return RecoveryResult(
            RecoveryStatus.ROLLED_BACK,
            True,
            'prepared uninstall staging was rolled back before mutation',
            record.transaction_id,
            record.disposition,
            applied,
        )
    raise TransactionIntegrityError(
        'completed uninstall journal has no current terminal disposition'
    )


def uninstall_blocks_startup() -> bool:
    """Whether a finished uninstall stops Daecore from starting until full setup rebuilds it; read-only."""
    return inspect_uninstall_transaction().status is RecoveryStatus.UNINSTALLED


def inspect_uninstall_transaction() -> RecoveryResult:
    """Return journal state without acquiring leases or changing anything."""
    try:
        record = read_uninstall_transaction()
    except TransactionIntegrityError as exc:
        return RecoveryResult(RecoveryStatus.FAILED, False, str(exc))
    if record is None:
        return RecoveryResult(
            RecoveryStatus.NONE,
            True,
            'no uninstall transaction is pending',
        )
    if record.phase == 'complete':
        return _terminal_result(record)
    if record.phase == 'prepared':
        return RecoveryResult(
            RecoveryStatus.PENDING,
            True,
            'uninstall staging is prepared but not committed',
            record.transaction_id,
            record.disposition,
        )
    return RecoveryResult(
        RecoveryStatus.PENDING,
        False,
        'a committed uninstall requires automatic recovery',
        record.transaction_id,
        record.disposition,
    )


def _default_executor(
    record: UninstallTransaction,
    checkpoint: Callable[[str], None],
) -> tuple[int, str]:
    from daecore.setup.uninstall_execution import recover_committed_uninstall

    return recover_committed_uninstall(record, checkpoint)


def recover_uninstall_transaction(
    *,
    executor: RecoveryExecutor | None = None,
) -> RecoveryResult:
    """Rollback prepared staging or roll a committed plan forward.

    Recovery owns both the maintenance and host-writer leases and fences
    daemon startup. Every uninstall is installation-wide, so there is no
    lesser variant that could leave a daemon serving through convergence.
    """
    try:
        record = read_uninstall_transaction()
    except TransactionIntegrityError as exc:
        return RecoveryResult(
            RecoveryStatus.FAILED,
            False,
            str(exc),
        )
    if record is None:
        return RecoveryResult(
            RecoveryStatus.NONE,
            True,
            'no uninstall transaction is pending',
        )
    if record.phase == 'complete':
        return _terminal_result(record)

    lifecycle_lease = None
    host_lease = None
    operation_stack = None
    operation_context = None
    try:
        from contextlib import ExitStack

        from daecore.operations.contract import Initiator
        from daecore.operations.runtime import operation_scope

        operation_stack = ExitStack()
        operation_context = operation_stack.enter_context(operation_scope(
            'daecore.cli.uninstall.system',
            initiator=Initiator.RECOVERY,
            trace_routine_lifecycle=False,
            trace_failures=False,
        ))
        lifecycle_attempt = acquire_lifecycle_lease(
            LifecycleMode.MAINTENANCE,
            operation='uninstall-recovery',
        )
        lifecycle_lease = lifecycle_attempt.lease
        if lifecycle_lease is None:
            return RecoveryResult(
                RecoveryStatus.PENDING,
                False,
                lifecycle_attempt.decision.reason,
                record.transaction_id,
                record.disposition,
            )
        host_attempt = acquire_host_config_lease(
            operation='uninstall-recovery',
        )
        host_lease = host_attempt.lease
        if host_lease is None:
            return RecoveryResult(
                RecoveryStatus.PENDING,
                False,
                host_attempt.decision.reason,
                record.transaction_id,
                record.disposition,
            )
        if not operation_context.acquire_exclusive_admission(timeout_sec=30.0):
            return RecoveryResult(
                RecoveryStatus.PENDING,
                False,
                'active operations did not release admission for uninstall recovery',
                record.transaction_id,
                record.disposition,
            )
        operation_context._set_offline_phase('cutover')

        # Another process may have completed the transaction while this one
        # waited for the lease. Re-read under authority before transitioning.
        record = _load_matching(record.transaction_id)
        if record.phase == 'complete':
            return _terminal_result(record)
        if record.phase == 'prepared':
            completed = complete_uninstall_transaction(
                record.transaction_id,
                disposition='rolled_back',
            )
            return _terminal_result(completed, applied=True)
        if record.phase not in _RECOVERABLE_PHASES:
            raise TransactionIntegrityError(
                f'cannot recover uninstall phase {record.phase!r}',
            )
        record = _publish_transition(
            record.transaction_id,
            phase='applying',
            disposition='recovery_required',
            last_error=None,
        )

        def checkpoint(step: str) -> None:
            mark_uninstall_step(record.transaction_id, step)

        run = executor or _default_executor
        rc, detail = run(record, checkpoint)
        if rc != 0:
            fail_uninstall_transaction(record.transaction_id, reason=detail)
            return RecoveryResult(
                RecoveryStatus.FAILED,
                False,
                detail,
                record.transaction_id,
                'recovery_required',
            )
        _publish_transition(
            record.transaction_id,
            phase='verifying',
            disposition='recovery_required',
        )
        disposition = 'purged' if bool(record.intent.get('purge')) else 'uninstalled'
        completed = complete_uninstall_transaction(
            record.transaction_id,
            disposition=disposition,
        )
        return _terminal_result(completed, applied=True)
    except Exception as exc:  # noqa: BLE001 - recovery must stay structured
        reason = exception_text.reason(exc)
        try:
            # Only the lifecycle-lease holder writes; another owner may hold the record.
            if lifecycle_lease is not None and record.phase != 'prepared':
                fail_uninstall_transaction(record.transaction_id, reason=reason)
        except Exception:  # noqa: BLE001 - preserve the primary failure
            pass
        return RecoveryResult(
            RecoveryStatus.FAILED,
            False,
            reason,
            record.transaction_id,
            'recovery_required',
            fault=lock_fault(exc),
        )
    finally:
        if operation_stack is not None:
            operation_stack.close()
        if host_lease is not None:
            host_lease.release()
        if lifecycle_lease is not None:
            lifecycle_lease.release()


def retained_home_conflict(record: UninstallTransaction | None, target: Path) -> bool:
    """A purge forgets the old location. A retained store must be reopened in its own home."""
    return (record is not None and record.phase == 'complete' and record.disposition == 'uninstalled'
            and target.resolve() != Path(record.intent['system_home']))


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
        and record.phase == 'complete'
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
    'INSTALL_TRANSACTION_ENV_VAR',
    'RecoveryResult',
    'RecoveryStatus',
    'clear_completed_uninstall',
    'completed_uninstall_allows_install_start',
    'inspect_uninstall_transaction',
    'recover_uninstall_transaction',
    'retained_home_conflict',
    'uninstall_blocks_startup',
]
