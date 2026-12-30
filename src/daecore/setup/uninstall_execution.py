"""Run one approved uninstall under every lease it needs."""
from __future__ import annotations

import sys
from collections.abc import Callable
from contextlib import ExitStack
from functools import partial
from pathlib import Path

from daecore._exclusive_lock import lock_fault
from daecore.term import diagnostic_text, reason

from . import uninstall_types as types
from ._uninstall_removal import RemovalExecution
from ._uninstall_runtime import launcher_removes_runtime

RECHECKING = 'Checking that nothing changed'
NOTHING_REMOVED = 'nothing was removed'
UNINSTALL_STOPPED = 'part of Daecore is removed; `daecore uninstall` shows what is left and finishes it'
PURGE_STOPPED = ('the purge is not finished; `daecore uninstall --purge` finishes it, and `daecore uninstall` keeps your '
                 'memory if all of it is still there')


def execute_uninstall(
    plan: types.ApprovedUninstallPlan, *,
    checkpoint: Callable[[str], None] | None = None,
    on_notice: Callable[[types.UninstallNotice], None] | None = None,
    leave_runtime: bool = False,
) -> types.UninstallResult:
    return RemovalExecution(plan, checkpoint, on_notice, leave_runtime).run()


def run_approved_uninstall(
    apply_plan: types.ApprovedUninstallPlan,
    transaction_intent: dict,
    *,
    home_safety,
    bundle_proof=None,
    earlier=None,
    on_notice: Callable[[types.UninstallNotice], None] | None = None,
) -> types.UninstallResult:
    """Own exclusion, revalidation, durable commitment and final verification.

    Approval belongs to the caller. All leases live outside the removable home
    and remain held through execution's final notices and verification.
    ``earlier`` is the stopped uninstall that the person saw and this one takes
    over. Once a purge has completed and released its leases, it removes the
    control directories' lock files too; only the purge record remains.
    """
    if apply_plan.dry_run:
        raise ValueError('a preview cannot start an uninstall transaction')
    result = _ApprovedRun(
        apply_plan, transaction_intent, home_safety=home_safety, bundle_proof=bundle_proof, earlier=earlier,
        on_notice=on_notice,
    ).run()
    if apply_plan.purge and result.success:
        finish_purge(runtime_left=result.runtime_left, on_notice=on_notice)
    return result


def finish_purge(*, runtime_left: bool, on_notice=None) -> None:
    """Remove what outlives the home: lock files, then its location record and the managed Python this process runs on.

    A launcher waiting outside the runtime does the second part instead, once the home is gone: while
    the runtime is left, the record must still lead the next command to this home.
    """
    remove_lock_files_after_purge(on_notice=on_notice)
    if not runtime_left:
        _forget_location(on_notice)
        from _daecore_entry import remove_managed_python

        if on_notice is not None:
            on_notice(types.starting('Deleting the program files'))
        left = remove_managed_python(Path(sys.base_prefix))
        if left and on_notice is not None:
            on_notice(types.UninstallNotice(
                'warn', 'Private installation files remain', f'{left}; delete it once nothing is using it', False, True,
            ))


def _forget_location(on_notice) -> None:
    """Remove the record of where the purged home was, so a later setup starts at the default folder.

    This process goes on resolving the purged home through its own environment, so nothing it
    still writes lands in the default folder instead.
    """
    import os

    from daecore import home_pointer
    from daecore.paths import home

    try:
        purged = home()
        os.environ[home_pointer.HOME_ENV_VAR] = str(purged)
        home_pointer.forget_home(purged)
    except (OSError, RuntimeError) as exc:
        if on_notice is not None:
            on_notice(types.UninstallNotice(
                'warn', 'Location record remains', f'{reason(exc)}; delete it before setting Daecore up again',
                False, True,
            ))


def remove_lock_files_after_purge(
    *, on_notice: Callable[[types.UninstallNotice], None] | None = None,
) -> None:
    """Remove the control directories' released lock files once a purge has completed.

    Files still in use, or a directory that cannot be read, become a warning;
    the purge has succeeded either way.
    """
    from daecore.lifecycle_gate import LifecycleGateError, remove_released_lock_files

    try:
        cleanup = remove_released_lock_files()
    except (OSError, LifecycleGateError) as exc:
        detail = f'the control directory could not be read: {reason(exc)}'
    else:
        if not cleanup.in_use:
            return
        names = ', '.join(cleanup.in_use)
        detail = (f'{names} stayed because it is still in use' if len(cleanup.in_use) == 1
                  else f'{names} stayed because they are still in use')
    if on_notice is not None:
        on_notice(types.UninstallNotice('warn', 'Lock files remain', detail, False, True))


class _ApprovedRun:
    """The locked part of one approved uninstall, from the last check of its plan to the verified result."""

    def __init__(self, plan: types.ApprovedUninstallPlan, intent: dict, *, home_safety, bundle_proof, earlier,
                 on_notice) -> None:
        self._plan, self._intent = plan, intent
        self._home_safety, self._bundle_proof, self._earlier = home_safety, bundle_proof, earlier
        self._on_notice = on_notice
        self._transaction = None

    def _fail(self, label: str, detail: str) -> None:
        if self._on_notice is not None:
            self._on_notice(types.UninstallNotice('fail', label, detail, True))

    def _starting(self, label: str) -> None:
        if self._on_notice is not None:
            self._on_notice(types.starting(label))

    def run(self) -> types.UninstallResult:
        self._starting(RECHECKING)
        with ExitStack() as resources:
            refused = _acquire_exclusion(resources, 'purge' if self._plan.purge else 'uninstall')
            # Its release comes after the failure below is journaled.
            return refused if refused is not None else self._run_offline(resources)

    def _run_offline(self, resources: ExitStack) -> types.UninstallResult:
        try:
            cutover = self._admit(resources)
            if cutover is None:
                return types.UninstallResult(
                    False, 'active installation operations did not release admission for uninstall')
            self._starting(RECHECKING)
            # The leases close the last plan/apply race. Revalidate once more
            # under authority, then durably publish prepared -> committed before
            # the daemon stop or first host write.
            refused = self._revalidate()
            if refused is not None:
                return refused
            self._commit()
            # The durably committed journal is this operation's cutover
            # boundary: authoritative destruction is now sanctioned.
            cutover()
            return self._apply()
        except KeyboardInterrupt:
            raise KeyboardInterrupt(self._close_attempt('interrupted')) from None
        except Exception as exc:  # noqa: BLE001 - the record keeps what this attempt left undone
            left = self._close_attempt(diagnostic_text(exc))
            if lock_fault(exc) is not None:
                raise  # A lock fault is the operator's to repair; the command boundary reports it.
            self._fail('Uninstall stopped', reason(exc))
            return types.UninstallResult(False, left)

    def _close_attempt(self, why: str) -> str:
        """End the record of an attempt that stopped, and say what the person has to know about it."""
        from daecore.daemon.uninstall_transaction import (
            fail_uninstall_transaction,
            read_uninstall_transaction,
            undo_uninstall_transaction,
        )

        if self._transaction is None:
            return NOTHING_REMOVED
        try:
            # What an earlier uninstall removed stays removed, so only a first attempt can be undone.
            if self._earlier is None and not read_uninstall_transaction().completed_steps:
                undo_uninstall_transaction(self._transaction.transaction_id)
                return NOTHING_REMOVED
            fail_uninstall_transaction(self._transaction.transaction_id, reason=why)
        except Exception:  # noqa: BLE001 - the attempt's own failure is what the person must see
            pass
        return PURGE_STOPPED if self._plan.purge else UNINSTALL_STOPPED

    def _admit(self, resources: ExitStack) -> Callable[[], None] | None:
        """Hold the exclusive admission lease until ``resources`` closes; ``None`` when others keep it.

        Full-system removal is an OFFLINE operation, so no new store, index, or host operation is
        admitted while the home is being taken apart. Live holders finish first (the acquire waits
        for them); afterwards ordinary admissions refuse with a retryable after-maintenance decision
        until this process or a later uninstall finishes. Under CLI dispatch the
        admitted `uninstall.system` context is offline-postured and the lease is bound to it; a
        direct handler call without that context still gets the identical cross-process exclusion.
        Returns what tells that context that the destruction begins.
        """
        from daecore.operations.context import current_operation_context
        from daecore.operations.contract import Posture
        from daecore.operations.lease import acquire_operation_admission_lease

        context = current_operation_context()
        lease = acquire_operation_admission_lease(
            exclusive=True,
            timeout_sec=30.0,
            on_wait=lambda: self._starting('Waiting for active Daecore work to finish'),
        )
        if lease is None:
            return None
        if context is None or context.descriptor.minimum_posture is not Posture.OFFLINE:
            resources.callback(lease.release)
            return lambda: None
        try:
            context.bind_admission_lease(lease)
        except BaseException:
            lease.release()
            raise
        resources.callback(context.release_admission_lease)
        return partial(context._set_offline_phase, 'cutover')

    # --- the plan, checked again under the leases

    def _revalidate(self) -> types.UninstallResult | None:
        for changed in (self._earlier_changed, self._agent_files_changed, self._home_changed, self._keys_changed,
                        self._memory_changed):
            found = changed()
            if found is not None:
                label, detail, result_detail = found
                self._fail(label, detail)
                return types.UninstallResult(False, result_detail)
        return None

    def _earlier_changed(self) -> tuple[str, str, str] | None:
        """This run replaces the record of a stopped uninstall, so it must be the one the person saw."""
        from daecore.setup.uninstall_earlier import earlier_uninstall

        if earlier_uninstall() == self._earlier:
            return None
        return ('Another uninstall ran meanwhile', 'nothing was removed', 'the earlier uninstall changed after approval')

    def _agent_files_changed(self) -> tuple[str, str, str] | None:
        from daecore.setup.uninstall import validate_uninstall_plan

        stale = validate_uninstall_plan(self._plan.items)
        if not stale:
            return None
        detail = '; '.join(f'{failure.item.target_path}: {failure.detail}' for failure in stale)
        return 'Approved uninstall plan is stale', detail, 'uninstall did not reach final verification'

    def _home_changed(self) -> tuple[str, str, str] | None:
        from daecore.setup.uninstall_home import revalidate_home_safety

        refusal = revalidate_home_safety(self._home_safety) if self._home_safety is not None else None
        if refusal is None:
            return None
        return ('Approved uninstall home is stale', f'system home: {refusal}',
                'approved home identity changed; nothing was removed')

    def _keys_changed(self) -> tuple[str, str, str] | None:
        if self._plan.frozen_key_plan is None:
            return None
        from daecore.security.key_material import revalidate_key_deletion_plan

        refusal = revalidate_key_deletion_plan(self._plan.frozen_key_plan, home=self._plan.system_home)
        if refusal is None:
            return None
        return ('Approved key plan is stale', f'{refusal}; nothing was removed',
                'approved key material changed; nothing was removed')

    def _memory_changed(self) -> tuple[str, str, str] | None:
        if self._bundle_proof is None:
            return None
        from daecore.setup.uninstall_bundle_proof import bundle_unchanged, prove_bundle_adoptable

        try:
            current = prove_bundle_adoptable(self._plan.system_home)
        except (OSError, RuntimeError, ValueError) as exc:
            return ('Memory bundle changed before uninstall', f'{exc}; nothing was removed',
                    'the approved memory bundle is no longer adoptable')
        if bundle_unchanged(self._bundle_proof, current):
            return None
        return ('Approved memory bundle is stale', 'the store changed after approval; nothing was removed',
                'approved memory bundle changed; nothing was removed')

    # --- the journaled removal

    def _commit(self) -> None:
        from daecore.daemon.uninstall_transaction import (
            begin_uninstall_transaction,
            commit_uninstall_transaction,
        )

        self._transaction = begin_uninstall_transaction(self._intent)
        self._transaction = commit_uninstall_transaction(self._transaction)

    def _checkpoint(self, step: str) -> None:
        from daecore.daemon.uninstall_transaction import mark_uninstall_step

        mark_uninstall_step(self._transaction.transaction_id, step)

    def _apply(self) -> types.UninstallResult:
        from daecore.daemon.uninstall_transaction import complete_uninstall_transaction

        purge = self._plan.purge
        applied = execute_uninstall(
            self._plan, checkpoint=self._checkpoint, on_notice=self._on_notice,
            leave_runtime=launcher_removes_runtime(self._plan.system_home / 'runtime'),
        )
        self._starting('Checking the result')
        if not (applied.success and self._verified()):
            return types.UninstallResult(False, self._close_attempt('uninstall apply or final verification failed'))
        complete_uninstall_transaction(self._transaction.transaction_id)
        return types.UninstallResult(True, _what_remains(purge, applied.runtime_left), runtime_left=applied.runtime_left)

    def _verified(self) -> bool:
        from daecore.setup.uninstall_intent import (
            verify_host_postimages,
            verify_store_terminal_states,
        )

        checks = [('Host postcondition', verify_host_postimages)]
        if self._plan.purge:
            checks.append(('Store postcondition', verify_store_terminal_states))
        for label, verify in checks:
            verified, detail = verify(self._intent)
            if not verified:
                self._fail(label, detail)
                return False
        return True


def _what_remains(purge: bool, runtime_left: bool) -> str:
    """The verdict's note. The launcher removes the runtime this process runs on once it exits."""
    if purge:
        return 'Daecore home and memory removed' + (
            '; the folder itself goes once this command exits' if runtime_left else '')
    return 'only your encrypted memory remains in this folder' + (' once this command exits' if runtime_left else '')


def _acquire_exclusion(resources, operation):
    from daecore.lifecycle_gate import (
        LifecycleGateError,
        LifecycleMode,
        acquire_host_config_lease,
        acquire_lifecycle_lease,
    )
    from daecore.relay_support.protocol import maintenance_refusal

    lifecycle_lease = None
    host_lease = None
    try:
        lifecycle_attempt = acquire_lifecycle_lease(
            LifecycleMode.MAINTENANCE,
            operation=operation,
        )
        lifecycle_lease = lifecycle_attempt.lease
        if lifecycle_lease is None:
            refusal_payload = maintenance_refusal(**lifecycle_attempt.decision.as_dict())
            result_detail = 'another lifecycle operation owns the control plane'
            return types.UninstallResult(False, result_detail, refusal=refusal_payload)
        resources.callback(lifecycle_lease.release)
        host_attempt = acquire_host_config_lease(operation=operation)
        host_lease = host_attempt.lease
        if host_lease is not None:
            resources.callback(host_lease.release)
    except (LifecycleGateError, OSError) as exc:
        if lock_fault(exc) is not None:
            raise  # A lock fault is the operator's to repair; the command boundary reports it.
        refusal_payload = maintenance_refusal(
            operation=operation,
            reason=f'lifecycle control unavailable: {reason(exc)}',
        )
        result_detail = 'maintenance exclusion could not be acquired'
        return types.UninstallResult(False, result_detail, refusal=refusal_payload)
    if host_lease is None:
        refusal_payload = {
            'kind': 'daecore.lifecycle.host-config', **host_attempt.decision.as_dict(),
        }
        result_detail = 'another host writer owns the control plane'
        return types.UninstallResult(False, result_detail, refusal=refusal_payload)
