"""Protect approved uninstall execution and verify committed recovery."""
from __future__ import annotations

import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path

from daecore import file_probe
from daecore._exclusive_lock import lock_fault
from daecore.term import diagnostic_text, reason

from . import uninstall_types as types
from ._uninstall_removal import RemovalExecution
from ._uninstall_runtime import launcher_removes_runtime, remove_root

RECHECKING = 'Checking that nothing changed'


def execute_uninstall(
    plan: types.ApprovedUninstallPlan, *,
    checkpoint: Callable[[str], None] | None = None,
    completed_steps: tuple[str, ...] = (),
    on_notice: Callable[[types.UninstallNotice], None] | None = None,
    leave_runtime: bool = False,
) -> types.UninstallResult:
    """Apply frozen intent, with the same ordering during command and recovery.

    Only the uninstall command leaves the runtime: its launcher is told what to
    do by the exit status, which a recovery inside another command cannot send.
    """
    return RemovalExecution(plan, checkpoint, completed_steps, on_notice, leave_runtime).run()


def recover_committed_uninstall(record, checkpoint, *, leave_runtime=False, on_notice=None):
    """Apply and verify one committed external uninstall journal.

    Recovery is intentionally quiet: guarded callers such as ``serve`` emit
    one structured recovery result, not an interleaving of human uninstall
    chrome. The journal contains no host payload bytes; reconstruction uses
    the frozen pre/post hashes and fails closed on any third state.
    """

    from daecore.daemon.uninstall_transaction import (
        reconstruct_host_plan,
        verify_store_terminal_states,
    )

    intent = record.intent
    try:
        items = reconstruct_host_plan(intent)
        purge = bool(intent['purge'])
        system_home = Path(str(intent['system_home']))
        manifest = intent['manifest']
        if not isinstance(manifest, dict):
            raise ValueError('manifest intent is not an object')
        from daecore.security.key_material import (
            credential_backend_available,
            key_deletion_plan_from_dict,
        )
        from daecore.setup.uninstall_bundle_proof import bundle_unchanged, prove_bundle_adoptable

        frozen_key_plan = None
        frozen_store_targets = tuple(
            Path(str(target['physical_path']))
            for target in intent['store_targets']
        )
        if purge:
            from daecore.security.key_material import load_home_id

            # A home whose identity is already gone may be this one partly purged; another identity is
            # another installation, and nothing in its folder is part of what was approved.
            current_home_id = load_home_id(create=False, home=system_home)
            if current_home_id is not None and current_home_id != intent['home_id']:
                raise ValueError(
                    f'{system_home} now holds another Daecore installation; '
                    'move it elsewhere, then run the command again'
                )
            frozen_key_plan = key_deletion_plan_from_dict(
                intent['key_deletion'], home=system_home,
            )
            if frozen_key_plan.refused:
                raise ValueError(frozen_key_plan.refusal)
            if (
                frozen_key_plan.requires_credential_backend
                and not credential_backend_available()
                and 'payload-removed' not in record.completed_steps
            ):
                raise ValueError(
                    'the credential store is unavailable; encrypted payload '
                    'was left in place for a safe retry'
                )
        else:
            current_bundle_proof = prove_bundle_adoptable(system_home)
            if not bundle_unchanged(intent['bundle_proof'], current_bundle_proof):
                raise ValueError(
                    'the preserved memory bundle diverged from the committed proof'
                )
    except Exception as exc:  # noqa: BLE001 - corrupt journals fail closed
        return 1, f'cannot reconstruct committed uninstall intent: {exc}'

    result = execute_uninstall(
        types.ApprovedUninstallPlan(
            items=tuple(items), dry_run=False, purge=purge, system_home=system_home,
            frozen_record_count=manifest.get('record_count'),
            frozen_manifest_version=str(manifest.get('version') or 'unknown'),
            frozen_manifest_created_at=str(manifest.get('created_at') or ''),
            frozen_key_plan=frozen_key_plan, frozen_store_targets=frozen_store_targets,
        ),
        checkpoint=checkpoint, completed_steps=record.completed_steps, on_notice=on_notice,
        leave_runtime=leave_runtime,
    )
    if not result.success:
        if purge:
            stores_ok, stores_detail = verify_store_terminal_states(intent)
            if not stores_ok:
                return 1, stores_detail
        return 1, 'committed uninstall apply did not converge'

    return _verify_recovery_postconditions(intent, system_home, purge, manifest, leave_runtime)


def recover_before_uninstall(system_home: Path, *, on_notice=None):
    """Converge an interrupted uninstall from the uninstall command itself.

    Unlike a recovery inside another command, this one can leave the runtime to
    its launcher, so a retry does not delete the code it is still running.
    ``on_notice`` learns only which work starts; the recovery's result says the rest.
    """

    def starting(notice: types.UninstallNotice) -> None:
        if on_notice is not None and notice.level == 'now':
            on_notice(notice)

    from daecore.daemon.uninstall_transaction import recover_uninstall_transaction

    return recover_uninstall_transaction(executor=partial(
        recover_committed_uninstall, leave_runtime=launcher_removes_runtime(system_home / 'runtime'),
        on_notice=starting,
    ))


def _verify_recovery_postconditions(intent, system_home, purge, manifest, leave_runtime=False):
    import json

    from daecore.daemon.uninstall_transaction import (
        verify_host_postimages,
        verify_store_terminal_states,
    )
    from daecore.paths import memory_store_dirs
    from daecore.setup.uninstall_home import reduce_home_to_bundle
    from daecore.setup.uninstall_manifest import BUNDLE_MANIFEST_FILENAME, MANIFEST_SCHEMA

    hosts_ok, hosts_detail = verify_host_postimages(intent)
    if not hosts_ok:
        return 1, hosts_detail
    if purge:
        if file_probe.path_exists(system_home) and not (
                leave_runtime and [entry.name.casefold() for entry in system_home.iterdir()] == ['runtime']):
            return 1, f'purge postcondition failed: {system_home} still exists'
        stores_ok, stores_detail = verify_store_terminal_states(intent)
        if not stores_ok:
            return 1, stores_detail
        try:
            store_residue = [
                path for path in memory_store_dirs(system_home) if file_probe.path_exists(path)
            ]
        except OSError as exc:
            return 1, f'cannot verify memory store purge: {exc}'
        if store_residue:
            return 1, 'purge postcondition failed: a memory store still exists'
        return 0, 'purge postconditions verified'

    manifest_path = system_home / BUNDLE_MANIFEST_FILENAME
    try:
        actual_manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        return 1, f'orphaned bundle manifest is not verifiable: {exc}'
    expected_manifest = {
        'schema': MANIFEST_SCHEMA,
        'daecore_version': str(manifest.get('version') or 'unknown'),
        'created_at': str(manifest.get('created_at') or ''),
        'record_count': manifest.get('record_count'),
    }
    if actual_manifest != expected_manifest:
        return 1, 'orphaned bundle manifest diverged from committed intent'
    reduction_probe = reduce_home_to_bundle(
        system_home,
        dry_run=True,
        remove_runtime=lambda path: remove_root(path, dry_run=True, leave_for_launcher=leave_runtime),
    )
    residual = [
        report for report in reduction_probe
        if report.status in {'removed', 'error'}
    ]
    if residual:
        return 1, 'uninstall postcondition failed: non-bundle home residue remains'
    return 0, 'uninstalled bundle postconditions verified'


def run_approved_uninstall(
    apply_plan: types.ApprovedUninstallPlan,
    transaction_intent: dict,
    *,
    home_safety,
    bundle_proof=None,
    on_notice: Callable[[types.UninstallNotice], None] | None = None,
) -> types.UninstallResult:
    """Own exclusion, revalidation, durable commitment and final verification.

    Approval belongs to the caller. All leases live outside the removable home
    and remain held through execution's final notices and verification. A
    committed journal remains authoritative if execution is interrupted. Once a
    purge has completed and released its leases, it removes the control
    directories' lock files too; only the purge record remains.
    """
    result = _run_under_exclusion(
        apply_plan, transaction_intent, home_safety=home_safety, bundle_proof=bundle_proof, on_notice=on_notice,
    )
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


def _run_under_exclusion(
    apply_plan: types.ApprovedUninstallPlan,
    transaction_intent: dict,
    *,
    home_safety,
    bundle_proof=None,
    on_notice: Callable[[types.UninstallNotice], None] | None = None,
) -> types.UninstallResult:
    from contextlib import ExitStack

    from daecore import exit_codes

    if apply_plan.dry_run:
        raise ValueError('a preview cannot start an uninstall transaction')
    purge = apply_plan.purge
    result_detail = 'uninstall did not reach final verification'

    def notify(level, label, *, detail='', error_stream=False, persistent=False):
        if on_notice is not None:
            on_notice(types.UninstallNotice(level, label, detail, error_stream, persistent))

    def starting(label):
        if on_notice is not None:
            on_notice(types.starting(label))

    from daecore.daemon.uninstall_transaction import (
        begin_uninstall_transaction,
        commit_uninstall_transaction,
        complete_uninstall_transaction,
        fail_uninstall_transaction,
        mark_uninstall_step,
        verify_host_postimages,
        verify_store_terminal_states,
    )

    operation = 'purge' if purge else 'uninstall'
    starting(RECHECKING)
    with ExitStack() as resources:
        refused = _acquire_exclusion(resources, operation)
        if refused is not None:
            return refused
        transaction = None
        operation_context = None
        held_admission_lease = None
        bound_admission = False
        try:
            # Full-system removal is an OFFLINE operation: hold the exclusive
            # admission lease across the destructive window so no new store,
            # index, or host operation is admitted while the home is being
            # taken apart. Live holders finish first (the acquire waits for
            # them); afterwards ordinary admissions refuse with a retryable
            # after-maintenance decision until this process completes or the
            # journal-led recovery converges. Under CLI dispatch the admitted
            # `uninstall.system` context is offline-postured and the lease is
            # bound to it; a direct handler call without that context still
            # gets the identical cross-process exclusion.
            from daecore.operations.context import current_operation_context
            from daecore.operations.contract import Posture as _Posture
            from daecore.operations.lease import (
                acquire_operation_admission_lease,
            )

            operation_context = current_operation_context()
            held_admission_lease = acquire_operation_admission_lease(
                exclusive=True,
                timeout_sec=30.0,
                on_wait=lambda: starting('Waiting for active Daecore work to finish'),
            )
            starting(RECHECKING)
            if held_admission_lease is None:
                result_detail = 'active installation operations did not release admission for uninstall'
                return types.UninstallResult(False, result_detail)
            if (
                operation_context is not None
                and operation_context.descriptor.minimum_posture
                is _Posture.OFFLINE
            ):
                try:
                    operation_context.bind_admission_lease(
                        held_admission_lease,
                    )
                except BaseException:
                    held_admission_lease.release()
                    held_admission_lease = None
                    raise
                held_admission_lease = None
                bound_admission = True
            # The leases close the last plan/apply race. Revalidate once more
            # under authority, then durably publish prepared -> committed before
            # the daemon stop or first host write.
            refused = _revalidate_approved_plan(apply_plan, home_safety, bundle_proof, notify)
            if refused is not None:
                return refused
            transaction = begin_uninstall_transaction(transaction_intent)
            transaction = commit_uninstall_transaction(transaction)
            if bound_admission:
                # The durably committed journal is this operation's cutover
                # boundary: authoritative destruction is now sanctioned.
                operation_context._set_offline_phase('cutover')

            def checkpoint(step: str) -> None:
                assert transaction is not None
                mark_uninstall_step(transaction.transaction_id, step)

            applied = execute_uninstall(
                apply_plan, checkpoint=checkpoint, on_notice=on_notice,
                leave_runtime=launcher_removes_runtime(apply_plan.system_home / 'runtime'),
            )
            apply_rc = exit_codes.OK if applied.success else exit_codes.FAILED
            starting('Checking the result')
            if apply_rc == 0:
                hosts_ok, hosts_detail = verify_host_postimages(transaction_intent)
                if not hosts_ok:
                    apply_rc = exit_codes.FAILED
                    notify('fail', 'Host postcondition', detail=hosts_detail, error_stream=True)
            if apply_rc == 0 and purge:
                stores_ok, stores_detail = verify_store_terminal_states(transaction_intent)
                if not stores_ok:
                    apply_rc = exit_codes.FAILED
                    notify('fail', 'Store postcondition', detail=stores_detail, error_stream=True)
            if apply_rc == 0:
                disposition = 'purged' if purge else 'uninstalled'
                complete_uninstall_transaction(
                    transaction.transaction_id,
                    disposition=disposition,
                )
            else:
                fail_uninstall_transaction(
                    transaction.transaction_id,
                    reason='uninstall apply or final verification failed',
                )
            runtime_left = apply_rc == exit_codes.OK and applied.runtime_left
            # The launcher removes the runtime this process runs on once it exits.
            result_detail = (
                ("Daecore home and memory removed; the folder itself goes once this command exits"
                 if runtime_left else 'Daecore home and memory removed') if purge and apply_rc == 0
                else 'only your encrypted memory remains in this folder'
                + (' once this command exits' if runtime_left else '')
                if apply_rc == 0 else 'the final check found something left behind'
            )
            return types.UninstallResult(apply_rc == exit_codes.OK, result_detail, runtime_left=runtime_left)
        except Exception as exc:  # noqa: BLE001 - journal keeps post-commit state recoverable
            _retain_failed_transaction(transaction, exc)
            if lock_fault(exc) is not None:
                raise  # A lock fault is the operator's to repair; the command boundary reports it.
            notify('fail', 'Uninstall transaction',
                   detail=reason(exc), error_stream=True)
            return types.UninstallResult(False, 'uninstall did not complete; rerun to recover')
        finally:
            if bound_admission:
                operation_context.release_admission_lease()
            elif held_admission_lease is not None:
                held_admission_lease.release()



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


def _revalidate_approved_plan(apply_plan, home_safety, bundle_proof, notify):
    from daecore.setup.uninstall import validate_uninstall_plan
    from daecore.setup.uninstall_home import revalidate_home_safety

    items = apply_plan.items
    system_home = apply_plan.system_home
    frozen_key_plan = apply_plan.frozen_key_plan
    frozen_system_home_safety = home_safety
    frozen_bundle_proof = bundle_proof
    result_detail = 'uninstall did not reach final verification'
    locked_stale = validate_uninstall_plan(items)
    if locked_stale:
        detail = '; '.join(
            f'{failure.item.target_path}: {failure.detail}'
            for failure in locked_stale
        )
        notify('fail', 'Approved uninstall plan is stale', detail=detail, error_stream=True)
        return types.UninstallResult(False, result_detail)
    locked_home_refusals = []
    for label, proof in (('system home', frozen_system_home_safety),):
        if proof is None:
            continue
        refusal = revalidate_home_safety(proof)
        if refusal is not None:
            locked_home_refusals.append(f'{label}: {refusal}')
    if locked_home_refusals:
        notify('fail', 'Approved uninstall home is stale', detail='; '.join(locked_home_refusals), error_stream=True)
        result_detail = 'approved home identity changed; nothing was removed'
        return types.UninstallResult(False, result_detail)
    if frozen_key_plan is not None:
        from daecore.security.key_material import revalidate_key_deletion_plan

        key_refusal = revalidate_key_deletion_plan(
            frozen_key_plan, home=system_home,
        )
        if key_refusal is not None:
            notify('fail', 'Approved key plan is stale', detail=f'{key_refusal}; nothing was removed', error_stream=True)
            result_detail = 'approved key material changed; nothing was removed'
            return types.UninstallResult(False, result_detail)
    if frozen_bundle_proof is not None:
        from daecore.setup.uninstall_bundle_proof import bundle_unchanged, prove_bundle_adoptable

        try:
            locked_bundle_proof = prove_bundle_adoptable(system_home)
        except (OSError, RuntimeError, ValueError) as exc:
            notify('fail', 'Memory bundle changed before uninstall', detail=f'{exc}; nothing was removed', error_stream=True)
            result_detail = 'the approved memory bundle is no longer adoptable'
            return types.UninstallResult(False, result_detail)
        if not bundle_unchanged(frozen_bundle_proof, locked_bundle_proof):
            notify('fail', 'Approved memory bundle is stale', detail='the store changed after approval; nothing was removed', error_stream=True)
            result_detail = 'approved memory bundle changed; nothing was removed'
            return types.UninstallResult(False, result_detail)


def _retain_failed_transaction(transaction, exc):
    from daecore.daemon.uninstall_transaction import fail_uninstall_transaction

    if transaction is not None:
        try:
            from daecore.daemon.uninstall_transaction import (
                read_uninstall_transaction,
            )

            current_transaction = read_uninstall_transaction()
            if (
                current_transaction is not None
                and current_transaction.transaction_id == transaction.transaction_id
                and current_transaction.phase != 'prepared'
            ):
                fail_uninstall_transaction(
                    transaction.transaction_id,
                    reason=diagnostic_text(exc),
                )
        except Exception:  # noqa: BLE001 - retain the primary failure
            pass
