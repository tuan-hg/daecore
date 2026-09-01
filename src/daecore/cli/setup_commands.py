"""Setup, install, and uninstall CLI commands.

Corpus policy lives in the global configuration authority
(`~/.daecore/daecore.toml`): workspace stanzas declare sources, convention
discovery covers the rest, and repository-local configuration files are
inert. Install never writes a repository file; the user-facing `init` verb
and its autodetect-scaffold helpers were removed accordingly.
"""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import term
from daecore.cli import data


def _delegated_argv(subcommand: str, args) -> list[str]:
    """Build argv for a delegated parser from the raw invocation tail."""
    del args
    try:
        idx = sys.argv.index(subcommand)
    except ValueError:
        argv = []
    else:
        argv = list(sys.argv[idx + 1:])
        if argv and argv[0] == '--':
            argv = argv[1:]
    return argv


def cmd_setup(args):
    """Delegate to `daecore.setup.cli` so the host-wiring CLI lives in its own module."""
    from daecore.setup.cli import main as setup_main
    return setup_main(_delegated_argv('setup', args))


def cmd_install(args):
    """Delegate to `daecore.setup.install` — one-shot bootstrap of the whole flow."""
    from daecore.setup.install import main as install_main
    return install_main(_delegated_argv('install', args))


def _remove_runtime_root(runtime_root: Path, *, dry_run: bool):
    """Remove `~/.daecore/runtime/` -- every side-by-side venv plus the
    `current`/`current.rollback` pointers.

    On Windows the CURRENTLY-RUNNING process may itself be executing out of
    a runtime venv (`daecore uninstall` invoked via `runtime/current` rather
    than the pipx seed venv); the busy interpreter file cannot be unlinked
    while this process holds it open. Removal is best-effort and never
    raises for that case -- whatever survives is reported back as a `warn`
    status with a hint to finish via `pipx uninstall daecore`, so the rest
    of uninstall still completes instead of crashing.
    """
    from daecore.setup.uninstall import UninstallItem, UninstallReport

    item = UninstallItem(
        target_path=runtime_root,
        kind='remove-runtime-root',
        rationale='Side-by-side runtime venvs (daecore-<version>/, current, current.rollback)',
    )
    if not runtime_root.exists():
        return UninstallReport(item=item, status='noop', detail=f'{runtime_root} absent')
    if dry_run:
        return UninstallReport(
            item=item, status='removed', detail=f'dry-run: would remove {runtime_root}',
        )
    from daecore.daemon.update import _safe_remove_tree
    _safe_remove_tree(runtime_root)
    if not runtime_root.exists():
        return UninstallReport(item=item, status='removed', detail=f'removed {runtime_root}')
    return UninstallReport(
        item=item, status='warn',
        detail=(
            f'{runtime_root} partially removed -- a runtime venv is still in use '
            '(likely the one this process is running from). Run `pipx uninstall '
            'daecore` to finish removing the seed venv, then delete any remaining '
            '`daecore-*` folders under it by hand if needed.'
        ),
    )


def _confirm_uninstall(
    *,
    purge: bool,
    home_path: Path,
    assume_yes: bool,
    confirm_purge: str | None,
    dry_run: bool,
):
    """Interactive gate for `daecore uninstall`; return an exit code to abort
    or None to proceed. Both paths are destructive now — the default removes
    the whole system and keeps only the decryptable memory bundle; `--purge`
    additionally destroys that bundle plus the OS-keychain entries."""
    from daecore.cli import exit_codes
    from daecore.cli.approval import approve_binary, approve_typed_intent

    if purge:
        decision = approve_typed_intent(
            prompt=(
                f'daecore uninstall --purge will PERMANENTLY delete the entire '
                f'Daecore home {home_path} INCLUDING the encrypted memory store '
                'and its keys, and remove this home\'s OS-keychain entries. '
                'Nothing of this home survives. This cannot be undone.'
            ),
            expected_token='PURGE',
            assume_yes=assume_yes,
            supplied_token=confirm_purge,
            dry_run=dry_run,
            required_invocation=(
                'daecore uninstall --purge --yes --confirm-purge PURGE'
            ),
            stream=sys.stderr,
        )
        if decision.approved:
            return None
        term.step(
            'fail', 'purge approval refused', detail=decision.detail,
            stream=sys.stderr,
        )
        return decision.exit_code

    prompt = (
        'daecore uninstall will remove this entire Daecore installation — host '
        'wiring, the side-by-side runtime, the index, model caches, config/registry, and '
        'backups — keeping ONLY the encrypted memory bundle for a later `daecore install` '
        'to adopt. Proceed? [y/N] '
    )
    decision = approve_binary(
        prompt=prompt.removesuffix(' [y/N] '),
        assume_yes=assume_yes,
        dry_run=dry_run,
        stream=sys.stderr,
    )
    if decision.approved:
        return None
    if decision.detail:
        term.step(
            'fail', 'uninstall approval refused', detail=decision.detail,
            stream=sys.stderr,
        )
    return exit_codes.FAILED


def cmd_uninstall(args):
    """Render the destructive lifecycle register around uninstall/purge."""
    from daecore.operations.context import current_operation_context

    if current_operation_context() is None:
        from daecore.operations.contract import Initiator
        from daecore.operations.runtime import operation_scope

        operation_type = (
            'daecore.cli.uninstall.preview'
            if bool(getattr(args, 'dry_run', False))
            else 'daecore.cli.uninstall.system'
        )
        with operation_scope(
            operation_type,
            initiator=Initiator.CLI,
            trace_routine_lifecycle=False,
            trace_failures=False,
        ):
            return _render_uninstall_lifecycle(args)
    return _render_uninstall_lifecycle(args)


def _render_uninstall_lifecycle(args):
    """Run the already-admitted uninstall handler with one visible lifecycle."""

    with term.lifecycle('Uninstall', stream=sys.stdout) as flow:
        rc = _cmd_uninstall(args, flow=flow)
        if not flow.finished:
            flow.finish(
                'complete' if rc == 0 else 'failed',
                detail='uninstall did not reach final verification',
            )
        return rc


def _cmd_uninstall(args, *, flow):
    """Remove the entire Daecore system, preserving only the orphaned memory bundle.

    Default: stops the daemon, unwires host integration, and reduces
    `~/.daecore/` to the *orphaned memory bundle* — the encrypted store(s), the
    sealed-key material (`.keystore/`), and an `orphaned.json` manifest —
    removing everything else (the side-by-side runtime, index, model caches,
    config/registry, backups, and the assurance store). The OS keychain is
    left intact so the bundle stays decryptable, and a later `daecore install`
    auto-adopts it. `--purge` additionally deletes the bundle and this home's
    keychain entries — nothing of this home survives. Consumer chain
    dispatchers are never touched; the authority file is Daecore-home state
    and is removed.
    The running interpreter cannot delete its own venv on
    Windows, so the receipt ends with the one manual `pipx uninstall` step.
    """
    from daecore.cli import exit_codes
    from daecore.paths import home
    from daecore.security.key_material import (
        credential_backend_available,
        home_identity,
        plan_key_deletion,
    )
    from daecore.setup.merge import SetupError
    from daecore.setup.uninstall import (
        build_uninstall_plan,
        freeze_home_safety,
        preflight_home_reduction,
        resolve_uninstall_plan,
        revalidate_home_safety,
        validate_uninstall_plan,
    )

    dry_run = bool(getattr(args, 'dry_run', False))
    purge = bool(getattr(args, 'purge', False))
    skip_confirm = bool(getattr(args, 'yes', False))
    confirm_purge = getattr(args, 'confirm_purge', None)
    # Runtime, index, model caches, config, key material, and generated memory
    # have one installation root. DAECORE_HOME relocates that root wholesale;
    # the retired split-memory-home selector has no uninstall semantics.
    system_home = home()
    # A prior process may have died after committing an uninstall. Converge
    # that exact journaled intent before resolving a new plan; never layer a
    # second destructive transaction over recovery-required state.
    import json

    from daecore.daemon.uninstall_transaction import (
        RecoveryStatus,
        inspect_uninstall_transaction,
        recover_uninstall_transaction,
    )

    recovery = (
        inspect_uninstall_transaction()
        if dry_run
        else recover_uninstall_transaction()
    )
    if recovery.status in {RecoveryStatus.FAILED, RecoveryStatus.PENDING}:
        flow.stage('preflight', 'Checking prior uninstall recovery', detail='refused')
        with term.suspend_live_output(stream=sys.stderr):
            data.emit(json.dumps(recovery.as_dict(), sort_keys=True), stream=sys.stderr)
        flow.finish(
            'failed',
            detail='a prior uninstall requires recovery; no new plan was applied',
        )
        return exit_codes.FAILED
    if (
        recovery.applied
        and recovery.status is RecoveryStatus.ROLLED_BACK
    ):
        flow.stage(
            'preflight',
            'Checking prior uninstall recovery',
            detail=recovery.reason,
        )
        term.step(
            'ok',
            'prior uninstall recovery applied',
            detail=recovery.reason,
            persistent=True,
            stream=sys.stdout,
        )

    try:
        items = resolve_uninstall_plan(build_uninstall_plan())
    except (SetupError, ValueError) as exc:
        term.step('fail', 'uninstall refused', detail=str(exc), stream=sys.stderr)
        flow.finish('failed', detail='uninstall plan refused; nothing changed')
        return exit_codes.FAILED
    flow.stage(
        'resolved',
        'Resolved uninstall plan',
        detail=f'{len(items)} host item(s); '
               f'{"purge" if purge else "standard uninstall"}',
    )
    planning_failures = validate_uninstall_plan(items)
    if planning_failures:
        flow.stage('preflight', 'Validating host unwiring plan', detail='refused')
        for failure in planning_failures:
            term.step(
                'fail',
                str(failure.item.target_path),
                detail=failure.detail,
                stream=sys.stderr,
            )
        flow.finish(
            'failed',
            detail='host unwiring intent is ambiguous or unsafe; nothing was removed',
        )
        return exit_codes.FAILED

    frozen_key_plan = plan_key_deletion(home=system_home) if purge else None
    if frozen_key_plan is not None and frozen_key_plan.refused:
        flow.stage('preflight', 'Checking keychain and blast radius', detail='refused')
        term.step(
            'fail', 'key custody',
            detail=f'{frozen_key_plan.refusal} Nothing was removed.',
            stream=sys.stdout,
        )
        flow.finish(
            'failed',
            detail='key-custody preflight refused purge; nothing was removed',
        )
        return exit_codes.FAILED
    if (
        frozen_key_plan is not None
        and frozen_key_plan.requires_credential_backend
        and not credential_backend_available()
    ):
        flow.stage('preflight', 'Checking keychain and blast radius', detail='refused')
        term.step(
            'fail', 'credential store',
            detail=(
                'this purge includes an operating-system credential entry, '
                'but the credential store is not responding. Nothing was '
                'removed. Repair the credential store and retry.'
            ),
            stream=sys.stdout,
        )
        flow.finish(
            'failed',
            detail='credential-store preflight refused purge; nothing was removed',
        )
        return exit_codes.FAILED

    frozen_system_home_safety = None
    home_refusals: list[tuple[str, str]] = []
    reduction_refusal = preflight_home_reduction(system_home)
    if reduction_refusal is not None:
        home_refusals.append(('system home', reduction_refusal))
    if home_refusals:
        flow.stage('preflight', 'Planning home cleanup', detail='refused')
        for label, refusal in home_refusals:
            term.step(
                'fail',
                f'{label} preflight',
                detail=f'{refusal}. Nothing was removed.',
                stream=sys.stdout,
            )
        flow.finish(
            'failed',
            detail='home preflight refused uninstall; nothing was removed',
        )
        return exit_codes.FAILED
    try:
        frozen_system_home_safety = freeze_home_safety(
            system_home,
            include_stores=purge,
        )
    except OSError as exc:
        flow.stage('preflight', 'Checking home identity', detail='refused')
        term.step(
            'fail', 'home preflight',
            detail=(
                f'could not freeze destructive filesystem identity: '
                f'{type(exc).__name__}: {exc}. Nothing was removed.'
            ),
            stream=sys.stdout,
        )
        flow.finish(
            'failed',
            detail='home identity could not be frozen; nothing was removed',
        )
        return exit_codes.FAILED

    # Freeze every recovery-relevant value before approval. This is an
    # in-memory intent only: the external journal is not written until after
    # approval, revalidation, and lease acquisition.
    from daecore.daemon import update
    from daecore.daemon.uninstall_transaction import build_uninstall_intent
    from daecore.setup.uninstall import prove_bundle_adoptable
    from daecore.time_utils import utc_now

    frozen_bundle_proof = None
    if not purge:
        try:
            frozen_bundle_proof = prove_bundle_adoptable(system_home)
        except (OSError, RuntimeError, ValueError) as exc:
            flow.stage('preflight', 'Proving the preserved memory bundle', detail='refused')
            term.step(
                'fail', 'memory bundle',
                detail=f'{exc}. Nothing was removed.',
                stream=sys.stdout,
            )
            flow.finish(
                'failed',
                detail='the memory bundle could not be proved adoptable',
            )
            return exit_codes.FAILED
    try:
        frozen_home_id = (
            frozen_bundle_proof.home_id
            if frozen_bundle_proof is not None
            else frozen_key_plan.home_id
            if frozen_key_plan is not None
            else home_identity(create=False, home=system_home)
        )
    except Exception as exc:
        flow.stage('preflight', 'Checking home identity', detail='refused')
        term.step(
            'fail', 'home identity', detail=f'{exc}. Nothing was removed.',
            stream=sys.stdout,
        )
        flow.finish('failed', detail='home identity is not trustworthy')
        return exit_codes.FAILED
    frozen_record_count = (
        frozen_bundle_proof.record_count
        if frozen_bundle_proof is not None
        else None
    )
    frozen_manifest_version = update._current_package_version()
    frozen_manifest_created_at = utc_now().isoformat()
    frozen_store_targets = tuple(
        physical
        for proof in (frozen_system_home_safety,)
        if proof is not None
        for _relative, physical, _identity in proof.store_identities
    ) if purge else ()
    transaction_intent = build_uninstall_intent(
        items=items,
        purge=purge,
        system_home=system_home,
        home_id=frozen_home_id,
        manifest_version=frozen_manifest_version,
        manifest_created_at=frozen_manifest_created_at,
        record_count=frozen_record_count,
        key_deletion=(
            frozen_key_plan.as_dict() if frozen_key_plan is not None else None
        ),
        bundle_proof=(
            frozen_bundle_proof.as_dict()
            if frozen_bundle_proof is not None
            else None
        ),
        store_targets=tuple(
            (frozen_system_home_safety.target / relative, physical)
            for relative, physical, _identity in (
                frozen_system_home_safety.store_identities
                if frozen_system_home_safety is not None
                else ()
            )
        ),
    )
    flow.stage(
        'preflight',
        'Reviewing safety and blast radius',
        detail='passed; no mutation performed',
    )
    if purge and frozen_key_plan is not None:
        external_count = sum(
            1 for target in frozen_key_plan.targets if target.external
        )
        local_count = len(frozen_key_plan.targets) - external_count
        term.step(
            'info',
            'key material in purge plan',
            detail=(
                f'{local_count} home-local item(s), '
                f'{external_count} credential-store item(s)'
            ),
            stream=sys.stdout,
        )

    # Confirmation follows complete read-only preflight. `--yes` only answers
    # the ordinary binary question; purge's unattended path additionally
    # requires the exact typed-intent flag. Dry-run records no approval because
    # it cannot apply the plan.
    flow.stage(
        'preflight' if dry_run else 'approval',
        'Confirming destructive intent',
        detail=(
            'dry-run; confirmation not required'
            if dry_run
            else '--yes + typed PURGE token' if purge and skip_confirm
            else 'typed PURGE' if purge
            else '--yes' if skip_confirm
            else 'interactive confirmation'
        ),
    )
    rc = _confirm_uninstall(
        purge=purge,
        home_path=system_home,
        assume_yes=skip_confirm,
        confirm_purge=confirm_purge,
        dry_run=dry_run,
    )
    if rc is not None:
        flow.finish(
            'failed',
            detail='destructive intent was not confirmed; nothing was removed',
        )
        return rc
    if not dry_run:
        flow.approval_granted(
            detail=(
                '--yes + typed PURGE token recorded'
                if purge and skip_confirm
                else 'typed PURGE matched' if purge
                else '--yes approval recorded' if skip_confirm
                else 'interactive approval granted'
            ),
        )

    stale_targets = validate_uninstall_plan(items)
    if stale_targets:
        for failure in stale_targets:
            term.step(
                'fail',
                'approved uninstall plan is stale',
                detail=f'{failure.item.target_path}: {failure.detail}',
                stream=sys.stderr,
            )
        flow.finish(
            'failed',
            detail='approved host plan changed; nothing was removed',
        )
        return exit_codes.FAILED

    apply_kwargs = {
        'items': items,
        'dry_run': dry_run,
        'purge': purge,
        'system_home': system_home,
        'frozen_record_count': frozen_record_count,
        'frozen_manifest_version': frozen_manifest_version,
        'frozen_manifest_created_at': frozen_manifest_created_at,
        'frozen_key_plan': frozen_key_plan,
        'frozen_store_targets': frozen_store_targets,
    }
    # Dry-runs never acquire a lease or write a transaction journal.
    if dry_run:
        flow.stage(
            'apply',
            'Applying uninstall plan',
            detail='dry-run',
        )
        apply_rc = _apply_uninstall_plan(**apply_kwargs)
        flow.stage('verify', 'Verifying final state', detail=f'exit={apply_rc}')
        flow.finish(
            'complete' if apply_rc == 0 else 'failed',
            detail='dry-run remained write-free',
        )
        return apply_rc

    from daecore.daemon.lifecycle_gate import (
        LifecycleGateError,
        LifecycleMode,
        acquire_host_config_lease,
        acquire_lifecycle_lease,
    )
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
    flow.stage(
        'apply',
        'Entering uninstall exclusion',
        detail=(
            'block daemon respawn and host writers through the destructive window'
        ),
    )
    lifecycle_lease = None
    host_lease = None
    try:
        lifecycle_attempt = acquire_lifecycle_lease(
            LifecycleMode.MAINTENANCE,
            operation=operation,
        )
        lifecycle_lease = lifecycle_attempt.lease
        if lifecycle_lease is None:
            with term.suspend_live_output(stream=sys.stderr):
                data.emit(json.dumps({
                    'kind': 'daecore.lifecycle.maintenance',
                    **lifecycle_attempt.decision.as_dict(),
                }, sort_keys=True), stream=sys.stderr)
            flow.finish(
                'failed',
                detail='another lifecycle operation owns the control plane',
            )
            return exit_codes.FAILED
        host_attempt = acquire_host_config_lease(operation=operation)
        host_lease = host_attempt.lease
    except (LifecycleGateError, OSError) as exc:
        if lifecycle_lease is not None:
            lifecycle_lease.release()
            lifecycle_lease = None
        with term.suspend_live_output(stream=sys.stderr):
            data.emit(json.dumps({
                'kind': 'daecore.lifecycle.maintenance',
                'active': True,
                'mode': None,
                'operation': operation,
                'retryable': True,
                'reason': f'lifecycle control unavailable: {type(exc).__name__}: {exc}',
            }, sort_keys=True), stream=sys.stderr)
        flow.finish('failed', detail='maintenance exclusion could not be acquired')
        return exit_codes.FAILED
    if host_lease is None:
        if lifecycle_lease is not None:
            lifecycle_lease.release()
            lifecycle_lease = None
        with term.suspend_live_output(stream=sys.stderr):
            data.emit(json.dumps({
                'kind': 'daecore.lifecycle.host-config',
                **host_attempt.decision.as_dict(),
            }, sort_keys=True), stream=sys.stderr)
        flow.finish('failed', detail='another host writer owns the control plane')
        return exit_codes.FAILED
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
        )
        if held_admission_lease is None:
            flow.finish(
                'failed',
                detail=(
                    'active installation operations did not release '
                    'admission for uninstall'
                ),
            )
            return exit_codes.FAILED
        if (
            operation_context is not None
            and operation_context.descriptor.minimum_posture
            is _Posture.OFFLINE
        ):
            try:
                operation_context.bind_admission_lease(
                    held_admission_lease,
                )
            except Exception:
                held_admission_lease.release()
                held_admission_lease = None
                raise
            held_admission_lease = None
            bound_admission = True
        # The leases close the last plan/apply race. Revalidate once more
        # under authority, then durably publish prepared -> committed before
        # the daemon stop or first host write.
        locked_stale = validate_uninstall_plan(items)
        if locked_stale:
            detail = '; '.join(
                f'{failure.item.target_path}: {failure.detail}'
                for failure in locked_stale
            )
            term.step(
                'fail',
                'approved uninstall plan is stale',
                detail=detail,
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        locked_home_refusals = []
        for label, proof in (('system home', frozen_system_home_safety),):
            if proof is None:
                continue
            refusal = revalidate_home_safety(proof)
            if refusal is not None:
                locked_home_refusals.append(f'{label}: {refusal}')
        if locked_home_refusals:
            term.step(
                'fail',
                'approved uninstall home is stale',
                detail='; '.join(locked_home_refusals),
                stream=sys.stderr,
            )
            flow.finish(
                'failed',
                detail='approved home identity changed; nothing was removed',
            )
            return exit_codes.FAILED
        if frozen_key_plan is not None:
            from daecore.security.key_material import revalidate_key_deletion_plan

            key_refusal = revalidate_key_deletion_plan(
                frozen_key_plan, home=system_home,
            )
            if key_refusal is not None:
                term.step(
                    'fail',
                    'approved key plan is stale',
                    detail=f'{key_refusal}; nothing was removed',
                    stream=sys.stderr,
                )
                flow.finish(
                    'failed',
                    detail='approved key material changed; nothing was removed',
                )
                return exit_codes.FAILED
        if frozen_bundle_proof is not None:
            from daecore.setup.uninstall import prove_bundle_adoptable

            try:
                locked_bundle_proof = prove_bundle_adoptable(system_home)
            except (OSError, RuntimeError, ValueError) as exc:
                term.step(
                    'fail',
                    'memory bundle changed before uninstall',
                    detail=f'{exc}; nothing was removed',
                    stream=sys.stderr,
                )
                flow.finish(
                    'failed',
                    detail='the approved memory bundle is no longer adoptable',
                )
                return exit_codes.FAILED
            if locked_bundle_proof != frozen_bundle_proof:
                term.step(
                    'fail',
                    'approved memory bundle is stale',
                    detail='the store changed after approval; nothing was removed',
                    stream=sys.stderr,
                )
                flow.finish(
                    'failed',
                    detail='approved memory bundle changed; nothing was removed',
                )
                return exit_codes.FAILED
        transaction = begin_uninstall_transaction(transaction_intent)
        transaction = commit_uninstall_transaction(transaction)
        if bound_admission:
            # The durably committed journal is this operation's cutover
            # boundary: authoritative destruction is now sanctioned.
            operation_context._set_offline_phase('cutover')

        def checkpoint(step: str) -> None:
            assert transaction is not None
            mark_uninstall_step(transaction.transaction_id, step)

        apply_rc = _apply_uninstall_plan(
            **apply_kwargs,
            checkpoint=checkpoint,
        )
        if apply_rc == 0:
            hosts_ok, hosts_detail = verify_host_postimages(transaction_intent)
            if not hosts_ok:
                apply_rc = exit_codes.FAILED
                term.step(
                    'fail', 'host postcondition', detail=hosts_detail,
                    stream=sys.stderr,
                )
        if apply_rc == 0 and purge:
            stores_ok, stores_detail = verify_store_terminal_states(transaction_intent)
            if not stores_ok:
                apply_rc = exit_codes.FAILED
                term.step(
                    'fail', 'store postcondition', detail=stores_detail,
                    stream=sys.stderr,
                )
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
        flow.stage('verify', 'Verifying destructive final state', detail=f'exit={apply_rc}')
        flow.finish(
            'complete' if apply_rc == 0 else 'failed',
            detail=(
                'Daecore home and memory removed' if purge and apply_rc == 0
                else 'installation removed; recoverable memory bundle retained'
                if apply_rc == 0
                else 'post-uninstall checks found remaining state'
            ),
        )
        return apply_rc
    except Exception as exc:  # noqa: BLE001 - journal keeps post-commit state recoverable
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
                        reason=f'{type(exc).__name__}: {exc}',
                    )
            except Exception:  # noqa: BLE001 - retain the primary failure
                pass
        term.step(
            'fail', 'uninstall transaction',
            detail=f'{type(exc).__name__}: {exc}',
            stream=sys.stderr,
        )
        flow.finish('failed', detail='committed uninstall requires recovery')
        return exit_codes.FAILED
    finally:
        if bound_admission:
            operation_context.release_admission_lease()
        elif held_admission_lease is not None:
            held_admission_lease.release()
        if host_lease is not None:
            host_lease.release()
        if lifecycle_lease is not None:
            # This is deliberately outside the removable Daecore homes and
            # remains held through final receipt/verification.
            lifecycle_lease.release()


def _apply_uninstall_plan(
    *,
    items,
    dry_run: bool,
    purge: bool,
    system_home: Path,
    frozen_record_count: int | None = None,
    frozen_manifest_version: str | None = None,
    frozen_manifest_created_at: str | None = None,
    frozen_key_plan=None,
    frozen_store_targets: tuple[Path, ...] = (),
    checkpoint=None,
    completed_steps: tuple[str, ...] = (),
):
    """Apply one already-resolved and approved uninstall action plan."""
    from daecore.cli import exit_codes
    from daecore.security.key_material import (
        execute_key_deletion,
    )
    from daecore.setup.uninstall import (
        apply_uninstall,
        reduce_home_to_bundle,
        remove_bundle_custody,
        remove_bundle_payload,
        remove_home_root,
        validate_uninstall_plan,
        write_orphaned_manifest,
    )
    completed = set(completed_steps)

    def complete_step(step: str) -> None:
        if checkpoint is not None:
            checkpoint(step)
        completed.add(step)

    stale_targets = validate_uninstall_plan(items)
    if stale_targets:
        for failure in stale_targets:
            term.step(
                'fail',
                'approved uninstall plan is stale',
                detail=f'{failure.item.target_path}: {failure.detail}',
                stream=sys.stderr,
            )
        return exit_codes.FAILED

    # 1. Stop the daemon so it releases any handle inside the home tree.
    if dry_run:
        term.step('skip', 'stop daemon', detail='dry-run', stream=sys.stdout)
    elif 'daemon-stopped' in completed:
        term.step('skip', 'stop daemon', detail='already completed', stream=sys.stdout)
    else:
        stop_status, stop_detail = _stop_daemon_for_uninstall(system_home)
        if stop_status == 'failed':
            term.step(
                'fail', 'stop daemon', detail=stop_detail, stream=sys.stderr,
            )
            return exit_codes.FAILED
        term.step(
            'ok' if stop_status == 'stopped' else 'skip', 'stop daemon',
            detail=stop_detail, stream=sys.stdout,
        )
        complete_step('daemon-stopped')

    # 2. Record count for the manifest + receipt — best-effort, taken AFTER the
    #    daemon is stopped (handle released) and closed before the reduce runs.
    record_count = frozen_record_count

    # 3. Host-config cleanup — the sentinel-preserving contract.
    host_reports = apply_uninstall(items, dry_run=dry_run)
    host_errors = any(report.status == 'error' for report in host_reports)
    if not dry_run and not host_errors:
        complete_step('host-unwired')

    # 4. Reduce the installation home to the bundle; `runtime/` is routed
    #    through the busy-interpreter-tolerant remover so the running Windows
    #    venv can't crash the sweep.
    if not dry_run and 'home-reduced' in completed:
        system_reports = []
    else:
        system_reports = reduce_home_to_bundle(
            system_home, dry_run=dry_run,
            remove_runtime=lambda p: _remove_runtime_root(p, dry_run=dry_run),
        )
        if not dry_run and not any(r.status == 'error' for r in system_reports):
            complete_step('home-reduced')
    # A refused reduction (blast-radius guard: dangerous root / no ownership
    # marker) means the directory was NOT treated as a Daecore home — no
    # manifest may be written into it and no bundle rows may be claimed.
    reduction_refused = any(
        r.item.kind == 'refuse-home-reduction' for r in system_reports
    )

    # 5. Purge crosses irreversible boundaries in data-safe order: encrypted
    #    payload first while its key still exists, then the exact frozen key
    #    targets, then the custody directory and home root. A failure before
    #    payload absence is proved leaves every key intact.
    key_outcomes: dict[str, str] = {}
    payload_failed = False
    key_material_failed = False
    custody_failed = False
    manifest_ok = True
    manifest_detail = ''
    if purge and not reduction_refused:
        blocking_cleanup = host_errors or any(
            report.status in {'error', 'skip'} for report in system_reports
        )
        if blocking_cleanup and not dry_run:
            payload_failed = True
        else:
            if dry_run:
                system_reports.extend(
                    remove_bundle_payload(system_home, dry_run=True)
                )
            elif 'payload-removed' not in completed:
                payload_reports = remove_bundle_payload(system_home, dry_run=False)
                system_reports.extend(payload_reports)
                payload_failed = any(
                    report.status == 'error'
                    or report.item.kind == 'purge-store-residue'
                    for report in payload_reports
                )
                if not payload_failed:
                    from daecore.memory.erasure_ledger import (
                        ERASURE_LEDGER_FILENAME,
                    )

                    remaining_payload = []
                    for path in frozen_store_targets:
                        try:
                            path.lstat()
                        except FileNotFoundError:
                            continue
                        except OSError as exc:
                            remaining_payload.append(
                                f'{path} ({type(exc).__name__}: {exc})'
                            )
                        else:
                            remaining_payload.append(str(path))
                    remaining_payload.extend(
                        str(path)
                        for path in (
                            system_home / ERASURE_LEDGER_FILENAME,
                            system_home / f'{ERASURE_LEDGER_FILENAME}-wal',
                            system_home / f'{ERASURE_LEDGER_FILENAME}-shm',
                        )
                        if path.exists()
                    )
                    if remaining_payload:
                        payload_failed = True
                        term.step(
                            'fail',
                            'encrypted payload',
                            detail=(
                                'still present: ' + ', '.join(remaining_payload)
                            ),
                            stream=sys.stderr,
                        )
                if not payload_failed:
                    complete_step('payload-removed')

            if not payload_failed and not dry_run:
                if 'key-material-removed' not in completed:
                    if frozen_key_plan is None or frozen_key_plan.refused:
                        key_material_failed = True
                    else:
                        from daecore.operations.contract import Authority, Effect
                        from daecore.operations.registry import (
                            INTERNAL_OPERATION_TYPES,
                        )
                        from daecore.operations.runtime import (
                            domain_authority_scope,
                        )

                        with domain_authority_scope(
                            internal_operation_type=INTERNAL_OPERATION_TYPES[
                                'key-material-management'
                            ],
                            authority=Authority.KEY_MATERIAL,
                            effect=Effect.DESTROY,
                        ):
                            deletion = execute_key_deletion(frozen_key_plan)
                        key_outcomes = deletion.as_dict()
                        key_material_failed = not deletion.complete
                        if not key_material_failed:
                            complete_step('key-material-removed')

                if not key_material_failed:
                    if 'custody-removed' not in completed:
                        custody_reports = remove_bundle_custody(
                            system_home, dry_run=False,
                        )
                        system_reports.extend(custody_reports)
                        custody_failed = any(
                            report.status == 'error'
                            for report in custody_reports
                        )
                        if not custody_failed:
                            complete_step('custody-removed')
                    if not custody_failed and 'home-removed' not in completed:
                        home_report = remove_home_root(system_home, dry_run=False)
                        system_reports.append(home_report)
                        custody_failed = home_report.status == 'error'
                        if not custody_failed:
                            complete_step('home-removed')
            elif dry_run:
                system_reports.extend(
                    remove_bundle_custody(system_home, dry_run=True)
                )
                system_reports.append(remove_home_root(system_home, dry_run=True))
    elif not reduction_refused:
        if not dry_run and 'manifest-written' in completed:
            manifest_ok = True
            manifest_detail = 'already completed'
        else:
            manifest_ok, manifest_detail = write_orphaned_manifest(
                system_home,
                version=frozen_manifest_version or 'unknown',
                record_count=record_count,
                dry_run=dry_run,
                created_at=frozen_manifest_created_at,
            )
            if not dry_run and manifest_ok:
                complete_step('manifest-written')

    # Receipt — summarised (the reduce sweeps dozens of files); anomalies loud:
    # errors fail, and every skip (a refusal to delete — sentinel missing, a
    # linked path) renders its own line so nothing left behind goes unsaid.
    all_reports = host_reports + system_reports
    errors = [r for r in all_reports if r.status == 'error']
    warns = [r for r in all_reports if r.status == 'warn']
    skips = [r for r in all_reports if r.status == 'skip']
    host_removed = sum(1 for r in host_reports if r.status == 'removed')
    sys_removed = sum(1 for r in system_reports if r.status == 'removed')

    term.step(
        'info' if dry_run else 'ok', 'host wiring',
        detail=(
            f'would unwire {host_removed} artifact(s)'
            if dry_run
            else f'{host_removed} artifact(s) unwired'
        ),
        stream=sys.stdout,
    )
    if not reduction_refused:
        term.step(
            'info' if dry_run else 'ok',
            'system removal' if dry_run else 'system removed',
            detail=(
                f'{"would remove " if dry_run else ""}{sys_removed} path(s) — '
                'runtime, index, model caches, config/registry, backups'
            ),
            stream=sys.stdout,
        )
    for r in skips:
        term.step('skip', r.item.target_path.name, detail=r.detail, stream=sys.stdout)
    for r in warns:
        term.step('warn', r.item.target_path.name, detail=r.detail, stream=sys.stdout)
    for r in errors:
        term.step('fail', r.item.target_path.name, detail=r.detail, stream=sys.stdout)

    if purge and not reduction_refused:
        if dry_run:
            term.step(
                'info', 'memory bundle',
                detail='would purge store, keys, and manifest', stream=sys.stdout,
            )
        elif payload_failed:
            term.step(
                'fail', 'encrypted payload',
                detail=(
                    'purge stopped before key deletion; key material was '
                    'retained so any surviving encrypted data remains readable'
                ),
                stream=sys.stdout,
            )
        elif key_material_failed:
            failed = sorted(
                label for label, state in key_outcomes.items()
                if state == 'failed'
            )
            term.step(
                'fail', 'key material',
                detail=(
                    'encrypted payload is gone, but key residue remains'
                    + (f': {", ".join(failed)}' if failed else '')
                    + '; repair the provider and retry cleanup'
                ),
                stream=sys.stdout,
            )
        elif custody_failed:
            term.step(
                'fail', 'home cleanup',
                detail=(
                    'memory payload and planned keys were removed, but '
                    'non-content home residue remains; retry cleanup'
                ),
                stream=sys.stdout,
            )
        else:
            term.step(
                'ok', 'memory bundle',
                detail='purged — store, keys, and manifest removed', stream=sys.stdout,
            )
            removed = sum(state == 'removed' for state in key_outcomes.values())
            term.step(
                'ok', 'key material',
                detail=(
                    f'{removed} planned item(s) removed'
                    if key_outcomes
                    else 'no persistent key material was present'
                ),
                stream=sys.stdout,
            )
    elif not reduction_refused:
        count_txt = (
            f'{record_count} records' if record_count is not None
            else 'record count unavailable'
        )
        if manifest_ok:
            term.step(
                'info' if dry_run else 'ok', 'memory bundle',
                detail=(
                    f'would preserve {count_txt} at {system_home / "projects"}'
                    if dry_run
                    else f'preserved — {count_txt} at {system_home / "projects"}'
                ),
                stream=sys.stdout,
            )
        else:
            term.step(
                'warn', 'memory bundle',
                detail=f'store preserved but manifest not written ({manifest_detail})',
                stream=sys.stdout,
            )
        term.step(
            'info' if dry_run else 'ok',
            'keychain',
            detail=(
                'would preserve; bundle remains decryptable'
                if dry_run
                else 'preserved — bundle stays decryptable'
            ),
            stream=sys.stdout,
        )

    # Honest exit: every irreversible boundary has its own failure bit. A
    # linked physical store also fails even when its logical link was removed.
    store_residue = purge and any(
        r.item.kind == 'purge-store-residue' for r in system_reports
    )
    ok = (
        not errors
        and manifest_ok
        and not payload_failed
        and not key_material_failed
        and not custody_failed
        and not store_residue
    )
    if not dry_run and ok:
        complete_step('final-state-verified')
    if dry_run:
        verdict = 'would uninstall'
    elif purge:
        verdict = (
            'purge incomplete — encrypted payload could not be fully removed'
            if payload_failed else
            'purge incomplete — key material remains after payload erasure'
            if key_material_failed else
            'purge incomplete — non-content home residue remains'
            if custody_failed else
            'purge incomplete — store residue survived; see the warning above'
            if store_residue else
            'uninstalled and purged'
        )
    else:
        verdict = 'uninstalled'
    term.step(
        'ok' if ok else 'fail',
        'uninstall result',
        detail=verdict,
        stream=sys.stdout,
    )
    if not dry_run and ok:
        if purge:
            note = (
                'This Daecore home was fully removed. Run `pipx uninstall daecore` to remove the runtime '
                'seed, then `daecore install` for a fresh bootstrap.'
            )
        else:
            note = (
                'Memory bundle preserved — `daecore install` will adopt it. Other workspaces '
                'were de-registered from the global registry. Run `pipx uninstall daecore` to '
                'remove the runtime seed.'
            )
        term.step(
            'info',
            'next step',
            detail=note,
            persistent=True,
            stream=sys.stdout,
        )
    return exit_codes.OK if ok else exit_codes.FAILED


def _stop_daemon_for_uninstall(system_home: Path) -> tuple[str, str]:
    """Stop the daemon and prove the singleton is absent before mutation."""
    from daecore.daemon.activation import request_daemon_stop
    from daecore.daemon.lock import _probe_lock_held, read_lock_owner

    stopped = request_daemon_stop()
    lock_path = Path(system_home) / 'daemon.lock'
    owner = read_lock_owner(lock_path)
    if owner is not None:
        return (
            'failed',
            f'daemon singleton is still held by pid {owner[0]}; nothing was removed',
        )
    if lock_path.exists():
        try:
            with open(lock_path, 'a+') as handle:
                if _probe_lock_held(handle):
                    return (
                        'failed',
                        'daemon singleton remains held but its owner is not verifiable; '
                        'nothing was removed',
                    )
        except OSError as exc:
            return (
                'failed',
                f'cannot verify daemon singleton release: {type(exc).__name__}: {exc}; '
                'nothing was removed',
            )
    if stopped:
        return 'stopped', 'daemon stopped and singleton released'
    return 'absent', 'daemon singleton proven absent'


def _recover_uninstall_transaction(record, checkpoint):
    """Apply and verify one committed external uninstall journal.

    Recovery is intentionally quiet: guarded callers such as ``serve`` emit
    one structured recovery result, not an interleaving of human uninstall
    chrome. The journal contains no host payload bytes; reconstruction uses
    the frozen pre/post hashes and fails closed on any third state.
    """
    import contextlib
    import io
    import json

    from daecore.daemon.uninstall_transaction import (
        reconstruct_host_plan,
        verify_host_postimages,
        verify_store_terminal_states,
    )
    from daecore.paths import memory_store_dirs
    from daecore.setup.uninstall import (
        BUNDLE_MANIFEST_FILENAME,
        MANIFEST_SCHEMA,
        reduce_home_to_bundle,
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
        from daecore.setup.uninstall import prove_bundle_adoptable

        frozen_key_plan = None
        frozen_store_targets = tuple(
            Path(str(target['physical_path']))
            for target in intent['store_targets']
        )
        if purge:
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
            if current_bundle_proof.as_dict() != intent['bundle_proof']:
                raise ValueError(
                    'the preserved memory bundle diverged from the committed proof'
                )
    except Exception as exc:  # noqa: BLE001 - corrupt journals fail closed
        return 1, f'cannot reconstruct committed uninstall intent: {exc}'

    captured_out = io.StringIO()
    captured_err = io.StringIO()
    with contextlib.redirect_stdout(captured_out), contextlib.redirect_stderr(captured_err):
        rc = _apply_uninstall_plan(
            items=items,
            dry_run=False,
            purge=purge,
            system_home=system_home,
            frozen_record_count=manifest.get('record_count'),
            frozen_manifest_version=str(manifest.get('version') or 'unknown'),
            frozen_manifest_created_at=str(manifest.get('created_at') or ''),
            frozen_key_plan=frozen_key_plan,
            frozen_store_targets=frozen_store_targets,
            checkpoint=checkpoint,
            completed_steps=record.completed_steps,
        )
    if rc != 0:
        if purge:
            stores_ok, stores_detail = verify_store_terminal_states(intent)
            if not stores_ok:
                return 1, stores_detail
        return 1, 'committed uninstall apply did not converge'

    hosts_ok, hosts_detail = verify_host_postimages(intent)
    if not hosts_ok:
        return 1, hosts_detail
    if purge:
        if system_home.exists():
            return 1, f'purge postcondition failed: {system_home} still exists'
        stores_ok, stores_detail = verify_store_terminal_states(intent)
        if not stores_ok:
            return 1, stores_detail
        try:
            store_residue = [
                path for path in memory_store_dirs(system_home) if path.exists()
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
        remove_runtime=lambda path: _remove_runtime_root(path, dry_run=True),
    )
    residual = [
        report for report in reduction_probe
        if report.status in {'removed', 'error'}
    ]
    if residual:
        return 1, 'uninstall postcondition failed: non-bundle home residue remains'
    return 0, 'uninstalled bundle postconditions verified'
