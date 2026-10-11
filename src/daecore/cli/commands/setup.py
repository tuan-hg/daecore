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
from daecore.relay_support.protocol import maintenance_refusal
from daecore.setup import uninstall_execution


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
    from daecore.cli.commands.daemon.doctor import cmd_doctor
    from daecore.cli.commands.models import cmd_models_prepare
    from daecore.cli.commands.retrieval.refresh import cmd_refresh
    from daecore.setup.install import main as install_main
    from daecore.setup.install.types import InstallCommands

    commands = InstallCommands(
        prepare_models=cmd_models_prepare, refresh=cmd_refresh, doctor=cmd_doctor,
    )
    return install_main(_delegated_argv('install', args), commands=commands)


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
    from daecore import exit_codes
    from daecore.approval import approve_binary, approve_typed_intent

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
    from daecore import exit_codes
    from daecore.paths import home
    from daecore.security.key_material import (
        credential_backend_available,
        home_identity,
        plan_key_deletion,
    )
    from daecore.setup.merge.types import SetupError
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
    except Exception as exc:  # noqa: BLE001 untriaged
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
    from daecore import __version__

    frozen_manifest_version = __version__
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

    apply_plan = uninstall_execution.ApprovedUninstallPlan(
        items=tuple(items), dry_run=dry_run, purge=purge, system_home=system_home,
        frozen_record_count=frozen_record_count,
        frozen_manifest_version=frozen_manifest_version,
        frozen_manifest_created_at=frozen_manifest_created_at,
        frozen_key_plan=frozen_key_plan,
        frozen_store_targets=frozen_store_targets,
    )
    # Dry-runs never acquire a lease or write a transaction journal.
    if dry_run:
        flow.stage(
            'apply',
            'Applying uninstall plan',
            detail='dry-run',
        )
        applied = uninstall_execution.execute_uninstall(
            apply_plan, on_notice=_render_uninstall_notice,
        )
        apply_rc = exit_codes.OK if applied.success else exit_codes.FAILED
        flow.stage('verify', 'Verifying final state', detail=f'exit={apply_rc}')
        flow.finish(
            'complete' if apply_rc == 0 else 'failed',
            detail='dry-run remained write-free',
        )
        return apply_rc

    from daecore.daemon.uninstall_transaction import (
        begin_uninstall_transaction,
        commit_uninstall_transaction,
        complete_uninstall_transaction,
        fail_uninstall_transaction,
        mark_uninstall_step,
        verify_host_postimages,
        verify_store_terminal_states,
    )
    from daecore.lifecycle_gate import (
        LifecycleGateError,
        LifecycleMode,
        acquire_host_config_lease,
        acquire_lifecycle_lease,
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
                data.emit(json.dumps(
                    maintenance_refusal(**lifecycle_attempt.decision.as_dict()),
                    sort_keys=True,
                ), stream=sys.stderr)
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
            data.emit(json.dumps(maintenance_refusal(
                operation=operation,
                reason=f'lifecycle control unavailable: {type(exc).__name__}: {exc}',
            ), sort_keys=True), stream=sys.stderr)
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

        applied = uninstall_execution.execute_uninstall(
            apply_plan, checkpoint=checkpoint, on_notice=_render_uninstall_notice,
        )
        apply_rc = exit_codes.OK if applied.success else exit_codes.FAILED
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


def _render_uninstall_notice(notice: uninstall_execution.UninstallNotice) -> None:
    term.step(
        notice.level, notice.label, detail=notice.detail,
        stream=sys.stderr if notice.error_stream else sys.stdout,
        persistent=notice.persistent,
    )
