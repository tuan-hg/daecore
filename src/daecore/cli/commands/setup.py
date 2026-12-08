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
from daecore.relay_support.environment import REMOVE_HOME_EXIT, REMOVE_RUNTIME_EXIT
from daecore.setup import uninstall_execution, uninstall_types


def cmd_setup(args):
    """Route focused setup modes or the complete reviewed setup workflow."""
    from daecore.setup.cli import run
    from daecore.workspace.registry import (
        RegistryRenameRequiredError,
        require_current_registry_name,
    )

    try:
        require_current_registry_name()
    except RegistryRenameRequiredError as exc:
        from daecore import exit_codes

        term.step('fail', 'Setup refused', detail=str(exc), stream=sys.stderr)
        return exit_codes.USAGE
    from daecore.daemon.runtime import launcher_conflict_hint

    if conflict := launcher_conflict_hint():
        term.step('warn', 'Another Daecore launcher is on PATH', detail=conflict, stream=sys.stderr)
    if not args.bootstrap:
        if args.accelerator:
            # Repair hints lead here too; refuse a per-user install before any work.
            from daecore import exit_codes
            from daecore.setup.bootstrap.planning import refuse_user_site_install

            if refuse_user_site_install():
                return exit_codes.FAILED
        return run(args)
    from daecore.cli.commands.models import cmd_models_prepare
    from daecore.cli.commands.retrieval.refresh import cmd_refresh
    from daecore.setup.bootstrap import run_from_args
    from daecore.setup.bootstrap.types import InstallCommands

    commands = InstallCommands(
        prepare_models=cmd_models_prepare, refresh=cmd_refresh,
    )
    return run_from_args(args, commands=commands)


def _confirm_uninstall(
    *,
    purge: bool,
    home_path: Path,
    moved_from: tuple[Path, ...],
    assume_yes: bool,
    confirm_purge: str | None,
    dry_run: bool,
):
    """Interactive gate for `daecore uninstall`; return an exit code to abort
    or None to proceed. Both paths are destructive now — the default removes
    the whole system and keeps only the decryptable memory bundle; `--purge`
    additionally destroys that bundle plus the OS-keychain entries, and
    Daecore's files in any folder the home moved from."""
    from daecore import exit_codes
    from daecore.approval import approve_binary, approve_typed_intent

    if purge:
        old = ''.join(f' It also deletes Daecore\'s files from {path}, where the home was before a move.'
                      for path in moved_from)
        decision = approve_typed_intent(
            prompt=(
                f'daecore uninstall --purge will PERMANENTLY delete the entire '
                f'Daecore home {home_path} INCLUDING the encrypted memory store '
                'and its keys, and remove this home\'s OS-keychain entries.'
                f'{old} Nothing of this home survives. This cannot be undone.'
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
            'fail', 'Purge approval refused', detail=decision.detail,
            stream=sys.stderr,
        )
        return decision.exit_code

    prompt = (
        'daecore uninstall will remove this entire Daecore installation — host '
        'wiring, the side-by-side runtime, the index, model caches, config/registry, and '
        'backups — keeping ONLY the encrypted memory bundle for a later `daecore setup` '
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
            'fail', 'Uninstall approval refused', detail=decision.detail,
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

    from daecore.paths import home

    if getattr(args, 'dry_run', False):
        title = f'Checking what uninstalling would remove from {home()}'
    elif getattr(args, 'purge', False):
        title = f'Removing Daecore and all memory in {home()}'
    else:
        title = f'Removing Daecore · memory stays in {home()}'
    with term.lifecycle(title, stream=sys.stdout) as flow:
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
    left intact so the bundle stays decryptable, and a later `daecore setup`
    auto-adopts it. `--purge` additionally deletes the bundle and this home's
    keychain entries — nothing of this home survives. Consumer chain
    dispatchers are never touched; the authority file is Daecore-home state
    and is removed.
    The running interpreter cannot delete its own venv on
    Windows, so the receipt names the original installer's removal command.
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
    )

    recovery = (
        inspect_uninstall_transaction()
        if dry_run
        else uninstall_execution.recover_before_uninstall(system_home)
    )
    if recovery.fault is not None:
        raise recovery.fault  # Retrying cannot cure it; the command boundary names the operator's repair.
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
            'Prior uninstall recovery applied',
            detail=recovery.reason,
            persistent=True,
            stream=sys.stdout,
        )

    try:
        items = resolve_uninstall_plan(build_uninstall_plan())
    except (SetupError, ValueError) as exc:
        term.step('fail', 'Uninstall refused', detail=str(exc), stream=sys.stderr)
        flow.finish('failed', detail='uninstall plan refused; nothing changed')
        return exit_codes.FAILED
    flow.stage(
        'resolved',
        'Resolved uninstall plan',
        detail=f'{term.count(len(items), "host item")}; '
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
            'fail', 'Key custody',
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
            'fail', 'Credential store',
            detail=(
                'This purge includes an operating-system credential entry, '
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
            'fail', 'Home preflight',
            detail=(
                f'Could not freeze destructive filesystem identity: '
                f'{term.reason(exc)}. Nothing was removed.'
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
                'fail', 'Memory bundle',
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
    except Exception as exc:  # noqa: BLE001 - unknown custody cannot authorize destruction
        flow.stage('preflight', 'Checking home identity', detail='refused')
        term.step(
            'fail', 'Home identity', detail=f'{exc}. Nothing was removed.',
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
            'Key material in purge plan',
            detail=(
                f'{term.count(local_count, "home-local item")}, '
                f'{term.count(external_count, "credential-store item")}'
            ),
            stream=sys.stdout,
        )
    moves_left = _left_by_moves() if purge else ()
    for folder in moves_left:
        term.step(
            'info', 'Old folder in purge plan',
            detail=("Daecore's files left where the home was before a move" if folder.moved_from
                    else 'a copy an undone home move set aside; removed only if unchanged'),
            path=str(folder.path), stream=sys.stdout,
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
        moved_from=tuple(folder.path for folder in moves_left if folder.moved_from),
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
                'Approved uninstall plan is stale',
                detail=f'{failure.item.target_path}: {failure.detail}',
                stream=sys.stderr,
            )
        flow.finish(
            'failed',
            detail='approved host plan changed; nothing was removed',
        )
        return exit_codes.FAILED

    apply_plan = uninstall_types.ApprovedUninstallPlan(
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

    flow.stage(
        'apply', 'Entering uninstall exclusion',
        detail='Daecore and host hooks stay stopped while files are removed',
    )
    from daecore.daemon import runtime

    # Read while the runtime that names the command's tool environment is still here.
    seed, removal_command = runtime.recorded_seed_venv(), runtime.launcher_removal_command()
    result = uninstall_execution.run_approved_uninstall(
        apply_plan, transaction_intent,
        home_safety=frozen_system_home_safety,
        bundle_proof=frozen_bundle_proof,
        on_notice=_render_uninstall_notice,
    )
    if result.refusal is not None:
        with term.suspend_live_output(stream=sys.stderr):
            data.emit(json.dumps(result.refusal, sort_keys=True), stream=sys.stderr)
    apply_rc = exit_codes.OK if result.success else exit_codes.FAILED
    if result.success:
        flow.stage('verify', 'Verifying destructive final state', detail=f'exit={apply_rc}')
        _remove_command_last(result, seed, removal_command)
    flow.finish('complete' if result.success else 'failed', detail=result.detail)
    if result.runtime_left:
        return REMOVE_HOME_EXIT if purge else REMOVE_RUNTIME_EXIT
    return apply_rc


def _remove_command_last(result, seed, removal_command) -> None:
    """The `daecore` command goes last, once the uninstall has succeeded, so a
    failed one keeps the command its retry needs.

    The launcher waiting for this uninstall on Windows removes it after this
    process exits. Elsewhere this process asks the installer and reports what
    happened. Otherwise the row names the installer's command.
    """
    from daecore.daemon import runtime
    from daecore.relay_support.environment import LAUNCHER_REMOVES_COMMAND, handoff_value

    shown = removal_command or 'uv tool uninstall daecore or pipx uninstall daecore, whichever installed it'
    if result.runtime_left and handoff_value(LAUNCHER_REMOVES_COMMAND) == '1':
        notice = uninstall_types.UninstallNotice(
            'info', 'Daecore command', f'removed once this command exits; if it stays, run `{shown}`', persistent=True)
    elif runtime.can_remove_command_in_process() and seed is not None and removal_command is not None:
        problem = runtime.remove_launcher_package(seed)
        notice = (uninstall_types.UninstallNotice('ok', 'Daecore command removed', '', persistent=True)
                  if problem is None else
                  uninstall_types.UninstallNotice('warn', 'Daecore command remains', problem, persistent=True, fix=shown))
    else:
        notice = uninstall_types.UninstallNotice('warn', 'Daecore command remains', '', persistent=True, fix=shown)
    _render_uninstall_notice(notice)


def _left_by_moves():
    """What home moves left outside the home, for the purge plan. If their records cannot be read,
    the plan shows nothing and the purge's own step warns that it could not check."""
    from daecore.daemon.relocation.retirement import left_by_moves

    try:
        return left_by_moves()
    except (OSError, RuntimeError, ValueError):
        return ()


def _render_uninstall_notice(notice: uninstall_types.UninstallNotice) -> None:
    term.step(
        notice.level, notice.label, detail=notice.detail, fix=notice.fix,
        stream=sys.stderr if notice.error_stream else sys.stdout,
        persistent=notice.persistent,
    )
