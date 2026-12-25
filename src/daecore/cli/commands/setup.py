"""Setup, install, and uninstall CLI commands.

Corpus policy lives in the global configuration authority
(`~/.daecore/daecore.toml`): workspace stanzas declare sources, convention
discovery covers the rest, and repository-local configuration files are
inert. Install never writes a repository file; the user-facing `init` verb
and its autodetect-scaffold helpers were removed accordingly.
"""
from __future__ import annotations

import sys

from daecore import term
from daecore.cli import data
from daecore.relay_support import environment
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


def _confirm_uninstall(flow, *, purge: bool, home_path, moved_from=(), assume_yes: bool,
                       confirm_purge: str | None, input_fn=None):
    """Ask uninstall's one question, beneath the review of what goes and what
    stays. `--purge` asks for the typed word PURGE, and unattended it needs
    `--confirm-purge PURGE` as well as `--yes`. The purge question names every
    folder it deletes itself, because it is asked on stderr and the review
    above it is on stdout, which may be redirected. ``input_fn`` stands in for
    the person's answer, for previews and tests."""
    from daecore.approval import approve_binary, approve_typed_intent, ask

    def decide():
        if purge:
            old = ''.join(f" It also deletes Daecore's files from {path}, where the home was before a move."
                          for path in moved_from)
            return approve_typed_intent(
                prompt=f'Delete Daecore and all memory in {home_path}? This cannot be undone.{old}',
                expected_token='PURGE',
                assume_yes=assume_yes,
                supplied_token=confirm_purge,
                dry_run=False,
                required_invocation='daecore uninstall --purge --yes --confirm-purge PURGE',
                token_option='--confirm-purge',
                stream=sys.stderr,
                input_fn=input_fn,
            )
        return approve_binary(
            prompt='Remove Daecore from this device? Your memory stays.',
            assume_yes=assume_yes,
            dry_run=False,
            stream=sys.stderr,
            input_fn=input_fn,
        )

    return ask(flow, decide, step='Approve removal', stream=sys.stderr)


def _review_uninstall(items, *, purge: bool, record_count: int | None, key_plan, moves_left) -> None:
    """What uninstall removes and keeps, in short, before its question and as
    a preview's answer. Anything unusual shows in full: an agent file Daecore
    will not touch, the system keychain's entries and old folders a purge
    deletes."""
    rows = [('Removes', 'everything in this folder: your memory, its keys and Daecore' if purge
             else "Daecore's runtime, search index, models, settings and backups")]
    changing = sum(item.planned_status == 'removed' for item in items)
    if changing:
        rows.append(('Agents', f"Daecore's connection, from {term.count(changing, 'file')}"))
    dot = term.glyph('·', sys.stdout)
    # Planning skips only a whole file whose ownership line does not name Daecore's owner.
    rows.extend(('Left in place', f'{item.target_path} {dot} no Daecore ownership line, so it stays')
                for item in items if item.planned_status == 'skip')
    keychain = sum(1 for target in key_plan.targets if target.external) if key_plan is not None else 0
    if keychain:
        rows.append(('Keychain', f"{term.count(keychain, 'entry', 'entries')} for this folder"))
    rows.extend(('Old folder', f'{folder.path} {dot} ' + (
        "Daecore's files left where the home was before a move" if folder.moved_from
        else 'a copy an undone home move set aside; removed only if unchanged')) for folder in moves_left)
    if purge:
        rows.append(('Keeps', 'nothing: this cannot be undone'))
    else:
        records = f"{term.count(record_count, 'record')}, " if record_count is not None else ''
        rows.append(('Keeps', f'your memory: {records}encrypted, for a later `daecore setup`'))
    term.panel('', rows, stream=sys.stdout)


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


def _uninstall_flow(system_home, *, dry_run: bool, purge: bool):
    """Uninstall's screen: its title and its verdicts in plain words."""
    if dry_run:
        return term.lifecycle(f'Checking what uninstalling would remove from {system_home}', stream=sys.stdout,
                              verdicts={'complete': 'Preview only', 'failed': 'Preview did not finish'})
    title = (f'Removing Daecore and all memory in {system_home}' if purge
             else f'Removing Daecore · memory stays in {system_home}')
    return term.lifecycle(title, stream=sys.stdout,
                          verdicts={'complete': 'Removed from this device', 'failed': 'Uninstall did not finish'})


def _render_uninstall_lifecycle(args):
    """Run the already-admitted uninstall handler with one visible lifecycle."""
    from contextlib import ExitStack

    from daecore.paths import home

    with _uninstall_flow(home(), dry_run=bool(getattr(args, 'dry_run', False)),
                         purge=bool(getattr(args, 'purge', False))) as flow:
        with ExitStack() as home_pin:
            rc = _cmd_uninstall(args, flow=flow, home_pin=home_pin)
        if not flow.finished:
            flow.finish(
                'complete' if rc == 0 else 'failed',
                detail='uninstall did not reach final verification',
            )
        return rc


def _cmd_uninstall(args, *, flow, home_pin):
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
        resolve_uninstall_plan,
        validate_uninstall_plan,
    )
    from daecore.setup.uninstall_home import freeze_home_safety, preflight_home_reduction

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

    notices = _uninstall_notices(flow)
    flow.stage('preflight', 'Checking for an unfinished uninstall')
    recovery = (
        inspect_uninstall_transaction()
        if dry_run
        else uninstall_execution.recover_before_uninstall(system_home, on_notice=notices)
    )
    if recovery.fault is not None:
        raise recovery.fault  # Retrying cannot cure it; the command boundary names the operator's repair.
    if recovery.status in {RecoveryStatus.FAILED, RecoveryStatus.PENDING}:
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
        term.step(
            'ok',
            'Undid an earlier uninstall that did not finish',
            detail=recovery.reason,
            persistent=True,
            stream=sys.stdout,
        )

    flow.stage('resolved', 'Reading agent files')
    try:
        items = resolve_uninstall_plan(build_uninstall_plan())
    except (SetupError, ValueError) as exc:
        return _refused(flow, [('Uninstall refused', str(exc))], stream=sys.stderr)
    planning_failures = validate_uninstall_plan(items)
    if planning_failures:
        return _refused(flow, [(str(failure.item.target_path), failure.detail) for failure in planning_failures],
                        stream=sys.stderr)

    flow.stage('preflight', 'Checking what will be deleted' if purge else 'Checking your memory')
    frozen_key_plan = plan_key_deletion(home=system_home) if purge else None
    if frozen_key_plan is not None and frozen_key_plan.refused:
        return _refused(flow, [('Key custody', frozen_key_plan.refusal)])
    if (
        frozen_key_plan is not None
        and frozen_key_plan.requires_credential_backend
        and not credential_backend_available()
    ):
        return _refused(flow, [('Credential store', 'This purge includes an operating-system credential entry, '
                                                    'but the credential store is not responding. Repair the '
                                                    'credential store and retry.')])

    frozen_system_home_safety = None
    reduction_refusal = preflight_home_reduction(system_home)
    if reduction_refusal is not None:
        return _refused(flow, [('Home check', reduction_refusal)])
    try:
        frozen_system_home_safety = freeze_home_safety(
            system_home,
            include_stores=purge,
            home_pin=home_pin,
        )
    except OSError as exc:
        return _refused(flow, [('Home check', f'could not record which files are there: {term.reason(exc)}')])

    # Freeze every recovery-relevant value before approval. This is an
    # in-memory intent only: the external journal is not written until after
    # approval, revalidation, and lease acquisition.
    from daecore.daemon.uninstall_transaction import build_uninstall_intent
    from daecore.setup.uninstall_bundle_proof import prove_bundle_adoptable
    from daecore.time_utils import utc_now

    frozen_bundle_proof = None
    if not purge:
        try:
            frozen_bundle_proof = prove_bundle_adoptable(system_home)
        except (OSError, RuntimeError, ValueError) as exc:
            return _refused(flow, [('Memory bundle', f'a later setup could not adopt it: {exc}')])
    try:
        frozen_home_id = (
            frozen_bundle_proof.home_id
            if frozen_bundle_proof is not None
            else frozen_key_plan.home_id
            if frozen_key_plan is not None
            else home_identity(create=False, home=system_home)
        )
    except Exception as exc:  # noqa: BLE001 - unknown custody cannot authorize destruction
        return _refused(flow, [('Home identity', str(exc))])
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
    # Every read-only check has passed: show what goes and what stays, then ask.
    moves_left = _left_by_moves() if purge else ()
    _review_uninstall(items, purge=purge, record_count=frozen_record_count, key_plan=frozen_key_plan,
                      moves_left=moves_left)

    # `--yes` only answers the ordinary question; purge's unattended path also
    # needs the exact typed word. A preview cannot apply the plan, so it asks
    # nothing and records no approval.
    if not dry_run:
        from daecore.approval import close_unapproved

        decision = _confirm_uninstall(
            flow, purge=purge, home_path=system_home,
            moved_from=tuple(folder.path for folder in moves_left if folder.moved_from),
            assume_yes=skip_confirm, confirm_purge=confirm_purge)
        if not decision.approved:
            close_unapproved(flow, decision, unchanged='nothing was removed')
            return decision.exit_code
        flow.stage('apply', uninstall_execution.RECHECKING)

    stale_targets = validate_uninstall_plan(items)
    if stale_targets:
        return _refused(flow, [('Approved uninstall plan is stale', f'{failure.item.target_path}: {failure.detail}')
                               for failure in stale_targets], stream=sys.stderr)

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
        flow.stage('apply', 'Checking what would be removed')
        applied = uninstall_execution.execute_uninstall(
            apply_plan, on_notice=notices,
        )
        apply_rc = exit_codes.OK if applied.success else exit_codes.FAILED
        flow.finish('complete' if apply_rc == 0 else 'failed', detail='nothing was removed')
        return apply_rc

    from daecore.daemon import runtime

    # Read while the runtime that names the command's tool environment is still here.
    seed, removal_command = runtime.recorded_seed_venv(), runtime.launcher_removal_command()
    result = uninstall_execution.run_approved_uninstall(
        apply_plan, transaction_intent,
        home_safety=frozen_system_home_safety,
        bundle_proof=frozen_bundle_proof,
        on_notice=notices,
    )
    if result.refusal is not None:
        with term.suspend_live_output(stream=sys.stderr):
            data.emit(json.dumps(result.refusal, sort_keys=True), stream=sys.stderr)
    if result.success:
        flow.stage('verify', 'Removing the daecore command')
        _remove_command_last(result, seed, removal_command)
    if not result.runtime_left:
        flow.finish('complete' if result.success else 'failed', detail=result.detail)
        return exit_codes.OK if result.success else exit_codes.FAILED
    if _launcher_offers(environment.LAUNCHER_ENDS_SCREEN):
        flow.hand_over()
        return environment.END_PURGE_EXIT if purge else environment.END_UNINSTALL_EXIT
    flow.finish('complete', detail=result.detail)
    return environment.REMOVE_HOME_EXIT if purge else environment.REMOVE_RUNTIME_EXIT


def _launcher_offers(handoff: str) -> bool:
    """Whether the launcher that waits for this uninstall does what ``handoff`` names."""
    return environment.handoff_value(handoff) == '1'


def _refused(flow, problems, *, stream=None) -> int:
    """Stop uninstall before anything is removed: each problem's row names its
    cause, and the verdict says that nothing was removed."""
    from daecore import exit_codes

    for label, detail in problems:
        term.step('fail', label, detail=detail, stream=stream or sys.stdout)
    flow.finish('failed', detail='nothing was removed')
    return exit_codes.FAILED


def _remove_command_last(result, seed, removal_command) -> None:
    """The `daecore` command goes last, once the uninstall has succeeded, so a
    failed one keeps the command its retry needs.

    The launcher waiting for this uninstall on Windows removes it after this
    process exits. Elsewhere this process asks the installer and reports what
    happened. Otherwise the row names the installer's command.
    """
    from daecore.daemon import runtime

    shown = removal_command or 'uv tool uninstall daecore or pipx uninstall daecore, whichever installed it'
    if result.runtime_left and _launcher_offers(environment.LAUNCHER_REMOVES_COMMAND):
        if _launcher_offers(environment.LAUNCHER_ENDS_SCREEN):
            return  # The launcher says so itself, once it has asked the installer.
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


def _uninstall_notices(flow):
    """Show the removal on ``flow``: the work that starts on its live row, and each result as a row."""
    def show(notice: uninstall_types.UninstallNotice) -> None:
        if notice.level == 'now':
            flow.stage('apply', notice.label)
        else:
            _render_uninstall_notice(notice)

    return show


def _render_uninstall_notice(notice: uninstall_types.UninstallNotice) -> None:
    term.step(
        notice.level, notice.label, detail=notice.detail, fix=notice.fix,
        stream=sys.stderr if notice.error_stream else sys.stdout,
        persistent=notice.persistent,
    )
