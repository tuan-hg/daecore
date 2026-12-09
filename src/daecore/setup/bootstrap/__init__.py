"""CLI approval for one prepared install plan and its ordered verification."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import file_probe, term
from daecore.setup._contracts import UNFINISHED_UNINSTALL
from daecore.setup.bootstrap.apply import apply_install
from daecore.setup.bootstrap.planning import prepare_install
from daecore.setup.bootstrap.receipt import UNFINISHED, close_unchanged
from daecore.setup.bootstrap.types import (
    InstallBack,
    InstallCommands,
    InstallOptions,
    InstallPreparationError,
)
from daecore.setup.bootstrap.types import InstallPlan as InstallPlan


def run_from_args(args, *, commands: InstallCommands) -> int:
    """Consume the single setup parser's approved mode and flags."""
    interactive_host_selection = (
        sys.stdin.isatty()
        and not args.yes
        and not args.host
        and args.plan is None
    )
    if not args.host and args.plan is None and not interactive_host_selection:
        term.step(
            'fail',
            'No agents chosen',
            detail='setup asks only in a terminal without --yes; pass --host detected, name each with --host, or pass --plan',
            stream=sys.stderr,
        )
        from daecore.setup.cli import HOST_SELECTION_HINT

        term.fix_hint(HOST_SELECTION_HINT, stream=sys.stderr)
        return 2
    opts = InstallOptions(
        skip=frozenset(args.skip),
        yes=bool(args.yes),
        refresh_templates=bool(args.refresh_templates),
        host=tuple(args.host or ()),
        commands=commands,
        force_virtualized_fs=bool(args.force_virtualized_fs),
        confirm_detected=bool(args.confirm_detected),
        plan_file=args.plan,
        interactive_host_selection=interactive_host_selection,
    )
    return run_install(opts)


def offer_private_home(*, assume_yes: bool) -> int | None:
    """Setup's first step: offer to make the home private when other accounts'
    access to a home this account owns is all that stops Daecore writing
    there. None carries on; anything else is the exit code. A link, another
    owner or an unsafe folder above the home keeps its change by hand.
    """
    from daecore import exit_codes
    from daecore.paths import home
    from daecore.private_files import control_refusal, custody_refusal

    path = home()
    refusal = control_refusal(path) if file_probe.path_is_dir(path) else None
    if refusal is None:
        return None
    if refusal.kind != 'write':
        problem, remedy = custody_refusal(refusal)
        term.step('fail', problem, path=refusal.path, fix=f'{remedy}, then run daecore setup', stream=sys.stderr)
        return exit_codes.FAILED
    return _offer_private_folder(refusal, "Daecore's home folder", assume_yes=assume_yes)


def offer_private_control(*, assume_yes: bool) -> int | None:
    """Before setup is admitted, offer to make Daecore's control folder private
    when other accounts can change it: until then every command refuses, setup
    included. None carries on; anything else is the exit code. Admission names
    any other refusal of the folder and its change by hand.
    """
    from daecore.lifecycle_gate import (
        LifecycleGateError,
        lifecycle_control_dir,
        lifecycle_state_dir,
    )
    from daecore.private_files import control_refusal

    try:
        folders = dict.fromkeys((lifecycle_state_dir(), lifecycle_control_dir()))
    except LifecycleGateError:
        return None
    for folder in folders:
        refusal = control_refusal(folder) if file_probe.path_is_dir(folder) else None
        if refusal is not None and refusal.kind == 'write':
            refused = _offer_private_folder(refusal, "Daecore's control folder", assume_yes=assume_yes)
            if refused is not None:
                return refused
    return None


def _offer_private_folder(refusal, area: str, *, assume_yes: bool) -> int | None:
    """Make the folder of a ``write`` refusal private to this account once approved."""
    from daecore import exit_codes
    from daecore.approval import ApprovalStatus, approve_binary
    from daecore.private_files import ControlCustodyError, custody_refusal, restrict_owned_directory

    problem, remedy = custody_refusal(refusal)
    fix = f'{remedy}, then run daecore setup'
    term.step('warn', problem, path=refusal.path, stream=sys.stdout)
    decision = approve_binary(
        prompt=f'Make {area} private to your account?',
        assume_yes=assume_yes, dry_run=False, stream=sys.stderr,
    )
    if not decision.approved:
        refused = decision.status is ApprovalStatus.REFUSED
        term.step('fail', f'{area} was left as it is',
                  detail=decision.detail if refused else None, fix=fix, stream=sys.stderr)
        return exit_codes.USAGE if refused else exit_codes.FAILED
    try:
        restrict_owned_directory(Path(refusal.path))
    except ControlCustodyError as exc:
        # Owned by a group such as Administrators rather than this account.
        problem, remedy = custody_refusal(exc)
        term.step('fail', problem, path=exc.path, fix=f'{remedy}, then run daecore setup', stream=sys.stderr)
        return exit_codes.FAILED
    except OSError as exc:
        term.step('fail', f'{area} could not be made private', detail=term.reason(exc),
                  path=refusal.path, fix=fix, stream=sys.stderr)
        return exit_codes.FAILED
    term.step('ok', f'{area} is now private to your account', persistent=True, stream=sys.stdout)
    return None


def run_install(opts: InstallOptions) -> int:
    """Use one interactive wizard or the ordinary captured-text workflow."""
    from daecore.setup.bootstrap import wizard as ui

    refused = offer_private_home(assume_yes=opts.yes)
    if refused is not None:
        return refused
    if ui.available(opts):
        wizard = ui.InstallWizard()
        try:
            with wizard.display() as flow:
                rc = _run_install(opts, flow=flow, wizard=wizard)
                _close(flow, rc)
        except KeyboardInterrupt:
            term.cancelled('completed work is kept; run `daecore setup` again to continue', stream=sys.stderr)
            return 130
        except BaseException:
            wizard.failure_details()
            raise
        from daecore.setup.bootstrap.receipt import names_its_cause, render_completion

        # The receipt names a failed step's cause itself. Anything else that
        # stopped setup, such as a refusal before the plan, is shown as the
        # problems setup reported, never as its whole captured output.
        if rc != 0 and (wizard.result is None or not names_its_cause(wizard.result)):
            wizard.failure_problems(verdict=wizard.result is None)
        if wizard.result is not None:
            render_completion(wizard.plan, wizard.result, started=wizard.began)
        return rc
    from daecore.paths import home

    with term.lifecycle(f'Setting up {home()}', stream=sys.stdout) as flow:
        rc = _run_install(opts, flow=flow)
        _close(flow, rc)
    return rc


def _close(flow, rc: int) -> None:
    """Every path closes its own flow; this keeps one that did not from ending without a verdict."""
    if not flow.finished:
        flow.finish('complete' if rc == 0 else 'failed', title=None if rc == 0 else UNFINISHED)


def _run_install(opts: InstallOptions, *, flow, wizard=None) -> int:
    """Recover prior work, then prepare, approve and apply a new intent."""
    from daecore.daemon.uninstall_transaction import (
        RecoveryStatus,
        recover_uninstall_transaction,
    )
    from daecore.operations.runtime import yield_operation_admission

    # Recovery needs exclusive admission. The new install owns no applied
    # state yet and must release its shared lease before the earlier owner
    # resumes, then pass the normal barriers again before preparing new work.
    with yield_operation_admission():
        recovery = recover_uninstall_transaction()
    if recovery.status in {RecoveryStatus.FAILED, RecoveryStatus.PENDING}:
        flow.stage('preflight', 'Verifying prior uninstall recovery', detail='refused')
        term.step('fail', UNFINISHED_UNINSTALL, detail=recovery.reason, stream=sys.stderr)
        # Recovery itself may have changed files, so the verdict does not claim that nothing changed.
        flow.finish('failed', title=UNFINISHED)
        return 1
    if (
        recovery.applied
        and recovery.status is RecoveryStatus.ROLLED_BACK
    ):
        flow.stage(
            'preflight',
            'Verifying prior uninstall recovery',
            detail=recovery.reason,
        )
        term.step(
            'ok',
            'Prior uninstall recovery applied',
            detail=recovery.reason,
            persistent=True,
            stream=sys.stdout,
        )

    while True:
        plan = None
        try:
            plan = prepare_install(opts, flow=flow, **({'wizard': wizard} if wizard is not None else {}))
            return _approve_and_apply(plan, flow=flow, wizard=wizard)
        except InstallBack:
            if wizard is None:
                raise
        except InstallPreparationError as exc:
            # Preparation only inspects: whatever stopped it, nothing changed.
            if exc.exit_code == 130:
                flow.finish('interrupted', detail='nothing changed')
            else:
                close_unchanged(flow)
            return exc.exit_code
        finally:
            if plan is not None:
                plan.close()


def _approve_and_apply(plan, *, flow, wizard):
    opts = plan.options
    flow.stage(
        'resolved',
        'Installation plan prepared',
        detail=f"{term.count(len(plan.setup_hosts), 'agent configuration')}; "
               f"{term.count(len(plan.native_memory.selected), 'memory source')}",
    )
    from daecore.approval import (
        APPROVED_BY_YES,
        ApprovalDecision,
        ApprovalStatus,
        approve_binary,
        ask,
        close_unapproved,
    )

    if wizard is None:
        from daecore.setup.bootstrap.review import print_review

        print_review(plan)

        def decide():
            return approve_binary(prompt='Set up Daecore on this device?', assume_yes=opts.yes, dry_run=False,
                                  stream=sys.stderr)
    else:
        def decide():
            # The wizard's last page is the review; pressing enter there approves it.
            wizard.approve(plan)
            return ApprovalDecision(ApprovalStatus.APPROVED,
                                    APPROVED_BY_YES if opts.yes else 'you approved the review')
    # The wizard shows its review on its own page, so nothing above the question needs setting apart.
    decision = ask(flow, decide, step='Approve setup', stream=sys.stderr, apart=wizard is None)
    if not decision.approved:
        # Nothing is written before approval: a no cancels, and no terminal to ask on does not finish.
        close_unapproved(flow, decision, title=UNFINISHED, unchanged='nothing changed')
        return 2 if decision.status is ApprovalStatus.REFUSED else 1
    result = apply_install(plan, flow=flow, **({'on_step': wizard.step} if wizard is not None else {}))
    if wizard is not None:
        wizard.result = result
    else:
        from daecore.setup.bootstrap.receipt import render_completion
        render_completion(plan, result, outcome_shown=True)
    return result.exit_code
