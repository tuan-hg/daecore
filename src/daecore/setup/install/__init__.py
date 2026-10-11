"""CLI approval for one prepared install plan and its ordered verification."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import daecore.setup.install.planning as planning
from daecore import term
from daecore.setup.hosts import HOST_KEYS
from daecore.setup.install.apply import apply_install
from daecore.setup.install.planning import prepare_install
from daecore.setup.install.types import (
    STEP_NAMES,
    InstallCommands,
    InstallOptions,
    InstallPreparationError,
)
from daecore.setup.install.types import InstallPlan as InstallPlan


def build_parser() -> argparse.ArgumentParser:
    """Argparse surface for `daecore install`. Reused by tests + delegate."""
    from daecore.term.verb_help import DesignedVerbParser

    p = DesignedVerbParser(
        prog='daecore install',
        description=(
            'Set up Daecore, prepare its models, add the current workspace, '
            'and verify that memory is ready for your agents.'
        ),
        examples=('daecore install', 'daecore install --host codex', 'daecore install --accelerator cpu'),
        epilog=(
            'Completion: ready or memory-ready exits 0; operator-selected partial '
            'exits 4; required-stage failure exits 1; invalid usage exits 2.'
        ),
    )
    p.add_argument(
        '--skip',
        action='append',
        choices=list(STEP_NAMES),
        default=[],
        help='Skip one or more steps. Repeatable.',
    )
    p.add_argument(
        '--accelerator',
        choices=('auto', 'cpu', 'vulkan', 'cuda'),
        default='auto',
        help=(
            'Execution profile for this installation. auto (default) selects '
            'the supported profile for this machine — including unattended '
            'installs; cpu/vulkan/cuda choose one explicitly. If accelerated '
            'setup cannot complete, the installation keeps its safe active '
            'profile (CPU on a new install) and reports acceleration as '
            'unfinished with the exact repair command.'
        ),
    )
    p.add_argument('--yes', action='store_true',
                   help=(
                       'Approve the resolved changes without prompting. '
                       'Does not select hosts or native-memory sources.'
                   ))
    p.add_argument(
        '--confirm-detected',
        action='store_true',
        help=(
            'Select every newly detected external Claude/Codex memory source for '
            'import. This is the explicit unattended source-selection contract.'
        ),
    )
    p.add_argument(
        '--refresh-templates',
        action='store_true',
        help='Run setup with --refresh-templates.',
    )
    selector = p.add_mutually_exclusive_group()
    selector.add_argument(
        '--host',
        action='append',
        choices=[*HOST_KEYS, 'detected'],
        default=[],
        help=(
            'Select one or more exact setup hosts. Repeatable. Use `detected` '
            'to explicitly accept detection-backed picker defaults.'
        ),
    )
    selector.add_argument(
        '--plan', type=Path,
        help='Resolve install host selection and setup policy from a setup YAML plan.',
    )
    p.add_argument(
        '--allow-editable-runtime',
        action='store_true',
        help=(
            'Pass through to setup. Use only when deliberately wiring MCP '
            'hosts to an editable Daecore development checkout.'
        ),
    )
    p.add_argument(
        '--force-virtualized-fs',
        action='store_true',
        help=(
            'Override only the name-based OneDrive/Dropbox/Google Drive '
            'advisory. Writes a permanent doctor warning; does not override network, '
            'cloud-tagged, unknown, or indeterminate filesystems.'
        ),
    )
    p.add_argument(
        '--project-root',
        type=Path,
        default=Path.cwd(),
        help='Project root (defaults to CWD).',
    )
    return p


def main(argv: list[str] | None, *, commands: InstallCommands) -> int:
    """CLI entry — parses argv and runs the orchestrator with the given command steps."""
    args = build_parser().parse_args(argv)
    interactive_host_selection = (
        sys.stdin.isatty()
        and not args.yes
        and not args.host
        and args.plan is None
    )
    if not args.host and args.plan is None and not interactive_host_selection:
        term.step(
            'fail',
            'install host selection required',
            detail=(
                'unattended installs must repeat --host with exact names, pass '
                '--host detected, or supply --plan'
            ),
            stream=sys.stderr,
        )
        term.fix_hint('daecore install --host detected --yes', stream=sys.stderr)
        return 2
    opts = InstallOptions(
        skip=frozenset(args.skip),
        yes=bool(args.yes),
        refresh_templates=bool(args.refresh_templates),
        project_root=args.project_root.resolve(),
        host=tuple(args.host),
        commands=commands,
        allow_editable_runtime=bool(args.allow_editable_runtime),
        force_virtualized_fs=bool(args.force_virtualized_fs),
        confirm_detected=bool(args.confirm_detected),
        plan_file=args.plan,
        interactive_host_selection=interactive_host_selection,
        accelerator=str(args.accelerator),
    )
    return run_install(opts)


def run_install(opts: InstallOptions) -> int:
    """Render one connected lifecycle rail around the install orchestrator."""
    with term.lifecycle('daecore install', stream=sys.stdout) as flow:
        rc = _run_install(opts, flow=flow)
        if not flow.finished:
            flow.finish(
                'complete' if rc == 0 else 'failed',
                detail='install exited before final readiness verification',
            )
    if rc == 0:
        term.brand_banner(stream=sys.stdout)
    return rc


def _run_install(opts: InstallOptions, *, flow) -> int:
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
        flow.stage('preflight', 'Checking prior uninstall recovery', detail='refused')
        term.step(
            'fail',
            'install cannot supersede a recovery-required uninstall',
            detail=recovery.reason,
            stream=sys.stderr,
        )
        return 1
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

    _print_install_context(opts)
    try:
        plan = prepare_install(opts, flow=flow)
    except InstallPreparationError as exc:
        return exc.exit_code
    try:
        flow.stage(
            'resolved',
            'Resolved install intent',
            detail=f'{len(plan.nodes)} nodes; {len(plan.setup_hosts)} hosts; '
                   f'{len(plan.native_memory.selected)} native sources',
        )
        planning._print_install_plan(plan)
        flow.stage(
            'approval',
            'Approval',
            detail='--yes' if opts.yes else 'interactive confirmation',
        )
        approved, approval_rc = planning._approve_install_plan(plan)
        if not approved:
            flow.finish('interrupted', detail='operator approval not granted')
            return approval_rc
        flow.approval_granted(
            detail='--yes approval recorded' if opts.yes else 'interactive approval granted',
        )
        return apply_install(plan, flow=flow).exit_code
    finally:
        plan.close()


def _print_install_context(opts: InstallOptions) -> None:
    rows = [
        ('project root', str(opts.project_root)),
        ('steps', ', '.join(s for s in STEP_NAMES if s not in opts.skip)),
    ]
    if opts.skip:
        rows.append(('skipping', ', '.join(sorted(opts.skip))))
    term.panel('context', rows, stream=sys.stdout)
    # `language:` substring is load-bearing for the default-language disclosure.
    term.step(
        'info',
        'language: English-focused retrieval by default',
        detail='Gemma embeddings + Ettin reranking; retrieval quality is qualified on English',
        stream=sys.stdout,
    )
