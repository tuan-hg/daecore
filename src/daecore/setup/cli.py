"""CLI parsing and coordination for Daecore's setup phases."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from daecore import term
from daecore.runtime_contracts import SUPPORTED_ACCELERATOR_MODES
from daecore.term.verb_help import DesignedVerbParser

from ._application import apply_setup_plan as apply_setup_plan
from ._contracts import (
    HOST_SELECTION_HINT as HOST_SELECTION_HINT,
)
from ._contracts import (
    CliOptions as CliOptions,
)
from ._contracts import (
    ResolvedSetupPlan as ResolvedSetupPlan,
)
from ._contracts import (
    StableRelayPlan as StableRelayPlan,
)
from ._planning import (
    resolve_setup_plan as resolve_setup_plan,
)
from ._planning import (
    validate_setup_plan as validate_setup_plan,
)
from .hosts import HOST_KEYS
from .interaction import approve_setup_plan as approve_setup_plan
from .interaction import report_check
from .plan_file import SAMPLE_PLAN_YAML


def build_parser() -> argparse.ArgumentParser:
    """Return the `daecore setup` argparse parser.

    Kept separate so `daecore.cli` can attach it to the top-level
    subparsers without circular imports.
    """
    p = DesignedVerbParser(
        prog='daecore setup',
        description=(
            'Prepare and verify Daecore for this user account, then connect your AI agents. '
            'Use --guide for any compatible MCP host.'
        ),
        examples=('daecore setup', 'daecore setup --host detected --yes', 'daecore setup --check'),
        epilog='Exit codes: 0 complete; 1 failed verification; 2 invalid usage; 4 partly complete',
    )
    selector = p.add_mutually_exclusive_group()
    selector.add_argument(
        '--host',
        action='append',
        choices=[*HOST_KEYS, 'detected'],
        help=(
            'Configure one or more exact host names; repeatable. Use `detected` '
            'for the same detected defaults the interactive picker offers'
        ),
    )
    selector.add_argument(
        '--plan', type=Path, metavar='FILE', help='Path to a YAML plan file (`-` for stdin)',
    )
    selector.add_argument('--accelerator', choices=SUPPORTED_ACCELERATOR_MODES, help=argparse.SUPPRESS)
    selector.add_argument('--guide', action='store_true', help='Print the agent skill and its connection, maintenance and diagnosis references')
    from daecore.setup import STEP_NAMES

    p.add_argument('--skip', action='append', choices=STEP_NAMES, default=[], metavar='STAGE',
                   help='Skip a setup stage and leave readiness incomplete; repeatable')
    p.add_argument('--without-classifier', action='store_true',
                   help='Set up core storage and retrieval without the optional classifier')
    p.add_argument('--confirm-detected', action='store_true',
                   help='Import every newly detected agent-memory source')
    p.add_argument('--force-virtualized-fs', action='store_true',
                   help='Accept the cloud-folder advisory; unsafe filesystems stay blocked')
    focused = p.add_mutually_exclusive_group()
    focused.add_argument('--emit-plan', action='store_true', help='Print a sample plan YAML')
    p.add_argument('--force', action='store_true', help='Replace Daecore-owned content shown in the plan, including customized sections')
    focused.add_argument(
        '--refresh-templates',
        action='store_true',
        help='Refresh stale Daecore-managed host templates and config blocks',
    )
    focused.add_argument('--check', action='store_true', help='Exit 0 if current, 1 if stale')
    p.add_argument(
        '--allow-editable-runtime',
        action='store_true',
        help=(
            'Allow MCP host configs to use an editable source-checkout runtime; '
            'for Daecore development only'
        ),
    )
    p.add_argument(
        '--yes',
        action='store_true',
        help='Approve the resolved changes without prompting; does not select hosts',
    )
    return p



def parse_args(argv: list[str] | None = None):
    """Validate the selected setup mode before operation admission."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.emit_plan and any((args.host, args.plan, args.force, args.yes, args.allow_editable_runtime)):
        parser.error('--emit-plan cannot be combined with configuration options')
    if args.check and (args.force or args.yes):
        parser.error('--check does not apply changes; omit --force and --yes')
    args.bootstrap = not any((args.accelerator, args.guide, args.check, args.refresh_templates, args.emit_plan))
    if not args.bootstrap and any((args.skip, args.confirm_detected, args.force_virtualized_fs, args.without_classifier)):
        parser.error('--skip, --confirm-detected, --force-virtualized-fs and --without-classifier apply only to full setup')
    if args.without_classifier and 'models' in args.skip:
        parser.error('--without-classifier selects the model set; do not also skip the models stage')
    if (args.accelerator or args.guide) and any((args.emit_plan, args.force, args.refresh_templates, args.check,
                                 args.allow_editable_runtime, args.yes)):
        parser.error('--accelerator and --guide cannot be combined with host setup options')
    return args



def _focused_setup_title(options) -> str:
    """The rail header names what focused setup acts on."""
    if options.refresh_templates:
        return 'Refreshing agent connections'
    if options.plan_file:
        return f'Applying {Path(options.plan_file).name}'
    if not options.hosts or 'detected' in options.hosts:
        return 'Connecting the detected agents'
    from .hosts import host_integration

    names = [host_integration(key).title for key in dict.fromkeys(options.hosts)]
    return 'Connecting ' + (names[0] if len(names) == 1 else ', '.join(names[:-1]) + ' and ' + names[-1])



def run(args) -> int:
    """Run a focused setup mode; the command layer owns full bootstrap routing."""
    if args.guide:
        from daecore.setup.guide import rendered_guide

        term.emit_line(rendered_guide())
        return 0
    if args.accelerator:
        from daecore.config import load_authority, resolve_setting
        from daecore.daemon.profile_setup import configure_accelerator
        from daecore.inference.memory_budget import pin_gpu_reserve_mb

        pin_gpu_reserve_mb(resolve_setting(load_authority('ordinary').raw, 'resources.gpu_reserve_mb'))
        return configure_accelerator(args.accelerator)

    if args.emit_plan:
        term.emit_line(SAMPLE_PLAN_YAML)
        return 0

    is_tty = sys.stdin.isatty()
    interactive = is_tty and not args.yes and not args.plan and not args.host
    prompt_on_tty = is_tty and not args.yes
    options = CliOptions(
        hosts=tuple(args.host or ()),
        plan_file=args.plan,
        yes=bool(args.yes),
        force=bool(args.force),
        refresh_templates=bool(args.refresh_templates),
        check=bool(args.check),
        emit_plan=False,
        interactive=interactive,
        prompt_on_tty=prompt_on_tty,
        allow_editable_runtime=bool(args.allow_editable_runtime),
    )

    try:
        if options.check:
            return _run(options)
        with term.lifecycle(_focused_setup_title(options), stream=sys.stdout) as flow:
            rc = _run(options, flow=flow)
            if not flow.finished:
                flow.finish(
                    'complete' if rc == 0 else 'failed',
                    detail='setup did not reach a terminal apply verdict',
                )
            return rc
    except ValueError as exc:
        term.step('fail', 'Setup refused', detail=str(exc), stream=sys.stderr)
        term.fix_hint('daecore setup --help', stream=sys.stderr)
        return 2



def _run(opts: CliOptions, *, flow=None) -> int:
    from daecore.daemon.uninstall_transaction import (
        RecoveryStatus,
        inspect_uninstall_transaction,
        recover_uninstall_transaction,
    )

    if opts.check:
        recovery = inspect_uninstall_transaction()
    else:
        recovery = recover_uninstall_transaction()
    if recovery.status in {
        RecoveryStatus.FAILED,
        RecoveryStatus.PENDING,
        RecoveryStatus.UNINSTALLED,
    }:
        term.step(
            'fail',
            'Setup cannot supersede uninstall state',
            detail=(
                'run `daecore setup` to rebuild the uninstalled system'
                if recovery.status is RecoveryStatus.UNINSTALLED
                else recovery.reason
            ),
            stream=sys.stderr,
        )
        if flow is not None:
            flow.finish('failed', detail='uninstall state still requires recovery')
        return 1
    if (
        recovery.applied
        and recovery.status is RecoveryStatus.ROLLED_BACK
    ):
        term.step(
            'ok',
            'Prior uninstall recovery applied',
            detail=recovery.reason,
            persistent=True,
            stream=sys.stdout,
        )
    resolved = resolve_setup_plan(opts, flow=flow)
    if isinstance(resolved, int):
        return resolved
    if opts.check:
        return report_check(list(resolved.host_plans))
    if not resolved.has_actions:
        # A NOOP is still a claimed postcondition. Validate it through the
        # same apply boundary so a file removed/changed during planning cannot
        # be reported as current.
        rc = apply_setup_plan(resolved, flow=flow)
        if flow is None and rc == 0:
            term.summary('Setup is current — nothing to do', stream=sys.stdout)
        return rc
    approval_rc = approve_setup_plan(resolved, flow=flow)
    if approval_rc is not None:
        return approval_rc
    return apply_setup_plan(resolved, flow=flow)
