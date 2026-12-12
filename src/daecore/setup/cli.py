"""CLI parsing and coordination for Daecore's setup phases."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from daecore import term
from daecore.command_help import page
from daecore.runtime_contracts import SUPPORTED_ACCELERATOR_MODES
from daecore.term.verb_help import DesignedVerbParser, advanced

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
from .review import joined, print_connection_review, title


def build_parser() -> argparse.ArgumentParser:
    """Return the `daecore setup` argparse parser.

    Kept separate so `daecore.cli` can attach it to the top-level
    subparsers without circular imports.
    """
    # No abbreviations: a removed flag such as `--force` must fail, not quietly
    # match the longer `--force-virtualized-fs` and accept its advisory.
    p = DesignedVerbParser(prog='daecore setup', allow_abbrev=False, **page('setup'))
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
    advanced(selector.add_argument(
        '--accelerator', choices=SUPPORTED_ACCELERATOR_MODES, metavar='MODE',
        help='Choose how models run, or `auto` to let Daecore pick; for troubleshooting',
    ))
    selector.add_argument('--guide', action='store_true', help='Print the agent skill and its connection, maintenance and diagnosis references')
    from daecore.setup import SKIPPABLE_STEPS

    p.add_argument('--skip', action='append', choices=SKIPPABLE_STEPS, default=[], metavar='STAGE',
                   help='Skip a stage and leave setup incomplete: setup (configure '
                        'agent apps), refresh (build workspace indexes), doctor (final checks); repeatable')
    p.add_argument('--confirm-detected', action='store_true',
                   help='Connect every newly detected agent memory source')
    p.add_argument('--force-virtualized-fs', action='store_true',
                   help='Accept the cloud-folder advisory; unsafe filesystems stay blocked')
    focused = p.add_mutually_exclusive_group()
    focused.add_argument(
        '--refresh-templates',
        action='store_true',
        help="Update Daecore's instructions and settings in your agent apps where they are out of date",
    )
    focused.add_argument('--check', action='store_true',
                         help="Check whether Daecore's instructions and settings in your agent apps are "
                              'current: exit 0 if they are, 1 if not or if an uninstall keeps Daecore from starting')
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
    if args.check and args.yes:
        parser.error('--check does not apply changes; omit --yes')
    args.bootstrap = not any((args.accelerator, args.guide, args.check, args.refresh_templates))
    if not args.bootstrap and any((args.skip, args.confirm_detected, args.force_virtualized_fs)):
        parser.error('--skip, --confirm-detected and --force-virtualized-fs apply only to full setup')
    if (args.accelerator or args.guide) and (args.refresh_templates or args.check):
        parser.error('--accelerator and --guide cannot be combined with --refresh-templates or --check')
    if (args.accelerator or args.guide) and args.yes:
        parser.error('--yes approves the changes of a full setup; omit it with --accelerator and --guide')
    return args



def _focused_setup_title(options) -> str:
    """The flow header names what focused setup acts on."""
    if options.check:
        return 'Checking agent connections'
    if options.refresh_templates:
        return 'Refreshing agent connections'
    if options.plan_file:
        return f'Applying {Path(options.plan_file).name}'
    if not options.hosts or 'detected' in options.hosts:
        return 'Connecting the detected agents'
    # The order the review and the verdict use, whatever order the options came in.
    return 'Connecting ' + joined(title(key) for key in HOST_KEYS if key in options.hosts)



def run(args) -> int:
    """Run a focused setup mode; the command layer owns full bootstrap routing."""
    if args.guide:
        from daecore.setup.guide import print_guide

        return print_guide()
    if args.accelerator:
        if _uninstall_state(check=False) is None:
            return 1
        from daecore.config import load_authority, resolve_setting
        from daecore.daemon.profile_setup import configure_accelerator
        from daecore.inference.memory_budget import pin_gpu_reserve_mb

        pin_gpu_reserve_mb(resolve_setting(load_authority('ordinary').raw, 'resources.gpu_reserve_mb'))
        return configure_accelerator(args.accelerator)

    is_tty = sys.stdin.isatty()
    interactive = is_tty and not args.yes and not args.plan and not args.host
    prompt_on_tty = is_tty and not args.yes
    options = CliOptions(
        hosts=tuple(args.host or ()),
        plan_file=args.plan,
        yes=bool(args.yes),
        refresh_templates=bool(args.refresh_templates),
        check=bool(args.check),
        interactive=interactive,
        prompt_on_tty=prompt_on_tty,
    )

    with term.lifecycle(_focused_setup_title(options), stream=sys.stdout) as flow:
        try:
            rc = _run(options, flow=flow)
        except ValueError as exc:
            # The refusal and its fix are told once, on their own rows; the verdict only closes the run.
            term.step('fail', 'Setup refused', detail=str(exc), stream=sys.stderr)
            term.fix_hint('daecore setup --help', stream=sys.stderr)
            flow.finish('failed', title='Setup did not finish')
            return 2
        if not flow.finished:
            # Only a refusal before any write leaves the flow open.
            flow.finish('complete' if rc == 0 else 'failed', title=None if rc == 0 else 'Setup did not finish',
                        detail=None if rc == 0 else 'nothing changed')
        return rc



def _uninstall_state(*, check: bool, flow=None) -> bool | None:
    """None refuses a write or an unfinished uninstall. Only inspection may report a completed block."""
    from daecore.daemon.uninstall_transaction import (
        RecoveryStatus,
        inspect_uninstall_transaction,
        recover_uninstall_transaction,
    )

    if check:
        recovery = inspect_uninstall_transaction()
    else:
        recovery = recover_uninstall_transaction()
    # The check only reads, so a finished uninstall's block does not stop it; the check names the block
    # first, so a planning failure below still leaves it on screen.
    blocked = check and recovery.status is RecoveryStatus.UNINSTALLED
    if blocked:
        from daecore.relay_support.startup import refusal_sentence

        term.step('warn', 'Daecore cannot start', detail=refusal_sentence(recovery.as_dict()),
                  persistent=True, stream=sys.stdout)
    if not blocked and recovery.status in {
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
        return None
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
    return blocked


def _run(opts: CliOptions, *, flow=None) -> int:
    blocked = _uninstall_state(check=opts.check, flow=flow)
    if blocked is None:
        return 1
    resolved = resolve_setup_plan(opts, flow=flow)
    if isinstance(resolved, int):
        return resolved
    if opts.check:
        return report_check(list(resolved.host_plans), flow=flow, blocked=blocked)
    print_connection_review(resolved)
    if not resolved.has_actions:
        # A NOOP is still a claimed postcondition. Validate it through the
        # same apply boundary so a file removed/changed during planning cannot
        # be reported as current. Nothing changes, so there is nothing to approve.
        return apply_setup_plan(resolved, flow=flow)
    approval_rc = approve_setup_plan(resolved, flow=flow)
    if approval_rc is not None:
        return approval_rc
    return apply_setup_plan(resolved, flow=flow)
