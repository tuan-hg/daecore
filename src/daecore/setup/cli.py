"""`daecore setup` — wire Daecore into agent hosts.

Top-level entry: `main(argv)` is called from `daecore.cli` after the
`setup` subparser triggers. Splits cleanly so the CLI can be reused
from tests without going through argparse.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe
from daecore.setup.merge.types import MergeAction, SetupError
from daecore.term.verb_help import DesignedVerbParser

from .. import term
from .config import load_setup_config
from .detection import detect_all
from .execute import (
    ApplyOutcome,
    apply_plans,
    validate_plan_preimages,
)
from .hosts import HOST_INTEGRATIONS, HOST_KEYS
from .plan import HostPlan, PlanItem, build_plan
from .plan_file import SAMPLE_PLAN_YAML, load_plan_file
from .render import build_render_params, references_stable_relay, runtime_project_location

ACTION_SYMBOL = {
    MergeAction.CREATE: 'CREATE',
    MergeAction.MERGE_SECTION: 'MERGE',
    MergeAction.MERGE_KEYS: 'MERGE',
    MergeAction.STALE_REFRESH: 'UPDATE',
    MergeAction.CUSTOMIZED: 'CUSTOM',
    MergeAction.NOOP: 'NOOP',
    MergeAction.ORPHAN_FILE_NO_MARKER: 'ORPHAN',
}

# A resolved plan has not applied anything yet: pending writes are neutral,
# while ambiguous/customized inputs are warnings.  The check surface uses a
# separate warning map below because every displayed row is unresolved drift.
_PLAN_ACTION_STATUS = {
    MergeAction.CREATE: 'info',
    MergeAction.MERGE_SECTION: 'info',
    MergeAction.MERGE_KEYS: 'info',
    MergeAction.STALE_REFRESH: 'info',
    MergeAction.CUSTOMIZED: 'warn',
    MergeAction.NOOP: 'skip',
    MergeAction.ORPHAN_FILE_NO_MARKER: 'warn',
}

_CHECK_ACTION_STATUS = {
    action: 'warn'
    for action in MergeAction
    if action is not MergeAction.NOOP
}


@dataclass(frozen=True)
class CliOptions:
    """Parsed CLI flags + derived choices."""

    hosts: tuple[str, ...]
    plan_file: Path | None
    yes: bool
    force: bool
    refresh_templates: bool
    check: bool
    emit_plan: bool
    interactive: bool
    prompt_on_tty: bool = False
    allow_editable_runtime: bool = False
    owned_only: bool = False


@dataclass(frozen=True)
class StableRelayPlan:
    """Read-only stable-relay action resolved before setup approval."""

    source: Path | None
    destination: Path
    needs_write: bool
    error: str | None = None
    payload: bytes | None = None
    destination_exists: bool | None = None
    destination_hash: str | None = None
    applicable: bool = True


@dataclass(frozen=True)
class ResolvedSetupPlan:
    """Concrete setup actions frozen before any approval or mutation."""

    options: CliOptions
    host_plans: tuple[HostPlan, ...]
    relay: StableRelayPlan | None = None
    relay_dependent_items: tuple[tuple[HostPlan, PlanItem], ...] = ()
    has_actions: bool = False
    # Identity of the setup values used to render this exact plan.  The
    # success stamp records the plan, not a later reread of a concurrently
    # edited authority file.
    setup_hash: str | None = None
    advisories: tuple[str, ...] = ()

    @property
    def selected_hosts(self) -> tuple[str, ...]:
        return tuple(plan.host for plan in self.host_plans if plan.enabled and plan.host in HOST_KEYS)

    @property
    def write_count(self) -> int:
        return sum(
            1
            for host_plan in self.host_plans
            if host_plan.enabled
            for item in host_plan.items
            if item.merge_plan.is_writable
        )


# Hosts are selected by exact name, so the hint lists every accepted one.
HOST_SELECTION_HINT = f"daecore setup --host <{'|'.join(('detected', *HOST_KEYS))}> --yes"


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
    selector.add_argument('--accelerator', choices=('auto', 'cpu', 'cuda', 'vulkan'), help=argparse.SUPPRESS)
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


def resolve_setup_plan(
    opts: CliOptions,
    *,
    flow=None,
    connected: bool = False,
    setup_config=None,
    select_hosts=None,
) -> ResolvedSetupPlan | int:
    """Resolve and preflight the complete setup plan without applying it.

    The integer return values are terminal resolution outcomes (usage,
    cancellation, or failed preflight). A returned ``ResolvedSetupPlan`` is
    the only object accepted by the approval and apply phases.
    """
    if setup_config is None:
        setup_config = load_setup_config('exact')
    from daecore.config import setup_identity

    setup_hash = setup_identity(setup_config)
    # Host detection is a handful of user-home probes — instant, no spinner.
    if flow is not None:
        flow.stage(
            'resolved',
            'Detecting agent hosts',
            detail='user-scoped host integrations',
        )
    signals = detect_all()
    ownership_derived = False
    if opts.plan_file is not None:
        parsed = load_plan_file(opts.plan_file)
        enabled = dict(parsed.enabled_hosts)
    elif opts.hosts:
        enabled = _enabled_from_flags(opts.hosts, signals)
    elif opts.owned_only or opts.refresh_templates or opts.check:
        # Managed refresh/check resolves ownership from frozen merge actions
        # below. Start with every adapter solely so the read-only planner can
        # inspect its targets; mere positive detection never becomes selection.
        enabled = dict.fromkeys(HOST_KEYS, True)
        ownership_derived = True
    elif opts.interactive:
        try:
            if flow is not None:
                detected = sum(1 for signal in signals.values() if signal.detected)
                flow.stage(
                    'resolved',
                    'Selecting agent hosts',
                    detail=f'{detected} detected · space toggles selection',
                )
            enabled = (select_hosts(signals) if select_hosts is not None else
                       _interactive_pick(signals, connected=connected or flow is not None))
        except KeyboardInterrupt:
            term.aborted('host selection canceled; nothing was changed', stream=sys.stderr)
            return 130
    else:
        term.step(
            'fail',
            'Setup selection required',
            detail=(
                'non-interactive runs must pass --host, --plan, --check, '
                '--refresh-templates, or --emit-plan'
            ),
            stream=sys.stderr,
        )
        term.fix_hint(HOST_SELECTION_HINT, stream=sys.stderr)
        return 2
    from daecore import __version__

    try:
        render_params = build_render_params(
            daecore_version=__version__,
            daemon_port=setup_config.daemon_port,
            codex_approval_mode=setup_config.codex_approval_mode,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        term.step('fail', 'Host launcher is unavailable', detail=str(exc), stream=sys.stderr)
        return 1

    # Template render: per enabled host this renders the asset, normalises +
    # hashes the content, and diffs it against the on-disk target through the
    # merge engine. Perceptible across several hosts; pure computation with no
    # prompt, so the spinner body is hang-safe.
    if flow is not None:
        flow.stage(
            'preflight',
            'Resolving host templates',
            detail=f'{sum(1 for active in enabled.values() if active)} selected',
        )
        plans = build_plan(
            enabled_hosts=enabled,
            render_params=render_params,
        )
    else:
        with term.task('Rendering host templates', stream=sys.stdout) as _t:
            plans = build_plan(
                enabled_hosts=enabled,
                render_params=render_params,
            )
            _t.stop(detail='configuration plan prepared')

    if ownership_derived:
        from .assurance_provider import owned_hosts as managed_hosts

        # CREATE/MERGE actions prove only that an adapter *could* be installed
        # into an absent or user-owned surface; managed refresh and update
        # reach only hosts whose current artifacts Daecore already owns. A
        # host that is not managed still sheds what an earlier version left.
        owned_hosts = managed_hosts(plans)
        enabled = {host: host in owned_hosts for host in HOST_KEYS}
        for host_plan in plans:
            if host_plan.host == 'shared' or host_plan.host in owned_hosts:
                continue
            if host_plan.evaluated:
                # A parsed, unowned host is outside managed refresh/check.
                # Unreadable targets still retain their planning failure.
                host_plan.planning_error = None
            retiring = [item for item in host_plan.items if item.retires is not None]
            if retiring:
                host_plan.items = retiring
                host_plan.enabled = True
                host_plan.skip_reason = None
            else:
                host_plan.enabled = False
                host_plan.skip_reason = 'no Daecore-owned host artifact found'

    # `--check` never writes host config, so the accidental-wiring refusal has
    # nothing to protect there — a read-only drift check from a source
    # checkout must report drift, not refuse. Every writing path below still
    # passes through the guard.
    if not opts.check:
        _validate_runtime_isolation(enabled, opts)
    if flow is not None:
        flow.stage(
            'preflight',
            'Validating host and runtime',
            detail=term.count(sum(1 for active in enabled.values() if active), 'host'),
        )

    planning_errors = [plan for plan in plans if plan.planning_error]
    if planning_errors:
        for host_plan in planning_errors:
            term.step(
                'fail',
                f'{host_plan.host} planning failed',
                detail=host_plan.planning_error,
                stream=sys.stderr,
            )
        if flow is not None:
            flow.finish(
                'failed',
                detail='selected host plans are not safe to apply; nothing changed',
            )
        else:
            term.summary(
                'Setup preflight failed — nothing was changed',
                ok=False,
                stream=sys.stderr,
            )
        return 1

    advisory = _cursor_node_advisory(plans)
    advisories = (advisory,) if advisory else ()
    for detail in advisories:
        term.step('warn', 'Cursor session prerequisite', detail=detail, persistent=True, stream=sys.stdout)
    for label, detail in _host_sandbox_notes(plans):
        term.step('info', label, detail=detail, persistent=True, stream=sys.stdout)

    if opts.check:
        return ResolvedSetupPlan(
            options=opts,
            host_plans=tuple(plans),
            setup_hash=setup_hash,
            advisories=advisories,
        )

    # Resolve every remaining action without mutation. Stable-relay
    # publication belongs to the unchanged plan applied below.
    relay_dependent_items = [
        (host_plan, item)
        for host_plan in plans
        if host_plan.enabled
        for item in host_plan.items
        if references_stable_relay(item.template_text)
    ]
    if relay_dependent_items:
        relay_plan = _build_stable_relay_plan()
    else:
        from daecore.paths import relay_script_path

        relay_plan = StableRelayPlan(
            source=None,
            destination=relay_script_path(),
            needs_write=False,
            applicable=False,
        )

    if flow is not None:
        write_count = sum(
            1
            for host_plan in plans
            if host_plan.enabled
            for item in host_plan.items
            if item.merge_plan.is_writable
        )
        flow.stage(
            'resolved',
            'Resolved setup plan',
            detail=f'{term.count(write_count, "host write")}; relay='
                   f'{"publish" if relay_plan.needs_write else "current"}',
        )
    _print_plan_summary(plans, connected=connected or flow is not None)
    _print_dependency_plan(relay_plan)

    if relay_plan.error and relay_dependent_items:
        hosts = ', '.join(sorted({hp.host for hp, _ in relay_dependent_items}))
        term.step(
            'fail',
            'Relay preflight',
            detail=f'{relay_plan.error}; relay-referencing writes blocked for: {hosts}',
            stream=sys.stdout,
        )
        if flow is not None:
            flow.finish(
                'failed',
                detail='stable relay could not be verified; host files unchanged',
            )
        else:
            term.summary(
                'Setup preflight failed — nothing was changed',
                ok=False,
                stream=sys.stdout,
            )
        return 1

    has_actions = _has_writes(plans) or relay_plan.needs_write
    return ResolvedSetupPlan(
        options=opts,
        host_plans=tuple(plans),
        relay=relay_plan,
        relay_dependent_items=tuple(relay_dependent_items),
        has_actions=has_actions,
        setup_hash=setup_hash,
        advisories=advisories,
    )


def approve_setup_plan(plan: ResolvedSetupPlan, *, flow=None) -> int | None:
    """Approve ``plan`` without changing its mutation policy.

    Returns ``None`` when approved, otherwise the command exit code. The only
    permitted plan refinement is the standalone interactive refresh picker,
    which resolves explicit per-file approvals before apply. Install passes a
    plan already covered by its top-level approval and does not call this
    function.
    """
    opts = plan.options
    plans = list(plan.host_plans)

    # Refresh has a per-file selection flow. An interactive [a]ll and --yes
    # both approve every displayed action; declines become NOOP before apply.
    approved_by_refresh_prompt = False
    if (
        opts.refresh_templates
        and opts.prompt_on_tty
        and _has_writes(plans)
    ):
        _interactive_refresh_templates_prompt(plans)
        approved_by_refresh_prompt = _has_writes(plans)

    dependency_approval_required = bool(
        plan.relay is not None and plan.relay.needs_write
    )
    if not approved_by_refresh_prompt or dependency_approval_required:
        from daecore.approval import approve_binary

        if flow is not None:
            flow.stage(
                'approval',
                'Approval',
                detail='--yes' if opts.yes else 'interactive confirmation',
            )
        decision = approve_binary(
            prompt=(
                'Apply this resolved setup plan, including relay publication?'
                if dependency_approval_required
                else 'Apply this resolved setup plan?'
            ),
            assume_yes=opts.yes,
            dry_run=False,
            stream=sys.stderr,
        )
        if not decision.approved:
            if decision.detail:
                term.step(
                    'fail', 'Setup approval refused', detail=decision.detail,
                    stream=sys.stderr,
                )
            term.aborted('setup plan was not applied', stream=sys.stderr)
            if flow is not None:
                flow.finish(
                    'failed' if decision.status.value == 'refused' else 'interrupted',
                    detail='setup plan was not approved',
                )
            return 2 if decision.status.value == 'refused' else 1
        if flow is not None:
            flow.approval_granted(
                detail=(
                    '--yes approval recorded'
                    if opts.yes
                    else 'interactive approval granted'
                ),
            )
    elif flow is not None:
        flow.stage('approval', 'Approval', detail='interactive per-file selection')
        flow.approval_granted(detail='interactive per-file selection approved')
    return None


def validate_setup_plan(plan: ResolvedSetupPlan) -> str | None:
    """Revalidate every frozen setup preimage before the first mutation."""
    opts = plan.options
    host_mismatch = validate_plan_preimages(
        list(plan.host_plans),
        include_customized=opts.refresh_templates or opts.force,
    )
    if host_mismatch:
        return host_mismatch

    relay = plan.relay
    if relay is None:
        return 'setup plan is missing its stable-relay preflight'
    # The relay SOURCE is not re-read here: custody reads it once at
    # publication and refuses a digest that is not the approved one, which is
    # the one check that cannot be raced. Only the destination preimage is
    # validated with every other planned target.
    if relay.destination_exists is not None:
        try:
            actual_exists = file_probe.path_exists(relay.destination)
            if actual_exists != relay.destination_exists:
                return 'stable relay existence changed after setup plan resolution'
            if actual_exists:
                actual_hash = hashlib.sha256(relay.destination.read_bytes()).hexdigest()
                if actual_hash != relay.destination_hash:
                    return 'stable relay content changed after setup plan resolution'
        except OSError as exc:
            return f'could not validate stable relay preimage: {exc}'

    return None


def apply_setup_plan(
    plan: ResolvedSetupPlan,
    *,
    flow=None,
    connected: bool = False,
    allow_completed_uninstall: bool = False,
) -> int:
    """Apply one approved plan under the user-wide host-writer lease.

    ``allow_completed_uninstall`` is reserved for the enclosing install DAG:
    it permits that already-approved rebuild to restore host wiring while the
    completed full-uninstall tombstone continues fencing every daemon spawn.
    Pending or failed recovery always blocks, and standalone setup never opts
    into this exception.
    """
    from daecore.daemon.uninstall_transaction import (
        RecoveryStatus,
        recover_uninstall_transaction,
    )

    recovery = recover_uninstall_transaction()
    blocked = recovery.status in {
        RecoveryStatus.FAILED,
        RecoveryStatus.PENDING,
    } or (
        recovery.status is RecoveryStatus.UNINSTALLED
        and not allow_completed_uninstall
    )
    if blocked:
        term.step(
            'fail',
            'Setup blocked by uninstall state',
            detail=(
                'run `daecore setup` to rebuild the uninstalled system'
                if recovery.status is RecoveryStatus.UNINSTALLED
                else recovery.reason
            ),
            stream=sys.stderr,
        )
        return 1
    from daecore.lifecycle_gate import acquire_host_config_lease

    try:
        attempt = acquire_host_config_lease(operation='setup')
    except OSError as exc:
        term.step(
            'fail', 'Host configuration writer unavailable',
            detail=term.reason(exc), stream=sys.stderr,
        )
        return 1
    if attempt.lease is None:
        term.step(
            'fail', 'Host configuration writer busy',
            detail=attempt.decision.reason, stream=sys.stderr,
        )
        return 1
    try:
        return _apply_setup_plan_locked(plan, flow=flow, connected=connected)
    finally:
        attempt.lease.release()


def _apply_setup_plan_locked(
    plan: ResolvedSetupPlan,
    *,
    flow=None,
    connected: bool = False,
) -> int:
    """Apply exactly one approved setup plan; this function never prompts."""
    opts = plan.options
    plans = list(plan.host_plans)
    relay_plan = plan.relay
    if relay_plan is None:
        raise ValueError('setup apply requires a fully resolved relay plan')
    relay_dependent_items = list(plan.relay_dependent_items)

    stale = validate_setup_plan(plan)
    if stale:
        term.step(
            'fail',
            'Setup plan is stale',
            detail=f'{stale}; nothing was changed',
            stream=sys.stderr,
        )
        if flow is not None:
            flow.finish(
                'failed',
                detail='approved host plan no longer matches disk; nothing changed',
            )
        return 1

    # Every target this run may write enters the record before any is
    # written, so an interrupted run never leaves a file a later version
    # cannot find to remove.
    from daecore.setup.record import read_record, updated_record, write_record

    record_hosts, record_current = _recorded_inputs(plans)
    try:
        write_record((*read_record(), *record_current))
    except (OSError, SetupError) as exc:
        term.step(
            'fail',
            'Setup target record',
            detail=f'{exc}; nothing was changed',
            stream=sys.stderr,
        )
        if flow is not None:
            flow.finish('failed', detail='setup target record could not be saved; nothing changed')
        return 1

    # Approval is complete. Only this region may publish the relay or write
    # host configuration.
    if flow is not None:
        flow.stage(
            'apply',
            'Applying setup plan',
            detail='publishing relay and host configuration',
        )
    relay_failed = False
    if relay_plan.needs_write:
        from daecore.daemon import runtime

        relay_detail = str(relay_plan.destination)
        if relay_plan.payload is None:
            relay_failed = True
            relay_detail = 'setup plan carries no approved relay bytes'
        else:
            try:
                # The approved bytes or nothing: custody refuses a source or a
                # stable copy that changed since the plan froze them.
                runtime.publish_selected_relay(
                    approved_sha256=hashlib.sha256(relay_plan.payload).hexdigest(),
                    expected_destination_sha256=relay_plan.destination_hash,
                )
            except runtime.RuntimeCustodyError as exc:
                relay_failed = True
                relay_detail = str(exc)
        term.step(
            'fail' if relay_failed else 'ok',
            'Stable relay',
            detail=relay_detail,
            stream=sys.stdout,
        )
    elif relay_plan.error:
        term.step('warn', 'Stable relay', detail=relay_plan.error, stream=sys.stdout)

    relay_blocked_items = relay_dependent_items if relay_failed else []
    if relay_blocked_items:
        hosts = ', '.join(sorted({hp.host for hp, _ in relay_blocked_items}))
        term.step(
            'fail', 'Relay path',
            detail='could not provision the stable MCP relay copy -- refusing '
                   f'to write relay-referencing config for: {hosts}',
            stream=sys.stdout,
        )

    skip_customized = not opts.refresh_templates and not opts.force
    # Interactive [y]/[a] and --yes approve the same customized replacements.
    # Sidecars remain an apply primitive but are not a second CLI meaning of yes.
    sidecar_customized = False
    # Withhold any relay-blocked items from what actually reaches disk --
    # `apply_plans` never learns they existed, so it cannot write them by
    # falling through some other branch. Everything else in `plans` is
    # unaffected: a failed relay copy blocks only the writes that would
    # reference it.
    plans_to_apply = plans
    if relay_blocked_items:
        blocked_ids = {id(item) for _host_plan, item in relay_blocked_items}
        plans_to_apply = [
            HostPlan(
                host=host_plan.host,
                enabled=host_plan.enabled,
                items=[it for it in host_plan.items if id(it) not in blocked_ids],
                skip_reason=host_plan.skip_reason,
                planning_error=host_plan.planning_error,
            )
            if any(id(it) in blocked_ids for it in host_plan.items)
            else host_plan
            for host_plan in plans
        ]

    # Disk writes for every planned host action. The interactive
    # refresh/confirm prompts already ran above, so this region is
    # prompt-free and the spinner is guaranteed to reach .stop().
    with term.task('Applying host configurations', stream=sys.stdout) as _t:
        report = apply_plans(
            plans_to_apply,
            skip_customized=skip_customized,
            sidecar_customized=sidecar_customized,
        )
        for _host_plan, item in relay_blocked_items:
            report.outcomes.append(
                ApplyOutcome(
                    item=item,
                    status='failed',
                    error=(
                        'stable MCP relay copy is missing on disk; refusing to '
                        'write a config that would reference it'
                    ),
                )
            )
        _t.stop(
            'fail' if report.failed else 'ok',
            detail=(
                f'written={report.written} '
                f'noop={report.noop} failed={report.failed}'
            ),
        )
    _print_apply_report(
        report,
        render_verdict=not connected,
    )
    rc = 0 if report.all_ok and not relay_failed else 1
    # A retired target leaves the record only once its removal was written;
    # a declined, skipped or failed removal stays for the next run.
    written = {id(outcome.item) for outcome in report.outcomes if outcome.status == 'written'}
    unremoved = [
        item.retires
        for host_plan in plans
        if host_plan.enabled
        for item in host_plan.items
        if item.retires is not None and id(item) not in written
    ]
    try:
        write_record(updated_record(read_record(), record_hosts, record_current, unremoved))
    except (OSError, SetupError) as exc:
        term.step(
            'fail',
            'Setup target record',
            detail=f'{exc}; the earlier record still names every target',
            stream=sys.stderr,
        )
        rc = 1
    if rc == 0:
        try:
            from daecore import __version__
            from daecore.assurance_runtime.builtin import reconcile_builtin_intents

            reconcile_builtin_intents(
                source="setup",
                source_version=__version__,
                managed_capability_ids=frozenset({
                    "host.integrations",
                    "models.acceleration",
                }),
                enabled_capability_ids=frozenset({"host.integrations", "models.acceleration"}),
            )
        except (OSError, ValueError, RuntimeError) as exc:
            term.step(
                'fail',
                'Assurance intent registry',
                detail=term.reason(exc),
                stream=sys.stderr,
            )
            rc = 1
    if rc == 0 and plan.setup_hash is not None:
        from daecore.config import write_setup_config_stamp
        from daecore.workspace.config_transaction import accept_active_authority

        if not (
            write_setup_config_stamp(plan.setup_hash)
            and accept_active_authority(plan.setup_hash)
        ):
            term.step(
                'warn',
                'Setup application receipt was not saved',
                detail='host changes succeeded; rerun setup after restoring ~/.daecore writes',
                stream=sys.stderr,
            )
    if flow is not None:
        flow.stage(
            'verify',
            'Verifying host configuration',
            detail=(
                f'written={report.written}; '
                f'noop={report.noop}; failed={report.failed}'
            ),
        )
        flow.finish(
            'ready' if rc == 0 else 'failed',
            detail=(
                f'host configuration verified; written={report.written}; '
                f'unchanged={report.noop}'
                if rc == 0
                else 'required host actions remain unresolved'
            ),
        )
    return rc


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
        return _do_check(list(resolved.host_plans))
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


def _build_stable_relay_plan() -> StableRelayPlan:
    """Resolve stable-relay source/destination and whether bytes would change.

    The source is the relay hosts must launch under custody's rule (the
    selected runtime's, else the running package's), so the plan freezes
    exactly the bytes ``runtime.publish_selected_relay`` will publish.
    """
    from daecore.daemon import runtime
    from daecore.paths import relay_script_path

    destination = relay_script_path()
    try:
        source = runtime.selected_relay_source()
    except runtime.RuntimeCustodyError as exc:
        return StableRelayPlan(
            source=None,
            destination=destination,
            needs_write=False,
            error=str(exc),
        )
    try:
        payload = source.read_bytes()
        try:
            destination_payload = destination.read_bytes()
        except FileNotFoundError:
            destination_payload = None
        destination_exists = destination_payload is not None
        destination_hash = (
            hashlib.sha256(destination_payload).hexdigest()
            if destination_payload is not None
            else None
        )
        if destination_payload == payload:
            return StableRelayPlan(
                source,
                destination,
                needs_write=False,
                payload=payload,
                destination_exists=destination_exists,
                destination_hash=destination_hash,
            )
        ancestor = destination.parent
        while not file_probe.path_exists(ancestor) and ancestor != ancestor.parent:
            ancestor = ancestor.parent
        if not file_probe.path_is_dir(ancestor) or not os.access(ancestor, os.W_OK):
            return StableRelayPlan(
                source,
                destination,
                needs_write=False,
                error=f'stable relay destination is not writable: {destination.parent}',
                payload=payload,
                destination_exists=destination_exists,
                destination_hash=destination_hash,
            )
    except OSError as exc:
        return StableRelayPlan(
            source,
            destination,
            needs_write=False,
            error=f'cannot preflight stable relay publication: {exc}',
        )
    return StableRelayPlan(
        source,
        destination,
        needs_write=True,
        payload=payload,
        destination_exists=destination_exists,
        destination_hash=destination_hash,
    )


def _print_dependency_plan(relay_plan: StableRelayPlan) -> None:
    """Render non-host actions that share setup's approval boundary."""
    from daecore import term

    if not relay_plan.applicable:
        term.step(
            'skip', 'Stable relay', detail='not required by selected hosts',
            stream=sys.stdout,
        )
    elif relay_plan.error:
        term.step('warn', 'Stable relay', detail=relay_plan.error, stream=sys.stdout)
    elif relay_plan.needs_write:
        term.step(
            'info',
            'Stable relay',
            detail=f'publish {relay_plan.destination}',
            stream=sys.stdout,
        )
    else:
        term.step('skip', 'Stable relay', detail='current', stream=sys.stdout)


def _interactive_refresh_templates_prompt(plans: list[HostPlan]) -> None:
    """Per-file `[y/n/a/q]` prompt for `--refresh-templates`.

    `[a]ll` flips every remaining item's plan to action-effective
    (leave action intact; the caller's `skip_customized=False` already
    permits writes). `[q]uit` flags subsequent items as skipped by
    forcing their action to NOOP. `[n]o` flags this item only.

    ``MergePlan`` is mutable-by-design here: each item's
    ``merge_plan.action`` transitions ``MergeAction.PROMPT`` →
    ``MergeAction.NOOP`` (or stays as-is for `[y]es`) in place as the
    operator answers. Callers downstream of this prompt should not
    assume read-only semantics post-prompt; build the plan, run the
    prompt, then inspect the (possibly-mutated) actions before
    dispatch.
    """
    accept_all = False
    for host_plan in plans:
        if not host_plan.enabled:
            continue
        for item in host_plan.items:
            # A refused target writes nothing, so there is nothing to approve.
            if item.merge_plan.action in (MergeAction.NOOP, MergeAction.ORPHAN_FILE_NO_MARKER):
                continue
            if accept_all:
                continue
            label = ACTION_SYMBOL[item.merge_plan.action]
            path = _shorten_path(item.target_path)
            term.step(
                'info',
                f'[{label}] {path}',
                detail=item.merge_plan.rationale,
                stream=sys.stderr,
            )
            if item.merge_plan.diff_preview:
                preview = '\n'.join(
                    f'    {line}'
                    for line in item.merge_plan.diff_preview.splitlines()[:30]
                )
                term.block('  diff (first 30 lines)\n' + preview, stream=sys.stderr)
            try:
                ans = term.choose(
                    'Apply this managed replacement?',
                    [
                        ('y', 'yes, apply this file'),
                        ('n', 'no, keep this file'),
                        ('a', 'apply this and all remaining files'),
                        ('q', 'quit and keep every remaining file'),
                    ],
                    default='n',
                    stream=sys.stderr,
                )
            except (EOFError, RuntimeError):
                ans = 'n'
            if ans.startswith('a'):
                accept_all = True
            elif ans.startswith('q'):
                item.merge_plan.action = MergeAction.NOOP
                item.merge_plan.rationale = 'user quit refresh-templates loop'
                # Mark the rest as NOOP too.
                _flag_remaining_noop(plans, host_plan, item)
                return
            elif not ans.startswith('y'):
                item.merge_plan.action = MergeAction.NOOP
                item.merge_plan.rationale = 'user declined refresh-templates for this file'


def _flag_remaining_noop(plans: list[HostPlan], current_host: HostPlan, current_item: PlanItem) -> None:
    """Mark every plan item after `current_item` as NOOP — `quit` semantics."""
    seen_current = False
    for host_plan in plans:
        if not host_plan.enabled:
            continue
        for item in host_plan.items:
            if not seen_current:
                if item is current_item:
                    seen_current = True
                continue
            item.merge_plan.action = MergeAction.NOOP
            item.merge_plan.rationale = 'user quit refresh-templates loop'


def _validate_runtime_isolation(enabled: dict[str, bool], opts: CliOptions) -> None:
    """Refuse accidental global MCP wiring to an editable Daecore checkout."""
    if not any(enabled.get(host) for host in HOST_KEYS):
        return
    if opts.allow_editable_runtime:
        return
    source_backed = runtime_project_location()
    if source_backed is None:
        return
    raise ValueError(
        'refusing to write MCP host config from an editable/source Daecore runtime. '
        f'This interpreter imports live source from {source_backed}; wiring an '
        'agent host to it means normal tool calls change when this '
        'source checkout is edited. Reinstall Daecore as a non-editable wheel/pipx '
        'runtime, or pass --allow-editable-runtime only for deliberate Daecore '
        'development.'
    )


def _enabled_from_flags(hosts: tuple[str, ...], signals: dict) -> dict[str, bool]:
    """Translate `--host` flags into the enabled-hosts mapping."""
    unknown = sorted(set(hosts) - {*HOST_KEYS, 'detected'})
    if unknown:
        raise ValueError(
            f'unknown host selector(s): {", ".join(unknown)}; use an exact host '
            'name or the explicit `detected` strategy'
        )
    enabled = {host: False for host in HOST_KEYS}
    if 'detected' in hosts:
        for host in HOST_KEYS:
            enabled[host] = bool(signals[host].detected)
    for host in hosts:
        if host != 'detected':
            enabled[host] = True
    return enabled


def _recorded_inputs(plans: list[HostPlan]):
    """The hosts an approved plan reconciles and the current targets it keeps.

    Every host the planner evaluated is reconciled, including one managed
    refresh then skipped: none of its files holds Daecore content any longer,
    so its entries need not outlive this run. A host left out of the
    selection, or whose planning failed, keeps its entries.
    """
    from daecore.setup.record import declared_targets, target_key

    keys = {
        target_key(item.target_path)
        for host_plan in plans
        if host_plan.enabled
        for item in host_plan.items
        if item.retires is None
    }
    hosts = tuple(host_plan.host for host_plan in plans if host_plan.evaluated)
    return hosts, tuple(
        target for target in declared_targets(hosts) if target_key(target.target_path) in keys
    )


# Width of the fixed scope tag column, so the description column lines up.
_SCOPE_TAG = 'user'


def _interactive_pick(
    signals: dict,
    *,
    connected: bool = False,
) -> dict[str, bool]:
    """Render the questionary checklist; return enabled-hosts mapping.

    Falls back to a plain stdin loop when `questionary` isn't installed,
    so the CLI still works in minimal environments.
    """
    try:
        import questionary
    except ImportError:
        return _stdin_pick(signals, connected=connected)

    from daecore.term._questionary import (
        CHECKLIST_INSTRUCTION,
        checklist_separator,
        checklist_style,
        checklist_title,
    )

    name_w = max(len(entry.title) for entry in HOST_INTEGRATIONS)
    choices: list = [
        questionary.Separator(
            checklist_separator('Agent hosts', 'user scope · every workspace'),
        ),
    ]
    for entry in HOST_INTEGRATIONS:
        label = checklist_title(
            entry.title,
            _SCOPE_TAG,
            entry.summary,
            name_width=name_w,
            meta_width=len(_SCOPE_TAG),
        )
        choices.append(questionary.Choice(
            label, value=entry.key, checked=signals[entry.key].detected,
        ))

    if not connected:
        term.header(
            'Set up Daecore',
            'choose agent hosts',
            stream=sys.stderr,
        )
    with term.suspend_live_output(stream=sys.stderr):
        picked = questionary.checkbox(
            'Select hosts to set up:',
            choices=choices,
            instruction=CHECKLIST_INSTRUCTION,
            style=checklist_style(),
        ).ask()
    if picked is None:
        raise KeyboardInterrupt
    return {h: (h in picked) for h in HOST_KEYS}


def _stdin_pick(
    signals: dict,
    *,
    connected: bool = False,
) -> dict[str, bool]:
    """Plain y/n fallback for when questionary (the TTY UI) isn't available."""
    if not connected:
        term.header('Set up Daecore', 'pick hosts', stream=sys.stderr)
    name_w = max(len(entry.title) for entry in HOST_INTEGRATIONS)
    enabled: dict[str, bool] = {}
    for entry in HOST_INTEGRATIONS:
        default_on = signals[entry.key].detected
        try:
            enabled[entry.key] = term.confirm(
                f'{entry.title:<{name_w}}  {_SCOPE_TAG}  {entry.summary}',
                default=default_on,
                stream=sys.stderr,
            )
        except (EOFError, RuntimeError):
            enabled[entry.key] = default_on
    return enabled


def _print_plan_summary(
    plans: list[HostPlan],
    *,
    connected: bool = False,
) -> None:
    from daecore import term

    if not connected:
        term.header('Set up Daecore', 'plan', stream=sys.stdout)
    rows = []
    for host_plan in plans:
        if not host_plan.enabled:
            rows.append(('skip', host_plan.host, host_plan.skip_reason or 'disabled'))
            continue
        for item in host_plan.items:
            action = item.merge_plan.action
            rows.append((
                _PLAN_ACTION_STATUS.get(action, 'info'),
                _shorten_path(item.target_path),
                f'[{ACTION_SYMBOL[action]}] {item.merge_plan.rationale}',
            ))
    term.report(rows, stream=sys.stdout)


def _print_apply_report(
    report,
    *,
    render_verdict: bool = True,
) -> None:
    from daecore import term

    if report.failed:
        term.report(
            [
                ('fail', _shorten_path(o.item.target_path), str(o.error))
                for o in report.outcomes if o.status == 'failed'
            ],
            stream=sys.stdout,
        )
    if render_verdict:
        term.summary(
            f'APPLY summary: written={report.written} '
            f'sidecars={report.sidecars} '
            f'noop={report.noop} failed={report.failed}',
            ok=not report.failed,
            stream=sys.stdout,
        )


def _cursor_node_advisory(plans: list[HostPlan]) -> str | None:
    """One-line warning when Cursor is selected but `node` is not on PATH.

    The Cursor continuity hook is the only host surface that needs a runtime
    interpreter at session start; without one the written file is current
    while delivery is dead, so the gap has to be said out loud rather than
    read back as a green check. PATH here is a heuristic for the PATH Cursor
    spawns hooks under, so this warns and never blocks.
    """
    from daecore.relay_support.spawn_broker import find_executable

    if not any(plan.enabled and plan.host == 'cursor' for plan in plans):
        return None
    if find_executable('node') is not None:
        return None
    return (
        "'node' was not found on PATH — the Cursor continuity hook runs "
        'under Node.js at session start; install Node.js so the installed '
        'hook can deliver'
    )


def _host_sandbox_notes(
    plans: list[HostPlan],
    *,
    platform: str = os.name,
) -> list[tuple[str, str]]:
    """One line per selected host whose sandbox this platform recognises.

    A host that runs commands under its own sandbox account reaches the
    daemon through the read grant that account holds on the Daecore home.
    Health and Doctor report that grant as the host's sandbox once the host
    is managed, so setup says so here rather than leaving the operator to
    find a grant they never made.
    """
    from .hosts import host_sandboxes

    selected = [plan.host for plan in plans if plan.enabled]
    return [
        (
            sandbox.label.lower(),
            f'commands run inside the {sandbox.label} use the local '
            f'{sandbox.principal} group; a read grant it holds on the Daecore '
            'home is reported by health and Doctor as that sandbox, not as '
            'exposure',
        )
        for sandbox in host_sandboxes(selected, platform=platform)
    ]


def _do_check(plans: list[HostPlan]) -> int:
    from daecore import term

    term.header('Set up Daecore', 'check', stream=sys.stdout)
    rows = []
    stale = 0
    for host_plan in plans:
        if not host_plan.enabled:
            continue
        for item in host_plan.items:
            action = item.merge_plan.action
            # A refused target is unresolved too: Daecore's entry is missing
            # until the conflicting content is resolved by hand.
            if action in (MergeAction.CREATE, MergeAction.STALE_REFRESH,
                          MergeAction.MERGE_SECTION, MergeAction.MERGE_KEYS,
                          MergeAction.CUSTOMIZED, MergeAction.ORPHAN_FILE_NO_MARKER):
                stale += 1
                rows.append((
                    _CHECK_ACTION_STATUS.get(action, 'warn'),
                    _shorten_path(item.target_path),
                    f'[{ACTION_SYMBOL[action]}] {item.merge_plan.rationale}',
                ))
    if rows:
        term.report(rows, stream=sys.stdout)
    if stale:
        term.summary(
            f'{term.count(stale, "file")} {"needs" if stale == 1 else "need"} updating',
            ok=False,
            stream=sys.stdout,
        )
        term.fix_hint('daecore setup --refresh-templates', stream=sys.stdout)
        return 1
    term.summary('Agent connection files are current', stream=sys.stdout)
    return 0


def _has_writes(plans: list[HostPlan]) -> bool:
    for hp in plans:
        if not hp.enabled:
            continue
        for item in hp.items:
            if item.merge_plan.action not in (MergeAction.NOOP, MergeAction.ORPHAN_FILE_NO_MARKER):
                return True
    return False


def _shorten_path(p: Path) -> str:
    """Render `p` relative to CWD when possible, else absolute."""
    try:
        rel = p.relative_to(Path.cwd())
        return str(rel).replace(os.sep, '/')
    except ValueError:
        # Outside CWD — use ~/ shorthand for home-relative paths.
        try:
            rel = p.relative_to(Path.home())
            return ('~/' + str(rel).replace(os.sep, '/'))
        except ValueError:
            return str(p)
