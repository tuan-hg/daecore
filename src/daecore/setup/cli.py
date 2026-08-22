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

from .. import _version, term
from ..cli import data
from ..cli.help_screens import DesignedVerbParser
from .auto_repair import (
    ProjectArtifactMigrationPlan,
    apply_project_artifact_migration,
    resolve_project_artifact_migration,
    validate_project_artifact_migration,
)
from .config import load_setup_config
from .detection import detect_all, detect_project_scope_artefacts
from .execute import (
    ApplyOutcome,
    apply_plans,
    provision_stable_relay,
    validate_plan_preimages,
)
from .merge import MergeAction
from .plan import HostPlan, PlanItem, build_plan
from .plan_file import SAMPLE_PLAN_YAML, load_plan_file
from .render import build_render_params, references_stable_relay, runtime_project_location

HOST_NAMES = ('agents_md', 'claude_md', 'claude', 'codex', 'cursor', 'copilot')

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
    scope: str | None
    project_root: Path
    interactive: bool
    prompt_on_tty: bool = False
    migrate: bool = False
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
    project_artefacts: tuple[Path, ...] = ()
    migration: ProjectArtifactMigrationPlan | None = None
    relay_dependent_items: tuple[tuple[HostPlan, PlanItem], ...] = ()
    has_migration: bool = False
    has_actions: bool = False
    # Identity of the setup values used to render this exact plan.  The
    # success stamp records the plan, not a later reread of a concurrently
    # edited authority file.
    setup_hash: str | None = None

    @property
    def selected_hosts(self) -> tuple[str, ...]:
        return tuple(plan.host for plan in self.host_plans if plan.enabled)

    @property
    def write_count(self) -> int:
        return sum(
            1
            for host_plan in self.host_plans
            if host_plan.enabled
            for item in host_plan.items
            if item.merge_plan.is_writable
        )


def build_parser() -> argparse.ArgumentParser:
    """Return the `daecore setup` argparse parser.

    Kept separate so `daecore.cli` can attach it to the top-level
    subparsers without circular imports.
    """
    p = DesignedVerbParser(
        prog='daecore setup',
        description='Wire Daecore into agent hosts (Claude Code, Codex, Cursor, Copilot, AGENTS.md).',
    )
    selector = p.add_mutually_exclusive_group()
    selector.add_argument(
        '--host',
        action='append',
        choices=[*HOST_NAMES, 'detected'],
        help=(
            'Install one or more exact host names. Repeatable. Use `detected` '
            'to explicitly select the same detection-backed defaults offered '
            'by the interactive picker.'
        ),
    )
    selector.add_argument(
        '--plan', type=Path, help='Path to a YAML plan file (`-` for stdin).',
    )
    p.add_argument('--emit-plan', action='store_true', help='Print a sample plan YAML to stdout.')
    p.add_argument(
        '--yes',
        action='store_true',
        help='Approve the same resolved setup plan that an interactive yes would apply.',
    )
    p.add_argument('--force', action='store_true', help='Re-write even when versions match.')
    p.add_argument(
        '--refresh-templates',
        action='store_true',
        help='Refresh stale Daecore-managed host templates/config blocks.',
    )
    p.add_argument('--check', action='store_true', help='Exit 0 if current, 1 if stale.')
    p.add_argument(
        '--scope',
        choices=['project', 'user'],
        help='Force project-only or user-only writes.',
    )
    p.add_argument(
        '--project-root',
        type=Path,
        default=Path.cwd(),
        help='Project root (defaults to CWD).',
    )
    p.add_argument(
        '--migrate',
        action='store_true',
        help=argparse.SUPPRESS,
    )
    p.add_argument(
        '--allow-editable-runtime',
        action='store_true',
        help=(
            'Allow MCP host configs to use an editable/source-checkout Daecore runtime. '
            'Use only for Daecore development; normal installs should use a wheel/pipx runtime.'
        ),
    )
    return p


def main(argv: list[str] | None = None) -> int:
    """Entry point invoked from `daecore setup ...`. Returns the CLI exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.emit_plan:
        data.emit(SAMPLE_PLAN_YAML, end='')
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
        scope=args.scope,
        project_root=args.project_root.resolve(),
        interactive=interactive,
        prompt_on_tty=prompt_on_tty,
        migrate=bool(args.migrate),
        allow_editable_runtime=bool(args.allow_editable_runtime),
    )

    try:
        if options.check:
            return _run(options)
        with term.lifecycle('daecore setup', stream=sys.stdout) as flow:
            rc = _run(options, flow=flow)
            if not flow.finished:
                flow.finish(
                    'complete' if rc == 0 else 'failed',
                    detail='setup did not reach a terminal apply verdict',
                )
            return rc
    except ValueError as exc:
        term.step('fail', 'setup refused', detail=str(exc), stream=sys.stderr)
        term.fix_hint('daecore setup --help', stream=sys.stderr)
        return 2


def resolve_setup_plan(
    opts: CliOptions,
    *,
    flow=None,
    connected: bool = False,
    setup_config=None,
) -> ResolvedSetupPlan | int:
    """Resolve and preflight the complete setup plan without applying it.

    The integer return values are terminal resolution outcomes (usage,
    cancellation, or failed preflight). A returned ``ResolvedSetupPlan`` is
    the only object accepted by the approval and apply phases.
    """
    if setup_config is None:
        setup_config = load_setup_config()
    from daecore.config.authority import setup_identity

    setup_hash = setup_identity(setup_config)
    # Host detection walks the project tree (recursive CLAUDE.md DFS) plus
    # several home-dir probes — perceptible on a large repo, so it gets a
    # spinner. Captured/prompt-free, so the task region can never block.
    if flow is not None:
        flow.stage(
            'resolved',
            'Detecting agent hosts',
            detail='workspace and user integrations',
        )
        signals = detect_all(opts.project_root)
    else:
        with term.task('Detecting agent hosts', stream=sys.stdout) as _t:
            signals = detect_all(opts.project_root)
            _t.stop(
                detail=f'{sum(1 for s in signals.values() if s.detected)} detected'
            )
    plan_file_scopes: dict[str, str] | None = None
    ownership_derived = False
    if opts.plan_file is not None:
        parsed = load_plan_file(opts.plan_file)
        enabled = dict(parsed.enabled_hosts)
        strategy = parsed.agents_md_strategy
        # Honor per-host `scope:` from the plan file. `--scope` on the
        # command line still wins below.
        if parsed.host_scopes:
            plan_file_scopes = {
                h: s for h, s in parsed.host_scopes.items()
                if s in ('user', 'project')
            }
    elif opts.hosts:
        enabled = _enabled_from_flags(opts.hosts, signals)
        strategy = 'prefer-plural'
    elif opts.owned_only or opts.refresh_templates or opts.check:
        # Managed refresh/check resolves ownership from frozen merge actions
        # below. Start with every adapter solely so the read-only planner can
        # inspect its targets; mere positive detection never becomes selection.
        enabled = dict.fromkeys(HOST_NAMES, True)
        ownership_derived = True
        strategy = 'prefer-plural'
    elif opts.interactive:
        try:
            if flow is not None:
                detected = sum(1 for signal in signals.values() if signal.detected)
                flow.stage(
                    'resolved',
                    'Selecting agent hosts',
                    detail=f'{detected} detected · space toggles selection',
                )
            enabled = _interactive_pick(
                signals,
                connected=connected or flow is not None,
            )
        except KeyboardInterrupt:
            term.aborted('host selection canceled; nothing was changed', stream=sys.stderr)
            return 130
        strategy = 'prefer-plural'
    else:
        term.step(
            'fail',
            'setup selection required',
            detail=(
                'non-interactive runs must pass --host, --plan, --check, '
                '--refresh-templates, or --emit-plan'
            ),
            stream=sys.stderr,
        )
        term.fix_hint('daecore setup --host detected --yes', stream=sys.stderr)
        return 2
    render_params = build_render_params(
        daecore_version=_version.__version__,
        daemon_port=setup_config.daemon_port,
        daemon_bind_host=setup_config.daemon_bind_host,
        codex_approval_mode=setup_config.codex_approval_mode,
    )

    host_scopes: dict[str, str] | None = dict(plan_file_scopes) if plan_file_scopes else None
    if opts.scope == 'project':
        host_scopes = {h: 'project' for h in ('claude', 'cursor', 'codex')}
    elif opts.scope == 'user':
        host_scopes = {h: 'user' for h in ('claude', 'cursor', 'codex')}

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
            signals=signals,
            enabled_hosts=enabled,
            setup_config=setup_config,
            render_params=render_params,
            project_root=opts.project_root,
            agents_md_strategy=strategy,
            host_scopes=host_scopes,
        )
    else:
        with term.task('Rendering host templates', stream=sys.stdout) as _t:
            plans = build_plan(
                signals=signals,
                enabled_hosts=enabled,
                setup_config=setup_config,
                render_params=render_params,
                project_root=opts.project_root,
                agents_md_strategy=strategy,
                host_scopes=host_scopes,
            )
            _t.stop(
                detail=f'{sum(1 for p in plans if p.enabled)} host(s) planned'
            )

    if ownership_derived:
        owned_hosts = _owned_hosts_from_plans(plans)
        enabled = {host: host in owned_hosts for host in HOST_NAMES}
        for host_plan in plans:
            if host_plan.host not in owned_hosts:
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
            detail=f'{sum(1 for active in enabled.values() if active)} host(s)',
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
                'setup preflight failed — nothing was changed',
                ok=False,
                stream=sys.stderr,
            )
        return 1

    if opts.check:
        return ResolvedSetupPlan(
            options=opts,
            host_plans=tuple(plans),
            setup_hash=setup_hash,
        )

    # Resolve every remaining action without mutation. Stable-relay publication
    # and legacy project-artifact migration used to run before the setup
    # confirmation; both now belong to the unchanged plan applied below.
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
    project_artefacts = detect_project_scope_artefacts(opts.project_root)
    migration_plan: ProjectArtifactMigrationPlan | None = None
    if project_artefacts and opts.migrate:
        try:
            migration_plan = resolve_project_artifact_migration(
                opts.project_root,
                project_artefacts,
            )
        except (OSError, ValueError) as exc:
            term.step(
                'fail',
                'legacy migration preflight',
                detail=str(exc),
                stream=sys.stderr,
            )
            if flow is not None:
                flow.finish(
                    'failed',
                    detail='legacy host artifacts could not be mapped safely; nothing changed',
                )
            else:
                term.summary(
                    'setup preflight failed — nothing was changed',
                    ok=False,
                    stream=sys.stderr,
                )
            return 1
    if project_artefacts and not opts.migrate:
        term.step(
            'warn',
            'Project-scope artefacts detected',
            detail=f'{len(project_artefacts)} legacy path(s)',
            stream=sys.stdout,
        )
        for p in project_artefacts:
            term.step('info', 'legacy artifact', detail=str(p), stream=sys.stdout)
        term.step(
            'info',
            'remove legacy artifacts before relying on user-scope hooks',
            stream=sys.stdout,
        )
        term.step(
            'info',
            'project-scope alternative',
            detail='keep the artifacts and pass --scope project',
            stream=sys.stdout,
        )
    elif project_artefacts and opts.migrate:
        for p in project_artefacts:
            term.step(
                'warn',
                'legacy artifact',
                detail=f'remove: {p}',
                stream=sys.stdout,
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
            detail=f'{write_count} host write(s); relay='
                   f'{"publish" if relay_plan.needs_write else "current"}',
        )
    _print_plan_summary(plans, connected=connected or flow is not None)
    _print_dependency_plan(
        relay_plan,
        project_artefacts,
        migrate=opts.migrate,
        migration=migration_plan,
    )

    if relay_plan.error and relay_dependent_items:
        hosts = ', '.join(sorted({hp.host for hp, _ in relay_dependent_items}))
        term.step(
            'fail',
            'relay preflight',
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
                'setup preflight failed — nothing was changed',
                ok=False,
                stream=sys.stdout,
            )
        return 1

    has_migration = migration_plan is not None
    has_actions = _has_writes(plans) or relay_plan.needs_write or has_migration
    return ResolvedSetupPlan(
        options=opts,
        host_plans=tuple(plans),
        relay=relay_plan,
        project_artefacts=tuple(project_artefacts),
        migration=migration_plan,
        relay_dependent_items=tuple(relay_dependent_items),
        has_migration=has_migration,
        has_actions=has_actions,
        setup_hash=setup_hash,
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
        (plan.relay is not None and plan.relay.needs_write)
        or plan.has_migration
    )
    if not approved_by_refresh_prompt or dependency_approval_required:
        from daecore.cli.approval import approve_binary

        if flow is not None:
            flow.stage(
                'approval',
                'Approval',
                detail='--yes' if opts.yes else 'interactive confirmation',
            )
        decision = approve_binary(
            prompt=(
                'Apply this resolved setup plan, including relay/migration actions?'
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
                    'fail', 'setup approval refused', detail=decision.detail,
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
    if relay.destination_exists is not None:
        try:
            actual_exists = relay.destination.exists()
            if actual_exists != relay.destination_exists:
                return 'stable relay existence changed after setup plan resolution'
            if actual_exists:
                actual_hash = hashlib.sha256(relay.destination.read_bytes()).hexdigest()
                if actual_hash != relay.destination_hash:
                    return 'stable relay content changed after setup plan resolution'
        except OSError as exc:
            return f'could not validate stable relay preimage: {exc}'

    if plan.migration is not None:
        migration_mismatch = validate_project_artifact_migration(plan.migration)
        if migration_mismatch:
            return migration_mismatch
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
            'setup blocked by uninstall state',
            detail=(
                'run `daecore install` to rebuild the uninstalled system'
                if recovery.status is RecoveryStatus.UNINSTALLED
                else recovery.reason
            ),
            stream=sys.stderr,
        )
        return 1
    from daecore.daemon.lifecycle_gate import acquire_host_config_lease

    try:
        attempt = acquire_host_config_lease(operation='setup')
    except OSError as exc:
        term.step(
            'fail', 'host configuration writer unavailable',
            detail=f'{type(exc).__name__}: {exc}', stream=sys.stderr,
        )
        return 1
    if attempt.lease is None:
        term.step(
            'fail', 'host configuration writer busy',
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
            'setup plan is stale',
            detail=f'{stale}; nothing was changed',
            stream=sys.stderr,
        )
        if flow is not None:
            flow.finish(
                'failed',
                detail='approved host plan no longer matches disk; nothing changed',
            )
        return 1

    # Approval is complete. Only this region may publish the relay, migrate
    # project artifacts, or write host configuration.
    if flow is not None:
        flow.stage(
            'apply',
            'Applying setup plan',
            detail='publishing relay and host configuration',
        )
    relay_failed = False
    if relay_plan.needs_write:
        relay_failed = provision_stable_relay(
            payload=relay_plan.payload,
            expected_exists=relay_plan.destination_exists,
            expected_hash=relay_plan.destination_hash,
        ) is None
        term.step(
            'fail' if relay_failed else 'ok',
            'stable relay',
            detail=(relay_plan.error if relay_failed else str(relay_plan.destination)),
            stream=sys.stdout,
        )
    elif relay_plan.error:
        term.step('warn', 'stable relay', detail=relay_plan.error, stream=sys.stdout)

    relay_blocked_items = relay_dependent_items if relay_failed else []
    if relay_blocked_items:
        hosts = ', '.join(sorted({hp.host for hp, _ in relay_blocked_items}))
        term.step(
            'fail', 'relay path',
            detail='could not provision the stable MCP relay copy -- refusing '
                   f'to write relay-referencing config for: {hosts}',
            stream=sys.stdout,
        )

    if plan.has_migration:
        migration_ok = _apply_project_artifact_migration(plan.migration)
        if not migration_ok:
            if flow is not None:
                flow.finish(
                    'failed',
                    detail='legacy host configuration remains in place',
                )
            return 1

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
    if rc == 0:
        try:
            from daecore.assurance.intent import reconcile_builtin_intents

            reconcile_builtin_intents(
                source="setup",
                source_version=_version.__version__,
                managed_capability_ids=frozenset({
                    "host.integrations",
                    "models.acceleration",
                }),
                enabled_capability_ids=(
                    frozenset({"host.integrations", "models.acceleration"})
                    if plan.selected_hosts
                    else frozenset({"models.acceleration"})
                ),
            )
        except (OSError, ValueError, RuntimeError) as exc:
            term.step(
                'fail',
                'assurance intent registry',
                detail=f'{type(exc).__name__}: {exc}',
                stream=sys.stderr,
            )
            rc = 1
    if rc == 0 and plan.setup_hash is not None:
        from daecore.config.application import write_setup_config_stamp

        if not write_setup_config_stamp(plan.setup_hash):
            term.step(
                'warn',
                'setup application receipt was not saved',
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
            'setup cannot supersede uninstall state',
            detail=(
                'run `daecore install` to rebuild the uninstalled system'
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
        and recovery.status in {RecoveryStatus.RECOVERED, RecoveryStatus.ROLLED_BACK}
    ):
        term.step(
            'ok',
            'prior uninstall recovery applied',
            detail=recovery.reason,
            persistent=True,
            stream=sys.stdout,
        )
    resolved = resolve_setup_plan(opts, flow=flow)
    if isinstance(resolved, int):
        return resolved
    if opts.check:
        return _do_check(list(resolved.host_plans), project_root=opts.project_root)
    if not resolved.has_actions:
        # A NOOP is still a claimed postcondition. Validate it through the
        # same apply boundary so a file removed/changed during planning cannot
        # be reported as current.
        rc = apply_setup_plan(resolved, flow=flow)
        if flow is None and rc == 0:
            term.summary('Setup is current — nothing to do.', stream=sys.stdout)
        return rc
    approval_rc = approve_setup_plan(resolved, flow=flow)
    if approval_rc is not None:
        return approval_rc
    return apply_setup_plan(resolved, flow=flow)


def _build_stable_relay_plan() -> StableRelayPlan:
    """Resolve stable-relay source/destination and whether bytes would change."""
    from daecore.paths import relay_script_path

    destination = relay_script_path()
    try:
        import daecore.scripts.mcp_relay as relay_module
    except ImportError as exc:
        return StableRelayPlan(
            source=None,
            destination=destination,
            needs_write=False,
            error=f'cannot import the stable relay source: {exc}',
        )
    module_file = getattr(relay_module, '__file__', None)
    source = Path(module_file) if module_file else None
    if source is None or not source.is_file():
        return StableRelayPlan(
            source=source,
            destination=destination,
            needs_write=False,
            error='the active runtime does not contain mcp_relay.py',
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
        while not ancestor.exists() and ancestor != ancestor.parent:
            ancestor = ancestor.parent
        if not ancestor.is_dir() or not os.access(ancestor, os.W_OK):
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


def _print_dependency_plan(
    relay_plan: StableRelayPlan,
    project_artefacts: list[Path],
    *,
    migrate: bool,
    migration: ProjectArtifactMigrationPlan | None = None,
) -> None:
    """Render non-host actions that share setup's approval boundary."""
    from daecore import term

    if not relay_plan.applicable:
        term.step(
            'skip', 'stable relay', detail='not required by selected hosts',
            stream=sys.stdout,
        )
    elif relay_plan.error:
        term.step('warn', 'stable relay', detail=relay_plan.error, stream=sys.stdout)
    elif relay_plan.needs_write:
        term.step(
            'info',
            'stable relay',
            detail=f'publish {relay_plan.destination}',
            stream=sys.stdout,
        )
    else:
        term.step('skip', 'stable relay', detail='current', stream=sys.stdout)
    if migrate and project_artefacts:
        term.step(
            'info',
            'legacy project artifacts',
            detail=f'remove {len(project_artefacts)} and scrub owned references',
            stream=sys.stdout,
        )
    if migration is not None:
        if migration.settings.removed_count:
            term.step(
                'info',
                'migration scrub',
                detail=(
                    f'{migration.settings.snapshot.path} '
                    f'({migration.settings.removed_count} block(s))'
                ),
                stream=sys.stdout,
            )
        for scrub in migration.dispatchers:
            if scrub.removed_count:
                term.step(
                    'info',
                    'migration scrub',
                    detail=f'{scrub.snapshot.path} ({scrub.removed_count} line(s))',
                    stream=sys.stdout,
                )


def _apply_project_artifact_migration(
    migration: ProjectArtifactMigrationPlan | None,
) -> bool:
    """Apply the already-resolved legacy artifact migration after approval."""
    if migration is None:
        return True
    try:
        removed, _scrubbed = apply_project_artifact_migration(migration)
    except OSError as exc:
        term.step(
            'fail',
            'legacy artifact migration failed',
            detail=str(exc),
            stream=sys.stderr,
        )
        return False
    if removed:
        term.step(
            'ok',
            'removed legacy artifacts',
            detail=f'{removed} exact preflighted path(s)',
            stream=sys.stdout,
        )
    settings_scrubbed = migration.settings.removed_count
    dispatcher_scrubbed = sum(
        plan.removed_count for plan in migration.dispatchers
    )
    if settings_scrubbed:
        term.step(
            'ok',
            f'scrubbed: {settings_scrubbed} orphan settings '
            f'block{"" if settings_scrubbed == 1 else "s"}',
            detail='from exact preflighted .claude/settings.json',
            stream=sys.stdout,
        )
    if dispatcher_scrubbed:
        term.step(
            'ok',
            f'scrubbed: {dispatcher_scrubbed} orphan dispatcher '
            f'entr{"y" if dispatcher_scrubbed == 1 else "ies"}',
            detail='from exact preflighted .claude/hooks/chains/',
            stream=sys.stdout,
        )
    return True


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
            if item.merge_plan.action == MergeAction.NOOP:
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
    mcp_hosts = {'claude', 'codex', 'cursor'}
    if not any(enabled.get(host) for host in mcp_hosts):
        return
    if opts.allow_editable_runtime:
        return
    if os.environ.get('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', '').strip().lower() in {
        '1', 'true', 'yes', 'on',
    }:
        return
    source_backed = runtime_project_location()
    if source_backed is None:
        return
    raise ValueError(
        'refusing to write MCP host config from an editable/source Daecore runtime. '
        f'This interpreter imports live source from {source_backed}; wiring Codex, '
        'Claude, or Cursor to it means normal tool calls change when this '
        'source checkout is edited. Reinstall Daecore as a non-editable wheel/pipx '
        'runtime, or pass --allow-editable-runtime only for deliberate Daecore '
        'development.'
    )


def _enabled_from_flags(hosts: tuple[str, ...], signals: dict) -> dict[str, bool]:
    """Translate `--host` flags into the enabled-hosts mapping."""
    unknown = sorted(set(hosts) - {*HOST_NAMES, 'detected'})
    if unknown:
        raise ValueError(
            f'unknown host selector(s): {", ".join(unknown)}; use an exact host '
            'name or the explicit `detected` strategy'
        )
    enabled = {host: False for host in HOST_NAMES}
    if 'detected' in hosts:
        for host in HOST_NAMES:
            enabled[host] = bool(signals[host].detected)
    for host in hosts:
        if host != 'detected':
            enabled[host] = True
    return enabled


def _owned_hosts_from_plans(plans: list[HostPlan]) -> set[str]:
    """Return hosts with affirmative Daecore ownership evidence on disk.

    CREATE/MERGE actions prove only that an adapter *could* be installed into
    an absent or user-owned surface. Only current, stale, or customized
    Daecore-managed regions establish ownership for managed refresh/update.
    """
    ownership_actions = {
        MergeAction.NOOP,
        MergeAction.STALE_REFRESH,
        MergeAction.CUSTOMIZED,
    }
    return {
        host_plan.host
        for host_plan in plans
        if any(item.merge_plan.action in ownership_actions for item in host_plan.items)
    }


# Per-host display for the picker: (name, scope tag, what `daecore setup` writes).
_HOST_DISPLAY: dict[str, tuple[str, str, str]] = {
    'claude':    ('Claude Code', 'user', 'hooks + settings + MCP, and ~/.claude/CLAUDE.md'),
    'codex':     ('Codex CLI',   'user', 'MCP server in ~/.codex/config.toml'),
    'cursor':    ('Cursor',      'user', 'MCP server + always-on rule in ~/.cursor/'),
    'agents_md': ('AGENTS.md',   'workspace', 'cross-host memory primer, committed to the workspace'),
    'claude_md': ('CLAUDE.md',   'workspace', 'Daecore section merged into each CLAUDE.md'),
    'copilot':   ('Copilot',     'workspace', '.github/copilot-instructions.md primer'),
}

# Width of the scope tag column ('user' vs 'workspace'), so the description
# column lines up across both groups.
_SCOPE_W = max(len(v[1]) for v in _HOST_DISPLAY.values())

# Grouped so the scope model is legible at a glance: user-scope integrations
# install once for every workspace; workspace primers are opt-in files
# committed into the workspace.
_PICK_GROUPS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ('Agent integrations', 'user scope · every workspace',
     ('claude', 'codex', 'cursor')),
    ('Workspace primers', 'project scope · committed with workspace',
     ('agents_md', 'claude_md', 'copilot')),
)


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

    name_w = max(len(v[0]) for v in _HOST_DISPLAY.values())
    choices: list = []
    for title, context, hosts in _PICK_GROUPS:
        choices.append(questionary.Separator(checklist_separator(title, context)))
        for host in hosts:
            name, scope, desc = _HOST_DISPLAY[host]
            label = checklist_title(
                name,
                scope,
                desc,
                name_width=name_w,
                meta_width=_SCOPE_W,
            )
            choices.append(questionary.Choice(label, value=host, checked=signals[host].detected))

    if not connected:
        term.header(
            'daecore setup',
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
    return {h: (h in picked) for h in HOST_NAMES}


def _stdin_pick(
    signals: dict,
    *,
    connected: bool = False,
) -> dict[str, bool]:
    """Plain y/n fallback for when questionary (the TTY UI) isn't available."""
    if not connected:
        term.header('daecore setup', 'pick hosts', stream=sys.stderr)
    name_w = max(len(v[0]) for v in _HOST_DISPLAY.values())
    enabled: dict[str, bool] = {}
    for _title, _context, hosts in _PICK_GROUPS:
        for host in hosts:
            name, scope, desc = _HOST_DISPLAY[host]
            default_on = signals[host].detected
            try:
                enabled[host] = term.confirm(
                    f'{name:<{name_w}}  {scope:<{_SCOPE_W}}  {desc}',
                    default=default_on,
                    stream=sys.stderr,
                )
            except (EOFError, RuntimeError):
                enabled[host] = default_on
    return enabled


def _print_plan_summary(
    plans: list[HostPlan],
    *,
    connected: bool = False,
) -> None:
    from daecore import term

    if not connected:
        term.header('daecore setup', 'plan', stream=sys.stdout)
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
        rows.extend(_retired_hook_rows(host_plan))
    term.report(rows, stream=sys.stdout)


def _retired_hook_rows(host_plan) -> list[tuple[str, str, str]]:
    """Warn about every retired hook file still present at the planned root.

    The root is read off a planned target rather than recomputed, so the
    warning follows whichever scope this plan installs. Both the filenames and
    the ownership keys come from the hook manifest: a hand-written pair here
    only ever named the Stop hook, so any later tombstone would have gone
    unreported.
    """
    from .hook_manifest import RETIRED_HOOKS, active_hooks

    retired = [entry for entry in RETIRED_HOOKS if entry.host == host_plan.host]
    if not retired:
        return []
    planned = {entry.target for entry in active_hooks(host_plan.host)}
    rows: list[tuple[str, str, str]] = []
    for item in host_plan.items:
        target = item.target_path.as_posix()
        match = next((rel for rel in planned if target.endswith(f'/{rel}')), None)
        if match is None:
            continue
        # Strip the manifest-relative target off the planned absolute path.
        # Slicing the known suffix is exact; counting path components would
        # couple this to how deep a hook happens to sit under the host root.
        host_root = Path(target[: -(len(match) + 1)])
        for entry in retired:
            path = host_root.joinpath(*entry.target.split('/'))
            if path.exists():
                identity = (
                    entry.registration.sentinel
                    if entry.registration is not None
                    else entry.ownership_key
                )
                rows.append((
                    'warn',
                    _shorten_path(path),
                    f'[ORPHAN] retired {identity} file remains; '
                    'run `daecore doctor --fix`',
                ))
        break
    return rows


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


def _do_check(plans: list[HostPlan], *, project_root: Path | None = None) -> int:
    from daecore import term

    term.header('daecore setup', 'check', stream=sys.stdout)
    rows = []
    stale = 0
    for host_plan in plans:
        if not host_plan.enabled:
            continue
        for item in host_plan.items:
            action = item.merge_plan.action
            if action in (MergeAction.CREATE, MergeAction.STALE_REFRESH,
                          MergeAction.MERGE_SECTION, MergeAction.MERGE_KEYS,
                          MergeAction.CUSTOMIZED):
                stale += 1
                rows.append((
                    _CHECK_ACTION_STATUS.get(action, 'warn'),
                    _shorten_path(item.target_path),
                    f'[{ACTION_SYMBOL[action]}] {item.merge_plan.rationale}',
                ))
    project_artefacts: list = []
    if project_root is not None:
        planned_project_paths = {
            item.target_path.resolve()
            for host_plan in plans
            if host_plan.enabled
            for item in host_plan.items
            if item.scope == 'project'
        }
        project_artefacts = [
            p for p in detect_project_scope_artefacts(project_root)
            if p.resolve() not in planned_project_paths
        ]
        for p in project_artefacts:
            rows.append(('info', str(p), '[PROJECT] pre-existing project-scope artefact'))
    if rows:
        term.report(rows, stream=sys.stdout)
    issues = stale + len(project_artefacts)
    if issues:
        msg = []
        if stale:
            msg.append(
                f'{stale} file(s) need update '
                '(run `daecore setup --refresh-templates`)'
            )
        if project_artefacts:
            msg.append(
                f'{len(project_artefacts)} project-scope file(s) '
                '(remove them or keep project mode with `daecore setup --scope project`)'
            )
        term.summary('; '.join(msg) + '.', ok=False, stream=sys.stdout)
        return 1
    term.summary('All Daecore setup artifacts are current.', stream=sys.stdout)
    return 0


def _has_writes(plans: list[HostPlan]) -> bool:
    for hp in plans:
        if not hp.enabled:
            continue
        for item in hp.items:
            if item.merge_plan.action != MergeAction.NOOP:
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
