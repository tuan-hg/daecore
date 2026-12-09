"""Resolve setup selections and validate the exact plan before application."""
from __future__ import annotations

import hashlib
import os
import sys

from daecore import file_probe, term

from . import detection, render
from ._contracts import (
    HOST_SELECTION_HINT,
    CliOptions,
    ResolvedSetupPlan,
    StableRelayPlan,
    has_writes,
)
from .config import load_setup_config
from .execute import validate_plan_preimages
from .hosts import HOST_KEYS
from .interaction import pick_hosts, print_dependency_plan, print_plan_summary
from .merge.types import UNPLACED_ACTIONS
from .plan import HostPlan, build_plan
from .plan_file import load_plan_file


def resolve_setup_plan(
    opts: CliOptions,
    *,
    flow=None,
    connected: bool = False,
    setup_config=None,
    select_hosts=None,
    shows_review: bool = False,
) -> ResolvedSetupPlan | int:
    """Resolve and preflight the complete setup plan without applying it.

    The integer return values are terminal resolution outcomes (usage,
    cancellation, or failed preflight). A returned ``ResolvedSetupPlan`` is
    the only object accepted by the approval and apply phases. A caller that
    ``shows_review`` prints its own review of the plan, so planning prints no
    rows of its own beyond a refusal.
    """
    return _PlanResolution(
        opts, flow=flow, connected=connected, select_hosts=select_hosts, shows_review=shows_review,
    ).resolve(setup_config)


class _PlanResolution:
    """Ordered planning phases with one selection and presentation context."""

    def __init__(self, opts: CliOptions, *, flow, connected, select_hosts, shows_review=False):
        self.opts = opts
        self.flow = flow
        self.connected = connected
        self.select_hosts = select_hosts
        self.shows_review = shows_review

    def resolve(self, setup_config):
        if setup_config is None:
            setup_config = load_setup_config('exact')
        from daecore.config import setup_identity

        setup_hash = setup_identity(setup_config)
        # Host detection is a handful of user-home probes — instant, no spinner.
        if self.flow is not None:
            self.flow.stage(
                'resolved',
                'Detecting agent hosts',
                detail='user-scoped host integrations',
            )
        signals = detection.detect_all()
        selection = self._select_hosts(signals)
        if isinstance(selection, int):
            return selection
        enabled, ownership_derived = selection
        from daecore import __version__

        try:
            render_params = render.build_render_params(
                daecore_version=__version__,
                daemon_port=setup_config.daemon_port,
                codex_approval_mode=setup_config.codex_approval_mode,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            term.step('fail', 'Host launcher is unavailable', detail=str(exc), stream=sys.stderr)
            return 1
        plans = self._render(enabled, render_params)
        if ownership_derived:
            enabled = _owned_selection(plans)
        preflight = self._preflight_hosts(enabled, plans)
        if preflight is not None:
            return preflight
        advisory = _cursor_node_advisory(plans)
        advisories = (advisory,) if advisory else ()
        if not self.shows_review:
            for detail in advisories:
                term.step('warn', 'Grok Build session prerequisite', detail=detail, persistent=True, stream=sys.stdout)
            for label, detail in host_sandbox_notes(plans):
                term.step('info', label, detail=detail, persistent=True, stream=sys.stdout)

        if self.opts.check:
            return ResolvedSetupPlan(
                options=self.opts,
                host_plans=tuple(plans),
                setup_hash=setup_hash,
                advisories=advisories,
            )
        relay_plan, relay_dependent_items = self._resolve_relay(plans)
        if not self._preflight_relay(plans, relay_plan, relay_dependent_items):
            return 1
        has_actions = has_writes(plans) or relay_plan.needs_write
        return ResolvedSetupPlan(
            options=self.opts,
            host_plans=tuple(plans),
            relay=relay_plan,
            relay_dependent_items=tuple(relay_dependent_items),
            has_actions=has_actions,
            setup_hash=setup_hash,
            advisories=advisories,
        )

    def _select_hosts(self, signals):
        ownership_derived = False
        if self.opts.plan_file is not None:
            parsed = load_plan_file(self.opts.plan_file)
            enabled = dict(parsed.enabled_hosts)
        elif self.opts.hosts:
            enabled = _enabled_from_flags(self.opts.hosts, signals)
        elif self.opts.owned_only or self.opts.refresh_templates or self.opts.check:
            # Managed refresh/check resolves ownership from frozen merge actions
            # below. Start with every adapter solely so the read-only planner can
            # inspect its targets; mere positive detection never becomes selection.
            enabled = dict.fromkeys(HOST_KEYS, True)
            ownership_derived = True
        elif self.opts.interactive:
            try:
                if self.flow is not None:
                    detected = sum(1 for signal in signals.values() if signal.detected)
                    self.flow.stage(
                        'resolved',
                        'Selecting agent hosts',
                        detail=f'{detected} detected · space toggles selection',
                    )
                enabled = (self.select_hosts(signals) if self.select_hosts is not None else
                           pick_hosts(signals, connected=self.connected or self.flow is not None))
            except KeyboardInterrupt:
                term.cancelled('nothing was changed', stream=sys.stderr)
                return 130
        else:
            term.step(
                'fail',
                'Setup selection required',
                detail=(
                    'non-interactive runs must pass --host, --plan, --check, '
                    'or --refresh-templates'
                ),
                stream=sys.stderr,
            )
            term.fix_hint(HOST_SELECTION_HINT, stream=sys.stderr)
            return 2
        return enabled, ownership_derived

    def _render(self, enabled, render_params):
        # Template render: per enabled host this renders the asset, normalises +
        # hashes the content, and diffs it against the on-disk target through the
        # merge engine. Perceptible across several hosts; pure computation with no
        # prompt, so the spinner body is hang-safe.
        if self.flow is not None:
            self.flow.stage(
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
        return plans

    def _preflight_hosts(self, enabled, plans):
        # `--check` never writes host config, so the accidental-wiring refusal has
        # nothing to protect there — a read-only drift check from a source
        # checkout must report drift, not refuse. Every writing path below still
        # passes through the guard.
        if not self.opts.check:
            _validate_runtime_isolation(enabled)
        if self.flow is not None:
            self.flow.stage(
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
            if self.flow is not None:
                self.flow.finish(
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
        return None

    def _resolve_relay(self, plans):
        # Resolve every remaining action without mutation. Stable-relay
        # publication belongs to the unchanged plan applied below.
        relay_dependent_items = [
            (host_plan, item)
            for host_plan in plans
            if host_plan.enabled
            for item in host_plan.items
            # A target setup will not write launches nothing through the relay.
            if item.merge_plan.action not in UNPLACED_ACTIONS
            and render.references_stable_relay(item.template_text)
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
        return relay_plan, relay_dependent_items

    def _preflight_relay(self, plans, relay_plan, relay_dependent_items):
        if self.flow is not None:
            write_count = sum(
                1
                for host_plan in plans
                if host_plan.enabled
                for item in host_plan.items
                if item.merge_plan.is_writable
            )
            self.flow.stage(
                'resolved',
                'Resolved setup plan',
                detail=f'{term.count(write_count, "host write")}; relay='
                       f'{"publish" if relay_plan.needs_write else "current"}',
            )
        if not self.shows_review:
            print_plan_summary(plans, connected=self.connected or self.flow is not None)
            print_dependency_plan(relay_plan)

        if relay_plan.error and relay_dependent_items:
            hosts = ', '.join(sorted({hp.host for hp, _ in relay_dependent_items}))
            term.step(
                'fail',
                'Relay preflight',
                detail=f'{relay_plan.error}; relay-referencing writes blocked for: {hosts}',
                stream=sys.stdout,
            )
            if self.flow is not None:
                self.flow.finish(
                    'failed',
                    detail='stable relay could not be verified; host files unchanged',
                )
            else:
                term.summary(
                    'Setup preflight failed — nothing was changed',
                    ok=False,
                    stream=sys.stdout,
                )
            return False
        return True


def _owned_selection(plans):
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
    return enabled


def validate_setup_plan(plan: ResolvedSetupPlan) -> str | None:
    """Revalidate every frozen setup preimage before the first mutation."""
    opts = plan.options
    host_mismatch = validate_plan_preimages(
        list(plan.host_plans),
        include_customized=opts.refresh_templates,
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



def _validate_runtime_isolation(enabled: dict[str, bool]) -> None:
    """Refuse wiring agent apps to a Daecore that runs from a source checkout."""
    if not any(enabled.get(host) for host in HOST_KEYS):
        return
    source_backed = render.runtime_project_location()
    if source_backed is None:
        return
    raise ValueError(
        'refusing to write MCP host config from an editable/source Daecore runtime. '
        f'This interpreter imports live source from {source_backed}; wiring an '
        'agent host to it means normal tool calls change when this '
        'source checkout is edited. Run setup through the installed `daecore` '
        'command instead.'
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



def _cursor_node_advisory(plans: list[HostPlan]) -> str | None:
    """One-line warning when Grok Build is selected but `node` is not on PATH.

    The Grok Build continuity hook is the only host surface that needs a runtime
    interpreter at session start; without one the written file is current
    while delivery is dead, so the gap has to be said out loud rather than
    read back as a green check. PATH here is a heuristic for the PATH Grok Build
    spawns hooks under, so this warns and never blocks.
    """
    from daecore.relay_support.spawn_broker import find_executable

    if not any(plan.enabled and plan.host == 'cursor' for plan in plans):
        return None
    if find_executable('node') is not None:
        return None
    return (
        "'node' was not found on PATH — the Grok Build continuity hook runs "
        'under Node.js at session start; install Node.js so the installed '
        'hook can deliver'
    )



def host_sandbox_notes(
    plans: list[HostPlan],
    *,
    platform: str = os.name,
) -> list[tuple[str, str]]:
    """One ``(label, note)`` per selected host whose sandbox this platform recognises.

    A host that runs commands under its own sandbox account reaches the
    daemon through the read access that account holds on the Daecore home.
    Health and Doctor report that access as the host's sandbox once the host
    is managed, so setup says so rather than leaving the operator to find
    access they never granted.
    """
    from .hosts import host_sandboxes

    selected = [plan.host for plan in plans if plan.enabled]
    return [
        (
            sandbox.label,
            f'Commands run inside the {sandbox.label} use the local {sandbox.principal} group, which can read '
            f'the Daecore folder. Health and Doctor report that access as the {sandbox.label}, not as exposure.',
        )
        for sandbox in host_sandboxes(selected, platform=platform)
    ]
