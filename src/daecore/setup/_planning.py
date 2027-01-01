"""Resolve setup selections and validate the exact plan before application."""
from __future__ import annotations

import sys

from daecore import term

from . import detection, render
from ._contracts import (
    HOST_SELECTION_HINT,
    CliOptions,
    ResolvedSetupPlan,
    has_writes,
)
from .config import load_setup_config
from .execute import validate_plan_preimages
from .hosts import HOST_KEYS, SHARED_ARTIFACTS
from .interaction import pick_hosts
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
) -> ResolvedSetupPlan | int:
    """Resolve and preflight the complete setup plan without applying it.

    The integer return values are terminal resolution outcomes (usage,
    cancellation, or failed preflight). A returned ``ResolvedSetupPlan`` is
    the only object accepted by the approval and apply phases. Every caller
    shows its own review of the plan, so planning prints only a refusal.
    """
    try:
        return _PlanResolution(opts, flow=flow, connected=connected, select_hosts=select_hosts).resolve(setup_config)
    except _Stopped as stopped:
        return stopped.code


class _Stopped(Exception):
    """Planning ended without a plan, and the screen says why."""

    def __init__(self, code: int) -> None:
        super().__init__(code)
        self.code = code


class _PlanResolution:
    """Ordered planning phases with one selection and presentation context."""

    def __init__(self, opts: CliOptions, *, flow, connected, select_hosts):
        self.opts = opts
        self.flow = flow
        self.connected = connected
        self.select_hosts = select_hosts

    def resolve(self, setup_config) -> ResolvedSetupPlan:
        if setup_config is None:
            setup_config = load_setup_config('exact')
        from daecore.config import setup_identity

        setup_hash = setup_identity(setup_config)
        enabled, owned_only = self._select_hosts(detection.detect_all())
        parameters = _render_parameters(setup_config)
        # Rendering every agent's files and comparing them with the disk takes a while.
        with term.task('Preparing agent connections', stream=sys.stdout):
            plans = build_plan(enabled_hosts=enabled, render_params=parameters)
        self._check(_owned_selection(plans) if owned_only else enabled, plans)
        advisory = _grok_node_advisory(plans)
        return ResolvedSetupPlan(
            options=self.opts,
            host_plans=tuple(plans),
            relay=_relay(plans, parameters),
            # A run that only keeps a hand-edited file changes nothing, so there is nothing to approve.
            has_actions=not self.opts.check and has_writes(plans, replaces_edits=self.opts.refresh_templates),
            setup_hash=setup_hash,
            advisories=(advisory,) if advisory else (),
        )

    def _select_hosts(self, signals) -> tuple[dict[str, bool], bool]:
        """The agents to plan for, and whether the files that Daecore owns narrow them down afterwards."""
        if self.opts.plan_file is not None:
            return dict(load_plan_file(self.opts.plan_file).enabled_hosts), False
        if self.opts.hosts:
            return _enabled_from_flags(self.opts.hosts, signals), False
        if any((self.opts.owned_only, self.opts.refresh_templates, self.opts.check)):
            # Every agent is planned for only so that its files are read: finding one never selects it.
            return dict.fromkeys(HOST_KEYS, True), True
        if self.opts.interactive:
            return self._asked(signals), False
        term.step('fail', 'Setup needs to know which agents to connect',
                  detail='without a terminal to ask on, pass --host, --plan, --check or --refresh-templates',
                  fix=HOST_SELECTION_HINT, stream=sys.stderr)
        raise _Stopped(2)

    def _asked(self, signals) -> dict[str, bool]:
        if self.select_hosts is not None:
            # A page of setup's wizard: Ctrl-C there ends setup as it does on every other page.
            return self.select_hosts(signals)
        if self.flow is not None:
            self.flow.stage('resolved', 'Waiting for your choice')
        try:
            return pick_hosts(signals, connected=self.connected or self.flow is not None)
        except KeyboardInterrupt:
            # The flow's owner closes it with the one verdict; full setup passes no flow and closes its own.
            if self.flow is not None:
                self.flow.finish('interrupted', detail='nothing changed')
            raise _Stopped(130) from None

    def _check(self, enabled, plans) -> None:
        # `--check` writes nothing, so from a source folder it reports what differs instead of refusing.
        if not self.opts.check:
            _validate_runtime_isolation(enabled)
        refused = [plan for plan in plans if plan.planning_error]
        for plan in refused:
            refusal = (f'{SHARED_ARTIFACTS.title} cannot be written' if plan.host == SHARED_ARTIFACTS.key
                       else f'{plan.host} cannot be connected')
            term.step('fail', refusal, detail=plan.planning_error, stream=sys.stderr)
        if not refused:
            return
        # Full setup, which passes no flow, closes with its own verdict.
        if self.flow is not None:
            self.flow.finish('failed', detail='nothing changed')
        raise _Stopped(1)


def _render_parameters(setup_config):
    from daecore import __version__

    try:
        return render.build_render_params(
            daecore_version=__version__, daemon_port=setup_config.daemon_port,
            codex_approval_mode=setup_config.codex_approval_mode)
    except (OSError, ValueError, RuntimeError) as exc:
        term.step('fail', 'The program that connects agents is not ready', detail=str(exc), stream=sys.stderr)
        raise _Stopped(1) from exc


def _relay(plans, parameters):
    """The program that connects agents, when a file to write names it."""
    if not _needs_connection(plans):
        return None
    if parameters.native_selection is None:
        term.step('fail', 'The program that connects agents is missing', fix='daecore update', stream=sys.stderr)
        raise _Stopped(1)
    return parameters.native_selection


def _needs_connection(plans) -> bool:
    return any(
        item.merge_plan.action not in UNPLACED_ACTIONS and render.references_stable_relay(item.template_text)
        for host in plans if host.enabled for item in host.items
    )


def _owned_selection(plans):
    """The agents whose files Daecore already owns: a file that it could write proves no ownership."""
    from .assurance_provider import owned_hosts as managed_hosts

    owned = managed_hosts(plans)
    for host_plan in plans:
        if host_plan.host != 'shared' and host_plan.host not in owned:
            _leave_out(host_plan)
    return {host: host in owned for host in HOST_KEYS}


def _leave_out(host_plan) -> None:
    """Keep only what an earlier version left in an agent that Daecore does not manage."""
    if host_plan.evaluated:
        # A target that could not be read keeps its error.
        host_plan.planning_error = None
    retiring = [item for item in host_plan.items if item.retires is not None]
    host_plan.enabled = bool(retiring)
    host_plan.skip_reason = None if retiring else 'Daecore owns none of its files'
    if retiring:
        host_plan.items = retiring


def validate_setup_plan(plan: ResolvedSetupPlan) -> str | None:
    """Revalidate every frozen setup preimage before the first mutation."""
    opts = plan.options
    host_mismatch = validate_plan_preimages(
        list(plan.host_plans),
        include_customized=opts.refresh_templates,
    )
    if host_mismatch:
        return host_mismatch

    if plan.relay is not None or _needs_connection(plan.host_plans):
        from daecore.daemon import runtime

        try:
            if plan.relay is None or runtime.selected_native_relay() != plan.relay:
                return 'the selected agent connection changed after review'
        except runtime.RuntimeCustodyError as exc:
            return str(exc)
    return None


def _validate_runtime_isolation(enabled: dict[str, bool]) -> None:
    """Refuse wiring agent apps to a Daecore that runs from a source checkout."""
    if not any(enabled.get(host) for host in HOST_KEYS):
        return
    source_backed = render.runtime_project_location()
    if source_backed is None:
        return
    raise ValueError(
        f'this Daecore runs from the source folder {source_backed}, so every edit there would change your '
        "agents' tools; run setup with the installed `daecore` command"
    )


def _enabled_from_flags(hosts: tuple[str, ...], signals: dict) -> dict[str, bool]:
    """Translate `--host` flags into the enabled-hosts mapping."""
    unknown = sorted(set(hosts) - {*HOST_KEYS, 'detected'})
    if unknown:
        raise ValueError(f'--host does not know {", ".join(unknown)}; use {", ".join(HOST_KEYS)} or detected')
    return {host: host in hosts or ('detected' in hosts and bool(signals[host].detected)) for host in HOST_KEYS}


def _grok_node_advisory(plans: list[HostPlan]) -> str | None:
    """Say when Grok Build is selected but `node` is not on PATH: its hook would be in place and never run.

    Grok Build may start hooks with another PATH, so this warns and never blocks.
    """
    from daecore.relay_support.spawn_broker import find_executable

    if not any(plan.enabled and plan.host == 'grok' for plan in plans):
        return None
    if find_executable('node') is not None:
        return None
    return (
        "'node' was not found on PATH — the Grok Build continuity hook runs "
        'under Node.js at session start; install Node.js so the installed '
        'hook can deliver'
    )
