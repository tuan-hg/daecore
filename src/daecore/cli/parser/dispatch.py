"""Dispatch: handler table, the lifecycle-sentinel gate, and housekeeping.

Names tests patch through the ``daecore.cli.parser`` namespace
(``_build_command_handlers``, ``_maybe_autonomous_forget_sweep``,
``_maybe_capture_drift``, ``build_parser``) are resolved through the package
at call time so those patches keep intercepting.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable

from daecore.cli import exit_codes
from daecore.cli.parser.handlers import LazyHandler as lazy
from daecore.cli.parser.visibility import _USER_SCOPE_ONLY_COMMANDS


# Noun-group dispatch: each leaf stamps one deferred handler during parser
# construction, and these routers call only the selected leaf.
def _cmd_store(args) -> int:
    return args.store_func(args)


def _cmd_reports(args) -> int:
    return args.reports_func(args)


def _cmd_maintenance(args) -> int:
    return args.maintenance_func(args)


def _cmd_verify(args) -> int:
    return args.verify_func(args)


def _cmd_memory(args) -> int:
    return args.memory_func(args)


def _cmd_models(args) -> int:
    return args.models_func(args)


def _build_command_handlers() -> dict[str, Callable[[argparse.Namespace], int]]:
    """Map every top-level command without importing command owners."""
    return {
        # Indexing & workspace intake
        'sync': lazy('sync_commands', 'cmd_sync'),
        'refresh': lazy('retrieval_commands.refresh', 'cmd_refresh'),
        'absorb': lazy('absorb_commands', 'cmd_absorb'),
        # Retrieval & memory core
        'search': lazy('retrieval_commands.search', 'cmd_search'),
        'remember': lazy('memory_commands.remember', 'cmd_remember'),
        # Install lifecycle & kill-switch
        'setup': lazy('setup_commands', 'cmd_setup'),
        'install': lazy('setup_commands', 'cmd_install'),
        'uninstall': lazy('setup_commands', 'cmd_uninstall'),
        'enable': lazy('daemon_commands.lifecycle', 'cmd_enable'),
        'disable': lazy('daemon_commands.lifecycle', 'cmd_disable'),
        # Versioning, update & daemon
        'version': lazy('daemon_commands.status', 'cmd_version'),
        'update': lazy('update_commands', 'cmd_update'),
        'restart': lazy('restart_commands', 'cmd_restart'),
        # Diagnostics
        'status': lazy('daemon_commands.status', 'cmd_status'),
        'doctor': lazy('daemon_commands.doctor', 'cmd_doctor'),
        # Noun groups
        'memory': _cmd_memory,
        'store': _cmd_store,
        'reports': _cmd_reports,
        'models': _cmd_models,
        'maintenance': _cmd_maintenance,
        # Host-internal, never advertised.
        '_drift-plan': lazy('drift_commands', 'cmd_drift_plan'),
        # Hidden (DEV_ONLY)
        'serve': lazy('daemon_commands.serve', 'cmd_serve'),
        'verify': _cmd_verify,
    }


def _machine_output_requested(args) -> bool:
    """Whether this invocation asked for the parseable stream."""
    return bool(getattr(args, 'json', False)) or getattr(args, 'format', None) == 'json'


def _maybe_release_notice(args) -> None:
    """Show a state-only release notice on eligible interactive commands.

    Network refresh belongs to the daemon worker. Dispatch only reads and
    atomically claims a notice that was already recorded, so command latency
    never depends on PyPI or Git. Machine output, pipes, internal host calls,
    daemon startup, and the update command itself remain silent.
    """
    command = getattr(args, 'cmd', None)
    if (
        command in {None, 'update', 'serve', '_drift-plan'}
        or _machine_output_requested(args)
        or not sys.stdout.isatty()
    ):
        return
    try:
        from daecore import term
        from daecore.daemon.update import claim_human_release_notice

        message = claim_human_release_notice()
        if message:
            term.state_notice(
                'Daecore update available',
                detail=message,
                action_label='update',
                action='daecore update',
                stream=sys.stderr,
            )
    except Exception:  # noqa: BLE001 - passive awareness never blocks a command
        return


# How a refusal names the work that did not run. Most verbs refuse whole, so
# the command name is the honest subject; a verb whose exemption is
# mode-scoped has to name the mode the operator typed, not the verb whose
# other modes still work. Display only — the gate itself resolves through
# `while_disabled_permission`.
_REFUSAL_DISPLAY = {
    'daecore.cli.doctor.fix': 'doctor --fix',
    'daecore.cli.reports.telemetry.reset': 'reports telemetry --reset',
    'daecore.cli.models.prepare': 'models prepare',
}


def _refuse_disabled_command(args, *, operation_type: str) -> int | None:
    """Refuse an operational verb while a lifecycle sentinel holds Daecore off.

    Returns the refusal exit code, or None to let dispatch continue. The
    sentinel is durable state that outlives the session that wrote it, so a
    command reaching a handler while it is set would act on a workspace the
    operator has explicitly fenced.

    What stays reachable is decided by ``while_disabled_permission`` over the
    resolved operation type: exemption follows declared effect, so a verb that
    grows a mutating mode loses its exemption at registry construction instead
    of keeping it by name. There is no override — an operator who wants the
    installation to act runs `daecore enable`.

    A probe fault fences dispatch: an unreadable sentinel resolves to
    "indeterminate" and gated commands FAIL CLOSED, because acting on a
    workspace whose fence cannot be read is the exact outcome the fence exists
    to prevent. The operator is never locked out — the exempt inspection and
    lifecycle operations stay reachable on an unreadable sentinel too.

    Side effect: stamps ``args._daecore_lifecycle_fenced`` whenever the fence
    is set or unreadable, INCLUDING for the exempt operations that dispatch
    anyway. Dispatch housekeeping (the autonomous forget sweep, drift capture)
    reads it: those are durable mutations riding on ANY invocation, and an
    operation exempted so the operator can inspect a fenced workspace must not
    quietly execute deletions on it.
    """
    command = getattr(args, 'cmd', None)
    if command is None:
        return None
    try:
        from pathlib import Path

        from daecore.sentinel.lifecycle import sentinel_state, sentinel_state_any
        state = (
            sentinel_state(scope='user')
            if command in _USER_SCOPE_ONLY_COMMANDS
            else sentinel_state_any(project_root=Path.cwd())
        )
    except Exception:  # noqa: BLE001 — an unreadable fence fails closed, not open
        state = 'indeterminate'
    if state == 'enabled':
        return None
    args._daecore_lifecycle_fenced = True
    from daecore.operations.registry import while_disabled_permission
    active_update_child = False
    try:
        from daecore.daemon.update import (
            UPDATE_CONVERGENCE_ENV_VAR,
            update_in_progress,
        )

        active_update_child = (
            os.environ.get(UPDATE_CONVERGENCE_ENV_VAR) == '1'
            and update_in_progress()
        )
    except (OSError, ValueError):
        # Failure to prove live update ownership keeps conditional children
        # fenced. Ordinary unconditional inspection exemptions are unaffected.
        active_update_child = False
    if while_disabled_permission(
        operation_type,
        dry_run=bool(getattr(args, 'dry_run', False)),
        active_update=active_update_child,
    ):
        return None

    display = _REFUSAL_DISPLAY.get(operation_type, command)
    if state == 'disabled':
        code = 'disabled'
        try:
            from daecore.sentinel.lifecycle import sentinel_state

            user_disabled = sentinel_state(scope='user') == 'disabled'
            workspace_disabled = (
                command not in _USER_SCOPE_ONLY_COMMANDS
                and sentinel_state(scope='project', project_root=Path.cwd()) == 'disabled'
            )
        except Exception:  # noqa: BLE001 - the composed probe already proved disabled
            user_disabled = False
            workspace_disabled = False
        if user_disabled:
            scope_label = 'the whole installation'
            enable_command = 'daecore enable'
        elif workspace_disabled:
            # The workspace-root sentinel is the registry-owned mirror of a
            # per-workspace disable; name the workspace so the enable command
            # targets it, and give machine consumers a code distinct from the
            # installation kill switch.
            code = 'workspace-disabled'
            workspace_label = None
            try:
                from daecore.workspace.registry import load_registry
                from daecore.workspace.scope import display_label, selector_argument

                registry = load_registry()
                entry = registry.workspace_for_path(Path.cwd())
                workspace_label = (
                    display_label(entry, registry) if entry is not None else None
                )
                workspace_token = (
                    selector_argument(entry, registry)
                    if entry is not None else None
                )
            except Exception:  # noqa: BLE001 - naming is best-effort
                workspace_label = None
                workspace_token = None
            scope_label = (
                f'this workspace ({workspace_label})'
                if workspace_label
                else 'this workspace'
            )
            enable_command = (
                f'daecore enable {workspace_token}'
                if workspace_token
                else 'daecore enable <workspace>'
            )
        else:
            scope_label = 'the active scope'
            enable_command = 'daecore enable'
        message = (
            f'Daecore is disabled in {scope_label}; `{display}` did not run. '
            f'Enable it with `{enable_command}`.'
        )
    else:
        code = 'sentinel-indeterminate'
        message = (
            f'Daecore\'s disable sentinel could not be read — `{display}` did '
            f'not run (failing closed). Check filesystem access to the '
            f'sentinel paths shown by `daecore status`.'
        )
    if _machine_output_requested(args):
        from daecore.cli import machine
        fields = {'code': code}
        if state == 'disabled':
            fields.update(scope=scope_label, enable_command=enable_command)
        machine.emit_error(message, schema_version=1, **fields)
    else:
        from daecore import term
        if state == 'disabled':
            term.state_notice(
                'Daecore is disabled',
                detail=f'`{display}` did not run · {scope_label}',
                action_label='enable',
                action=enable_command,
                stream=sys.stderr,
            )
        else:
            term.step('fail', message, stream=sys.stderr)
            term.fix_hint('daecore status', stream=sys.stderr)
    return exit_codes.DISABLED


def _delegated_subcommand_from_argv(argv: list[str]) -> str | None:
    """Find setup/install before their dedicated parser consumes argv."""
    if argv and argv[0] in {'setup', 'install'}:
        return argv[0]
    return None


def _dispatch() -> int:
    import daecore.cli.parser as _pkg
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import operation_type_for_cli
    from daecore.operations.runtime import operation_scope
    # `setup` and `install` own their own argparse surface (in
    # `daecore.setup.cli` and `daecore.setup.install`). Short-circuit before the
    # top-level parser so their flags can't be eaten as unknown args. The
    # lifecycle gate still runs here: the namespace carries the command name,
    # which is all the operation type needs.
    command = _delegated_subcommand_from_argv(sys.argv[1:])
    if command is not None:
        delegated_args = argparse.Namespace(cmd=command)
        operation_type = operation_type_for_cli(delegated_args)
        refusal = _refuse_disabled_command(
            delegated_args, operation_type=operation_type,
        )
        if refusal is not None:
            return refusal
        # setup/install are daecore activities too: fire the same due-forget
        # sweep the generic path runs below, so a forget that came due while the
        # daemon was down executes on the next invocation of ANY kind (the
        # delegated early-return would otherwise skip it). Watermark-gated +
        # fail-soft, so it is a swallowed no-op on a storeless fresh install.
        with operation_scope(operation_type, initiator=Initiator.CLI):
            _maybe_release_notice(delegated_args)
            _pkg._maybe_autonomous_forget_sweep(delegated_args)
            return _pkg._build_command_handlers()[command](delegated_args)
    parser = _pkg.build_parser()
    bare_rc = _designed_bare_screens(parser, sys.argv[1:])
    if bare_rc is not None:
        return bare_rc
    args = parser.parse_args()
    if (
        args.cmd == 'refresh'
        and bool(getattr(args, 'cold', False))
        and not bool(getattr(args, 'rebuild_global', False))
    ):
        parser.error(
            '--cold requires --all; use `daecore refresh --all --cold` for a '
            'clean-room rebuild'
        )
    # The gate reads the LIVE operation type, before residency can rewrite it:
    # exemption is a property of the work the operator asked for, not of the
    # fenced sibling an offline escalation would run it under.
    operation_type = operation_type_for_cli(args)
    refusal = _refuse_disabled_command(args, operation_type=operation_type)
    if refusal is not None:
        return refusal
    # Resolve automatic offline escalation BEFORE the scope opens: a
    # resource-heavy refresh that must run offline has to be admitted under the
    # maintenance-fence type, never the shared live lease (posture cannot be
    # rewritten once a live scope has admitted).
    operation_type = _resolve_dispatch_residency(args, operation_type)
    wait_started: float | None = None

    def _report_admission_wait() -> None:
        nonlocal wait_started
        if wait_started is not None:
            return
        wait_started = time.monotonic()
        if _machine_output_requested(args):
            return
        from daecore import term

        term.step(
            "info",
            "Waiting for current Daecore work to finish",
            detail="Deep Doctor will start automatically",
            stream=sys.stdout,
        )

    on_wait = (
        _report_admission_wait
        if operation_type == "daecore.cli.doctor.deep"
        else None
    )
    with operation_scope(
        operation_type,
        initiator=Initiator.CLI,
        on_wait=on_wait,
    ):
        if wait_started is not None and not _machine_output_requested(args):
            from daecore import term

            term.step(
                "ok",
                "Current Daecore work finished",
                detail="stable view ready; starting Deep Doctor",
                elapsed=term._fmt_secs(time.monotonic() - wait_started),
                stream=sys.stdout,
            )
        # Claiming the daily release notice rewrites update state. Exempt
        # inspection commands must remain genuinely read-only while the kill
        # switch is set or unreadable, not merely skip the larger autonomous
        # sweep below.
        if not getattr(args, '_daecore_lifecycle_fenced', False):
            _maybe_release_notice(args)
        # Fenced dispatch (sentinel set, or unreadable) suppresses autonomous
        # housekeeping even for the exempt operations: the forget sweep
        # executes durable deletions and drift capture mutates state, and an
        # operator inspecting a fenced workspace with `daecore status` did not
        # ask for either.
        if not getattr(
            args, '_skip_autonomous_housekeeping', False,
        ) and not getattr(args, '_daecore_lifecycle_fenced', False):
            _pkg._maybe_autonomous_forget_sweep(args)
            _pkg._maybe_capture_drift(args)
        handler = _pkg._build_command_handlers()[args.cmd]
        return handler(args)


def _resolve_dispatch_residency(args, operation_type: str) -> str:
    """Resolve automatic offline escalation for a resource-heavy refresh.

    Returns the operation type the command must be admitted under, and stashes
    both the resolved config and residency decision on ``args`` so
    ``cmd_refresh`` executes the SAME authority revision and decision it was
    admitted under. Every refresh is considered because a plain command can
    implicitly become a global cold rebuild when hard geometry is pending.
    Other commands pass through without loading config. Any config-load or
    probe failure falls back to the live type so preflight cannot swallow the
    handler's authoritative error or crash dispatch.
    """
    from daecore.operations.registry import REFRESH_OPERATION_TYPE

    if operation_type != REFRESH_OPERATION_TYPE:
        return operation_type
    try:
        from daecore.cli.common import _load_config
        from daecore.operations.resource_posture import resolve_cli_residency

        config = _load_config(args)
        args._daecore_resolved_config = config
        rewritten, decision = resolve_cli_residency(
            operation_type, args, config,
        )
    except Exception:  # noqa: BLE001 - a residency hiccup must never crash dispatch
        return operation_type
    args._daecore_residency_decision = decision
    return rewritten


def _designed_bare_screens(parser, argv) -> int | None:
    """Bare ``daecore`` and bare ``daecore <group>`` get designed screens.

    Both keep the honest usage exit (2): a bare invocation asked for nothing
    runnable, however good the screen looks. Every other argv shape returns
    None and parses normally.
    """
    from daecore.cli import exit_codes, help_screens
    if not argv:
        if sys.stdout.isatty():
            help_screens.render_front_door(parser)
        else:
            help_screens.render_bare_usage()
        return exit_codes.USAGE
    if len(argv) == 1:
        if argv[0] == 'reports':
            return None
        sub = help_screens._subparsers_action(parser)  # noqa: SLF001
        candidate = sub.choices.get(argv[0]) if sub is not None else None
        if candidate is not None and isinstance(getattr(candidate, '_dc_role', None), tuple):
            help_screens.render_group_help(argv[0], candidate, bare=True)
            return exit_codes.USAGE
    return None


def _maybe_autonomous_forget_sweep(args) -> None:
    """Fire a due-forget sweep on CLI activation — best-effort, synchronous.

    Any daecore CLI invocation is an activation opportunity: a forget that
    came due while the daemon was down should execute on the next command of
    any kind. Each CLI run is a fresh interpreter, so there is no in-process
    throttle to lean on — the per-invocation watermark read (a tiny JSONL) is
    the gate, and ``maybe_sweep_due`` skips the store open entirely when
    nothing is due.

    That gate is only as cheap as reaching it. ``daecore.memory.forget`` and
    the package facade above it both resolve ``MemoryStore`` lazily for this
    reason: a module-level binding meant importing the SQLCipher backend,
    sqlite-vec and numpy on EVERY command before the journal could report
    that there was nothing to sweep.

    Skipped for the ``store forget`` subcommand itself: ``store forget
    --execute-due`` already runs the sweep as an operator action, and the other
    forget subcommands (status/cancel/schedule) should not trigger a surprise
    autonomous deletion in the same breath. Never raises into command
    dispatch.
    """
    if (getattr(args, 'cmd', None) == 'store'
            and getattr(args, 'store_cmd', None) == 'forget'):
        return
    try:
        from daecore.cli.common import _load_config
        from daecore.daemon.maintenance.quiescence import background_mutation_unit
        from daecore.memory.forget import maybe_sweep_due

        with background_mutation_unit('due-forget-sweep') as admitted:
            if admitted:
                maybe_sweep_due(_load_config(args), trigger='autonomous')
    except Exception:  # noqa: BLE001 — CLI dispatch must survive a forget hiccup
        pass


def _maybe_capture_drift(args) -> None:
    """Record an index-only drift snapshot on CLI activation — gated, best-effort.

    Mirrors the forget sweep: any CLI run is an activation opportunity, so a
    drift that appeared while the daemon was down (an external `pipx upgrade`, a
    manual index swap) is noticed on the next command of any kind. Index axes
    only — reading the classifier would unseal the encrypted store on every
    command; the daemon boot pass owns the full three-axis snapshot.
    Watermark-gated (skips when a fresh snapshot exists) and never raises into
    dispatch. Suppressed for verbs that own their own convergence flow —
    `update` and `doctor --fix` (a bare `doctor` still detects:
    surfacing drift is its whole job).
    """
    cmd = getattr(args, 'cmd', None)
    if cmd == 'update':
        return
    if cmd == 'doctor' and getattr(args, 'fix', False):
        return
    try:
        from daecore.cli.common import _load_config
        from daecore.daemon.drift_state import capture_cli_preamble
        from daecore.daemon.maintenance.quiescence import background_mutation_unit

        with background_mutation_unit('cli-activation-drift-capture') as admitted:
            if admitted:
                capture_cli_preamble(_load_config(args))
    except Exception:  # noqa: BLE001 — CLI dispatch must survive a drift hiccup
        pass
