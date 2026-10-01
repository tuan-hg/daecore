"""Dispatch: handler table, the lifecycle-sentinel gate, and housekeeping.

Names tests patch through the ``daecore.cli.parser`` namespace
(``_build_command_handlers``, ``_maybe_capture_drift``, ``build_parser``) are resolved through the package
at call time so those patches keep intercepting.
"""
from __future__ import annotations

import argparse
import os
import sys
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
        'unregister': lazy('workspace_commands', 'cmd_unregister'),
        # Retrieval & memory core
        'search': lazy('retrieval_commands.search', 'cmd_search'),
        'remember': lazy('memory_commands.remember', 'cmd_remember'),
        'forget': lazy('forget_commands', 'cmd_forget'),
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
        # Host-internal, never advertised.
        '_drift-plan': lazy('drift_commands', 'cmd_drift_plan'),
        # Hidden (DEV_ONLY)
        'serve': lazy('daemon_commands.serve', 'cmd_serve'),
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
    anyway. Dispatch drift capture reads it: that is a durable mutation riding
    on an invocation, and an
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


def _validate_sync_args(parser: argparse.ArgumentParser, args) -> None:
    action = getattr(args, 'sync_action', None)
    source = getattr(args, 'source_ref', None)
    mode = getattr(args, 'sync_mode', 'manual')
    dry_run = bool(getattr(args, 'dry_run', False))
    if action not in {None, 'status', 'connect', 'disconnect'}:
        parser.error(
            f'unknown sync action {action!r}; use status, connect, or disconnect'
        )
    if mode in {'auto', 'off'} and action is not None:
        parser.error(f'sync --{mode} cannot be combined with {action}')
    if action in {'connect', 'disconnect'} and not source:
        parser.error(f'sync {action} requires exactly one SOURCE')
    if action in {None, 'status'} and source:
        parser.error('SOURCE is valid only with sync connect or sync disconnect')
    if dry_run and action not in {'connect', 'disconnect'}:
        parser.error('--dry-run is valid only with sync connect or sync disconnect')
    if bool(getattr(args, 'yes', False)) and action not in {'connect', 'disconnect'}:
        parser.error('--yes is valid only with sync connect or sync disconnect')


def _ordered_leaf_argv(argv: list[str]) -> list[str] | None:
    """Keep option placement from changing two-positional leaf parsing.

    ``forget`` and ``sync`` each carry two optional positionals. Argparse
    otherwise treats a flag between them as the end of the positional run.
    Move flags after the positionals without adding, dropping, or rewriting
    tokens; ``--workspace`` keeps its value attached. Other commands return
    None so parse_args keeps reading sys.argv untouched.
    """
    if not argv or argv[0] not in {'forget', 'sync'}:
        return None
    positionals: list[str] = []
    flags: list[str] = []
    tokens = iter(argv[1:])
    for token in tokens:
        if token == '--workspace':
            flags.append(token)
            value = next(tokens, None)
            if value is not None:
                flags.append(value)
        elif token.startswith('-') and token != '-':
            flags.append(token)
        else:
            positionals.append(token)
    return [argv[0], *positionals, *flags]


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
        with operation_scope(operation_type, initiator=Initiator.CLI):
            _maybe_release_notice(delegated_args)
            return _pkg._build_command_handlers()[command](delegated_args)
    parser = _pkg.build_parser()
    bare_rc = _designed_bare_screens(parser, sys.argv[1:])
    if bare_rc is not None:
        return bare_rc
    args = parser.parse_args(_ordered_leaf_argv(sys.argv[1:]))
    if (
        args.cmd == 'refresh'
        and bool(getattr(args, 'cold', False))
        and not bool(getattr(args, 'rebuild_global', False))
    ):
        parser.error(
            '--cold requires --all; use `daecore refresh --all --cold` for a '
            'clean-room rebuild'
        )
    if args.cmd == 'sync':
        _validate_sync_args(parser, args)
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
    from daecore.operations.contract import Idempotency
    from daecore.operations.registry import (
        DEEP_DOCTOR_ADMISSION_TIMEOUT_SEC,
        descriptor_for,
    )

    descriptor = descriptor_for(operation_type)
    observation_only = (
        descriptor is not None
        and descriptor.idempotency is Idempotency.READ_ONLY
    )
    removes_telemetry_home = operation_type == 'daecore.cli.uninstall.system'
    with operation_scope(
        operation_type,
        initiator=Initiator.CLI,
        timeout_sec=(
            DEEP_DOCTOR_ADMISSION_TIMEOUT_SEC
            if operation_type == "daecore.cli.doctor.deep"
            else None
        ),
        trace_expected_refusals=not observation_only,
        trace_routine_lifecycle=(
            not observation_only and not removes_telemetry_home
        ),
        trace_failures=not observation_only and not removes_telemetry_home,
    ):
        # Claiming the daily release notice rewrites update state. Exempt
        # inspection commands must remain genuinely read-only while the kill
        # switch is set or unreadable, not merely skip the larger autonomous
        # sweep below.
        if not getattr(
            args, '_skip_autonomous_housekeeping', False,
        ) and not getattr(args, '_daecore_lifecycle_fenced', False):
            _maybe_release_notice(args)
        # Fenced dispatch suppresses drift capture even for exempt operations.
        # Permanent erasure converges at daemon boot or a content boundary,
        # never as a side effect of an unrelated CLI command.
        if not getattr(
            args, '_skip_autonomous_housekeeping', False,
        ) and not getattr(args, '_daecore_lifecycle_fenced', False):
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
        from daecore.retrieval.resource_posture import resolve_cli_residency

        config = _load_config(args)
        args._daecore_resolved_config = config
        scoped_requires_global = False
        if not (
            getattr(args, 'rebuild_global', False)
            or getattr(args, 'reembed_only', False)
        ):
            from daecore.cli.retrieval_commands.refresh import _refresh_workspace_root
            from daecore.retrieval.build.workspace_build import _workspace_refresh_requires_global
            from daecore.workspace.registry import load_registry
            from daecore.workspace.scope import workspace_owning_path

            registry = load_registry()
            entry = workspace_owning_path(registry, _refresh_workspace_root(args))
            # An unregistered or disabled workspace must reach the handler's
            # intake refusal, never become authority for an offline rebuild.
            if entry is not None and not entry.disabled:
                scoped_requires_global = _workspace_refresh_requires_global(
                    config, registry, entry.workspace_id,
                )
        rewritten, decision = resolve_cli_residency(
            operation_type, args, config,
            scoped_requires_global=scoped_requires_global,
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
        sub = help_screens._subparsers_action(parser)  # noqa: SLF001
        candidate = sub.choices.get(argv[0]) if sub is not None else None
        if candidate is not None and isinstance(getattr(candidate, '_dc_role', None), tuple):
            help_screens.render_group_help(argv[0], candidate, bare=True)
            return exit_codes.USAGE
    return None


def _maybe_capture_drift(args) -> None:
    """Record an index-only drift snapshot on CLI activation — gated, best-effort.

    Any CLI run is an activation opportunity, so a
    drift that appeared while the daemon was down (an external `pipx upgrade`, a
    manual index swap) is noticed on the next command of any kind. Index axes
    only — reading the classifier would unseal the encrypted store on every
    command; the daemon boot pass owns the full three-axis snapshot.
    Watermark-gated (skips when a fresh snapshot exists) and never raises into
    dispatch. Suppressed for verbs that own their own convergence flow —
    `update` (Doctor itself is read-only and only reports drift).
    """
    cmd = getattr(args, 'cmd', None)
    if cmd == 'update':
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
