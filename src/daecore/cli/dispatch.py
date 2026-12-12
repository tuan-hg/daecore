"""Dispatch: handler table, the lifecycle-sentinel gate, and housekeeping.

"""
from __future__ import annotations

import argparse
import sys

import daecore.cli.handlers as handlers
import daecore.cli.parser.builder as parser_builder
from daecore import exit_codes
from daecore.cli.parser.visibility import _USER_SCOPE_ONLY_COMMANDS


def _machine_output_requested(args) -> bool:
    """Whether this invocation asked for the parseable stream."""
    return bool(getattr(args, 'json', False)) or getattr(args, 'format', None) == 'json'


def _notice_eligible(args) -> bool:
    """Whether a command shows the version notice: interactive commands do, while machine
    output, pipes, internal host calls, daemon startup and the update command stay silent."""
    command = getattr(args, 'cmd', None)
    return (command not in {None, 'update', 'serve', '_drift-plan'}
            and not _machine_output_requested(args) and sys.stdout.isatty())


def _maybe_release_notice(args) -> None:
    """Show the version notice on eligible interactive commands.

    Network refresh belongs to the daemon worker. Dispatch only reads two installed
    versions and atomically claims a notice that was already recorded, so command
    latency never depends on PyPI or Git.
    """
    if _notice_eligible(args):
        from daecore.cli import version_notice

        version_notice.show(args)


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
    from daecore.operations.registry import (
        WHILE_DISABLED_POLICY,
        cli_entrypoint_path,
        while_disabled_permission,
    )

    rule = WHILE_DISABLED_POLICY.get(operation_type)
    require_readable = rule is not None and rule.requires_readable_sentinel
    try:
        from pathlib import Path

        from daecore.enablement import sentinel_state, sentinel_state_any
        state = (
            sentinel_state(scope='user')
            if command in _USER_SCOPE_ONLY_COMMANDS
            else sentinel_state_any(project_root=Path.cwd(), require_readable=require_readable)
        )
    except Exception:  # noqa: BLE001 — an unreadable fence fails closed, not open
        state = 'indeterminate'
    if state == 'enabled':
        return None
    args._daecore_lifecycle_fenced = True
    active_update_child = False
    try:
        from daecore.daemon.update.ownership import update_convergence_owner

        active_update_child = update_convergence_owner() is not None
    except (OSError, ValueError):
        # Failure to prove live update ownership keeps conditional children
        # fenced. Ordinary unconditional inspection exemptions are unaffected.
        active_update_child = False
    if while_disabled_permission(
        operation_type,
        dry_run=bool(getattr(args, 'dry_run', False)),
        active_update=active_update_child,
        sentinel_readable=state == 'disabled',
    ):
        return None

    # A group member names itself: its siblings may still run while it is refused.
    display = cli_entrypoint_path(args)
    if state == 'disabled':
        code = 'disabled'
        try:
            from daecore.enablement import sentinel_state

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
        from daecore.relay_support.protocol import ON_OFF_UNREADABLE

        message = f'{ON_OFF_UNREADABLE}, so `{display}` did not run'
    if _machine_output_requested(args):
        from daecore.cli.results import emit_command_failure
        fields = {'code': code}
        if state == 'disabled':
            fields.update(scope=scope_label, enable_command=enable_command)
        emit_command_failure(args, RuntimeError(message), **fields)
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
    """Find setup before its dedicated parser consumes argv."""
    if argv and argv[0] == 'setup':
        return argv[0]
    return None


def _validate_sync_args(parser: argparse.ArgumentParser, args) -> None:
    action = getattr(args, 'sync_action', None)
    source = getattr(args, 'source_ref', None)
    mode = getattr(args, 'sync_mode', 'manual')
    dry_run = bool(getattr(args, 'dry_run', False))
    if action not in {None, 'connect', 'disconnect'}:
        parser.error(
            f'unknown sync action {action!r}; use connect or disconnect; inspect sources with `daecore sources`'
        )
    if mode in {'auto', 'off'} and action is not None:
        parser.error(f'sync --{mode} cannot be combined with {action}')
    if action in {'connect', 'disconnect'} and not source:
        parser.error(f'sync {action} requires exactly one SOURCE')
    if action is None and source:
        parser.error('SOURCE is valid only with sync connect or sync disconnect')
    if dry_run and action not in {'connect', 'disconnect'}:
        parser.error('--dry-run is valid only with sync connect or sync disconnect')
    if bool(getattr(args, 'yes', False)) and action not in {'connect', 'disconnect'}:
        parser.error('--yes is valid only with sync connect or sync disconnect')


def _ordered_leaf_argv(argv: list[str]) -> list[str]:
    """Keep option placement from changing two-positional leaf parsing.

    ``forget`` and ``sync`` each carry two optional positionals. Argparse
    otherwise treats a flag between them as the end of the positional run.
    Move flags after the positionals without adding, dropping, or rewriting
    tokens; value-taking flags keep their values attached. Other commands keep
    the supplied arguments unchanged.
    """
    if not argv or argv[0] not in {'forget', 'sync'}:
        return argv
    positionals: list[str] = []
    flags: list[str] = []
    tokens = iter(argv[1:])
    for token in tokens:
        if token in {'-w', '--workspace', '--filter'}:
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
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import operation_type_for_cli
    from daecore.operations.runtime import operation_scope
    argv = sys.argv[1:]
    # Setup owns its argparse surface. Short-circuit before the
    # top-level parser so its flags reach the owning parser. Resolve the
    # selected mode before admission: full setup and inspection have different effects.
    command = _delegated_subcommand_from_argv(argv)
    if command is not None:
        from daecore.setup.cli import parse_args

        delegated_args = parse_args(argv[1:])
        delegated_args.cmd = command
        operation_type = operation_type_for_cli(delegated_args)
        refusal = _refuse_disabled_command(
            delegated_args, operation_type=operation_type,
        )
        if refusal is not None:
            return refusal
        read_only = delegated_args.check or delegated_args.guide
        if (not read_only and not getattr(delegated_args, '_daecore_lifecycle_fenced', False)
                and not _machine_output_requested(delegated_args)):
            from daecore.cli import version_notice

            # Before any operation is admitted, so the update it may run can take the installation.
            # Unattended setup shows the line too; only someone at a terminal is asked.
            updated = version_notice.offer_update(delegated_args, argv)
            if updated is not None:
                return updated
        if not read_only:
            # Admission refuses every command while other accounts can change
            # the control folder, so setup offers that repair before it.
            from daecore.setup.bootstrap import offer_private_control

            refused = offer_private_control(assume_yes=delegated_args.yes)
            if refused is not None:
                return refused
        with operation_scope(operation_type, initiator=Initiator.CLI,
                             trace_expected_refusals=not read_only,
                             trace_routine_lifecycle=not read_only,
                             trace_failures=not read_only) as context:
            if not read_only and not getattr(delegated_args, '_daecore_lifecycle_fenced', False):
                _maybe_release_notice(delegated_args)
            result = handlers._build_command_handlers()[command](delegated_args)
            context.cli_exit_code = result
            return result
    from daecore.classifier.installation import ClassifierInstallationError, installed

    try:
        classifier_visible = installed()
    except (OSError, ClassifierInstallationError):
        # Help grants no capability. Keep diagnosis callable when state is damaged;
        # the command's owning boundary still reads the record strictly.
        classifier_visible = False
    parser = parser_builder.build_parser(classifier_installed=classifier_visible)
    bare_rc = _designed_bare_screens(parser, argv)
    if bare_rc is not None:
        return bare_rc
    args = parser.parse_args(_ordered_leaf_argv(argv))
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
    from daecore.cli.results import result_boundary

    with result_boundary(args):
        return _dispatch_parsed(args)


def _dispatch_parsed(args) -> int:
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import operation_type_for_cli
    from daecore.operations.runtime import operation_scope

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
        descriptor_for,
    )

    descriptor = descriptor_for(operation_type)
    observation_only = (
        descriptor is not None
        and descriptor.idempotency is Idempotency.READ_ONLY
    )
    skip_housekeeping = (getattr(args, '_skip_autonomous_housekeeping', False)
                         or (observation_only and getattr(args, 'dry_run', False)))
    on_wait = None
    if operation_type == 'daecore.cli.doctor':
        from daecore.cli.commands.doctor import waiting_notice

        on_wait = waiting_notice()
    elif not observation_only:
        from daecore import term

        def on_wait():
            term.step('info', 'Waiting for active Daecore work to finish',
                      detail='Ctrl-C cancels only this command', stream=sys.stderr)

    removes_telemetry_home = operation_type == 'daecore.cli.uninstall.system'
    with operation_scope(
        operation_type,
        initiator=Initiator.CLI,
        on_wait=on_wait,
        trace_expected_refusals=not observation_only,
        trace_routine_lifecycle=(
            not observation_only and not removes_telemetry_home
        ),
        trace_failures=not observation_only and not removes_telemetry_home,
    ) as context:
        # Claiming the daily release notice rewrites update state. Exempt
        # inspection commands must remain genuinely read-only while the kill
        # switch is set or unreadable, not merely skip the larger autonomous
        # sweep below.
        if not skip_housekeeping and not getattr(args, '_daecore_lifecycle_fenced', False):
            _maybe_release_notice(args)
        # Fenced dispatch suppresses drift capture even for exempt operations.
        # Permanent erasure converges at daemon boot or a content boundary,
        # never as a side effect of an unrelated CLI command.
        if not skip_housekeeping and not getattr(args, '_daecore_lifecycle_fenced', False):
            _maybe_capture_drift(args)
        handler = handlers._build_command_handlers()[args.cmd]
        args._daecore_handler_started = True
        context.models_only = args.cmd == 'update' and bool(getattr(args, 'models', False))
        reads_documents = (args.cmd in {'add', 'refresh'} or
                           (args.cmd == 'sync' and not args.sync_action and args.sync_mode != 'off') or
                           (args.cmd == 'memory' and args.memory_cmd in {'import', 'restore'}))
        if reads_documents and not getattr(args, 'dry_run', False):
            from daecore.decoder_activation import activate_selected

            with activate_selected(daemon=False):
                result = handler(args)
        else:
            result = handler(args)
        context.cli_exit_code = result
        return result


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
        from daecore.config import load_config
        from daecore.retrieval.resource_posture import resolve_cli_residency

        config = load_config()
        from daecore.inference.memory_budget import pin_gpu_reserve_mb

        pin_gpu_reserve_mb(config.resources.gpu_reserve_mb)
        args._daecore_resolved_config = config
        scoped_requires_global = False
        if not getattr(args, 'rebuild_global', False):
            from daecore.cli.commands.retrieval.refresh_targets import workspace_root
            from daecore.retrieval.build.ledger_candidate import can_copy_served_index
            from daecore.workspace.registry import load_registry
            from daecore.workspace.scope import workspace_owning_path

            registry = load_registry()
            entry = workspace_owning_path(registry, workspace_root(args))
            # An unregistered or disabled workspace must reach the handler's
            # intake refusal, never become authority for an offline rebuild.
            if entry is not None and not entry.disabled:
                scoped_requires_global = not can_copy_served_index(config)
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
    from daecore import exit_codes
    from daecore.cli import help_screens
    if not argv:
        if sys.stdout.isatty():
            help_screens.render_front_door()
        else:
            help_screens.render_bare_usage()
        return exit_codes.USAGE
    if len(argv) == 1:
        sub = next((a for a in parser._actions if isinstance(a, argparse._SubParsersAction)), None)  # noqa: SLF001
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
    dispatch. Update owns convergence, and serve captures all drift axes after
    boot. Neither may run background recovery before its own coordinator.
    Doctor itself is read-only and only reports drift.
    """
    cmd = getattr(args, 'cmd', None)
    if cmd in {'update', 'serve'}:
        return
    try:
        from daecore.config import load_config
        from daecore.daemon.drift_state import capture_cli_preamble
        from daecore.daemon.quiescence import background_mutation_unit

        with background_mutation_unit('cli-activation-drift-capture') as admitted:
            if admitted:
                capture_cli_preamble(load_config())
    except Exception:  # noqa: BLE001 — CLI dispatch must survive a drift hiccup
        pass
