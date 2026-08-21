"""build_parser(): the one ordered construction sequence for the CLI surface.

Top-level registration order is owned HERE and preserved exactly (it is the
order the help inventory and suggestion sets render in); each group's internal
order is owned by its wiring function in ``groups``/``verbs``. Help
finalization runs at the end, once, over every group.
"""
from __future__ import annotations

import argparse

from daecore.cli.parser.groups import (
    _wire_group_parents,
    _wire_memory,
    _wire_models,
    _wire_reports,
    _wire_runtime,
    _wire_store,
    _wire_verify,
)
from daecore.cli.parser.suggest import (
    _SuggestiveParser,
)
from daecore.cli.parser.verbs import (
    _wire_daemon_verbs,
    _wire_lifecycle_verbs,
    _wire_memory_root_verbs,
    _wire_versioning_verbs,
    _wire_workspace_verbs,
)
from daecore.cli.parser.visibility import (
    _MAINTENANCE_COMMAND_VISIBILITY,
    _MEMORY_COMMAND_VISIBILITY,
    _MODELS_COMMAND_VISIBILITY,
    _REPORTS_COMMAND_VISIBILITY,
    _RUNTIME_COMMAND_VISIBILITY,
    _STORE_COMMAND_VISIBILITY,
    _TOP_LEVEL_VISIBILITY,
    _VERIFY_COMMAND_VISIBILITY,
    _WHILE_DISABLED_FLAG,
    _finalize_help_surface,
    _help_for,
    _inherit_subcommand_descriptions,
    _show_dev_commands,
)
from daecore.sentinel.lifecycle import _disabled_allowed_commands_text


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI parser with every subcommand wired."""
    parser = _SuggestiveParser(prog='daecore')
    # `--version` reads through the same path as `daecore.__version__`
    # (importlib.metadata when installed, _version.py fallback otherwise),
    # so what `daecore --version` prints matches what `pip show daecore`
    # reports — no second source of truth.
    from daecore import __version__ as _pkg_version
    parser.add_argument(
        '--version', action='version', version=f'daecore {_pkg_version}',
    )
    # `--traceback` (alias `--debug`) is consumed by main() BEFORE parsing (it
    # must also reach the delegated setup/install path, which never touches this
    # parser); it is registered here so `--help` documents it. It controls crash
    # diagnostics only — the full traceback on an unexpected error — not verbose
    # logging.
    parser.add_argument(
        '--traceback', '--debug', dest='traceback', action='store_true',
        help='Print the full traceback on an unexpected error (crash '
             'diagnostics only, not verbose logging; or set DAECORE_DEBUG=1).',
    )
    # Consumed by _dispatch() BEFORE parsing (it must also reach the delegated
    # setup/install path, whose resolver stops at the first unknown flag); it is
    # registered here so `--help` documents it.
    parser.add_argument(
        _WHILE_DISABLED_FLAG, dest='while_disabled', action='store_true',
        help='Run the command even while Daecore is disabled by a lifecycle '
             'sentinel. Without it, commands other than '
             f'{_disabled_allowed_commands_text()} refuse while disabled; '
             'mutating leaves under those groups still refuse.',
    )
    show_dev = _show_dev_commands()
    # parser_class propagates the suggestion-aware error() to first-level
    # subparsers, so a nested typo (`daecore memory <typo>`) is handled too.
    sub = parser.add_subparsers(dest='cmd', required=True, parser_class=_SuggestiveParser)
    context_bind_p = sub.add_parser(
        '_context-bind',
        help=_help_for('_context-bind', 'Establish bounded conversation context'),
    )
    context_bind_p.set_defaults(_skip_autonomous_housekeeping=True)
    drift_plan_p = sub.add_parser(
        '_drift-plan',
        help=_help_for('_drift-plan', 'Inspect package-owned data migrations'),
    )
    drift_plan_p.set_defaults(_skip_autonomous_housekeeping=True)
    config_migrate_p = sub.add_parser(
        '_config-migrate',
        help=_help_for(
            '_config-migrate', 'Migrate the global configuration authority',
        ),
    )
    config_migrate_p.add_argument(
        '--apply', action='store_true',
        help='Perform the migration (default: report the plan only).',
    )
    config_migrate_p.add_argument(
        '--check', action='store_true',
        help='Emit a JSON currency probe and exit without writing.',
    )
    config_migrate_p.add_argument(
        '--interactive', action='store_true',
        help='Permit migration choices that require direct operator input.',
    )
    config_migrate_p.set_defaults(_skip_autonomous_housekeeping=True)

    # --- Noun-group parents ---------------------------------------------------
    # Members attach to these `<group>_sub` handles; each group parent is
    # itself a _SuggestiveParser (parser_class propagates from the top-level
    # subparsers), so a grandchild typo (`daecore store bakup`) still routes
    # through the suggestion-aware error().
    (
        store_sub,
        reports_sub,
        runtime_sub,
        models_sub,
        maintenance_sub,
        verify_sub,
    ) = _wire_group_parents(sub)

    # --- Standalone verbs + group members (top-level order lives here) --------
    _wire_workspace_verbs(sub)
    _wire_store(store_sub)
    _wire_reports(reports_sub)
    _wire_runtime(runtime_sub)
    _wire_models(models_sub)
    _wire_lifecycle_verbs(sub)
    _wire_versioning_verbs(sub)
    _wire_verify(verify_sub)
    _wire_daemon_verbs(sub)
    _wire_memory_root_verbs(sub)

    memory_p = sub.add_parser(
        'memory',
        help='Manage generated adaptive memory records',
    )
    memory_sub = memory_p.add_subparsers(dest='memory_cmd', required=True)
    _wire_memory(memory_sub)

    _finalize_help_surface(memory_sub, show_dev, _MEMORY_COMMAND_VISIBILITY)

    _finalize_help_surface(store_sub, show_dev, _STORE_COMMAND_VISIBILITY)
    _finalize_help_surface(reports_sub, show_dev, _REPORTS_COMMAND_VISIBILITY)
    _finalize_help_surface(runtime_sub, show_dev, _RUNTIME_COMMAND_VISIBILITY)
    _finalize_help_surface(models_sub, show_dev, _MODELS_COMMAND_VISIBILITY)
    _finalize_help_surface(
        maintenance_sub,
        show_dev,
        _MAINTENANCE_COMMAND_VISIBILITY,
    )
    _finalize_help_surface(verify_sub, show_dev, _VERIFY_COMMAND_VISIBILITY)
    _finalize_help_surface(sub, show_dev, _TOP_LEVEL_VISIBILITY)

    # Screen routing: print_help() and the bare-invocation intercept pick a
    # designed screen by parser role — root reference, per-group screen, or
    # restyled verb help for everything untagged.
    parser._dc_role = 'root'  # noqa: SLF001
    parser._dc_subcommand_visibility = _TOP_LEVEL_VISIBILITY  # noqa: SLF001
    parser._dc_show_dev = show_dev  # noqa: SLF001
    from daecore.cli.help_screens import _GROUP_ORDER
    for group_name in _GROUP_ORDER:
        group_parser = sub.choices.get(group_name)
        if group_parser is not None:
            group_parser._dc_role = ('group', group_name)  # noqa: SLF001
    _inherit_subcommand_descriptions(parser)
    return parser
