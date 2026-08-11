"""Command-surface taxonomy: visibility classes, dicts, and help finalization."""
from __future__ import annotations

import argparse
import os
from enum import Enum

_UNSTABLE_JSON_NOTICE = (
    'JSON output is best-effort and not part of the machine contract '
    '(shape may change).'
)

_CONFIG_HELP = 'Path to daecore.toml (default: ./daecore.toml)'

_WHILE_DISABLED_FLAG = '--while-disabled'

# Default-deny gate: while a lifecycle sentinel holds Daecore off, only the
# verbs that report or repair that state itself stay reachable. Everything
# else — indexing, serving, mutating, host wiring — stops at dispatch, because
# a kill switch is only as strong as its least-covered entry point. `--help`
# and the bare screens return before the gate; the MCP stdio path is a
# separate console script and never reaches this parser at all. The allowlist
# is LEAF-AWARE: `doctor` and `report` pass only in their read-only modes —
# their mutating leaves refuse via `_disabled_blocked_leaf` in dispatch.
_DISABLED_ALLOWED_COMMANDS: frozenset[str] = frozenset({
    'enable',
    'disable',
    'status',
    'version',
    'report',
    'doctor',
})

# The daemon is a cross-workspace singleton, so one project's sentinel must
# not decide whether it may run: project scope means "stay quiet in this
# project", never "stop the daemon every other workspace shares". These verbs
# therefore read user scope alone; everything else composes both scopes.
_USER_SCOPE_ONLY_COMMANDS: frozenset[str] = frozenset({'serve'})


def _unstable_json_help(default: str | None = None) -> str:
    lead = f'Output format (default: {default}).' if default else 'Output format.'
    return f'{lead} {_UNSTABLE_JSON_NOTICE}'


class VisibilityClass(str, Enum):
    OPERATOR = 'operator'
    DEV_ONLY = 'dev_only'
    INTERNAL = 'internal'


# Surface taxonomy: a small operator core stays top-level; the long tail nests
# under noun groups. DEV_ONLY gates dev machinery out of default help (it still
# runs; shown under DAECORE_SHOW_DEV). A missing name defaults to OPERATOR
# (see `_is_visible`).
_TOP_LEVEL_VISIBILITY: dict[str, VisibilityClass] = {
    # Indexing & workspace intake
    'refresh': VisibilityClass.OPERATOR,
    'absorb': VisibilityClass.OPERATOR,
    'use': VisibilityClass.OPERATOR,
    # Retrieval & memory core
    'search': VisibilityClass.OPERATOR,
    'brief': VisibilityClass.OPERATOR,
    'remember': VisibilityClass.OPERATOR,
    # Install lifecycle & kill-switch
    'setup': VisibilityClass.OPERATOR,
    'install': VisibilityClass.OPERATOR,
    'uninstall': VisibilityClass.OPERATOR,
    'enable': VisibilityClass.OPERATOR,
    'disable': VisibilityClass.OPERATOR,
    'console': VisibilityClass.OPERATOR,
    # Versioning, update & daemon
    'version': VisibilityClass.OPERATOR,
    'update': VisibilityClass.OPERATOR,
    'restart': VisibilityClass.OPERATOR,
    # Diagnostics
    'status': VisibilityClass.OPERATOR,
    'doctor': VisibilityClass.OPERATOR,
    # Noun groups
    'memory': VisibilityClass.OPERATOR,
    'store': VisibilityClass.OPERATOR,
    'report': VisibilityClass.OPERATOR,
    'runtime': VisibilityClass.OPERATOR,
    # Recovery remains invocable by exact name from Doctor/refusal guidance,
    # but it is installation machinery rather than a command family users
    # should learn from the general or developer help inventory.
    'maintenance': VisibilityClass.INTERNAL,
    # Hidden (DEV_ONLY): serve is launcher-spawned (name FROZEN);
    # verify/archon are governance groups an operator never drives directly.
    'serve': VisibilityClass.DEV_ONLY,
    'verify': VisibilityClass.DEV_ONLY,
    'archon': VisibilityClass.DEV_ONLY,
    # Host adapters invoke this exact-runtime bridge. It is machinery, not an
    # operator or developer command, and never appears in help.
    '_context-bind': VisibilityClass.INTERNAL,
    '_drift-plan': VisibilityClass.INTERNAL,
}

_STORE_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'backup': VisibilityClass.OPERATOR,
    'restore': VisibilityClass.OPERATOR,
    'export': VisibilityClass.OPERATOR,
    'import': VisibilityClass.OPERATOR,
    'forget': VisibilityClass.OPERATOR,
    'recover': VisibilityClass.OPERATOR,
    'prune': VisibilityClass.OPERATOR,
    'relocate': VisibilityClass.OPERATOR,
}

_REPORT_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'stats': VisibilityClass.OPERATOR,
    'ingestion': VisibilityClass.OPERATOR,
    'explain': VisibilityClass.OPERATOR,
    'inspect': VisibilityClass.OPERATOR,
    # Tuning instrumentation (DEV_ONLY): model-diagnostics views over the
    # query log and the near-duplicate shadow sink. Callable by exact name;
    # hidden from operator help.
    'telemetry': VisibilityClass.DEV_ONLY,
    'near-dup-shadow': VisibilityClass.DEV_ONLY,
}

_RUNTIME_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'rollback': VisibilityClass.OPERATOR,
    'versions': VisibilityClass.OPERATOR,
    'warm': VisibilityClass.OPERATOR,
    # DEV_ONLY escape hatch: `hosts` remains the targeted `--host-config`
    # repair path doctor's remediation names.
    'hosts': VisibilityClass.DEV_ONLY,
}

_MAINTENANCE_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'status': VisibilityClass.INTERNAL,
    'recover': VisibilityClass.INTERNAL,
}

_VERIFY_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'events': VisibilityClass.OPERATOR,
    'chain': VisibilityClass.OPERATOR,
    'inclusion': VisibilityClass.OPERATOR,
    'checkpoint': VisibilityClass.OPERATOR,
    'anchor': VisibilityClass.OPERATOR,
}

_ARCHON_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'log': VisibilityClass.OPERATOR,
    'breach': VisibilityClass.OPERATOR,
    'acknowledge': VisibilityClass.OPERATOR,
}

_MEMORY_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'search': VisibilityClass.OPERATOR,
    'activate': VisibilityClass.OPERATOR,
    'decay': VisibilityClass.OPERATOR,
    'reclassify': VisibilityClass.OPERATOR,
    'map': VisibilityClass.OPERATOR,
    'clear-flag': VisibilityClass.OPERATOR,
    'sync-native': VisibilityClass.OPERATOR,
    # Agent-protocol + governance-internal surfaces (DEV_ONLY).
    'revert-correction': VisibilityClass.DEV_ONLY,
    'maintain': VisibilityClass.DEV_ONLY,
}
_TRUTHY_ENV = {'1', 'true', 'yes', 'on'}


def _show_dev_commands() -> bool:
    return os.environ.get('DAECORE_SHOW_DEV', '').strip().lower() in _TRUTHY_ENV


def _is_visible(
    name: str,
    show_dev: bool,
    visibility: dict[str, VisibilityClass],
) -> bool:
    classification = visibility.get(name, VisibilityClass.OPERATOR)
    return classification is VisibilityClass.OPERATOR or (
        show_dev and classification is VisibilityClass.DEV_ONLY
    )


def _help_for(
    name: str,
    help_text: str,
    *,
    visibility: dict[str, VisibilityClass] = _TOP_LEVEL_VISIBILITY,
) -> str:
    if not _is_visible(name, _show_dev_commands(), visibility):
        return argparse.SUPPRESS
    return help_text


def _dev_flag_help(help_text: str) -> str:
    """Help for a dev-gated FLAG on an operator verb.

    The flag parses either way — visibility gates help, never parsing — but
    its help renders only under DAECORE_SHOW_DEV, so dev tooling riding an
    operator verb (`console --demo`, `console --dev`) stays out of the
    operator help surface.
    """
    return help_text if _show_dev_commands() else argparse.SUPPRESS


def _finalize_help_surface(
    sub: argparse._SubParsersAction,
    show_dev: bool,
    visibility: dict[str, VisibilityClass],
) -> None:
    # No brace-wall: usage lines name a placeholder; the command inventory
    # lives in the designed help screens, grouped and aligned.
    sub.metavar = '<command>'
    sub._choices_actions = [  # noqa: SLF001 - argparse exposes no public hook for this.
        action for action in sub._choices_actions  # noqa: SLF001
        if _is_visible(action.dest, show_dev, visibility)
    ]
    # A command group can itself live inside a broader group. Keep this
    # group's policy on its action so outer help finalization cannot overwrite
    # the nested typo-suggestion policy.
    sub._dc_subcommand_visibility = visibility  # noqa: SLF001
    sub._dc_show_dev = show_dev  # noqa: SLF001
    for parser in sub.choices.values():
        parser._dc_subcommand_visibility = visibility  # noqa: SLF001
        parser._dc_show_dev = show_dev  # noqa: SLF001


def _inherit_subcommand_descriptions(parser: argparse.ArgumentParser) -> None:
    """Use each live command's inventory help as its default help preface.

    Argparse consumes ``add_parser(..., help=...)`` for the parent command
    list but does not reuse it on ``command --help``. That left most leaf help
    screens as a bare usage line plus flags. Explicit descriptions still win;
    this only supplies the already-canonical one-line explanation when a leaf
    has none.
    """
    sub = next(
        (
            action
            for action in parser._actions  # noqa: SLF001
            if isinstance(action, argparse._SubParsersAction)
        ),
        None,
    )
    if sub is None:
        return
    help_by_name = {
        action.dest: action.help
        for action in sub._choices_actions  # noqa: SLF001
        if action.help is not argparse.SUPPRESS
    }
    for name, child in sub.choices.items():
        if not (child.description or '').strip():
            help_text = help_by_name.get(name)
            if help_text:
                child.description = help_text
        _inherit_subcommand_descriptions(child)
