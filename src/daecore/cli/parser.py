"""Argparse wiring for the Daecore CLI."""
from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from enum import Enum

from daecore.cli import exit_codes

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
# their mutating leaves refuse via `_disabled_blocked_leaf` below.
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
    'discover': VisibilityClass.OPERATOR,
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
    'reconcile': VisibilityClass.OPERATOR,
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
    'oci': VisibilityClass.OPERATOR,
    'routing': VisibilityClass.OPERATOR,
    'near-dup-shadow': VisibilityClass.OPERATOR,
    'observability': VisibilityClass.OPERATOR,
    'explain': VisibilityClass.OPERATOR,
    'inspect': VisibilityClass.OPERATOR,
    'info': VisibilityClass.OPERATOR,
}

_RUNTIME_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'rollback': VisibilityClass.OPERATOR,
    'versions': VisibilityClass.OPERATOR,
    'warm': VisibilityClass.OPERATOR,
    'hosts': VisibilityClass.OPERATOR,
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
    'budget': VisibilityClass.OPERATOR,
    'graph': VisibilityClass.OPERATOR,
    'compact': VisibilityClass.OPERATOR,
    'sync-native': VisibilityClass.OPERATOR,
    # Agent-protocol + governance-internal surfaces (DEV_ONLY).
    'revert-correction': VisibilityClass.DEV_ONLY,
    'maintain': VisibilityClass.DEV_ONLY,
    'synthesize': VisibilityClass.DEV_ONLY,
    'bootstrap-golden': VisibilityClass.DEV_ONLY,
    'eval': VisibilityClass.DEV_ONLY,
    'eval-context': VisibilityClass.DEV_ONLY,
    'capture-context': VisibilityClass.DEV_ONLY,
    'baseline': VisibilityClass.DEV_ONLY,
    'export-training': VisibilityClass.DEV_ONLY,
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


class _SuggestiveParser(argparse.ArgumentParser):
    """ArgumentParser that turns an invalid `choices=` value -- most visibly a
    mistyped subcommand (`daecore obsorb`) -- into a clean, suggestion-aware
    line instead of argparse's full usage dump. Every other usage error keeps
    the default output. The valid set is read back out of argparse's own error
    text, so this covers the top-level command and any nested one (the prog in
    the help hint already names the level, e.g. `daecore memory`)."""

    def error(self, message):
        parsed = _parse_invalid_choice(message)
        if parsed is not None:
            bad, choices = parsed
            visibility = getattr(self, '_dc_subcommand_visibility', None)
            show_dev = getattr(self, '_dc_show_dev', _show_dev_commands())
            for action in self._actions:
                if isinstance(action, argparse._SubParsersAction):  # noqa: SLF001
                    action_visibility = getattr(action, '_dc_subcommand_visibility', None)
                    if action_visibility is not None:
                        visibility = action_visibility
                        show_dev = getattr(action, '_dc_show_dev', show_dev)
                    break
            if visibility is not None:
                choices = [
                    choice for choice in choices
                    if _is_visible(choice, show_dev, visibility)
                ]
            _render_unknown_choice(self.prog, bad, choices)
            self.exit(exit_codes.USAGE)
        # Every other usage error: one clean line + help pointer instead of
        # argparse's usage dump.
        from daecore.cli import help_screens
        help_screens.render_usage_error(self.prog, message)
        self.exit(exit_codes.USAGE)

    def print_help(self, file=None):
        from daecore.cli import help_screens
        role = getattr(self, '_dc_role', None)
        if role == 'root':
            help_screens.render_root_help(self, stream=file or sys.stdout)
        elif isinstance(role, tuple):
            help_screens.render_group_help(role[1], self, stream=file or sys.stdout)
        else:
            help_screens.restyled_verb_help(self, stream=file or sys.stdout)


def _parse_invalid_choice(message: str):
    """Pull (bad_token, [choices]) out of argparse's invalid-choice message, or
    None for any other error. Tolerates BOTH the quoted (`'a', 'b'`) and the
    unquoted (`a, b`) "choose from" formats CPython has shipped across the
    supported >=3.12 range (gh-130750) -- scraping only the quoted form would
    silently render no suggestion on a newer interpreter."""
    import re
    m = re.search(r"invalid choice: '?([^'\s)]+)'? \(choose from (.+)\)", message)
    if m is None:
        return None
    raw = m.group(2)
    quoted = re.findall(r"'([^']+)'", raw)
    choices = quoted or [c.strip() for c in raw.split(',') if c.strip()]
    return m.group(1), choices


def _render_unknown_choice(prog: str, bad: str, choices: list[str]) -> None:
    """Clean stderr lines for a mistyped command, with a `did you mean` hint."""
    import difflib

    from daecore import term
    s = sys.stderr
    term.step('fail', f'unknown command {bad!r}', stream=s)
    match = difflib.get_close_matches(bad, choices, n=1, cutoff=0.6)
    if match:
        s.write('    ' + term.style('did you mean ', 'dim', stream=s)
                + term.style(repr(match[0]), 'cyan', 'bold', stream=s)
                + term.style('?', 'dim', stream=s) + '\n')
    s.write('    ' + term.style(f'{prog} --help', 'cyan', stream=s)
            + term.style(' lists all commands', 'dim', stream=s) + '\n')
    s.flush()


def _accept_config_after_subcommand(parser: argparse.ArgumentParser) -> None:
    """Accept the global ``--config`` (daecore.toml path) after the subcommand.

    argparse does not inherit a top-level optional into its subparsers, so
    ``daecore <cmd> --config X`` is otherwise rejected while the prefix form
    ``daecore --config X <cmd>`` works. Recursively add ``--config`` to every
    subparser that does not already define it, with a ``SUPPRESS`` default so a
    value parsed from the prefix position is never clobbered — a non-SUPPRESS
    default would resurface as a value when nested subparser namespaces merge
    back up the chain and overwrite one set at a shallower level. The help
    text is real (not suppressed), so the now-position-independent flag stays
    documented on every subcommand it lands on. No subcommand may define its
    own ``--config``: a leaf owning the spelling would shadow this global flag
    in the postfix position, silently routing an intended daecore.toml path
    onto the leaf's dest (``runtime hosts`` did exactly that before its flag
    was renamed to ``--host-config``). The already-defined guard below stays
    as crash-safety, and the no-owner invariant is pinned by
    ``test_runtime_hosts_config_scoping.py``.
    """
    for action in parser._actions:  # noqa: SLF001 — walk the argparse subparser tree
        if isinstance(action, argparse._SubParsersAction):  # noqa: SLF001
            for sub_parser in action.choices.values():
                if '--config' not in sub_parser._option_string_actions:  # noqa: SLF001
                    sub_parser.add_argument(
                        '--config', default=argparse.SUPPRESS, help=_CONFIG_HELP,
                    )
                _accept_config_after_subcommand(sub_parser)


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI parser with every subcommand wired.

    Imports daecore.cli lazily, same as main(): the memory subparsers bind
    cmd_memory_* callables via set_defaults during construction, and
    cli/__init__.py imports this module while still initializing, so a
    module-level import would read a partially-populated package. Safe here
    because build_parser() runs at call time, never at import time.
    """
    from daecore import cli as _cli

    # `cmd_memory_map` and `cmd_memory_clear_flag` are imported directly from
    # their owning module rather than via `_cli.cmd_memory_map` (the pattern
    # every sibling memory verb uses): daecore/cli/__init__.py re-exports
    # each `cmd_memory_*` name through an explicit, hand-maintained import
    # list, and adding a new name there is out of scope for this change.
    # Deferred to call time for the same reason as the `_cli` import above
    # (see the docstring).
    from daecore.cli.memory_commands import cmd_memory_clear_flag, cmd_memory_map
    parser = _SuggestiveParser(prog='daecore')
    # `--version` reads through the same path as `daecore.__version__`
    # (importlib.metadata when installed, _version.py fallback otherwise),
    # so what `daecore --version` prints matches what `pip show daecore`
    # reports — no second source of truth.
    from daecore import __version__ as _pkg_version
    parser.add_argument(
        '--version', action='version', version=f'daecore {_pkg_version}',
    )
    parser.add_argument('--config', help=_CONFIG_HELP)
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
             'sentinel. Without it, commands other than enable/disable/status/'
             'version/report/doctor refuse while disabled.',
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

    # --- Noun-group parents ---------------------------------------------------
    # Members attach to these `<group>_sub` handles throughout build_parser.
    # Each group parent is itself a _SuggestiveParser (parser_class propagates
    # from the top-level subparsers), so a grandchild typo (`daecore store
    # bakup`) still routes through the suggestion-aware error(). rollback +
    # versions land directly on `runtime` (from runtime_commands); the rest of
    # each group is wired where its verb block lives below.
    from daecore.cli.runtime_commands import (
        cmd_runtime_rollback as _cmd_runtime_rollback,
    )
    from daecore.cli.runtime_commands import (
        cmd_runtime_versions as _cmd_runtime_versions,
    )
    store_p = sub.add_parser(
        'store',
        help='Back up, restore, export/import, forget, and prune the memory store',
    )
    store_sub = store_p.add_subparsers(dest='store_cmd', required=True)
    report_p = sub.add_parser(
        'report',
        help='Read-only reports: index health, retrieval provenance, and telemetry',
    )
    report_sub = report_p.add_subparsers(dest='report_cmd', required=True)
    runtime_p = sub.add_parser(
        'runtime',
        help='Manage side-by-side runtime targets, warm models, and align MCP hosts',
    )
    runtime_sub = runtime_p.add_subparsers(dest='runtime_cmd', required=True)
    maintenance_p = sub.add_parser(
        'maintenance',
        help='Inspect or recover an installation maintenance barrier',
    )
    maintenance_sub = maintenance_p.add_subparsers(
        dest='maintenance_cmd',
        required=True,
    )
    maintenance_status_p = maintenance_sub.add_parser(
        'status',
        help='Inspect the durable maintenance barrier',
    )
    maintenance_status_p.add_argument(
        '--json',
        action='store_true',
        help='Emit a machine-readable maintenance status object',
    )
    maintenance_status_p.set_defaults(
        maintenance_func=_cli.cmd_maintenance_status,
    )
    maintenance_recover_p = maintenance_sub.add_parser(
        'recover',
        help='Derive a recovery action from sealed maintenance evidence',
    )
    maintenance_recover_p.add_argument(
        '--apply',
        action='store_true',
        help='Apply the proven action (default only previews it)',
    )
    maintenance_recover_p.add_argument(
        '--json',
        action='store_true',
        help='Emit a machine-readable recovery result',
    )
    maintenance_recover_p.set_defaults(
        maintenance_func=_cli.cmd_maintenance_recover,
    )
    runtime_rollback_p = runtime_sub.add_parser(
        'rollback',
        help='Flip the active runtime back to the previously-installed target',
    )
    runtime_rollback_p.set_defaults(runtime_func=_cmd_runtime_rollback)
    runtime_versions_p = runtime_sub.add_parser(
        'versions',
        help='List installed side-by-side runtime targets and recent update history',
    )
    runtime_versions_p.add_argument(
        '--json', action='store_true',
        help='Emit the runtime target list and update history as a versioned '
             'JSON object',
    )
    runtime_versions_p.set_defaults(runtime_func=_cmd_runtime_versions)
    verify_p = sub.add_parser(
        'verify',
        help=_help_for(
            'verify',
            'Verify transparency-log integrity: events, chain, inclusion, '
            'checkpoint, anchor',
        ),
    )
    verify_sub = verify_p.add_subparsers(dest='verify_cmd', required=True)
    archon_p = sub.add_parser(
        'archon',
        help=_help_for(
            'archon',
            'Browse the Archon decision log; inspect and acknowledge breaches',
        ),
    )
    archon_sub = archon_p.add_subparsers(dest='archon_cmd', required=True)

    # --- Indexing & workspace intake -----------------------------------------
    refresh_p = sub.add_parser('refresh', help='Re-index source files')
    refresh_mode = refresh_p.add_mutually_exclusive_group()
    refresh_mode.add_argument(
        '--reembed-only',
        action='store_true',
        help=(
            're-embed the existing chunks with the configured embedder and '
            'swap only the dense vectors (skips re-parse + re-classify). Fast '
            'path for a PURE embedder swap; falls back to a full rebuild when '
            'no index exists yet. If source CONTENT changed since the last '
            'full build, run a plain `refresh` instead — this flag does not '
            're-read sources. A connected MCP host must reconnect afterward to '
            'load the new embedder'
        ),
    )
    refresh_mode.add_argument(
        '--cold',
        action='store_true',
        help=(
            'force a from-scratch full-index build: do not resume an unserved '
            'candidate or reuse cached classifier facets, corpus vectors, or '
            'memory vectors. Requires --all'
        ),
    )
    refresh_p.add_argument(
        '--all', '--global', '--rebuild-global',
        dest='rebuild_global',
        action='store_true',
        help=(
            'refresh ALL registered workspaces (rebuild the full shared index). '
            'Without this flag, `refresh` re-indexes ONLY the current '
            '(cwd-resolved) workspace; if that workspace has not been absorbed it '
            'refuses and points you at `daecore absorb`'
        ),
    )
    absorb_p = sub.add_parser(
        'absorb',
        help='Register and index another workspace into the global index',
    )
    absorb_p.add_argument(
        'path',
        nargs='?',
        help='Workspace root to absorb (default: the current directory)',
    )
    absorb_p.add_argument(
        '--yes',
        action='store_true',
        help=(
            'Approve the same resolved workspace-registration and index plan '
            'that an interactive yes would apply.'
        ),
    )
    discover_p = sub.add_parser(
        'discover',
        help='Preview what a workspace would admit, without registering or indexing',
    )
    discover_p.add_argument(
        'path',
        nargs='?',
        help='Workspace root to preview (default: the current directory)',
    )
    discover_p.add_argument(
        '--json',
        action='store_true',
        help='Emit a machine-readable admission report',
    )
    use_p = sub.add_parser(
        'use',
        help='Set or show the active workspace for scoped recall',
    )
    use_p.add_argument(
        'workspace',
        nargs='?',
        help='Workspace id or display name to make active (omit to show the current one)',
    )
    stats_p = report_sub.add_parser('stats', help='Index health and strategy advice')
    stats_p.set_defaults(report_func=_cli.cmd_stats)
    prune_p = store_sub.add_parser(
        'prune',
        help='Reclaim superseded backup/staging artifacts (dry-run by default)',
    )
    prune_p.add_argument(
        '--apply', action='store_true',
        help='Execute the plan (default only prints it)',
    )
    prune_p.set_defaults(store_func=_cli.cmd_prune)
    # --- Observability reports -----------------------------------------------
    oci_report_p = report_sub.add_parser(
        'oci',
        help='How coordinate ranking refined recent retrievals (from the query log)',
    )
    oci_report_p.add_argument('--days', type=int, default=7, help='Window in days (default 7)')
    oci_report_p.add_argument('--tool', help='Filter to one recall tool')
    oci_report_p.set_defaults(report_func=_cli.cmd_oci_report)
    routing_report_p = report_sub.add_parser(
        'routing',
        help='How agents route recalls — composer vs facet-specific (from the query log)',
    )
    routing_report_p.add_argument('--days', type=int, default=0, help='Window in days (0 = all)')
    routing_report_p.set_defaults(report_func=_cli.cmd_routing_report)
    observability_p = report_sub.add_parser(
        'observability',
        help='Inspect or reset query-log observability data',
    )
    observability_p.set_defaults(report_func=_cmd_observability)
    observability_sub = observability_p.add_subparsers(
        dest='observability_cmd', required=True,
    )
    # No brace-wall on this 3rd-level group either; the batch finalize below
    # reaches only the top-level and its direct groups.
    observability_sub.metavar = '<command>'
    observability_sub.add_parser(
        'reset',
        help='Clear the query log (telemetry reset)',
    )
    # Binds by direct module reference (the `runtime` precedent) rather than
    # through the daecore.cli namespace, so the report surface grows without a
    # re-export.
    from daecore.cli.near_dup_shadow_commands import (
        cmd_report_near_dup_shadow as _cmd_near_dup_shadow,
    )
    near_dup_shadow_p = report_sub.add_parser(
        'near-dup-shadow',
        help='What the write-time near-duplicate gate suppressed, and how near the misses were',
    )
    near_dup_shadow_p.add_argument(
        '--events',
        type=int,
        default=0,
        metavar='N',
        help=(
            'also list the N most recent captured events. Content-free: '
            'timestamps, outcome, producer, cosine, threshold, and record ids '
            'only — stored memory content is never printed'
        ),
    )
    near_dup_shadow_p.set_defaults(report_func=_cmd_near_dup_shadow)
    warm_p = runtime_sub.add_parser(
        'warm',
        help='Warm the local cache with the embedder + reranker model bundles',
    )
    warm_p.set_defaults(runtime_func=_cli.cmd_warm)
    # --- Data portability & backup -------------------------------------------
    export_p = store_sub.add_parser(
        'export',
        help='Export generated memory as a portable archive',
    )
    export_p.add_argument(
        '--format',
        choices=['portable'],
        default='portable',
        help='Export format (default: portable)',
    )
    export_p.add_argument('archive', help='Output portable archive path')
    export_p.add_argument(
        '--exclude-conversations',
        action='store_true',
        help='Omit conversations.jsonl from the encrypted archive '
             '(conversations are included by default)',
    )
    export_p.add_argument(
        '--non-interactive',
        action='store_true',
        help='Skip TTY check + confirmation prompt; must be paired with '
             '--confirm-decrypt-export for CI use',
    )
    export_p.add_argument(
        '--confirm-decrypt-export',
        action='store_true',
        help='Acknowledge that the archive contains decrypted memory '
             'content; must be paired with --non-interactive',
    )
    export_p.set_defaults(store_func=_cli.cmd_export)
    import_p = store_sub.add_parser(
        'import',
        help='Import portable archives or manage native-memory families',
    )
    import_sub = import_p.add_subparsers(dest='import_cmd', required=True)
    import_archive_p = import_sub.add_parser(
        'archive',
        help='Import a portable generated-memory archive and refresh',
    )
    import_archive_p.add_argument('archive', help='Portable archive path')
    import_archive_p.add_argument(
        '--force',
        action='store_true',
        help='Replace existing generated-memory records',
    )
    import_archive_p.add_argument(
        '--allow-unscanned',
        action='store_true',
        help='Admit archive records the content scanner cannot inspect '
             '(stamped scanner_unavailable). Default: refuse the import '
             'when the scanner is unavailable.',
    )
    import_archive_p.add_argument(
        '--non-interactive',
        action='store_true',
        help='Skip TTY check + confirmation prompt; must be paired with '
             '--confirm-decrypt-import for CI use',
    )
    import_archive_p.add_argument(
        '--confirm-decrypt-import',
        action='store_true',
        help='Acknowledge that the import will overwrite local memory and '
             're-encrypt foreign content under the local master key; must '
             'be paired with --non-interactive',
    )
    import_archive_p.set_defaults(store_func=_cli.cmd_import)
    import_list_p = import_sub.add_parser(
        'list',
        help='List native-memory import families, sources, consent, and health',
    )
    import_list_p.add_argument(
        '--format',
        choices=['markdown', 'json'],
        default='markdown',
        help=_unstable_json_help(),
    )
    import_list_p.set_defaults(store_func=_cli.cmd_store_import_list)
    import_detach_p = import_sub.add_parser(
        'detach',
        help='Revoke native-source consent and delete its imported records',
    )
    import_detach_p.add_argument('family', help='Family id from `store import list`')
    import_detach_p.add_argument(
        '--dry-run',
        action='store_true',
        help='Show the exact consent and record set without changing it',
    )
    import_detach_p.add_argument(
        '--yes',
        action='store_true',
        help='Approve the resolved detach plan without an interactive prompt',
    )
    import_detach_p.add_argument(
        '--format',
        choices=['markdown', 'json'],
        default='markdown',
        help=_unstable_json_help(),
    )
    import_detach_p.set_defaults(store_func=_cli.cmd_store_import_detach)
    backup_p = store_sub.add_parser(
        'backup',
        help='Create a WAL-safe same-host Daecore backup directory',
    )
    backup_p.add_argument(
        '--force',
        action='store_true',
        help='Replace an existing non-empty backup directory',
    )
    backup_p.add_argument('path', help='Output backup directory path')
    backup_p.set_defaults(store_func=_cli.cmd_backup)
    restore_p = store_sub.add_parser(
        'restore',
        help='Restore a full same-host Daecore backup directory',
    )
    restore_p.add_argument('path', help='Backup directory path')
    restore_p.add_argument(
        '--force',
        action='store_true',
        help='Replace existing generated-memory records',
    )
    restore_p.add_argument(
        '--confirm-key-migration',
        action='store_true',
        help='Confirm local key migration for a backup created on another machine',
    )
    restore_p.set_defaults(store_func=_cli.cmd_restore)
    # --- Memory inspection & lifecycle ---------------------------------------
    inspect_p = report_sub.add_parser(
        'inspect',
        help='Inspect operator-visible Daecore state',
    )
    inspect_p.add_argument(
        'inspect_target',
        help=(
            'Inspection target: "record" (record <memory_id>), '
            '"reconcilers" (show live reconciler state from the daemon '
            'snapshot file), or a memory id shortcut'
        ),
    )
    inspect_p.add_argument(
        'memory_id',
        nargs='?',
        help='Memory id when using `daecore report inspect record <memory_id>`',
    )
    inspect_p.add_argument(
        '--format',
        choices=['markdown', 'json'],
        default='markdown',
        help=_unstable_json_help('markdown'),
    )
    inspect_p.add_argument(
        '--home',
        default=None,
        help='Daecore home directory (default: from config / ~/.daecore)',
    )
    inspect_p.add_argument(
        '--limit', dest='salience_limit', type=int, default=None,
        help='inspect salience: cap recent fire/nudge/skip decisions shown',
    )
    inspect_p.add_argument(
        '--aging', action='store_true',
        help='inspect salience: aging rules (empty in v1)',
    )
    inspect_p.add_argument(
        '--proposed', action='store_true',
        help='inspect salience: proposed rules (empty in v1)',
    )
    inspect_p.add_argument(
        '--relay-skips', action='store_true',
        help='inspect salience: host relay skips (empty in v1)',
    )
    inspect_p.set_defaults(report_func=_cli.cmd_inspect)
    forget_p = store_sub.add_parser(
        'forget',
        help='Schedule or manage generated-memory forget operations',
    )
    forget_group = forget_p.add_mutually_exclusive_group(required=True)
    forget_group.add_argument(
        '--workspace',
        help='Forget records attributed to this workspace (id or display name)',
    )
    forget_group.add_argument('--before', help='Forget records before this ISO-8601 date')
    forget_group.add_argument(
        '--all',
        action='store_true',
        help='Schedule a full generated-memory reset',
    )
    forget_group.add_argument(
        '--status',
        nargs='?',
        const='',
        help='List pending forget operations, optionally restricted to one forget id',
    )
    forget_group.add_argument('--cancel', help='Cancel a pending forget id')
    forget_group.add_argument(
        '--execute-due',
        action='store_true',
        help=argparse.SUPPRESS,
    )
    forget_p.set_defaults(store_func=_cli.cmd_forget)
    recover_p = store_sub.add_parser(
        'recover',
        help='Recover generated memory from a pre-forget snapshot',
    )
    recover_p.add_argument(
        '--from',
        dest='snapshot',
        required=True,
        help='Path to a pre-forget recovery snapshot directory',
    )
    recover_p.set_defaults(store_func=_cli.cmd_recover)
    # --- Install lifecycle & host wiring -------------------------------------
    sub.add_parser(
        'setup',
        help='Wire Daecore into agent hosts (Claude Code, Codex, Cursor, Copilot, AGENTS.md)',
        add_help=False,
    )
    sub.add_parser(
        'install',
        help=('Idempotent workspace bootstrap '
              '(config + warm + setup + refresh + doctor)'),
        add_help=False,
    )
    uninstall_p = sub.add_parser(
        'uninstall',
        help='Remove daecore-owned setup artifacts, preserving the memory store',
    )
    uninstall_p.add_argument(
        '--scope',
        choices=('user', 'project', 'all'),
        default='all',
        help='Which install scope(s) to remove from (default: all).',
    )
    uninstall_p.add_argument(
        '--purge',
        action='store_true',
        help='Destructive full wipe: remove the store, index, and the rest of '
             '`~/.daecore/` (queries log, ledger). Interactive use requires '
             'typing PURGE; unattended use requires --yes --confirm-purge PURGE. '
             'daecore.toml is never touched.',
    )
    uninstall_p.add_argument(
        '--dry-run',
        action='store_true',
        help='Report what would be removed without touching disk.',
    )
    uninstall_p.add_argument(
        '--yes',
        action='store_true',
        help=(
            'Approve the resolved uninstall plan non-interactively. Purge also '
            'requires --confirm-purge PURGE.'
        ),
    )
    uninstall_p.add_argument(
        '--confirm-purge',
        metavar='PURGE',
        help=(
            'Typed purge intent for unattended use; valid only together with '
            '--yes and the exact value PURGE.'
        ),
    )
    uninstall_p.add_argument(
        '--project-root',
        help='Project root (defaults to CWD).',
    )
    disable_p = sub.add_parser(
        'disable',
        help='Disable daecore hooks and the MCP server (reversible with daecore enable)',
    )
    disable_p.add_argument(
        '--scope',
        choices=('user', 'project', 'all'),
        default='user',
        help='Which scope to disable (default: user — silences across every project).',
    )
    disable_p.add_argument(
        '--project-root',
        help='Project root for project-scope sentinel (defaults to CWD).',
    )
    disable_p.add_argument(
        '--reason',
        help='Optional reason recorded in the sentinel file (for status output).',
    )
    disable_p.add_argument(
        '--dry-run',
        action='store_true',
        help='Report what would happen without touching disk.',
    )

    # --- Versioning, update & maintenance ------------------------------------
    version_p = sub.add_parser(
        'version',
        help='Print the installed version and recent update history',
    )
    version_p.add_argument(
        '--limit',
        type=int,
        default=5,
        help='Maximum update entries to show (default: 5).',
    )

    update_p = sub.add_parser(
        'update',
        help=('Converge the managed Daecore runtime; no-op when current '
              '(--auto on|off toggles auto-update)'),
    )
    update_p.add_argument(
        '--source',
        help='Install from a local source tree instead of the published package',
    )
    update_p.add_argument(
        '--check', action='store_true',
        help='Report what an update would do without changing anything',
    )
    update_p.add_argument(
        '--json', action='store_true',
        help='With --check, emit the update assessment as a versioned JSON '
             'object and exit (implies --check; never installs). Exit 0 when '
             'up to date, 3 when an update or reconcile is pending.',
    )
    update_p.add_argument(
        '--no-reconcile', action='store_true', dest='no_reconcile',
        help='Skip the post-install `daecore reconcile` step (schema/embedder/'
             'classifier fingerprint diff -> refresh/reclassify). Defers every '
             'reconciliation to a later manual `daecore reconcile`; the code '
             'install + host template refresh still run',
    )
    update_p.add_argument(
        '--full', action='store_true', dest='full',
        help='Force-reinstall every dependency (the old slow path). The default '
             'is an incremental install that reinstalls only daecore and lets '
             'pip/uv skip unchanged dependencies',
    )
    update_p.add_argument(
        '--no-restart', action='store_true', dest='no_restart',
        help='Do not restart the daemon after a successful update. Default is to '
             'restart so the new code is live immediately (connected hosts '
             'reattach through their relay on the next tool call); pass this in '
             'CI/headless runs where no daemon should be spawned.',
    )
    update_p.add_argument(
        '--skip-warm', action='store_true', dest='skip_warm',
        help='Skip warming the new runtime\'s models before reconcile. Default '
             'warms them so the first reconcile does not ambush a cold '
             'classifier; models otherwise warm on first use.',
    )
    update_p.add_argument(
        '--verbose', action='store_true',
        help='Settle each install phase to its own line with sub-step detail. '
             'The default flows the phases through one live line and closes '
             'with the receipt.',
    )
    update_p.add_argument(
        '--auto',
        choices=['on', 'off'],
        help='Turn background auto-update on or off, then exit.',
    )
    update_p.add_argument(
        '--project-root',
        help='Project root holding daecore.toml (defaults to CWD; used by --auto).',
    )

    reconcile_p = sub.add_parser(
        'reconcile',
        help='Run the reconciliations a version change requires',
    )
    reconcile_p.add_argument(
        '--check', action='store_true',
        help='Print the reconcile plan without running anything',
    )
    reconcile_p.add_argument(
        '--json', action='store_true',
        help='Emit the reconcile plan as a versioned JSON object and exit '
             '(implies --check; never runs a reconcile). Exit 0 when nothing '
             'is planned, 3 when drift is planned.',
    )

    sub.add_parser(
        'restart',
        help='Restart the daemon in place',
    )

    enable_p = sub.add_parser(
        'enable',
        help='Re-enable daecore hooks and the MCP server',
    )
    enable_p.add_argument(
        '--scope',
        choices=('user', 'project', 'all'),
        default='user',
        help='Which scope to enable (default: user).',
    )
    enable_p.add_argument(
        '--project-root',
        help='Project root for project-scope sentinel (defaults to CWD).',
    )
    enable_p.add_argument(
        '--dry-run',
        action='store_true',
        help='Report what would happen without touching disk.',
    )

    status_p = sub.add_parser(
        'status',
        help='Report enabled/disabled state per scope and memory-store presence',
    )
    status_p.add_argument(
        '--project-root',
        help='Project root for project-scope reporting (defaults to CWD).',
    )
    status_p.add_argument(
        '--json',
        action='store_true',
        help='Emit a machine-readable status report.',
    )
    status_p.add_argument(
        '--live',
        action='store_true',
        help=(
            'htop-style refresh-every-1s view of the daemon\'s operational '
            'surface (runtime fingerprint, uptime, in-flight, drain state, '
            'MCP clients, event summaries, last index duration). '
            'Reads /health when the daemon is alive; falls back to on-disk '
            'snapshots when it is down.'
        ),
    )
    status_p.add_argument(
        '--refresh',
        type=float,
        default=1.0,
        help='Refresh interval in seconds for --live (default: 1.0).',
    )

    # --- Diagnostics ----------------------------------------------------------
    doctor_p = sub.add_parser(
        'doctor',
        help='Run health checks on the daecore install, workspace, and memory store',
    )
    doctor_p.add_argument(
        '--json',
        action='store_true',
        help='Emit a machine-readable doctor report',
    )
    doctor_p.add_argument(
        '--all',
        action='store_true',
        help='Show every check, not just problems (the default lists only '
             'findings that need attention).',
    )
    doctor_p.add_argument(
        '--verbose',
        action='store_true',
        help='Expand summarized findings to their full lists (long source '
             'enumerations are collapsed to counts by default).',
    )
    doctor_p.add_argument(
        '--fix',
        action='store_true',
        help=(
            'Repair findings that Daecore can fix safely. Automatic repairs '
            'run without confirmation; prompted repairs require interactive '
            'approval or --yes; '
            'interactive repairs write a .new sidecar and leave customized '
            'files untouched.'
        ),
    )
    doctor_p.add_argument(
        '--yes',
        action='store_true',
        help=(
            'Approve PROMPT-tier repairs in the already-resolved fix plan. '
            'Automatic repairs need no approval; manual repairs remain manual.'
        ),
    )
    doctor_p.add_argument(
        '--dry-run',
        action='store_true',
        help='Report what --fix would do without touching disk.',
    )

    info_p = report_sub.add_parser(
        'info',
        help='Show version, resolved models, index state, and active retrieval '
             'feature flags (oci rank, rerank, paraphrase route)',
    )
    info_p.add_argument(
        '--json',
        action='store_true',
        help='Emit a machine-readable inventory',
    )
    info_p.set_defaults(report_func=_cli.cmd_info)
    doctor_p.add_argument(
        '--project-root',
        help='Project root for setup-layer remediations (defaults to CWD).',
    )
    doctor_p.add_argument(
        '--three-state',
        action='store_true',
        help=(
            'Force the Archon three-state surface (BREACH SIGNAL / '
            'INTERNAL Archon handling / ESCALATION upstream-patch / '
            'ESCALATION operator-hardware) even when Archon is not '
            'detected via meta.enc. Auto-enabled when meta.enc exists.'
        ),
    )

    # --- verify: transparency-log integrity ----------------------------------
    verify_events_p = verify_sub.add_parser(
        'events',
        help='Lint Daecore event logs against semantic conventions',
    )
    verify_events_p.add_argument(
        '--home',
        help='Daecore home directory (default: DAECORE_HOME or ~/.daecore)',
    )
    verify_events_p.add_argument(
        '--format',
        choices=['markdown', 'json'],
        default='markdown',
        help=_unstable_json_help('markdown'),
    )
    verify_events_p.set_defaults(verify_func=_cli.cmd_verify_events)

    verify_chain_p = verify_sub.add_parser(
        'chain',
        help='Walk the Archon SHA chain; report breaks',
    )
    verify_chain_p.add_argument('--home', help='Daecore home directory (default: DAECORE_HOME or ~/.daecore)')
    verify_chain_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help('markdown'),
    )
    verify_chain_p.set_defaults(verify_func=_cli.cmd_verify_chain)

    verify_inclusion_p = verify_sub.add_parser(
        'inclusion',
        help='Build + verify a Merkle inclusion proof for one decision_id',
    )
    verify_inclusion_p.add_argument('--decision-id', required=True, help='Decision id (AD-<uuid>)')
    verify_inclusion_p.add_argument('--home', help='Daecore home directory')
    verify_inclusion_p.add_argument(
        '--segment',
        help='Segment id whose anchored Merkle root the proof must match (default: archon_global.seg-001)',
    )
    verify_inclusion_p.add_argument(
        '--against',
        help='Path to an exported offline anchor JSON to cross-verify the proof root against',
    )
    verify_inclusion_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help('markdown'),
    )
    verify_inclusion_p.set_defaults(verify_func=_cli.cmd_verify_inclusion)

    verify_checkpoint_p = verify_sub.add_parser(
        'checkpoint',
        help='Verify persisted checkpoint signatures (and optionally an offline anchor)',
    )
    verify_checkpoint_p.add_argument('--home', help='Daecore home directory')
    verify_checkpoint_p.add_argument(
        '--against', help='Path to an exported offline anchor JSON to verify against',
    )
    verify_checkpoint_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help('markdown'),
    )
    verify_checkpoint_p.set_defaults(verify_func=_cli.cmd_verify_checkpoint)

    verify_anchor_p = verify_sub.add_parser(
        'anchor',
        help='Export the latest checkpoint to an offline anchor file',
    )
    verify_anchor_p.add_argument(
        '--to', choices=['file', 'usb', 'gpg'], default='file',
        help='Export medium (default: file)',
    )
    verify_anchor_p.add_argument('--output', required=True, help='Destination path for the anchor bundle')
    verify_anchor_p.add_argument('--home', help='Daecore home directory')
    verify_anchor_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help('markdown'),
    )
    verify_anchor_p.set_defaults(verify_func=_cli.cmd_anchor_export)

    # --- archon: decision log, breach handling -------------------------------
    archon_log_p = archon_sub.add_parser('log', help='Browse the cross-project Archon decision log')
    archon_log_p.add_argument('--home', help='Daecore home directory')
    archon_log_p.add_argument('--kind', help='Filter by decision kind')
    archon_log_p.add_argument('--since', help='Filter to entries with timestamp >= since (ISO-8601)')
    archon_log_p.add_argument('--limit', type=int, help='Cap rows returned')
    archon_log_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help('markdown'),
    )
    archon_log_p.set_defaults(archon_func=_cli.cmd_archon_log)

    archon_breach_p = archon_sub.add_parser('breach', help='Show current breach state')
    archon_breach_p.add_argument('--home', help='Daecore home directory')
    archon_breach_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help('markdown'),
    )
    archon_breach_p.set_defaults(archon_func=_cli.cmd_breach_status)

    archon_ack_p = archon_sub.add_parser(
        'acknowledge',
        help='Acknowledge an active breach (TTY + sentence + flag pair gated)',
    )
    archon_ack_p.add_argument('--home', help='Daecore home directory')
    archon_ack_p.add_argument('--reason', required=True, help='Operator-supplied reason (non-empty)')
    archon_ack_p.add_argument(
        '--acknowledge-breach', dest='acknowledge_breach', action='store_true',
        help='Mandatory flag confirming intent to acknowledge breach',
    )
    archon_ack_p.add_argument(
        '--non-interactive', dest='non_interactive', action='store_true',
        help='Skip TTY check; --confirm-sentence MUST match the locked sentence',
    )
    archon_ack_p.add_argument(
        '--confirm-sentence', dest='confirm_sentence',
        help='Confirmation sentence (required when --non-interactive is set)',
    )
    archon_ack_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help('markdown'),
    )
    archon_ack_p.set_defaults(archon_func=_cli.cmd_breach_acknowledge)

    # --- Daemon & console -----------------------------------------------------
    serve_p = sub.add_parser(
        'serve',
        help=_help_for(
            'serve',
            (
                'Run the Daecore MCP server as a long-lived HTTP daemon on localhost. '
                'Multiple MCP-aware clients (Claude Code, Codex, Cursor, …) can then share '
                'one warm model load and one index instead of paying per-spawn cold-start.'
            ),
        ),
    )
    serve_p.add_argument(
        '--host', default='127.0.0.1',
        help=(
            'Bind host (default: 127.0.0.1). Daecore daemon is localhost-only by '
            'design; binding to a non-loopback interface would expose the memory '
            'store to the network. Use --allow-remote to override (unsafe).'
        ),
    )
    serve_p.add_argument(
        '--port', type=int, default=7424,
        help='Bind port (default: 7424; 1024 + 0x1A30 = "daecore" mnemonic).',
    )
    serve_p.add_argument(
        '--idle-timeout-sec', type=int, default=28800,
        help=(
            'Self-exit after this many seconds with no client requests. '
            'Set to 0 to disable. Default: 28800s = 8h. The auto-spawn '
            'launcher re-starts the daemon on the next client call, so '
            'idle shutdown is invisible to clients. '
            'Override precedence (highest to lowest): '
            'DAECORE_IDLE_TIMEOUT_SEC env > [daemon].idle_timeout_sec '
            'in daecore.toml > this flag.'
        ),
    )
    serve_p.add_argument(
        '--pidfile',
        help=(
            'Override pidfile location (default: $DAECORE_HOME/daemon.pid '
            'or ~/.daecore/daemon.pid). The pidfile records {pid, host, port, '
            'started_at, python_executable, config} so launchers can probe + '
            'verify before spawning.'
        ),
    )
    serve_p.add_argument(
        '--allow-remote', action='store_true',
        help=(
            'Allow --host outside localhost; unsafe — daemon has no auth/CSRF '
            'and exposes the full memory store + write surface. Use only on '
            'trusted dev networks for cross-machine experimentation.'
        ),
    )

    console_p = sub.add_parser('console', help='Open Daecore Console (localhost UI) in the browser')
    console_p.add_argument('--host', default='127.0.0.1', help='Bind host (default: 127.0.0.1)')
    console_p.add_argument(
        '--allow-remote',
        action='store_true',
        help='Allow --host outside localhost; unsafe on untrusted networks because Console has no auth/CSRF',
    )
    console_p.add_argument('--port', type=int, default=7423, help='Bind port (default: 7423)')
    console_p.add_argument(
        '--demo',
        action='store_true',
        help=(
            'Seed a screenshot-grade queries.jsonl with 30 entries '
            'spread over 7d (deterministic; index required). '
            'For animation GIFs run live recalls instead.'
        ),
    )
    console_p.add_argument('--no-open', action='store_true', help="Don't auto-open the browser")
    console_p.add_argument(
        '--dev',
        action='store_true',
        help=(
            'Spawn the Vite frontend dev server (HMR) alongside the '
            'backend; both processes share lifetime — Ctrl+C kills the '
            'whole tree. Requires pnpm + a checkout of ui/console/. '
            'Browser opens to http://127.0.0.1:5173/ (proxies /api to backend).'
        ),
    )

    search_p = sub.add_parser('search', help='Ad-hoc retrieval query')
    search_p.add_argument('query')
    search_p.add_argument('--source', help='Restrict to one source by name')
    search_p.add_argument('--pipeline', choices=['dense', 'hybrid'], default='hybrid')
    search_p.add_argument('--top-k', type=int, default=5)
    search_p.add_argument('--threshold', type=float, default=0.30)

    hosts_p = runtime_sub.add_parser('hosts', help='Detect or repair Daecore MCP host config drift')
    hosts_p.add_argument(
        '--host-config', action='append', default=[], dest='host_configs',
        help=(
            'MCP host config file to check or align (.mcp.json, Codex '
            'config.toml, ...); repeatable. The global --config '
            '(daecore.toml) is a separate flag and keeps its usual meaning '
            'here.'
        ),
    )
    hosts_p.add_argument('--apply', action='store_true', help='Rewrite supported drifted host configs')
    hosts_p.add_argument(
        '--format', choices=['text', 'json'], default='text',
        help=_unstable_json_help(),
    )
    hosts_p.set_defaults(runtime_func=_cli.cmd_hosts)

    relocate_p = store_sub.add_parser('relocate', help='Move DAECORE_HOME to a local-only path')
    relocate_p.add_argument('--to', required=True, help='New DAECORE_HOME path')
    relocate_p.add_argument('--from-path', help='Override current Daecore home path')
    relocate_p.add_argument('--dry-run', action='store_true')
    relocate_p.add_argument(
        '--update-profile',
        action='store_true',
        help=(
            'Persist DAECORE_HOME into the operator shell profile '
            '(Windows: setx; POSIX: ~/.bashrc + ~/.zshrc). Default OFF — '
            'use the marker file instructions instead.'
        ),
    )
    relocate_p.add_argument(
        '--format', choices=['text', 'json'], default='text',
        help=_unstable_json_help(),
    )
    relocate_p.set_defaults(store_func=_cli.cmd_relocate_home)

    # --- Memory & retrieval verbs ---------------------------------------------
    explain_p = report_sub.add_parser(
        'explain',
        help='Show retrieval provenance and evidence contract for a query',
    )
    explain_p.add_argument('query')
    explain_p.add_argument('--source', help='Restrict to one source by name')
    explain_p.add_argument('--pipeline', choices=['dense', 'hybrid'], default='hybrid')
    explain_p.add_argument('--top-k', type=int, default=5)
    explain_p.add_argument('--threshold', type=float, default=0.30)
    explain_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help(),
    )
    explain_p.set_defaults(report_func=_cli.cmd_explain)

    remember_p = sub.add_parser(
        'remember',
        help='Write or reinforce generated short/long memory',
    )
    remember_p.add_argument('content')
    remember_p.add_argument('--tier', choices=['short', 'long'], default='short')
    remember_p.add_argument('--source', default='agent')
    remember_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help(),
    )

    brief_p = sub.add_parser(
        'brief',
        help='Build a read-only agent memory brief',
    )
    brief_p.add_argument('query')
    brief_p.add_argument('--limit', type=int, default=8)
    brief_p.add_argument(
        '--include-dormant',
        action='store_true',
        help='include dormant current memories',
    )
    brief_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help(),
    )

    memory_p = sub.add_parser(
        'memory',
        help='Manage generated adaptive memory records',
    )
    memory_sub = memory_p.add_subparsers(dest='memory_cmd', required=True)

    memory_search_p = memory_sub.add_parser('search', help='Search generated memory')
    memory_search_p.add_argument('query')
    memory_search_p.add_argument('--tier', choices=['short', 'long'])
    memory_search_p.add_argument('--limit', type=int, default=10)
    memory_search_p.add_argument(
        '--include-dormant',
        action='store_true',
        help='include dormant current memories',
    )
    memory_search_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help(),
    )
    memory_search_p.set_defaults(memory_func=_cli.cmd_memory_search)

    memory_activate_p = memory_sub.add_parser('activate', help='Reinforce or weaken memory')
    memory_activate_p.add_argument('id')
    memory_activate_p.add_argument(
        '--event',
        choices=['recalled', 'brief', 'used', 'validated', 'contradicted'],
        default='used',
    )
    memory_activate_p.add_argument('--reason')
    memory_activate_p.add_argument('--coactivate', action='append', default=[])
    memory_activate_p.set_defaults(memory_func=_cli.cmd_memory_activate)

    memory_decay_p = memory_sub.add_parser('decay', help='Preview or apply adaptive forgetting')
    memory_decay_p.add_argument('--apply', action='store_true')
    memory_decay_p.set_defaults(memory_func=_cli.cmd_memory_decay)

    memory_synth_p = memory_sub.add_parser('synthesize', help='Create coactivation synthesis candidates')
    memory_synth_p.add_argument('--threshold', type=int, default=2)
    memory_synth_p.add_argument('--apply', action='store_true')
    memory_synth_p.set_defaults(memory_func=_cli.cmd_memory_synthesize)

    memory_budget_p = memory_sub.add_parser('budget', help='Report memory size and working cap pressure')
    memory_budget_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help(),
    )
    memory_budget_p.set_defaults(memory_func=_cli.cmd_memory_budget)

    memory_graph_p = memory_sub.add_parser('graph', help='Report durable coactivation edges and clusters')
    memory_graph_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help(),
    )
    memory_graph_p.set_defaults(memory_func=_cli.cmd_memory_graph)

    memory_map_p = memory_sub.add_parser(
        'map',
        help=(
            'Show current memory health and composition, or list filtered '
            'records'
        ),
    )
    memory_map_p.add_argument(
        '--type',
        help='Filter by routing-facet membership',
    )
    memory_map_p.add_argument(
        '--tier', choices=['short', 'long'], help='Filter by tier',
    )
    memory_map_p.add_argument(
        '--attention',
        choices=['candidate', 'established', 'dormant'],
        help='Filter by current attention state',
    )
    memory_map_p.add_argument(
        '--workspace',
        help="Filter by origin workspace (id or display name; "
             "'(unattributed)' selects records with no origin workspace)",
    )
    memory_map_p.add_argument(
        '--flagged', action='store_true',
        help='List only records flagged by the content-safety scanner',
    )
    memory_map_p.add_argument(
        '--limit', type=int, default=50,
        help='Max records in a filtered listing, newest first (default: 50)',
    )
    memory_map_p.add_argument(
        '--all', action='store_true',
        help='List every matching record, ignoring --limit',
    )
    memory_map_p.add_argument(
        '--json', action='store_true',
        help=_unstable_json_help(),
    )
    memory_map_p.set_defaults(memory_func=cmd_memory_map)

    memory_clear_flag_p = memory_sub.add_parser(
        'clear-flag',
        help='Clear a false-positive content-safety scanner flag on one record',
    )
    memory_clear_flag_p.add_argument('memory_id', help='Record id to un-flag')
    memory_clear_flag_p.add_argument(
        '--json', action='store_true',
        help=_unstable_json_help(),
    )
    memory_clear_flag_p.set_defaults(memory_func=cmd_memory_clear_flag)

    memory_compact_p = memory_sub.add_parser('compact', help='Dry-run or apply generated-memory compaction')
    memory_compact_p.add_argument('--apply', action='store_true')
    memory_compact_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help(),
    )
    memory_compact_p.set_defaults(memory_func=_cli.cmd_memory_compact)

    memory_sync_native_p = memory_sub.add_parser(
        'sync-native',
        help='Synchronize consented Claude/Codex native-memory files',
    )
    memory_sync_native_p.add_argument(
        '--confirm-detected',
        action='store_true',
        help='Consent and import newly detected native-memory sources',
    )
    memory_sync_native_p.add_argument(
        '--format',
        choices=['markdown', 'json'],
        default='markdown',
        help=_unstable_json_help(),
    )
    memory_sync_native_p.set_defaults(memory_func=_cli.cmd_memory_sync_native)

    memory_bootstrap_p = memory_sub.add_parser(
        'bootstrap-golden',
        help='Derive a starter generated-memory golden set from current memories',
    )
    memory_bootstrap_p.add_argument('--output', help='Output JSONL path (default: ./eval/memory_golden.jsonl)')
    memory_bootstrap_p.add_argument('--target-per-type', type=int, default=12)
    memory_bootstrap_p.add_argument('--force', action='store_true', help='Overwrite an existing output file')
    memory_bootstrap_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help(),
    )
    memory_bootstrap_p.set_defaults(memory_func=_cli.cmd_memory_bootstrap_golden)

    memory_eval_p = memory_sub.add_parser('eval', help='Evaluate generated-memory retrieval')
    memory_eval_p.add_argument('--golden', required=True, help='Path to memory golden JSONL')
    memory_eval_p.add_argument('--min-recall-at-k', type=float, default=1.0)
    memory_eval_p.add_argument('--max-forbidden-hit-rate', type=float, default=0.0)
    memory_eval_p.add_argument('--max-stale-hit-rate', type=float, default=0.0)
    memory_eval_p.add_argument('--max-overload-hit-rate', type=float)
    memory_eval_p.add_argument('--max-candidate-hit-rate', type=float)
    memory_eval_p.set_defaults(memory_func=_cli.cmd_memory_eval)

    memory_eval_context_p = memory_sub.add_parser(
        'eval-context',
        help='Evaluate saved brief JSON bundles against context-composition cases',
    )
    memory_eval_context_p.add_argument('--golden', required=True, help='Path to memory/context golden JSONL')
    memory_eval_context_p.add_argument('--bundle', required=True, help='Path to brief JSON output')
    memory_eval_context_p.add_argument('--case-id', help='Case id for a single bundle JSON file')
    memory_eval_context_p.set_defaults(memory_func=_cli.cmd_memory_eval_context)

    memory_capture_context_p = memory_sub.add_parser(
        'capture-context',
        help='Capture live brief JSON bundles for context-composition eval',
    )
    memory_capture_context_p.add_argument('--golden', required=True, help='Path to memory/context golden JSONL')
    memory_capture_context_p.add_argument('--output', help='Write captured bundle payload to this path')
    memory_capture_context_p.add_argument('--max-per-source', type=int, default=4)
    memory_capture_context_p.add_argument('--max-memory', type=int, default=6)
    memory_capture_context_p.add_argument('--threshold', type=float, default=0.20)
    memory_capture_context_p.add_argument('--include-candidates', action='store_true')
    memory_capture_context_p.set_defaults(memory_func=_cli.cmd_memory_capture_context)

    memory_baseline_p = memory_sub.add_parser(
        'baseline',
        help='Write a pre-training generated-memory eval baseline report',
    )
    memory_baseline_p.add_argument('--golden', required=True, help='Path to memory golden JSONL')
    memory_baseline_p.add_argument('--output', help='Write baseline JSON to this path instead of stdout')
    memory_baseline_p.add_argument('--strict', action='store_true', help='Exit non-zero when eval gates fail')
    memory_baseline_p.add_argument('--min-training-examples', type=int, default=20)
    memory_baseline_p.add_argument('--min-recall-at-k', type=float, default=1.0)
    memory_baseline_p.add_argument('--max-forbidden-hit-rate', type=float, default=0.0)
    memory_baseline_p.add_argument('--max-stale-hit-rate', type=float, default=0.0)
    memory_baseline_p.add_argument('--max-overload-hit-rate', type=float)
    memory_baseline_p.add_argument('--max-candidate-hit-rate', type=float)
    memory_baseline_p.set_defaults(memory_func=_cli.cmd_memory_baseline)

    memory_train_p = memory_sub.add_parser(
        'export-training',
        help='Export memory lifecycle labels for future retriever/reranker tuning',
    )
    memory_train_p.add_argument('--output', help='Write output to this path instead of stdout')
    memory_train_p.add_argument('--dataset', action='store_true', help='Write a JSON dataset with manifest and splits')
    memory_train_p.add_argument('--split-seed', type=int, default=0)
    memory_train_p.add_argument('--validation-fraction', type=float, default=0.20)
    memory_train_p.add_argument('--holdout-fraction', type=float, default=0.20)
    memory_train_p.set_defaults(memory_func=_cli.cmd_memory_export_training)

    memory_reclassify_p = memory_sub.add_parser(
        'reclassify',
        help='Re-stamp all generated memory and the current corpus workspace; '
             '--all widens the corpus side',
    )
    memory_reclassify_p.add_argument(
        '--dry-run', action='store_true',
        help='Report the records that would be re-stamped without mutating the store',
    )
    memory_reclassify_p.add_argument(
        '--all', '--global',
        dest='all_workspaces',
        action='store_true',
        help='also re-stamp corpus chunks from every workspace (including '
             'unattributed); generated memory is always installation-global',
    )
    memory_reclassify_p.set_defaults(memory_func=_cli.cmd_reclassify)

    memory_revert_p = memory_sub.add_parser(
        'revert-correction',
        help='Undo a supersession (restore the corrected memory)',
    )
    memory_revert_p.add_argument('correction_id', help='The correction id to revert')
    memory_revert_p.add_argument('--reason', help='Optional reason recorded on the authorship chain')
    memory_revert_p.set_defaults(memory_func=_cli.cmd_correction_revert)

    memory_maintain_p = memory_sub.add_parser(
        'maintain',
        help='Agent-facing memory maintenance report; safe writes require --apply-safe',
    )
    memory_maintain_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help(),
    )
    memory_maintain_p.add_argument(
        '--apply-safe',
        action='store_true',
        help='Write generated maintenance artifacts only; never edits source docs',
    )
    memory_maintain_p.add_argument(
        '--candidate-limit',
        type=int,
        default=20,
        help='Max golden-set candidates to append when --apply-safe is used',
    )
    memory_maintain_p.add_argument(
        '--query-limit',
        type=int,
        default=500,
        help='Recent query-log entries to inspect for usage-driven maintenance',
    )
    memory_maintain_p.add_argument(
        '--candidate-stale-days',
        type=int,
        default=30,
        help='Expire candidate rows older than this when confidence is low',
    )
    memory_maintain_p.add_argument(
        '--candidate-min-keep-confidence',
        type=float,
        default=0.5,
        help='Keep repeated candidates at or above this confidence',
    )
    memory_maintain_p.add_argument(
        '--candidate-hygiene-limit',
        type=int,
        default=5000,
        help='Max eval-candidate rows to inspect for hygiene',
    )
    memory_maintain_p.add_argument(
        '--fail-on-error',
        action='store_true',
        help='Exit 2 when report contains error-severity issues',
    )
    memory_maintain_p.set_defaults(memory_func=_cli.cmd_maintain)

    _finalize_help_surface(memory_sub, show_dev, _MEMORY_COMMAND_VISIBILITY)

    _finalize_help_surface(store_sub, show_dev, _STORE_COMMAND_VISIBILITY)
    _finalize_help_surface(report_sub, show_dev, _REPORT_COMMAND_VISIBILITY)
    _finalize_help_surface(runtime_sub, show_dev, _RUNTIME_COMMAND_VISIBILITY)
    _finalize_help_surface(
        maintenance_sub,
        show_dev,
        _MAINTENANCE_COMMAND_VISIBILITY,
    )
    _finalize_help_surface(verify_sub, show_dev, _VERIFY_COMMAND_VISIBILITY)
    _finalize_help_surface(archon_sub, show_dev, _ARCHON_COMMAND_VISIBILITY)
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
    _accept_config_after_subcommand(parser)
    return parser


# Noun-group dispatch: each group member stamps `set_defaults(<group>_func=…)`
# during parser construction, so the group handler routes by attribute lookup
# (same indirection as `cmd_memory` / `cmd_runtime`).
def _cmd_store(args) -> int:
    return args.store_func(args)


def _cmd_report(args) -> int:
    return args.report_func(args)


def _cmd_maintenance(args) -> int:
    return args.maintenance_func(args)


def _cmd_verify(args) -> int:
    return args.verify_func(args)


def _cmd_archon(args) -> int:
    return args.archon_func(args)


def _cmd_observability(args) -> int:
    from daecore import cli as _cli
    if args.observability_cmd == 'reset':
        return _cli.cmd_observability_reset(args)
    raise SystemExit(f'unknown observability subcommand: {args.observability_cmd}')


def _build_command_handlers() -> dict[str, Callable[[argparse.Namespace], int]]:
    """Map every top-level CLI command name to its handler callable.

    Built on call, not as a module-level dict literal: the values resolve
    daecore.cli attributes, and cli/__init__.py imports this module while it
    is still initializing, so resolving them at import time would read a
    partially-populated package.
    """
    from daecore import cli as _cli

    # `runtime` binds by direct module reference (not re-exported via
    # daecore.cli).
    from daecore.cli.runtime_commands import cmd_runtime as _cmd_runtime
    return {
        # Indexing & workspace intake
        'refresh': _cli.cmd_refresh,
        'absorb': _cli.cmd_absorb,
        'discover': _cli.cmd_discover,
        'use': _cli.cmd_use,
        # Retrieval & memory core
        'search': _cli.cmd_search,
        'brief': _cli.cmd_brief,
        'remember': _cli.cmd_remember,
        # Install lifecycle & kill-switch
        'setup': _cli.cmd_setup,
        'install': _cli.cmd_install,
        'uninstall': _cli.cmd_uninstall,
        'enable': _cli.cmd_enable,
        'disable': _cli.cmd_disable,
        'console': _cli.cmd_ui,
        # Versioning, update & daemon
        'version': _cli.cmd_version,
        'update': _cli.cmd_update,
        'reconcile': _cli.cmd_reconcile,
        'restart': _cli.cmd_restart,
        # Diagnostics
        'status': _cli.cmd_status,
        'doctor': _cli.cmd_doctor,
        # Noun groups
        'memory': _cli.cmd_memory,
        'store': _cmd_store,
        'report': _cmd_report,
        'runtime': _cmd_runtime,
        'maintenance': _cmd_maintenance,
        # Host-internal, never advertised.
        '_context-bind': _cli.cmd_context_bind,
        # Hidden (DEV_ONLY)
        'serve': _cli.cmd_serve,
        'verify': _cmd_verify,
        'archon': _cmd_archon,
    }


def main():
    """CLI entry: the global exception boundary around dispatch.

    A raw traceback reaching an operator is a defect: unexpected exceptions
    render one crash frame (type + message + log pointer) with the full
    traceback available under ``--traceback`` (alias ``--debug``) /
    ``DAECORE_DEBUG=1``; Ctrl-C
    renders ``‒ aborted`` and exits 130. ``SystemExit`` passes through —
    argparse usage errors (2) and verb return codes own their meaning.
    """
    from daecore.cli import exit_codes
    from daecore.memory.store import EcsRequiredButUnavailableError
    from daecore.operations.errors import OperationRefusedError
    from daecore.security.lock_state import StoreLockedError
    from daecore.security.sqlcipher_keystore import KeystoreUnavailableError
    from daecore.storage.fs_safety import StoreFsUnsafeError
    from daecore.storage.index_generations import (
        GenerationActivationError,
        GenerationLeaseHeldError,
    )
    from daecore.storage.index_key import IndexKeyUnavailable
    debug = _debug_enabled()
    _traceback_flags = ('--traceback', '--debug')
    if any(flag in sys.argv[1:] for flag in _traceback_flags):
        # Consumed here, pre-parse, so the flag also works on the delegated
        # setup/install path whose own parsers do not know it.
        sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a not in _traceback_flags]
    try:
        from daecore import term
        with term.command_timing():
            rc = _dispatch()
    except KeyboardInterrupt:
        from daecore import term
        term.aborted(stream=sys.stderr)
        rc = exit_codes.INTERRUPTED
    except SystemExit:
        raise
    except StoreFsUnsafeError as exc:
        from daecore import term
        term.step(
            'fail',
            'store filesystem unsafe',
            detail=str(exc),
            stream=sys.stderr,
        )
        rc = exit_codes.FAILED
    except (
        EcsRequiredButUnavailableError,
        IndexKeyUnavailable,
        KeystoreUnavailableError,
        StoreLockedError,
    ) as exc:
        from daecore import term
        term.step(
            'fail',
            'store locked: master key unavailable',
            detail=f'{exc}; check the OS keychain, then run `daecore doctor`',
            stream=sys.stderr,
        )
        term.fix_hint('daecore doctor', stream=sys.stderr)
        rc = exit_codes.FAILED
    except GenerationLeaseHeldError as exc:
        from daecore import term
        term.step(
            'fail',
            'index busy: another process owns the generation lifecycle',
            detail=(
                f'{exc}; a running daemon or another daecore command is '
                'building the index — retry after it finishes, or run '
                '`daecore restart`'
            ),
            stream=sys.stderr,
        )
        rc = exit_codes.FAILED
    except GenerationActivationError as exc:
        from daecore import term
        term.step(
            'fail',
            'index pointer unusable after generation cutover',
            detail=f'{exc}; run `daecore doctor` to inspect, then '
                   '`daecore refresh --all` to rebuild and heal the pointer',
            stream=sys.stderr,
        )
        term.fix_hint('daecore doctor', stream=sys.stderr)
        rc = exit_codes.FAILED
    except OperationRefusedError as exc:
        from daecore import term

        refusal = exc.refusal
        blocked = refusal.blocked_by or 'operation control policy'
        term.step(
            'fail',
            'operation refused',
            detail=(
                f'code={refusal.code}; operation={refusal.requested_operation}; '
                f'blocked_by={blocked}; posture={refusal.posture}; '
                f'retryable={str(refusal.retryable).lower()}; {refusal.reason}'
            ),
            stream=sys.stderr,
        )
        if refusal.recovery_action:
            term.fix_hint(refusal.recovery_action, stream=sys.stderr)
        rc = exit_codes.FAILED
    except Exception as exc:  # noqa: BLE001 — the boundary this exists to be
        from daecore import term
        term.crash_frame(exc, log_pointer=_write_crash_log(exc), stream=sys.stderr)
        if debug:
            import traceback
            traceback.print_exc()
        rc = exit_codes.FAILED
    sys.exit(rc)


def _debug_enabled() -> bool:
    if os.environ.get('DAECORE_DEBUG', '').strip().lower() in _TRUTHY_ENV:
        return True
    return any(flag in sys.argv[1:] for flag in ('--debug', '--traceback'))


def _write_crash_log(exc: BaseException) -> str | None:
    """Persist the full traceback so the crash frame's log pointer is real.

    Best-effort: a failure to write must never mask the original error.
    """
    try:
        import io
        import re
        import traceback

        from daecore.observability.rotate import append_with_rotation
        from daecore.paths import home

        path = home() / 'cli-crash.log'
        path.parent.mkdir(parents=True, exist_ok=True)
        argv = list(sys.argv[1:])
        raw_command = argv[0] if argv else ''
        command = (
            raw_command
            if re.fullmatch(r'[A-Za-z0-9_-]{1,64}', raw_command)
            else '<redacted>'
        )
        flags = [
            token.partition('=')[0]
            for token in argv
            if token.startswith('-')
        ]
        payload = io.StringIO()
        payload.write(
            f'\n--- {type(exc).__name__}: {exc} | '
            f'command: {command} | argc: {len(argv)} | flags: {flags} ---\n'
        )
        traceback.print_exception(exc, file=payload)
        # One serialized write keeps concurrent traceback blocks intact; the
        # shared bounded-log policy prevents crash diagnostics growing forever.
        append_with_rotation(path, payload.getvalue())
        return str(path)
    except Exception:  # noqa: BLE001
        return None


def _machine_output_requested(args) -> bool:
    """Whether this invocation asked for the parseable stream."""
    return bool(getattr(args, 'json', False)) or getattr(args, 'format', None) == 'json'


def _disabled_blocked_leaf(args) -> str | None:
    """The mutating leaf under an otherwise-allowlisted verb, or None.

    `doctor` and `report` stay reachable while disabled so the fenced state
    can be inspected, but their mutating modes act on the workspace exactly
    like a blocked verb: `doctor --fix` executes remediations and `report
    observability reset` erases query telemetry — precisely the evidence an
    operator may be preserving during incident containment. Those leaves
    refuse unless the operator overrides. `doctor --fix --dry-run` stays
    reachable: it resolves and prints the fix plan without touching disk.
    """
    command = getattr(args, 'cmd', None)
    if command == 'doctor':
        if bool(getattr(args, 'fix', False)) and not bool(getattr(args, 'dry_run', False)):
            return 'doctor --fix'
        return None
    if command == 'report':
        if (
            getattr(args, 'report_cmd', None) == 'observability'
            and getattr(args, 'observability_cmd', None) == 'reset'
        ):
            return 'report observability reset'
        return None
    return None


def _refuse_disabled_command(args, *, override: bool) -> int | None:
    """Refuse an operational verb while a lifecycle sentinel holds Daecore off.

    Returns the refusal exit code, or None to let dispatch continue. The
    sentinel is durable state that outlives the session that wrote it, so a
    command reaching a handler while it is set would act on a workspace the
    operator has explicitly fenced.

    A probe fault fences dispatch: an unreadable sentinel resolves to
    "indeterminate" and gated commands FAIL CLOSED, because acting on a
    workspace whose fence cannot be read is the exact outcome the fence exists
    to prevent. The operator is never locked out — the recovery allowlist
    stays reachable and `--while-disabled` overrides any single invocation.

    Side effect: stamps ``args._daecore_lifecycle_fenced`` whenever the fence
    is set or unreadable, INCLUDING for the allow-listed verbs that dispatch
    anyway. Dispatch housekeeping (the autonomous forget sweep, drift capture)
    reads it: those are durable mutations riding on ANY invocation, and a verb
    allow-listed so the operator can inspect a fenced workspace must not
    quietly execute deletions on it. The explicit override leaves the flag
    unset — "act anyway" is exactly what the operator asked for.
    """
    if override:
        return None
    command = getattr(args, 'cmd', None)
    if command is None:
        return None
    blocked_leaf = _disabled_blocked_leaf(args)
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
    if command in _DISABLED_ALLOWED_COMMANDS and blocked_leaf is None:
        return None

    display = blocked_leaf or command
    if state == 'disabled':
        code = 'disabled'
        message = (
            f'Daecore is disabled — `{display}` did not run. Run `daecore enable` '
            f'to restore it, or re-run with {_WHILE_DISABLED_FLAG} to act anyway.'
        )
    else:
        code = 'sentinel-indeterminate'
        message = (
            f'Daecore\'s disable sentinel could not be read — `{display}` did '
            f'not run (failing closed). Check filesystem access to the '
            f'sentinel paths shown by `daecore status`, or re-run with '
            f'{_WHILE_DISABLED_FLAG} to act anyway.'
        )
    if _machine_output_requested(args):
        from daecore.cli import machine
        machine.emit_error(message, schema_version=1, code=code)
    else:
        from daecore import term
        term.step('fail', message, stream=sys.stderr)
        hint = 'daecore enable' if state == 'disabled' else 'daecore status'
        term.fix_hint(hint, stream=sys.stderr)
    return exit_codes.DISABLED


def _dispatch() -> int:
    from daecore import cli as _cli
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import operation_type_for_cli
    from daecore.operations.runtime import operation_scope
    # Consumed before anything reads argv: the delegated resolver below stops
    # at the first unknown flag, so leaving this in place would misroute
    # `daecore --while-disabled setup`. Stripping here also makes the flag
    # position-independent for every other verb — but only within the OPTION
    # region: everything past an end-of-options `--` marker is data an
    # operator may legitimately pass verbatim (`daecore search --
    # --while-disabled`), so there it is neither an override nor stripped.
    _argv_tail = sys.argv[1:]
    _terminator = (
        _argv_tail.index('--') if '--' in _argv_tail else len(_argv_tail)
    )
    while_disabled = _WHILE_DISABLED_FLAG in _argv_tail[:_terminator]
    if while_disabled:
        sys.argv = [sys.argv[0]] + [
            token for index, token in enumerate(_argv_tail)
            if token != _WHILE_DISABLED_FLAG or index > _terminator
        ]
    # `setup` and `install` own their own argparse surface (in
    # `daecore.setup.cli` and `daecore.setup.install`). Short-circuit before the
    # top-level parser so their flags can't be eaten as unknown args.
    delegated = _cli._delegated_subcommand_from_argv(sys.argv[1:])
    if delegated is not None:
        command, config_path = delegated
        delegated_args = argparse.Namespace(cmd=command, config=config_path)
        refusal = _refuse_disabled_command(delegated_args, override=while_disabled)
        if refusal is not None:
            return refusal
        # setup/install are daecore activities too: fire the same due-forget
        # sweep the generic path runs below, so a forget that came due while the
        # daemon was down executes on the next invocation of ANY kind (the
        # delegated early-return would otherwise skip it). Watermark-gated +
        # fail-soft, so it is a swallowed no-op on a storeless fresh install.
        operation_type = operation_type_for_cli(delegated_args)
        with operation_scope(operation_type, initiator=Initiator.CLI):
            _maybe_autonomous_forget_sweep(delegated_args)
            if command == 'setup':
                return _cli.cmd_setup(delegated_args)
            return _cli.cmd_install(delegated_args)
    parser = build_parser()
    bare_rc = _designed_bare_screens(parser, sys.argv[1:])
    if bare_rc is not None:
        return bare_rc
    args = parser.parse_args()
    if (
        args.cmd == 'refresh'
        and bool(getattr(args, 'cold', False))
        and not bool(getattr(args, 'rebuild_global', False))
    ):
        parser.error('--cold requires --all')
    # The parsed attribute is the second override source: argparse resolves
    # unambiguous prefix abbreviations (`--while-dis`), which the exact-token
    # strip above cannot see. Without this, the operator who typed the
    # documented escape hatch abbreviated gets refused with a message telling
    # them to pass the flag they just passed.
    refusal = _refuse_disabled_command(
        args,
        override=while_disabled or bool(getattr(args, 'while_disabled', False)),
    )
    if refusal is not None:
        return refusal
    operation_type = operation_type_for_cli(args)
    # Resolve automatic offline escalation BEFORE the scope opens: a
    # resource-heavy refresh that must run offline has to be admitted under the
    # maintenance-fence type, never the shared live lease (posture cannot be
    # rewritten once a live scope has admitted).
    operation_type = _resolve_dispatch_residency(args, operation_type)
    with operation_scope(operation_type, initiator=Initiator.CLI):
        # Fenced dispatch (sentinel set, or unreadable) suppresses autonomous
        # housekeeping even for the allow-listed verbs: the forget sweep
        # executes durable deletions and drift capture mutates state, and an
        # operator inspecting a fenced workspace with `daecore status` did not
        # ask for either. `--while-disabled` leaves the flag unset — the
        # override is "act anyway", housekeeping included.
        if not getattr(args, '_skip_autonomous_housekeeping', False) and not getattr(
            args, '_daecore_lifecycle_fenced', False,
        ):
            _maybe_autonomous_forget_sweep(args)
            _maybe_capture_drift(args)
        handler = _build_command_handlers()[args.cmd]
        return handler(args)


def _resolve_dispatch_residency(args, operation_type: str) -> str:
    """Resolve automatic offline escalation for a resource-heavy refresh.

    Returns the operation type the command must be admitted under, and stashes
    the residency decision on ``args`` (private attr) so ``cmd_refresh`` binds
    the SAME decision it was admitted under. Only a build-shaped refresh
    (``--all`` / ``--reembed-only``) is considered; a bare/scoped refresh and
    every other command pass through WITHOUT loading config, so their behaviour
    (including the pre-config intake refusal) is byte-for-byte unchanged. Any
    failure — a config-load or probe hiccup — falls back to the live type so a
    residency problem can neither crash dispatch nor swallow a clean refusal.
    """
    from daecore.operations.registry import REFRESH_OPERATION_TYPE

    if operation_type != REFRESH_OPERATION_TYPE:
        return operation_type
    if not (
        bool(getattr(args, 'rebuild_global', False))
        or bool(getattr(args, 'reembed_only', False))
    ):
        return operation_type
    try:
        from daecore.cli.common import _load_config
        from daecore.operations.resource_posture import resolve_cli_residency

        rewritten, decision = resolve_cli_residency(
            operation_type, args, _load_config(args)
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


def _maybe_autonomous_forget_sweep(args) -> None:
    """Fire a due-forget sweep on CLI activation — best-effort, synchronous.

    Any daecore CLI invocation is an activation opportunity: a forget that
    came due while the daemon was down should execute on the next command of
    any kind. Each CLI run is a fresh interpreter, so there is no in-process
    throttle to lean on — the per-invocation watermark read (a tiny JSONL) is
    the gate, and ``maybe_sweep_due`` skips the store open entirely when
    nothing is due.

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
    `update`, `reconcile`, and `doctor --fix` (a bare `doctor` still detects:
    surfacing drift is its whole job).
    """
    cmd = getattr(args, 'cmd', None)
    if cmd in ('update', 'reconcile'):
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
