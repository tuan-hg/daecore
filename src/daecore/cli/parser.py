"""Argparse wiring for the Daecore CLI."""
from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Iterable
from enum import Enum


class VisibilityClass(str, Enum):
    OPERATOR = 'operator'
    DEV_ONLY = 'dev_only'


_TOP_LEVEL_VISIBILITY: dict[str, VisibilityClass] = {
    'refresh': VisibilityClass.OPERATOR,
    'absorb': VisibilityClass.OPERATOR,
    'discover': VisibilityClass.OPERATOR,
    'use': VisibilityClass.OPERATOR,
    'stats': VisibilityClass.OPERATOR,
    'oci-report': VisibilityClass.OPERATOR,
    'routing-report': VisibilityClass.OPERATOR,
    'observability': VisibilityClass.OPERATOR,
    'prune': VisibilityClass.OPERATOR,
    'warm': VisibilityClass.OPERATOR,
    'export': VisibilityClass.OPERATOR,
    'import': VisibilityClass.OPERATOR,
    'backup': VisibilityClass.OPERATOR,
    'restore': VisibilityClass.OPERATOR,
    'inspect': VisibilityClass.OPERATOR,
    'forget': VisibilityClass.OPERATOR,
    'recover': VisibilityClass.OPERATOR,
    'setup': VisibilityClass.OPERATOR,
    'install': VisibilityClass.OPERATOR,
    'uninstall': VisibilityClass.OPERATOR,
    'disable': VisibilityClass.OPERATOR,
    'version': VisibilityClass.OPERATOR,
    'update': VisibilityClass.OPERATOR,
    'reconcile': VisibilityClass.OPERATOR,
    'restart': VisibilityClass.OPERATOR,
    'enable': VisibilityClass.OPERATOR,
    'status': VisibilityClass.OPERATOR,
    'doctor': VisibilityClass.OPERATOR,
    'info': VisibilityClass.OPERATOR,
    'migrate-to-encrypted': VisibilityClass.OPERATOR,
    'migrate-schema': VisibilityClass.OPERATOR,
    'verify-events': VisibilityClass.OPERATOR,
    'verify-chain': VisibilityClass.OPERATOR,
    'verify-inclusion': VisibilityClass.OPERATOR,
    'verify-checkpoint': VisibilityClass.OPERATOR,
    'anchor': VisibilityClass.OPERATOR,
    'archon': VisibilityClass.OPERATOR,
    'breach': VisibilityClass.OPERATOR,
    'feedback': VisibilityClass.OPERATOR,
    'serve': VisibilityClass.DEV_ONLY,
    'ui': VisibilityClass.OPERATOR,
    'search': VisibilityClass.OPERATOR,
    'hosts': VisibilityClass.OPERATOR,
    'relocate-home': VisibilityClass.OPERATOR,
    'explain': VisibilityClass.OPERATOR,
    'remember': VisibilityClass.OPERATOR,
    'reclassify': VisibilityClass.OPERATOR,
    'brief': VisibilityClass.OPERATOR,
    'memory': VisibilityClass.OPERATOR,
    'maintain': VisibilityClass.DEV_ONLY,
    'migrate': VisibilityClass.OPERATOR,
    'runtime': VisibilityClass.OPERATOR,
}

_MIGRATE_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'epistemic-backfill': VisibilityClass.OPERATOR,
    'schema-v2': VisibilityClass.OPERATOR,
    'content-rekey': VisibilityClass.OPERATOR,
    'drop-procedural-firing': VisibilityClass.OPERATOR,
}

_MEMORY_COMMAND_VISIBILITY: dict[str, VisibilityClass] = {
    'search': VisibilityClass.OPERATOR,
    'activate': VisibilityClass.OPERATOR,
    'decay': VisibilityClass.OPERATOR,
    'resolve-conflicts': VisibilityClass.OPERATOR,
    'conflicts': VisibilityClass.OPERATOR,
    'apply-resolution': VisibilityClass.OPERATOR,
    'synthesize': VisibilityClass.DEV_ONLY,
    'budget': VisibilityClass.OPERATOR,
    'graph': VisibilityClass.OPERATOR,
    'compact': VisibilityClass.OPERATOR,
    'sync-native': VisibilityClass.OPERATOR,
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
    return show_dev or visibility.get(name, VisibilityClass.OPERATOR) is VisibilityClass.OPERATOR


def _visible_command_metavar(
    commands: Iterable[str],
    show_dev: bool,
    visibility: dict[str, VisibilityClass],
) -> str:
    visible = [
        name for name in commands
        if _is_visible(name, show_dev, visibility)
    ]
    return '{' + ','.join(visible) + '}'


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
    sub.metavar = _visible_command_metavar(sub.choices, show_dev, visibility)
    if show_dev:
        return
    sub._choices_actions = [  # noqa: SLF001 - argparse exposes no public hook for this.
        action for action in sub._choices_actions  # noqa: SLF001
        if _is_visible(action.dest, show_dev, visibility)
    ]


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
            _render_unknown_choice(self.prog, bad, choices)
            self.exit(2)
        super().error(message)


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


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI parser with every subcommand wired.

    Imports daecore.cli lazily, same as main(): the memory subparsers bind
    cmd_memory_* callables via set_defaults during construction, and
    cli/__init__.py imports this module while still initializing, so a
    module-level import would read a partially-populated package. Safe here
    because build_parser() runs at call time, never at import time.
    """
    from daecore import cli as _cli
    parser = _SuggestiveParser(prog='daecore')
    # `--version` reads through the same path as `daecore.__version__`
    # (importlib.metadata when installed, _version.py fallback otherwise),
    # so what `daecore --version` prints matches what `pip show daecore`
    # reports — no second source of truth.
    from daecore import __version__ as _pkg_version
    parser.add_argument(
        '--version', action='version', version=f'daecore {_pkg_version}',
    )
    parser.add_argument('--config', help='Path to daecore.toml (default: ./daecore.toml)')
    # `--debug` is consumed by main() BEFORE parsing (it must also reach the
    # delegated setup/install path, which never touches this parser); it is
    # registered here so `--help` documents it.
    parser.add_argument(
        '--debug', action='store_true',
        help='Print full tracebacks on unexpected errors (or set DAECORE_DEBUG=1).',
    )
    show_dev = _show_dev_commands()
    # parser_class propagates the suggestion-aware error() to first-level
    # subparsers, so a nested typo (`daecore memory <typo>`) is handled too.
    sub = parser.add_subparsers(dest='cmd', required=True, parser_class=_SuggestiveParser)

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
        help='Absorb another workspace into your global daecore index '
             '(register + index a repo by path or cwd)',
    )
    absorb_p.add_argument(
        'path',
        nargs='?',
        help='Workspace root to absorb (default: the current directory)',
    )
    absorb_p.add_argument(
        '--yes',
        action='store_true',
        help='Skip the confirmation prompt (non-interactive).',
    )
    discover_p = sub.add_parser(
        'discover',
        help='Preview the admission cascade\'s decisions for a workspace '
             '(read-only -- never registers or indexes)',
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
    discover_p.add_argument(
        '--config',
        help='Path to daecore.toml (defaults to ./daecore.toml).',
    )
    use_p = sub.add_parser(
        'use',
        help='Set (or, with no argument, show) the active workspace for scoped recall',
    )
    use_p.add_argument(
        'workspace',
        nargs='?',
        help='Workspace id or display name to make active (omit to show the current one)',
    )
    sub.add_parser('stats', help='Index health and strategy advice')
    prune_p = sub.add_parser(
        'prune',
        help='Reclaim superseded backup/staging artifacts (dry-run by default)',
    )
    prune_p.add_argument(
        '--apply', action='store_true',
        help='Execute the plan (default only prints it)',
    )
    # --- Observability reports -----------------------------------------------
    oci_report_p = sub.add_parser(
        'oci-report',
        help='How coordinate ranking refined recent retrievals (from the query log)',
    )
    oci_report_p.add_argument('--days', type=int, default=7, help='Window in days (default 7)')
    oci_report_p.add_argument('--tool', help='Filter to one recall tool')
    routing_report_p = sub.add_parser(
        'routing-report',
        help='How agents route recalls — composer vs facet-specific (from the query log)',
    )
    routing_report_p.add_argument('--days', type=int, default=0, help='Window in days (0 = all)')
    observability_p = sub.add_parser(
        'observability',
        help='Inspect or reset query-log observability data',
    )
    observability_sub = observability_p.add_subparsers(
        dest='observability_cmd', required=True,
    )
    observability_sub.add_parser(
        'reset',
        help='Clear the query log (telemetry reset)',
    )
    sub.add_parser(
        'warm',
        help='Warm the local cache with the embedder + reranker model bundles',
    )
    # --- Data portability & backup -------------------------------------------
    export_p = sub.add_parser(
        'export',
        help='Export generated memory as portable JSONL records',
    )
    export_p.add_argument(
        '--format',
        choices=['portable'],
        default='portable',
        help='Export format (default: portable)',
    )
    export_p.add_argument('archive', help='Output JSONL archive path')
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
    import_p = sub.add_parser(
        'import',
        help='Import portable generated-memory JSONL records and refresh',
    )
    import_p.add_argument('archive', help='Portable JSONL archive path')
    import_p.add_argument(
        '--force',
        action='store_true',
        help='Replace existing generated-memory records',
    )
    import_p.add_argument(
        '--non-interactive',
        action='store_true',
        help='Skip TTY check + confirmation prompt; must be paired with '
             '--confirm-decrypt-import for CI use',
    )
    import_p.add_argument(
        '--confirm-decrypt-import',
        action='store_true',
        help='Acknowledge that the import will overwrite local memory and '
             're-encrypt foreign content under the local master key; must '
             'be paired with --non-interactive',
    )
    backup_p = sub.add_parser(
        'backup',
        help='Create a WAL-safe same-host Daecore backup directory',
    )
    backup_p.add_argument(
        '--force',
        action='store_true',
        help='Replace an existing non-empty backup directory',
    )
    backup_p.add_argument('path', help='Output backup directory path')
    restore_p = sub.add_parser(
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
    # --- Memory inspection & lifecycle ---------------------------------------
    inspect_p = sub.add_parser(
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
        help='Memory id when using `daecore inspect record <memory_id>`',
    )
    inspect_p.add_argument(
        '--format',
        choices=['markdown', 'json'],
        default='markdown',
        help='Output format (default: markdown)',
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
    forget_p = sub.add_parser(
        'forget',
        help='Schedule or manage generated-memory forget operations',
    )
    forget_group = forget_p.add_mutually_exclusive_group(required=True)
    forget_group.add_argument('--scope', help='Forget records under this memory scope')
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
    forget_p.add_argument(
        '--by',
        choices=['created_at', 'valid_at', 'observed_at'],
        default='created_at',
        help='Date field for --before (default: created_at)',
    )
    recover_p = sub.add_parser(
        'recover',
        help='Recover generated memory from a pre-forget snapshot',
    )
    recover_p.add_argument(
        '--from',
        dest='snapshot',
        required=True,
        help='Path to a pre-forget recovery snapshot directory',
    )
    # --- Install lifecycle & host wiring -------------------------------------
    sub.add_parser(
        'setup',
        help='Wire Daecore into agent hosts (Claude Code, Codex, Cursor, Copilot, AGENTS.md)',
        add_help=False,
    )
    sub.add_parser(
        'install',
        help='One-shot bootstrap (config + warm + setup + refresh + doctor)',
        add_help=False,
    )
    uninstall_p = sub.add_parser(
        'uninstall',
        help=(
            'Remove Daecore-owned setup artifacts. Memory store is preserved '
            'by default; use --purge to wipe `~/.daecore/`. daecore.toml '
            'is never touched.'
        ),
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
             '`~/.daecore/` (queries log, ledger). daecore.toml is never touched.',
    )
    uninstall_p.add_argument(
        '--dry-run',
        action='store_true',
        help='Report what would be removed without touching disk.',
    )
    uninstall_p.add_argument(
        '--yes',
        action='store_true',
        help='Skip the confirmation prompt (CI-friendly).',
    )
    uninstall_p.add_argument(
        '--project-root',
        help='Project root (defaults to CWD).',
    )
    disable_p = sub.add_parser(
        'disable',
        help=(
            'Disable Daecore hooks + MCP server via a sentinel file. '
            'Reversible (`daecore enable`). Memory store untouched.'
        ),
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
        help='Print daecore version and recent hot-swap update history.',
    )
    version_p.add_argument(
        '--limit',
        type=int,
        default=5,
        help='Maximum update entries to show (default: 5).',
    )

    update_p = sub.add_parser(
        'update',
        help='Update daecore now (code + deps + host templates + a cheap in-place '
             'schema migration; hints `daecore refresh` when a full index rebuild '
             'is needed) — or toggle auto-update with --enable/--disable',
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
        '--no-refresh', action='store_true', dest='no_refresh',
        help="Deprecated no-op: `update` never rebuilds the index (a full rebuild "
             "is `daecore refresh`'s job). Accepted for compatibility; has no effect",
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
    update_p_group = update_p.add_mutually_exclusive_group()
    update_p_group.add_argument(
        '--enable',
        action='store_true',
        help='Enable background auto-update and exit.',
    )
    update_p_group.add_argument(
        '--disable',
        action='store_true',
        help='Disable background auto-update and exit.',
    )
    update_p.add_argument(
        '--project-root',
        help='Project root holding daecore.toml (defaults to CWD; '
             'used by --enable/--disable).',
    )

    reconcile_p = sub.add_parser(
        'reconcile',
        help='Derive which reconciliations a schema/embedder/classifier '
             'fingerprint change requires and run them (refresh/reclassify, as '
             'needed) -- what `daecore update` runs post-install',
    )
    reconcile_p.add_argument(
        '--check', action='store_true',
        help='Print the reconcile plan without running anything',
    )

    sub.add_parser(
        'migrate-schema',
        help='Bring an existing index up to the current corpus schema in place '
             '(no re-embed) when a minor migration exists; else report that a '
             'full `daecore refresh` rebuild is required',
    )

    sub.add_parser(
        'restart',
        help='Restart the daemon in place — connected hosts reattach through '
             'their relay on the next tool call',
    )

    enable_p = sub.add_parser(
        'enable',
        help='Re-enable Daecore hooks + MCP server (inverse of `daecore disable`).',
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
        help='Report Daecore enabled/disabled state per scope + memory-store presence.',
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
        '--fix',
        action='store_true',
        help=(
            'Repair findings that Daecore can fix safely. Automatic repairs '
            'run without confirmation; prompted repairs require --yes; '
            'interactive repairs write a .new sidecar and leave customized '
            'files untouched.'
        ),
    )
    doctor_p.add_argument(
        '--yes',
        action='store_true',
        help='Confirm prompted repairs (e.g. re-download HF caches).',
    )
    doctor_p.add_argument(
        '--dry-run',
        action='store_true',
        help='Report what --fix would do without touching disk.',
    )

    info_p = sub.add_parser(
        'info',
        help='Show version, resolved models, index state, and active retrieval '
             'feature flags (oci rank, rerank, paraphrase route)',
    )
    info_p.add_argument(
        '--json',
        action='store_true',
        help='Emit a machine-readable inventory',
    )
    info_p.add_argument(
        '--config',
        help='Path to daecore.toml (defaults to ./daecore.toml).',
    )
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

    # --- Encryption & event-integrity verification ---------------------------
    migrate_enc_p = sub.add_parser(
        'migrate-to-encrypted',
        help=_help_for(
            'migrate-to-encrypted',
            (
                'Migrate plaintext JSONL memory artifacts to the encrypted '
                'canonical store (store.enc). Default dry-run; --no-dry-run '
                'mutates. Plaintext preserved for 7d under .migrated_plaintext/.'
            ),
        ),
    )
    migrate_enc_p.add_argument(
        '--project',
        help=(
            'Restrict migration to one project id. Reserved for the future '
            'multi-project layout; in the current flat layout this is '
            'ignored and the verb operates on the single per-home project.'
        ),
    )
    migrate_enc_p.add_argument(
        '--all', action='store_true',
        help=(
            'Migrate every project under the home. In the current flat '
            'layout equivalent to no flag (one project per home).'
        ),
    )
    migrate_enc_p.add_argument(
        '--no-dry-run', action='store_true',
        help=(
            'Mutate. Without this flag the verb prints the plan + counts '
            'and exits without touching disk; dry-run is the default.'
        ),
    )
    migrate_enc_p.add_argument(
        '--confirm-cleanup', action='store_true',
        help=(
            'Separate verb mode: remove .migrated_plaintext/ after the '
            '7-day grace period elapses. Refuses earlier with a clear '
            'message.'
        ),
    )
    migrate_enc_p.add_argument(
        '--force-virtualized-fs', action='store_true',
        help=(
            'Bypass the OneDrive/Dropbox/GDrive sync-FS guard. Use only '
            'if you accept the at-rest atomic-replace + mmap risk.'
        ),
    )

    verify_events_p = sub.add_parser(
        'verify-events',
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
        help='Output format (default: markdown)',
    )

    verify_chain_p = sub.add_parser(
        'verify-chain',
        help='Walk the Archon SHA chain; report breaks',
    )
    verify_chain_p.add_argument('--home', help='Daecore home directory (default: DAECORE_HOME or ~/.daecore)')
    verify_chain_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help='Output format (default: markdown)',
    )

    verify_inclusion_p = sub.add_parser(
        'verify-inclusion',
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
        help='Output format (default: markdown)',
    )

    verify_checkpoint_p = sub.add_parser(
        'verify-checkpoint',
        help='Verify persisted checkpoint signatures (and optionally an offline anchor)',
    )
    verify_checkpoint_p.add_argument('--home', help='Daecore home directory')
    verify_checkpoint_p.add_argument(
        '--against', help='Path to an exported offline anchor JSON to verify against',
    )
    verify_checkpoint_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help='Output format (default: markdown)',
    )

    anchor_p = sub.add_parser(
        'anchor',
        help='Operator-controlled offline anchor management for the transparency log',
    )
    anchor_sub = anchor_p.add_subparsers(dest='anchor_cmd', required=True)
    anchor_export_p = anchor_sub.add_parser(
        'export',
        help='Export the latest checkpoint to an offline anchor file',
    )
    anchor_export_p.add_argument(
        '--to', choices=['file', 'usb', 'gpg'], default='file',
        help='Export medium (default: file)',
    )
    anchor_export_p.add_argument('--output', required=True, help='Destination path for the anchor bundle')
    anchor_export_p.add_argument('--home', help='Daecore home directory')
    anchor_export_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help='Output format (default: markdown)',
    )

    # --- Governance: corrections, Archon, breach, feedback -------------------
    correction_p = sub.add_parser(
        'correction',
        help='Revert a supersession correction (operator parity for the MCP tool)',
    )
    correction_sub = correction_p.add_subparsers(dest='correction_cmd', required=True)
    correction_revert_p = correction_sub.add_parser(
        'revert',
        help='Undo a supersession (restore the corrected memory)',
    )
    correction_revert_p.add_argument('correction_id', help='The correction id to revert')
    correction_revert_p.add_argument('--reason', help='Optional reason recorded on the authorship chain')
    correction_revert_p.set_defaults(correction_func=_cli.cmd_correction_revert)

    archon_p = sub.add_parser('archon', help='Browse the Archon decision log')
    archon_sub = archon_p.add_subparsers(dest='archon_cmd', required=True)
    archon_log_p = archon_sub.add_parser('log', help='Browse the cross-project Archon decision log')
    archon_log_p.add_argument('--home', help='Daecore home directory')
    archon_log_p.add_argument('--kind', help='Filter by decision kind')
    archon_log_p.add_argument('--since', help='Filter to entries with timestamp >= since (ISO-8601)')
    archon_log_p.add_argument('--limit', type=int, help='Cap rows returned')
    archon_log_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help='Output format (default: markdown)',
    )

    breach_p = sub.add_parser('breach', help='Inspect or acknowledge breach state')
    breach_sub = breach_p.add_subparsers(dest='breach_cmd', required=True)
    breach_status_p = breach_sub.add_parser('status', help='Show current breach state')
    breach_status_p.add_argument('--home', help='Daecore home directory')
    breach_status_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help='Output format (default: markdown)',
    )
    breach_ack_p = breach_sub.add_parser(
        'acknowledge',
        help='Acknowledge an active breach (TTY + sentence + flag pair gated)',
    )
    breach_ack_p.add_argument('--home', help='Daecore home directory')
    breach_ack_p.add_argument('--reason', required=True, help='Operator-supplied reason (non-empty)')
    breach_ack_p.add_argument(
        '--acknowledge-breach', dest='acknowledge_breach', action='store_true',
        help='Mandatory flag confirming intent to acknowledge breach',
    )
    breach_ack_p.add_argument(
        '--non-interactive', dest='non_interactive', action='store_true',
        help='Skip TTY check; --confirm-sentence MUST match the locked sentence',
    )
    breach_ack_p.add_argument(
        '--confirm-sentence', dest='confirm_sentence',
        help='Confirmation sentence (required when --non-interactive is set)',
    )
    breach_ack_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help='Output format (default: markdown)',
    )

    feedback_p = sub.add_parser('feedback', help='Submit or list Archon feedback')
    feedback_sub = feedback_p.add_subparsers(dest='feedback_cmd', required=True)
    feedback_submit_p = feedback_sub.add_parser('submit', help='Submit feedback through the intake')
    feedback_submit_p.add_argument('--home', help='Daecore home directory')
    feedback_submit_p.add_argument('--kind', required=True, help='Feedback kind')
    feedback_submit_p.add_argument('--source', required=True, help='Submitter id (operator or agent)')
    feedback_submit_p.add_argument('--content', required=True, help='Feedback content (free text)')
    feedback_submit_p.add_argument('--target-memory-id', dest='target_memory_id', help='Memory id the feedback targets')
    feedback_submit_p.add_argument('--project-id', dest='project_id', help='Project scope (optional)')
    feedback_submit_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help='Output format (default: markdown)',
    )
    feedback_list_p = feedback_sub.add_parser('list', help='List recent feedback rows')
    feedback_list_p.add_argument('--home', help='Daecore home directory')
    feedback_list_p.add_argument('--limit', type=int, default=50, help='Cap rows returned (default 50)')
    feedback_list_p.add_argument(
        '--project-id', dest='project_id',
        help='Also list feedback rows from the named project store',
    )
    feedback_list_p.add_argument(
        '--all-projects', dest='all_projects', action='store_true',
        help='Also list feedback from every discovered per-project store',
    )
    feedback_list_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help='Output format (default: markdown)',
    )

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

    ui_p = sub.add_parser('ui', help='Open Daecore Console (localhost UI) in the browser')
    ui_p.add_argument('--host', default='127.0.0.1', help='Bind host (default: 127.0.0.1)')
    ui_p.add_argument(
        '--allow-remote',
        action='store_true',
        help='Allow --host outside localhost; unsafe on untrusted networks because Console has no auth/CSRF',
    )
    ui_p.add_argument('--port', type=int, default=7423, help='Bind port (default: 7423)')
    ui_p.add_argument(
        '--demo',
        action='store_true',
        help=(
            'Seed a screenshot-grade queries.jsonl with 30 entries '
            'spread over 7d (deterministic; index required). '
            'For animation GIFs run live recalls instead.'
        ),
    )
    ui_p.add_argument('--no-open', action='store_true', help="Don't auto-open the browser")
    ui_p.add_argument(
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

    hosts_p = sub.add_parser('hosts', help='Manage MCP host config alignment')
    hosts_sub = hosts_p.add_subparsers(dest='hosts_cmd', required=True)
    hosts_align_p = hosts_sub.add_parser('align', help='Detect or repair Daecore MCP host config drift')
    hosts_align_p.add_argument('--config', action='append', default=[], help='Host config path to inspect')
    hosts_align_p.add_argument('--apply', action='store_true', help='Rewrite supported drifted host configs')
    hosts_align_p.add_argument('--format', choices=['text', 'json'], default='text')

    relocate_p = sub.add_parser('relocate-home', help='Move DAECORE_HOME to a local-only path')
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
    relocate_p.add_argument('--format', choices=['text', 'json'], default='text')

    # --- Memory & retrieval verbs ---------------------------------------------
    explain_p = sub.add_parser(
        'explain',
        help='Show retrieval provenance and evidence contract for a query',
    )
    explain_p.add_argument('query')
    explain_p.add_argument('--source', help='Restrict to one source by name')
    explain_p.add_argument('--pipeline', choices=['dense', 'hybrid'], default='hybrid')
    explain_p.add_argument('--top-k', type=int, default=5)
    explain_p.add_argument('--threshold', type=float, default=0.30)
    explain_p.add_argument('--format', choices=['markdown', 'json'], default='markdown')

    remember_p = sub.add_parser(
        'remember',
        help='Write or reinforce generated short/long memory',
    )
    remember_p.add_argument('content')
    remember_p.add_argument('--tier', choices=['short', 'long'], default='short')
    remember_p.add_argument('--source', default='agent')
    remember_p.add_argument('--scope')
    remember_p.add_argument('--format', choices=['markdown', 'json'], default='markdown')

    reclassify_p = sub.add_parser(
        'reclassify',
        help='Re-stamp memory records through the comprehension classifier '
             '(scoped to the current workspace by default; --all for every workspace)',
    )
    reclassify_p.add_argument(
        '--dry-run', action='store_true',
        help='Report the records that would be re-stamped without mutating the store',
    )
    reclassify_p.add_argument(
        '--all', '--global',
        dest='all_workspaces',
        action='store_true',
        help='re-stamp records in EVERY workspace (incl. unattributed); '
             'default scopes to the current workspace, like `refresh`',
    )

    brief_p = sub.add_parser(
        'brief',
        help='Build an agent memory brief and reinforce included memories',
    )
    brief_p.add_argument('query')
    brief_p.add_argument('--limit', type=int, default=8)
    brief_p.add_argument('--format', choices=['markdown', 'json'], default='markdown')

    memory_p = sub.add_parser(
        'memory',
        help='Manage generated adaptive memory records',
    )
    memory_sub = memory_p.add_subparsers(dest='memory_cmd', required=True)

    memory_search_p = memory_sub.add_parser('search', help='Search generated memory')
    memory_search_p.add_argument('query')
    memory_search_p.add_argument('--tier', choices=['short', 'long'])
    memory_search_p.add_argument('--limit', type=int, default=10)
    memory_search_p.add_argument('--format', choices=['markdown', 'json'], default='markdown')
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

    memory_resolve_p = memory_sub.add_parser(
        'resolve-conflicts',
        help='Auto-resolve generated-memory conflicts',
    )
    memory_resolve_p.add_argument('--apply', action='store_true')
    memory_resolve_p.set_defaults(memory_func=_cli.cmd_memory_resolve)

    memory_conflicts_p = memory_sub.add_parser(
        'conflicts',
        help='Emit generated-memory conflict packets for primary-agent reasoning',
    )
    memory_conflicts_p.add_argument('--format', choices=['markdown', 'json'], default='markdown')
    memory_conflicts_p.set_defaults(memory_func=_cli.cmd_memory_conflicts)

    memory_apply_resolution_p = memory_sub.add_parser(
        'apply-resolution',
        help='Apply a primary-agent conflict-resolution decision JSON file',
    )
    memory_apply_resolution_p.add_argument('--decision', required=True, help='Path to decision JSON')
    memory_apply_resolution_p.add_argument('--min-confidence', type=float, default=0.70)
    memory_apply_resolution_p.set_defaults(memory_func=_cli.cmd_memory_apply_resolution)

    memory_synth_p = memory_sub.add_parser('synthesize', help='Create coactivation synthesis candidates')
    memory_synth_p.add_argument('--threshold', type=int, default=2)
    memory_synth_p.add_argument('--apply', action='store_true')
    memory_synth_p.set_defaults(memory_func=_cli.cmd_memory_synthesize)

    memory_budget_p = memory_sub.add_parser('budget', help='Report memory size and active cap pressure')
    memory_budget_p.add_argument('--format', choices=['markdown', 'json'], default='markdown')
    memory_budget_p.set_defaults(memory_func=_cli.cmd_memory_budget)

    memory_graph_p = memory_sub.add_parser('graph', help='Report durable coactivation edges and clusters')
    memory_graph_p.add_argument('--format', choices=['markdown', 'json'], default='markdown')
    memory_graph_p.set_defaults(memory_func=_cli.cmd_memory_graph)

    memory_compact_p = memory_sub.add_parser('compact', help='Dry-run or apply generated-memory compaction')
    memory_compact_p.add_argument('--apply', action='store_true')
    memory_compact_p.add_argument('--format', choices=['markdown', 'json'], default='markdown')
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
    )
    memory_sync_native_p.set_defaults(memory_func=_cli.cmd_memory_sync_native)

    memory_bootstrap_p = memory_sub.add_parser(
        'bootstrap-golden',
        help='Derive a starter generated-memory golden set from current memories',
    )
    memory_bootstrap_p.add_argument('--output', help='Output JSONL path (default: ./eval/memory_golden.jsonl)')
    memory_bootstrap_p.add_argument('--target-per-type', type=int, default=12)
    memory_bootstrap_p.add_argument('--force', action='store_true', help='Overwrite an existing output file')
    memory_bootstrap_p.add_argument('--format', choices=['markdown', 'json'], default='markdown')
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

    _finalize_help_surface(memory_sub, show_dev, _MEMORY_COMMAND_VISIBILITY)

    # `migrate` is a top-level verb with sub-subcommands. Mirrors the
    # `memory` group's set_defaults(memory_func=...) dispatch indirection
    # so cmd_migrate routes to the right verb by attribute lookup.
    from daecore.cli.migration_v2_commands import (
        cmd_migrate_content_rekey as _cmd_migrate_content_rekey,
    )
    from daecore.cli.migration_v2_commands import (
        cmd_migrate_drop_procedural_firing as _cmd_migrate_drop_procedural_firing,
    )
    from daecore.cli.migration_v2_commands import (
        cmd_migrate_epistemic_backfill as _cmd_migrate_epistemic_backfill,
    )
    from daecore.cli.migration_v2_commands import (
        cmd_migrate_schema_v2 as _cmd_migrate_schema_v2,
    )
    migrate_p = sub.add_parser(
        'migrate',
        help='Schema and data migrations.',
    )
    migrate_sub = migrate_p.add_subparsers(dest='migrate_cmd', required=True)
    migrate_schema_v2_p = migrate_sub.add_parser(
        'schema-v2',
        help='Migrate records.jsonl to MEMORY_SCHEMA_VERSION=2 (idempotent).',
    )
    migrate_schema_v2_p.add_argument(
        '--home',
        default='~/.daecore',
        help='Daecore home directory (default: ~/.daecore).',
    )
    migrate_schema_v2_p.set_defaults(migrate_func=_cmd_migrate_schema_v2)
    migrate_epistemic_p = migrate_sub.add_parser(
        'epistemic-backfill',
        help='Re-stamp mislabeled agent-authored records (idempotent; dry-run by default).',
    )
    migrate_epistemic_p.add_argument(
        '--apply',
        action='store_true',
        help='Write changes (default: dry-run that only reports counts).',
    )
    migrate_epistemic_p.set_defaults(migrate_func=_cmd_migrate_epistemic_backfill)
    migrate_content_rekey_p = migrate_sub.add_parser(
        'content-rekey',
        help='Collapse same-content records onto a content-only id (idempotent; dry-run by default).',
    )
    migrate_content_rekey_p.add_argument(
        '--apply',
        action='store_true',
        help='Write changes (default: dry-run census of would-merge groups).',
    )
    migrate_content_rekey_p.set_defaults(migrate_func=_cmd_migrate_content_rekey)
    migrate_drop_firing_p = migrate_sub.add_parser(
        'drop-procedural-firing',
        help='Retire explicit-rule firing residue: drop procedural_rule_stats + '
             'strip trigger_condition (idempotent; dry-run by default).',
    )
    migrate_drop_firing_p.add_argument(
        '--apply',
        action='store_true',
        help='Write changes (default: dry-run census).',
    )
    migrate_drop_firing_p.set_defaults(migrate_func=_cmd_migrate_drop_procedural_firing)
    _finalize_help_surface(migrate_sub, show_dev, _MIGRATE_COMMAND_VISIBILITY)

    # `runtime` is a top-level verb with sub-subcommands, mirroring `migrate`'s
    # set_defaults(migrate_func=...) dispatch indirection via
    # set_defaults(runtime_func=...). Direct-imported from runtime_commands
    # (not routed through cli/__init__.py) so building this parser never
    # touches the shared cli package init sequence.
    from daecore.cli.runtime_commands import (
        cmd_runtime_rollback as _cmd_runtime_rollback,
    )
    from daecore.cli.runtime_commands import (
        cmd_runtime_versions as _cmd_runtime_versions,
    )
    runtime_p = sub.add_parser(
        'runtime',
        help='Inspect or roll back side-by-side runtime targets '
             '(the versions `daecore update` installs under ~/.daecore/runtime/)',
    )
    runtime_sub = runtime_p.add_subparsers(dest='runtime_cmd', required=True)
    runtime_rollback_p = runtime_sub.add_parser(
        'rollback',
        help='Flip the active runtime back to the previously-installed target',
    )
    runtime_rollback_p.set_defaults(runtime_func=_cmd_runtime_rollback)
    runtime_versions_p = runtime_sub.add_parser(
        'versions',
        help='List installed side-by-side runtime targets and recent update history',
    )
    runtime_versions_p.set_defaults(runtime_func=_cmd_runtime_versions)

    maintain_p = sub.add_parser(
        'maintain',
        help=_help_for(
            'maintain',
            'Agent-facing memory maintenance report; safe writes require --apply-safe',
        ),
    )
    maintain_p.add_argument('--format', choices=['markdown', 'json'], default='markdown')
    maintain_p.add_argument(
        '--apply-safe',
        action='store_true',
        help='Write generated maintenance artifacts only; never edits source docs',
    )
    maintain_p.add_argument(
        '--candidate-limit',
        type=int,
        default=20,
        help='Max golden-set candidates to append when --apply-safe is used',
    )
    maintain_p.add_argument(
        '--query-limit',
        type=int,
        default=500,
        help='Recent query-log entries to inspect for usage-driven maintenance',
    )
    maintain_p.add_argument(
        '--candidate-stale-days',
        type=int,
        default=30,
        help='Expire candidate rows older than this when confidence is low',
    )
    maintain_p.add_argument(
        '--candidate-min-keep-confidence',
        type=float,
        default=0.5,
        help='Keep repeated candidates at or above this confidence',
    )
    maintain_p.add_argument(
        '--candidate-hygiene-limit',
        type=int,
        default=5000,
        help='Max eval-candidate rows to inspect for hygiene',
    )
    maintain_p.add_argument(
        '--fail-on-error',
        action='store_true',
        help='Exit 2 when report contains error-severity issues',
    )

    _finalize_help_surface(sub, show_dev, _TOP_LEVEL_VISIBILITY)
    return parser


def _cmd_anchor(args) -> int:
    from daecore import cli as _cli
    if args.anchor_cmd == 'export':
        return _cli.cmd_anchor_export(args)
    raise SystemExit(f'unknown anchor subcommand: {args.anchor_cmd}')


def _cmd_archon(args) -> int:
    from daecore import cli as _cli
    if args.archon_cmd == 'log':
        return _cli.cmd_archon_log(args)
    raise SystemExit(f'unknown archon subcommand: {args.archon_cmd}')


def _cmd_breach(args) -> int:
    from daecore import cli as _cli
    if args.breach_cmd == 'status':
        return _cli.cmd_breach_status(args)
    if args.breach_cmd == 'acknowledge':
        return _cli.cmd_breach_acknowledge(args)
    raise SystemExit(f'unknown breach subcommand: {args.breach_cmd}')


def _cmd_feedback(args) -> int:
    from daecore import cli as _cli
    if args.feedback_cmd == 'submit':
        return _cli.cmd_feedback_submit(args)
    if args.feedback_cmd == 'list':
        return _cli.cmd_feedback_list(args)
    raise SystemExit(f'unknown feedback subcommand: {args.feedback_cmd}')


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

    # `migrate`/`migrate-to-encrypted` bind by direct module reference (not
    # re-exported via daecore.cli). `migrate-to-encrypted` flips a home onto the
    # SQLCipher backend by writing the per-home marker MemoryStore consults;
    # distinct from the nested `migrate schema-v2` record-level bump.
    from daecore.cli.migrate_commands import (
        cmd_migrate_to_encrypted as _cmd_migrate_to_encrypted,
    )
    from daecore.cli.migration_v2_commands import cmd_migrate as _cmd_migrate
    from daecore.cli.runtime_commands import cmd_runtime as _cmd_runtime
    from daecore.cli.schema_commands import cmd_migrate_schema as _cmd_migrate_schema
    return {
        'refresh': _cli.cmd_refresh,
        'absorb': _cli.cmd_absorb,
        'discover': _cli.cmd_discover,
        'use': _cli.cmd_use,
        'search': _cli.cmd_search,
        'hosts': _cli.cmd_hosts,
        'relocate-home': _cli.cmd_relocate_home,
        'stats': _cli.cmd_stats,
        'oci-report': _cli.cmd_oci_report,
        'routing-report': _cli.cmd_routing_report,
        'observability': _cmd_observability,
        'prune': _cli.cmd_prune,
        'warm': _cli.cmd_warm,
        'export': _cli.cmd_export,
        'import': _cli.cmd_import,
        'backup': _cli.cmd_backup,
        'restore': _cli.cmd_restore,
        'inspect': _cli.cmd_inspect,
        'forget': _cli.cmd_forget,
        'recover': _cli.cmd_recover,
        'setup': _cli.cmd_setup,
        'install': _cli.cmd_install,
        'uninstall': _cli.cmd_uninstall,
        'disable': _cli.cmd_disable,
        'enable': _cli.cmd_enable,
        'version': _cli.cmd_version,
        'update': _cli.cmd_update,
        'reconcile': _cli.cmd_reconcile,
        'restart': _cli.cmd_restart,
        'status': _cli.cmd_status,
        'doctor': _cli.cmd_doctor,
        'info': _cli.cmd_info,
        'verify-events': _cli.cmd_verify_events,
        'verify-chain': _cli.cmd_verify_chain,
        'verify-inclusion': _cli.cmd_verify_inclusion,
        'verify-checkpoint': _cli.cmd_verify_checkpoint,
        'anchor': _cmd_anchor,
        'archon': _cmd_archon,
        'breach': _cmd_breach,
        'feedback': _cmd_feedback,
        'serve': _cli.cmd_serve,
        'ui': _cli.cmd_ui,
        'explain': _cli.cmd_explain,
        'remember': _cli.cmd_remember,
        'reclassify': _cli.cmd_reclassify,
        'brief': _cli.cmd_brief,
        'memory': _cli.cmd_memory,
        'correction': _cli.cmd_correction,
        'maintain': _cli.cmd_maintain,
        'migrate': _cmd_migrate,
        'migrate-to-encrypted': _cmd_migrate_to_encrypted,
        'migrate-schema': _cmd_migrate_schema,
        'runtime': _cmd_runtime,
    }


def main():
    """CLI entry: the global exception boundary around dispatch (C8).

    A raw traceback reaching an operator is a defect: unexpected exceptions
    render one crash frame (type + message + log pointer) with the full
    traceback available under ``--debug`` / ``DAECORE_DEBUG=1``; Ctrl-C
    renders ``‒ aborted`` and exits 130. ``SystemExit`` passes through —
    argparse usage errors (2) and verb return codes own their meaning.
    """
    from daecore.cli import exit_codes
    debug = _debug_enabled()
    if '--debug' in sys.argv[1:]:
        # Consumed here, pre-parse, so the flag also works on the delegated
        # setup/install path whose own parsers do not know it.
        sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a != '--debug']
    try:
        rc = _dispatch()
    except KeyboardInterrupt:
        from daecore import term
        term.aborted(stream=sys.stderr)
        rc = exit_codes.INTERRUPTED
    except SystemExit:
        raise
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
    return '--debug' in sys.argv[1:]


def _write_crash_log(exc: BaseException) -> str | None:
    """Persist the full traceback so the crash frame's log pointer is real.

    Best-effort: a failure to write must never mask the original error.
    """
    try:
        import traceback

        from daecore.paths import home
        path = home() / 'cli-crash.log'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a', encoding='utf-8') as fh:
            fh.write(f'\n--- {type(exc).__name__}: {exc} | argv: {sys.argv[1:]} ---\n')
            traceback.print_exception(exc, file=fh)
        return str(path)
    except Exception:  # noqa: BLE001
        return None


def _dispatch() -> int:
    from daecore import cli as _cli
    # `setup` and `install` own their own argparse surface (in
    # `daecore.setup.cli` and `daecore.setup.install`). Short-circuit before the
    # top-level parser so their flags can't be eaten as unknown args.
    delegated = _cli._delegated_subcommand_from_argv(sys.argv[1:])
    if delegated is not None:
        command, config_path = delegated
        delegated_args = argparse.Namespace(config=config_path)
        # setup/install are daecore activities too: fire the same due-forget
        # sweep the generic path runs below, so a forget that came due while the
        # daemon was down executes on the next invocation of ANY kind (the
        # delegated early-return would otherwise skip it). Watermark-gated +
        # fail-soft, so it is a swallowed no-op on a storeless fresh install.
        _maybe_autonomous_forget_sweep(delegated_args)
        if command == 'setup':
            return _cli.cmd_setup(delegated_args)
        return _cli.cmd_install(delegated_args)
    parser = build_parser()
    args = parser.parse_args()
    _maybe_autonomous_forget_sweep(args)
    handler = _build_command_handlers()[args.cmd]
    return handler(args)


def _maybe_autonomous_forget_sweep(args) -> None:
    """Fire a due-forget sweep on CLI activation — best-effort, synchronous.

    Any daecore CLI invocation is an activation opportunity: a forget that
    came due while the daemon was down should execute on the next command of
    any kind. Each CLI run is a fresh interpreter, so there is no in-process
    throttle to lean on — the per-invocation watermark read (a tiny JSONL) is
    the gate, and ``maybe_sweep_due`` skips the store open entirely when
    nothing is due.

    Skipped for the ``forget`` subcommand itself: ``forget --execute-due``
    already runs the sweep as an operator action, and the other forget
    subcommands (status/cancel/schedule) should not trigger a surprise
    autonomous deletion in the same breath. Never raises into command
    dispatch.
    """
    if getattr(args, 'cmd', None) == 'forget':
        return
    try:
        from daecore.cli.common import _load_config
        from daecore.memory.forget import maybe_sweep_due

        maybe_sweep_due(_load_config(args), trigger='autonomous')
    except Exception:  # noqa: BLE001 — CLI dispatch must survive a forget hiccup
        pass

