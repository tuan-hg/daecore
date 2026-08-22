"""Standalone top-level verb wiring, in top-level registration-order segments."""
from __future__ import annotations

import argparse

from daecore.cli.parser.visibility import (
    _help_for,
    _unstable_json_help,
)


def _wire_workspace_verbs(sub):
    """Indexing & workspace intake: sync, refresh, absorb, use."""
    sync_p = sub.add_parser(
        'sync',
        help='Synchronize registered sources and control automatic updates',
        description=(
            'Without a flag, reconcile every enabled registered workspace and '
            'every consented native-memory mirror. Automatic mode watches both '
            'families; turning it off leaves the daemon and MCP service running.'
        ),
    )
    sync_mode = sync_p.add_mutually_exclusive_group()
    sync_mode.add_argument(
        '--auto',
        dest='sync_mode',
        action='store_const',
        const='auto',
        help='Catch up every source, then enable automatic synchronization',
    )
    sync_mode.add_argument(
        '--off',
        dest='sync_mode',
        action='store_const',
        const='off',
        help='Turn off automatic source synchronization; keep the daemon running',
    )
    sync_mode.add_argument(
        '--status',
        dest='sync_mode',
        action='store_const',
        const='status',
        help='Show persisted policy and live corpus/native watcher state',
    )
    sync_p.set_defaults(sync_mode='manual')
    refresh_p = sub.add_parser(
        'refresh',
        help='Re-index source files',
        description=(
            'Build and atomically publish a new index generation from source '
            'files. The default refreshes only the current registered '
            'workspace; --all refreshes every registered workspace. Compatible '
            'classifier results and byte-identical vectors are reused, and an '
            'interrupted compatible candidate resumes automatically.'
        ),
    )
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
        '--all', '--global',
        dest='rebuild_global',
        action='store_true',
        help=(
            'refresh ALL registered workspaces (rebuild the full shared index). '
            'Without this flag, `refresh` re-indexes ONLY the current '
            '(cwd-resolved) workspace; if that workspace has not been absorbed it '
            'refuses and points you at `daecore absorb`'
        ),
    )
    refresh_p.add_argument(
        '--_complete-profile-transition',
        dest='_complete_profile_transition',
        action='store_true',
        help=argparse.SUPPRESS,
    )
    absorb_p = sub.add_parser(
        'absorb',
        help='Review, register, and index a workspace in the shared index',
    )
    absorb_p.add_argument(
        'path',
        nargs='?',
        help='Workspace root to register (default: the current directory)',
    )
    absorb_p.add_argument(
        '--yes',
        action='store_true',
        help='Approve the displayed registration-and-index plan without prompting',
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


def _wire_lifecycle_verbs(sub):
    """Install lifecycle & host wiring: setup, install, uninstall, disable."""
    sub.add_parser(
        'setup',
        help='Connect Daecore to supported agent hosts',
        add_help=False,
    )
    sub.add_parser(
        'install',
        help='Set up and verify Daecore in this workspace',
        add_help=False,
    )
    uninstall_p = sub.add_parser(
        'uninstall',
        help='Remove Daecore setup while preserving memory',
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
             'This includes the configuration authority.',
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
        help='Disable Daecore entirely, or disable one workspace',
        description=(
            'Without a workspace, hold the whole installation off: hooks and '
            'the MCP server stay silent and the daemon stops. With a '
            'workspace (registry id or display name), disable only that '
            'workspace: it leaves recall, indexing, watching, and hooks as '
            'though it were not registered until re-enabled.'
        ),
    )
    disable_p.add_argument(
        'workspace',
        nargs='?',
        help='Registered workspace (id or unique display name) to disable; '
             'omit to disable the whole installation.',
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


def _wire_versioning_verbs(sub):
    """Versioning, update, daemon restart & diagnostics: version, update,
    restart, enable, status, doctor."""
    sub.add_parser(
        'version',
        help='Print the installed version',
    )

    update_p = sub.add_parser(
        'update',
        help='Install, repair, or confirm the managed Daecore runtime',
        description=(
            'Check live for the newest stable release, or use an explicit local '
            'source tree. Install or repair the runtime side-by-side, refresh '
            'host templates, complete any required index rebuild or memory '
            'restamp, verify that the work converged, and restart the daemon. '
            'Update uses the normal cache-aware rebuild path and never chooses '
            'the clean-room --cold path on its own.'
        ),
    )
    update_p.add_argument(
        '--source',
        help='Install from a local source tree instead of the published package',
    )
    update_p.add_argument(
        '--accelerator', choices=('auto', 'cuda', 'dml', 'cpu'),
        help='Change the execution profile: auto re-resolves the supported '
             'profile for this machine; cuda/dml/cpu select one explicitly. '
             'The candidate runtime is built, provider-verified, and its '
             'models prepared BEFORE activation; a change that alters '
             'embedding compatibility stays pending until `daecore refresh` '
             'rebuilds the index. Without this flag the recorded '
             'profile is preserved.',
    )
    update_p.add_argument(
        '--no-restart', action='store_true', dest='no_restart',
        help='Do not restart the daemon after a successful update. Default is to '
             'restart so the new code is live immediately (connected hosts '
             'reattach through their relay on the next tool call); pass this in '
             'CI/headless runs where no daemon should be spawned.',
    )
    update_p.add_argument(
        '--skip-models', action='store_true', dest='skip_models',
        help='Skip preparing the new runtime\'s model bundles. Default '
             'prepares them so the first post-update workload does not ambush '
             'a cold download. This cannot be combined with a profile change '
             'or profile-state repair; otherwise the classifier remains '
             'unavailable until `models prepare` runs.',
    )
    sub.add_parser(
        'restart',
        help='Restart the daemon in place',
    )

    enable_p = sub.add_parser(
        'enable',
        help='Re-enable Daecore entirely, or enable one workspace',
        description=(
            'Without a workspace, restore the whole installation (removes the '
            'disable sentinel and starts the daemon). With a workspace '
            '(registry id or display name), re-enable that workspace: a '
            'running daemon rescans it to catch up file changes; without one, '
            'the next daemon start sweeps it, or run `daecore refresh` there.'
        ),
    )
    enable_p.add_argument(
        'workspace',
        nargs='?',
        help='Registered workspace (id or unique display name) to enable; '
             'omit to enable the whole installation.',
    )
    enable_p.add_argument(
        '--dry-run',
        action='store_true',
        help='Report what would happen without touching disk.',
    )

    status_p = sub.add_parser(
        'status',
        help='Show installation and workspace status',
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
        help='Check installation, workspace, and memory health',
    )
    doctor_p.add_argument(
        '--json',
        action='store_true',
        help='Emit a machine-readable doctor report',
    )
    doctor_p.add_argument(
        '--verbose',
        action='store_true',
        help='Show bounded evidence details for findings that need attention.',
    )
    doctor_mode = doctor_p.add_mutually_exclusive_group()
    doctor_mode.add_argument(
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
    doctor_mode.add_argument(
        '--deep',
        action='store_true',
        help=(
            'Run one complete installation-wide diagnostic campaign. '
            'Deep may use bounded scratch space and records durable evidence; '
            'it cannot be combined with --fix.'
        ),
    )
    doctor_p.add_argument(
        '--no-repair',
        action='store_true',
        help='For --deep, do not admit new repairs after the evidence receipt seals.',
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
    doctor_p.set_defaults(_skip_autonomous_housekeeping=True)


def _wire_daemon_verbs(sub):
    """Daemon and ad-hoc search: serve, search."""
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
            'in ~/.daecore/daecore.toml > this flag.'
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

    search_p = sub.add_parser('search', help='Ad-hoc retrieval query')
    search_p.add_argument('query')
    search_p.add_argument('--source', help='Restrict to one source by name')
    search_p.add_argument('--pipeline', choices=['dense', 'hybrid'], default='hybrid')
    search_p.add_argument('--top-k', type=int, default=5)
    search_p.add_argument('--threshold', type=float, default=0.30)


def _wire_memory_root_verbs(sub):
    """Memory root verbs: remember."""
    remember_p = sub.add_parser(
        'remember',
        help='Write or reinforce generated memory',
    )
    remember_p.add_argument('content')
    remember_p.add_argument(
        '--tier', choices=['short', 'long'], default=None,
        help='explicit revision-scoped tier pin; an omitted tier leaves the '
             'record in automatic mode, effectively short and active',
    )
    remember_p.add_argument('--source', default='agent')
    remember_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help(),
    )
