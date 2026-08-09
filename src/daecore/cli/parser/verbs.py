"""Standalone top-level verb wiring, in top-level registration-order segments."""
from __future__ import annotations

from daecore.cli.parser.visibility import _help_for, _unstable_json_help


def _wire_workspace_verbs(sub):
    """Indexing & workspace intake: refresh, absorb, discover, use."""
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


def _wire_lifecycle_verbs(sub):
    """Install lifecycle & host wiring: setup, install, uninstall, disable."""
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
        description=(
            'Install and activate the newest runtime side-by-side, refresh '
            'host templates, and restart the daemon. Pending data '
            'migration (schema/embedder/classifier fingerprint drift) is '
            'detected with its owning command. Update never rebuilds the index '
            'or restamps memory itself and exits 3 while either is owed.'
        ),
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
             'up to date, 3 when an update or data migration is pending.',
    )
    update_p.add_argument(
        '--full', action='store_true', dest='full',
        help='Rebuild the runtime even when the code is already current, '
             'replacing an existing non-active target of the same version. '
             'Every update builds a fresh side-by-side venv either way.',
    )
    update_p.add_argument(
        '--accelerator', choices=('cuda', 'dml', 'cpu'),
        help='Switch the runtime\'s ONNX accelerator: builds a fresh runtime '
             'with the named flavor, verifies the provider actually serves, '
             'and flips atomically. Without this flag the current flavor '
             'carries over. cuda and dml both serve the registered reranker.',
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
        help='Skip warming the new runtime\'s models. Default warms them so '
             'the first post-update workload does not ambush a cold model; '
             'models otherwise warm on first use.',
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
    doctor_p.add_argument(
        '--project-root',
        help='Project root for setup-layer remediations (defaults to CWD).',
    )


def _wire_daemon_verbs(sub):
    """Daemon & console & ad-hoc search: serve, console, search."""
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


def _wire_memory_root_verbs(sub):
    """Memory root verbs: remember, brief."""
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
