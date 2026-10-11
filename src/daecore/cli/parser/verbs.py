"""Standalone top-level verb wiring, in top-level registration-order segments."""
from __future__ import annotations

import argparse


def _tcp_port(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError('port must be between 1 and 65535')
    return port




def _wire_workspace_verbs(sub):
    """Indexing & workspace intake: sync, refresh, absorb."""
    sync_p = sub.add_parser(
        'sync',
        help='Catch up sources or control automatic syncing',
        description='Catch up sources or control automatic syncing.',
    )
    sync_p.add_argument(
        'sync_action',
        nargs='?',
        metavar='connect|disconnect',
        help='Connect or disconnect an agent memory source',
    )
    sync_p.add_argument(
        'source_ref',
        nargs='?',
        metavar='SOURCE',
        help='exact displayed source_ref for connect or disconnect',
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
    sync_p.set_defaults(sync_mode='manual')
    sync_p.add_argument(
        '--json',
        action='store_true',
        help='emit one stable versioned JSON result',
    )
    sync_p.add_argument(
        '--dry-run',
        action='store_true',
        help='show the connect or disconnect plan without writing',
    )
    sync_p.add_argument(
        '--yes',
        action='store_true',
        help='approve the displayed connect or disconnect plan without prompting',
    )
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
    refresh_p.add_argument(
        '--cold',
        action='store_true',
        help=(
            'force a from-scratch full-index build: do not resume an unserved '
            'candidate or reuse cached classifier facets, corpus vectors, or '
            'memory vectors. Requires --all'
        ),
    )
    refresh_p.add_argument(
        '--all',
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
        help='Review, register, and index a workspace in the shared index',
    )
    absorb_p.add_argument(
        'path',
        nargs='?',
        help='Workspace root to register (default: the current directory)',
    )
    absorb_p.add_argument('--dry-run', action='store_true', help='Preview registration and file decisions without making changes')
    absorb_p.add_argument('--json', action='store_true', help='Emit a versioned result; applying changes requires --yes')
    absorb_p.add_argument(
        '--yes',
        action='store_true',
        help='Approve the displayed registration-and-index plan without prompting',
    )
    absorb_p.add_argument(
        '--reattach',
        metavar='WORKSPACE',
        help=(
            'Move an existing workspace to this path, preserving its identity '
            'and source references'
        ),
    )
    unregister_p = sub.add_parser(
        'unregister',
        help="Remove a workspace's indexed file content from Daecore; keep saved memories",
    )
    unregister_p.add_argument('workspace', metavar='WORKSPACE', help='Exact workspace name')
    unregister_p.add_argument('--yes', action='store_true', help='Approve removal without prompting')
    unregister_p.add_argument('--cancel', action='store_true', help='Cancel a pending removal before it commits')
    unregister_p.add_argument('--json', action='store_true', help='Emit a versioned JSON result')
    unregister_p.add_argument('--dry-run', action='store_true', help='Preview indexed file removal without making changes')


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
        help='Remove this Daecore installation while preserving memory',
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
    disable_p = sub.add_parser(
        'disable',
        help='Disable Daecore entirely, or disable one workspace',
        description=(
            'Without a workspace, hold the whole installation off: the MCP '
            'server refuses work and the daemon stops. With a '
            'workspace (name, or NAME@SUFFIX when names collide), disable only that '
            'workspace: it leaves recall, indexing, and watching as '
            'though it were not registered until re-enabled.'
        ),
    )
    disable_p.add_argument(
        'workspace',
        nargs='?',
        help='Registered workspace (name or NAME@SUFFIX) to disable; '
             'omit to disable the whole installation.',
    )
    disable_p.add_argument(
        '--reason',
        help='Optional reason recorded in the sentinel file (for status output).',
    )


def _wire_versioning_verbs(sub):
    """Versioning, update, daemon restart & diagnostics: version, update,
    restart, enable, status, doctor."""
    sub.add_parser(
        'version',
        help='Print the active version',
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
        '--accelerator', choices=('auto', 'cuda', 'vulkan', 'cpu'),
        help='Change the execution profile: auto re-resolves the supported '
             'profile for this machine; cuda/vulkan/cpu select one explicitly. '
             'The candidate runtime is built, provider-verified, and its '
             'models prepared before activation. Update rebuilds incompatible '
             'vectors and verifies convergence before completing. Without this '
             'flag the recorded mode is preserved.',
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
             'or profile-state repair; otherwise the classifier stays '
             'unavailable until models are prepared (`daecore doctor` names '
             'the exact recovery command).',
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
            'disable sentinel, then restart and verify the daemon even if already enabled). With a workspace '
            '(name, or NAME@SUFFIX when names collide), re-enable that workspace: a '
            'running daemon rescans it to catch up file changes; without one, '
            'the next daemon start sweeps it, or run `daecore refresh` there.'
        ),
    )
    enable_p.add_argument(
        'workspace',
        nargs='?',
        help='Registered workspace (name or NAME@SUFFIX) to enable; '
             'omit to enable the whole installation.',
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
    status_p.set_defaults(_skip_autonomous_housekeeping=True)
    status_p.add_argument('--watch', action='store_true',
                          help='Watch until Ctrl-C; stopping this view leaves ongoing work running')
    status_p.add_argument('-v', '--verbose', action='store_true', help='Show the full storage breakdown')

    sources_p = sub.add_parser('sources', help='Show connected sources and stored file decisions')
    sources_p.add_argument('-w', '--workspace', help='Workspace name or NAME@SUFFIX (default: all workspaces)')
    detail = sources_p.add_mutually_exclusive_group()
    detail.add_argument('--path', help='Explain a stored file decision; relative to cwd, or the root with -w')
    detail.add_argument('--all', action='store_true', help='Show every stored file decision; requires -w WORKSPACE')
    sources_p.add_argument('--json', action='store_true', help='Emit a versioned source snapshot')
    sources_p.add_argument('-v', '--verbose', action='store_true', help='Include classifier evidence')
    sources_p.set_defaults(_skip_autonomous_housekeeping=True)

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
        help='Show every check and its evidence',
    )
    doctor_p.set_defaults(_skip_autonomous_housekeeping=True)


def _wire_daemon_verbs(sub):
    """Daemon and ad-hoc search: serve, search."""
    serve_p = sub.add_parser(
        'serve',
        help=(
            'Run the Daecore MCP server as a long-lived HTTP daemon on localhost. '
            'Multiple MCP-aware clients (Claude Code, Codex, Cursor, …) can then share '
            'one warm model load and one index instead of paying per-spawn cold-start.'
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
        '--port', type=_tcp_port, default=7424,
        help='Bind port (default: 7424; 1024 + 0x1A30 = "daecore" mnemonic).',
    )
    serve_p.add_argument(
        '--pidfile',
        help=(
            'Override pidfile location (default: $DAECORE_HOME/daemon.pid '
            'or ~/.daecore/daemon.pid). The pidfile is the versioned daemon '
            'identity record launchers probe + verify before spawning.'
        ),
    )
    serve_p.add_argument(
        '--allow-remote', action='store_true',
        help=(
            'Allow --host outside localhost; unsafe on untrusted networks — '
            'Daecore uses local-user trust and unencrypted HTTP. Use only on '
            'trusted dev networks for cross-machine experimentation.'
        ),
    )

    search_p = sub.add_parser(
        'search',
        help='Search corpus and memory through the daemon',
        description=(
            'Search the same fused corpus-and-memory relevance order agent '
            'recall uses, or inspect one exact result reference.'
        ),
    )
    search_p.add_argument('query', nargs='?', help='Natural-language search query')
    search_p.add_argument(
        '--inspect',
        metavar='REF',
        help='Inspect one exact mem_, imp_, or corp_ result reference',
    )
    from daecore.retrieval.presentation import FOCUS_VALUES
    search_p.add_argument('--focus', choices=FOCUS_VALUES, default=None, help='Highlight a role without changing result order')
    search_scope = search_p.add_mutually_exclusive_group()
    search_scope.add_argument(
        '-w', '--workspace', action='append',
        help='Search corpus from one workspace (name or NAME@SUFFIX)',
    )
    search_scope.add_argument(
        '--all',
        dest='all_workspaces',
        action='store_true',
        help='Search corpus from all enabled workspaces',
    )
    search_p.add_argument(
        '--type',
        dest='result_type',
        choices=('memory', 'corpus'),
        help='Restrict results to memory or corpus',
    )
    search_p.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Show the served request and exact ranking identity',
    )
    search_p.add_argument(
        '--json',
        action='store_true',
        help='Emit the versioned machine-readable result',
    )
    search_p.add_argument(
        '--include-bodies',
        action='store_true',
        help='With --inspect, include exact predecessor and successor bodies',
    )
    search_p.add_argument(
        '--cursor',
        help='With --inspect, continue a retained event page',
    )
    search_p.set_defaults(_skip_autonomous_housekeeping=True)


def _wire_memory_root_verbs(sub):
    """Memory root verbs: remember, forget."""
    remember_p = sub.add_parser(
        'remember',
        help='Keep information available across future sessions',
    )
    remember_p.add_argument(
        'content',
        nargs='?',
        metavar='TEXT',
        help='text to keep; omit only when standard input is redirected',
    )
    remember_p.add_argument(
        '--json', action='store_true',
        help='Emit one stable versioned JSON result',
    )

    forget_p = sub.add_parser(
        'forget',
        help='Permanently erase owned memory after a 24-hour undo window',
        description=(
            'Schedule permanent erasure of Daecore-owned memory: one exact '
            'mem_ reference (with its superseded revision history), every '
            'owned memory attributed to one workspace, a --filter, or --all. '
            'Selected memories include all older revisions, never newer replacements. Every '
            'request waits a fixed 24 hours and can be undone until '
            'execution begins; once executed, Daecore prevents its own '
            'restore, import, replay, and rebuild paths from reviving the '
            'erased memory, and no recovery command exists. Imported and '
            'corpus evidence are source-owned and are refused here. '
            'For corrections, supersede the memory instead. Copies outside Daecore are unaffected.'
        ),
    )
    # `status` and `undo` are reserved action words on the same leaf; the
    # typed mem_ namespace guarantees a memory reference can never collide
    # with them.
    forget_p.add_argument(
        'target',
        nargs='?',
        metavar='MEM_REF|status|undo',
        help=(
            'an exact or abbreviated owned mem_ reference to erase, or the '
            'action word `status` / `undo`'
        ),
    )
    forget_p.add_argument(
        'request',
        nargs='?',
        metavar='REQUEST',
        help='request id: optional filter for `status`, required for `undo`',
    )
    forget_p.add_argument(
        '--workspace',
        help=(
            'erase every owned memory attributed to this workspace '
            '(name, NAME@SUFFIX, or a retained origin ID after removal)'
        ),
    )
    forget_p.add_argument(
        '--all',
        action='store_true',
        help='erase the complete owned-memory population',
    )
    forget_p.add_argument(
        '--filter', metavar='JSON|@FILE',
        help='select owned memory with fetch_stats filters; current revisions by default, no link filters',
    )
    forget_p.add_argument('--dry-run', action='store_true', help='preview the exact impact without scheduling erasure')
    forget_p.add_argument(
        '--yes',
        action='store_true',
        help=(
            'approve the displayed impact without the interactive typed '
            'confirmation; the 24-hour wait still applies'
        ),
    )
    forget_p.add_argument(
        '--json',
        action='store_true',
        help=(
            'emit one stable versioned JSON result; scheduling additionally '
            'requires --yes because machine output never implies approval'
        ),
    )
