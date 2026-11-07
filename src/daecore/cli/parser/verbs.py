"""Standalone top-level verb wiring, in top-level registration-order segments."""
from __future__ import annotations

import argparse

from daecore.cli.machine import JSON_RESULT_HELP


def _tcp_port(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError('port must be between 1 and 65535')
    return port




def _wire_workspace_verbs(sub):
    """Sync, exact index recovery and workspace membership."""
    sync_p = sub.add_parser(
        'sync',
        help='Catch up sources or control automatic syncing',
        examples=('daecore sync', 'daecore sync --auto', 'daecore sync connect SOURCE --dry-run'),
        epilog='Exit codes: 0 complete; 1 failed; 3 catch-up required; 4 partly complete; 130 interrupted',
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
        help='Source reference exactly as `daecore sources -v` shows it',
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
        help='Turn off automatic source synchronization; Daecore keeps running',
    )
    sync_p.set_defaults(sync_mode='manual')
    sync_p.add_argument(
        '--dry-run',
        action='store_true',
        help='Preview the connect or disconnect plan without making changes',
    )
    sync_p.add_argument(
        '--yes',
        action='store_true',
        help='Approve the resolved changes without prompting',
    )
    sync_p.add_argument(
        '--json',
        action='store_true',
        help=JSON_RESULT_HELP,
    )
    refresh_p = sub.add_parser(
        'refresh',
        help='Rebuild the index from workspace files',
        description=(
            'Rebuild the index from workspace files and switch to it in one '
            'step. Only the current workspace is refreshed unless you pass '
            '--all. Unchanged work is reused, and an interrupted refresh '
            'resumes automatically.'
        ),
    )
    refresh_p.add_argument(
        '--cold',
        action='store_true',
        help='Rebuild everything from scratch without reusing earlier work; requires --all',
    )
    refresh_p.add_argument(
        '--all',
        dest='rebuild_global',
        action='store_true',
        help='Refresh every registered workspace, not only the current one',
    )
    add_p = sub.add_parser(
        'add',
        help="Add a workspace's files to Daecore",
        examples=('daecore add .', 'daecore add ../notes --dry-run', 'daecore add ../notes --yes'),
        epilog='Exit codes: 0 complete; 1 failed; 4 workspace registered but indexing incomplete',
    )
    add_p.add_argument(
        'path',
        nargs='?',
        help='Workspace root to register (default: the current directory)',
    )
    add_p.add_argument(
        '--reattach',
        metavar='WORKSPACE',
        help=(
            'Move an existing workspace to this path, preserving its identity '
            'and source references'
        ),
    )
    add_p.add_argument('--dry-run', action='store_true', help='Preview registration and file decisions without making changes')
    add_p.add_argument(
        '--yes',
        action='store_true',
        help='Approve the resolved changes without prompting',
    )
    add_p.add_argument('--json', action='store_true', help=JSON_RESULT_HELP + '; applying changes requires --yes')
    remove_p = sub.add_parser(
        'remove',
        help="Remove a workspace's files from Daecore; keep saved memories",
        description=("Remove a workspace's files from Daecore and stop syncing it. "
                     'Saved memories keep their source details; the files on disk are untouched.'),
    )
    remove_p.add_argument('workspace', metavar='WORKSPACE', help='Exact workspace name')
    remove_p.add_argument('--cancel', action='store_true', help='Cancel a pending removal before it commits')
    remove_p.add_argument('--dry-run', action='store_true', help='Preview indexed file removal without making changes')
    remove_p.add_argument('--yes', action='store_true', help='Approve the resolved changes without prompting')
    remove_p.add_argument('--json', action='store_true', help=JSON_RESULT_HELP)


def _wire_lifecycle_verbs(sub):
    """Installation lifecycle and host wiring: setup, uninstall, relocate, disable."""
    sub.add_parser(
        'setup',
        help='Set up Daecore for your AI agents',
        add_help=False,
    )
    uninstall_p = sub.add_parser(
        'uninstall',
        help='Remove this Daecore installation while preserving memory',
    )
    uninstall_p.add_argument(
        '--purge',
        action='store_true',
        help='Remove everything, memory included: the store, index, configuration '
             'and the rest of `~/.daecore/`. Interactive use asks you to type PURGE; '
             'unattended use needs --yes --confirm-purge PURGE',
    )
    uninstall_p.add_argument(
        '--confirm-purge',
        metavar='PURGE',
        help=(
            'Typed purge intent for unattended use; valid only with --yes and '
            'the exact value PURGE'
        ),
    )
    uninstall_p.add_argument(
        '--dry-run',
        action='store_true',
        help='Preview what would be removed without making changes',
    )
    uninstall_p.add_argument(
        '--yes',
        action='store_true',
        help=(
            'Approve the resolved changes without prompting; purge also '
            'needs --confirm-purge PURGE'
        ),
    )
    relocate_p = sub.add_parser(
        'relocate',
        help='Move the active Daecore home to a local-only path',
    )
    relocate_p.add_argument('--to', required=True, metavar='PATH', help='New Daecore home path')
    relocate_p.add_argument(
        '--dry-run', action='store_true',
        help='Preview the move without making changes',
    )
    relocate_p.add_argument(
        '--yes', action='store_true',
        help='Approve the resolved changes without prompting',
    )
    relocate_p.add_argument(
        '--json', action='store_true',
        help=JSON_RESULT_HELP + '; moving also requires --yes',
    )
    disable_p = sub.add_parser(
        'disable',
        help='Disable Daecore entirely, or disable one workspace',
        description=(
            'Without a workspace, turn Daecore off: the MCP server refuses work '
            'and Daecore stops. With a workspace (name, or NAME@SUFFIX when names '
            'collide), turn off only that workspace: recall, indexing and watching '
            'skip it until it is enabled again.'
        ),
    )
    disable_p.add_argument(
        'workspace',
        nargs='?',
        help='Registered workspace (name or NAME@SUFFIX) to disable; '
             'omit to disable the whole installation',
    )


def _wire_versioning_verbs(sub):
    """Update, daemon restart & diagnostics: update,
    restart, enable, status, doctor."""
    update_p = sub.add_parser(
        'update',
        help='Update Daecore, or repair the current version',
        examples=('daecore update', 'daecore update --models'),
        description=(
            'Install the newest stable release, or a local source tree with '
            '--source. The new runtime is installed beside the current one; '
            'update then refreshes agent connections, finishes any index '
            'rebuild it needs, verifies the result and restarts Daecore. It '
            'reuses earlier work and never starts a '
            'from-scratch rebuild on its own. With --models it only repairs the '
            "installed version's models."
        ),
    )
    update_p.add_argument(
        '--source', metavar='PATH',
        help='Install from a local source tree instead of the published package',
    )
    # The launcher's handover names the plan it wrote; people never type this.
    update_p.add_argument('--handover', metavar='PLAN', help=argparse.SUPPRESS)
    update_p.add_argument(
        '--no-restart', action='store_true', dest='no_restart',
        help='Leave Daecore stopped after a successful update; by default it '
             'restarts so the new version serves right away. For CI and headless runs',
    )
    update_p.add_argument(
        '--models', action='store_true',
        help="Only repair the installed version's models: download missing or "
             'damaged files and test each model. With GPU acceleration a running '
             'Daecore stops for the repair and then starts again. Not allowed '
             'with --source or --skip-models',
    )
    update_p.add_argument('--classifier', choices=('install', 'remove'),
                          help='Install or remove optional classifier labels and tools; requires --models')
    update_p.add_argument('--yes', action='store_true', help='Approve classifier removal without prompting')
    update_p.add_argument(
        '--skip-models', action='store_true', dest='skip_models',
        help='Skip downloading and verifying models until daecore update '
             '--models prepares them. Not allowed with an accelerator '
             'change or profile repair',
    )
    sub.add_parser(
        'restart',
        help='Restart Daecore so settings read at start take effect',
        description=(
            'Replace the running Daecore with a fresh start, so settings that '
            'apply at the next start take effect. Connected agents stay '
            'attached. Starts Daecore if it is stopped; if Daecore is disabled, '
            'follow the reported `daecore enable` command first.'
        ),
    )

    enable_p = sub.add_parser(
        'enable',
        help='Re-enable Daecore entirely, or enable one workspace',
        description=(
            'Without a workspace, turn Daecore back on: remove the disabled '
            'state, then restart and verify Daecore even if it was already on. '
            'With a workspace (name, or NAME@SUFFIX when names collide), turn '
            'that workspace back on. With automatic sync on, Daecore catches up '
            'its file changes while it runs or at its next start; otherwise run '
            '`daecore sync`.'
        ),
    )
    enable_p.add_argument(
        'workspace',
        nargs='?',
        help='Registered workspace (name or NAME@SUFFIX) to enable; '
             'omit to enable the whole installation',
    )

    status_p = sub.add_parser(
        'status',
        # The root help row points to -v; the verb's own help lists it.
        help='Show installation and workspace status; -v for details',
        description='Show installation and workspace status',
        examples=('daecore status', 'daecore status -v', 'daecore status --watch'),
    )
    status_p.set_defaults(_skip_autonomous_housekeeping=True)
    status_p.add_argument('--watch', action='store_true',
                          help='Watch until Ctrl-C; stopping this view leaves ongoing work running')
    status_p.add_argument('-v', '--verbose', action='store_true',
                          help='Also show models, memory and disk use, tool use and retained files')
    status_p.add_argument(
        '--json',
        action='store_true',
        help=JSON_RESULT_HELP + '; --watch emits one object per changed state',
    )

    sources_p = sub.add_parser('sources', help='Show connected sources and stored file decisions')
    sources_p.add_argument('-w', '--workspace', help='Workspace name or NAME@SUFFIX (default: all workspaces)')
    detail = sources_p.add_mutually_exclusive_group()
    detail.add_argument('--path', help='Explain a stored file decision; relative to cwd, or the root with -w')
    detail.add_argument('--all', action='store_true', help='Show every stored file decision; requires -w WORKSPACE')
    sources_p.add_argument('-v', '--verbose', action='store_true', help='Include folders and the evidence behind file decisions')
    sources_p.add_argument('--json', action='store_true', help=JSON_RESULT_HELP)
    sources_p.set_defaults(_skip_autonomous_housekeeping=True)

    # --- Diagnostics ----------------------------------------------------------
    doctor_p = sub.add_parser(
        'doctor',
        help='Check that Daecore works: settings, models, storage, search, agent apps and backups',
        examples=('daecore doctor', 'daecore doctor -v', 'daecore doctor --json'),
        epilog='Exit codes: 0 checks completed without failure; 1 failed or incomplete; 130 interrupted',
    )
    doctor_p.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Show every check and when it ran',
    )
    doctor_p.add_argument(
        '--json',
        action='store_true',
        help=JSON_RESULT_HELP,
    )
    doctor_p.set_defaults(_skip_autonomous_housekeeping=True)


def _wire_daemon_verbs(sub, *, classifier_installed: bool = False):
    """Daemon and ad-hoc search: serve, search."""
    serve_p = sub.add_parser(
        'serve',
        help='Run the Daecore MCP server as a long-lived local HTTP service',
        description=(
            'Run the Daecore MCP server as a long-lived local HTTP service. MCP '
            'clients such as Claude Code, Codex and Cursor then share one warm '
            'model load and one index.'
        ),
    )
    serve_p.add_argument(
        '--host', default='127.0.0.1',
        help=(
            'Bind host (default: 127.0.0.1). Daecore is localhost-only by '
            'design; binding to a non-loopback interface would expose the memory '
            'store to the network. Use --allow-remote to override (unsafe)'
        ),
    )
    serve_p.add_argument(
        '--port', type=_tcp_port, default=None,
        help=(
            'Bind port (default: DAECORE_DAEMON_PORT, else [setup.daemon] '
            'port in daecore.toml, else 7424)'
        ),
    )
    serve_p.add_argument(
        '--pidfile',
        help=(
            'Override pidfile location (default: $DAECORE_HOME/daemon.pid '
            'or ~/.daecore/daemon.pid). The pidfile is the versioned Daecore '
            'identity record launchers check before starting it'
        ),
    )
    serve_p.add_argument(
        '--allow-remote', action='store_true',
        help=(
            'Allow --host outside localhost; unsafe on untrusted networks — '
            'Daecore uses pinned TLS and local-user trust. Use only on '
            'trusted development networks'
        ),
    )

    search_p = sub.add_parser(
        'search',
        help="Search your agents' memory and workspace files",
        examples=('daecore search "why was this approach chosen?"',
                  'daecore search "release checks" -w Atlas', 'daecore search --inspect MEM_ID'),
        description=(
            "Search memory and workspace files in the same order your agents' "
            'recall uses, or inspect one result'
        ),
    )
    search_p.add_argument('query', nargs='?', help='Natural-language search query')
    search_p.add_argument(
        '--inspect',
        metavar='REF',
        help='Inspect one exact mem_, imp_ or corp_ result, or a doc_ file or heading',
    )
    from daecore.classifier.labels import FOCUS_VALUES
    if classifier_installed:
        search_p.add_argument('--focus', choices=FOCUS_VALUES, default=None, help='Highlight a role without changing result order')
    search_scope = search_p.add_mutually_exclusive_group()
    search_scope.add_argument(
        '-w', '--workspace', action='append',
        help='Workspace name or NAME@SUFFIX; repeat to include more workspaces',
    )
    search_scope.add_argument(
        '--all',
        dest='all_workspaces',
        action='store_true',
        help='Search files from every enabled workspace',
    )
    search_p.add_argument(
        '--type',
        dest='result_type',
        metavar='TYPE',
        choices=('memory', 'corpus'),
        help='Show only memory, or only workspace files (corpus)',
    )
    search_p.add_argument(
        '--include-bodies',
        action='store_true',
        help='With --inspect, include the wording of every other memory in its correction history',
    )
    search_p.add_argument(
        '--cursor',
        help='With --inspect, continue a retained event page',
    )
    search_p.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Show the served request and exact ranking identity',
    )
    search_p.add_argument(
        '--json',
        action='store_true',
        help=JSON_RESULT_HELP,
    )
    search_p.set_defaults(_skip_autonomous_housekeeping=True)


def _wire_memory_root_verbs(sub):
    """Memory root verbs: remember, forget."""
    remember_p = sub.add_parser(
        'remember',
        help='Keep information available across future sessions',
        examples=('daecore remember "Verify the changed behavior before committing"',),
    )
    remember_p.add_argument(
        'content',
        nargs='?',
        metavar='TEXT',
        help='Text to keep; omit it to read standard input',
    )
    remember_p.add_argument(
        '--json', action='store_true',
        help=JSON_RESULT_HELP,
    )

    forget_p = sub.add_parser(
        'forget',
        help='Permanently erase owned memory after a 24-hour undo window',
        examples=('daecore forget MEM_ID --dry-run', 'daecore forget --filter "@filters.json" --dry-run',
                  'daecore forget status', 'daecore forget undo REQUEST'),
        description=(
            'Permanently erase memory Daecore owns: one memory by its mem_ '
            'reference, every memory from one --workspace, a --filter, or '
            '--all. Older revisions go with the memory; newer replacements stay '
            'unless selected. Each request waits 24 hours and can be undone '
            'until it runs; after that, nothing in Daecore can bring the memory '
            'back. Imported memories and workspace files belong to their '
            'sources and cannot be erased here; to fix a memory, correct it '
            'instead. Copies outside Daecore are not affected.'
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
            'A mem_ reference to erase (exact or abbreviated), or `status` / `undo`'
        ),
    )
    forget_p.add_argument(
        'request',
        nargs='?',
        metavar='REQUEST',
        help='Request ID: optional for `status`, required for `undo`',
    )
    forget_p.add_argument(
        '--workspace',
        help=(
            'Erase every memory from this workspace (name, NAME@SUFFIX, or its '
            'origin ID after removal)'
        ),
    )
    forget_p.add_argument(
        '--all',
        action='store_true',
        help='Erase all memory Daecore owns',
    )
    forget_p.add_argument(
        '--filter', metavar='JSON|@FILE',
        help=('Select memory with a fetch_stats JSON filter (no links or source_provider); '
              'current revisions only by default'),
    )
    forget_p.add_argument('--dry-run', action='store_true', help='Preview the exact impact without scheduling erasure')
    forget_p.add_argument(
        '--yes',
        action='store_true',
        help=(
            'Approve the resolved changes without prompting; '
            'the 24-hour wait still applies'
        ),
    )
    forget_p.add_argument(
        '--json',
        action='store_true',
        help=(
            JSON_RESULT_HELP + '; scheduling also requires --yes'
        ),
    )
