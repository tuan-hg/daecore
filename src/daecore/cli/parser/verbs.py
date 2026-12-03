"""Standalone top-level verb wiring, in top-level registration-order segments."""
from __future__ import annotations

import argparse

from daecore.cli.machine import JSON_RESULT_HELP
from daecore.command_help import page, summary


def _tcp_port(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError('port must be between 1 and 65535')
    return port


def _command(sub, name: str):
    """Register a command with its summary, notes, examples and exit codes."""
    return sub.add_parser(name, help=summary(name), **page(name))


def _workspace_option(parser, help: str, **kwargs):  # noqa: A002 - argparse's own keyword
    """The one spelling of the workspace selector: ``-w, --workspace WORKSPACE``."""
    return parser.add_argument('-w', '--workspace', metavar='WORKSPACE', help=help, **kwargs)


def _wire_workspace_verbs(sub):
    """Sync, exact index recovery and workspace membership."""
    sync_p = _command(sub, 'sync')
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
    refresh_p = _command(sub, 'refresh')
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
    add_p = _command(sub, 'add')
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
    remove_p = _command(sub, 'remove')
    remove_p.add_argument('workspace', metavar='WORKSPACE', help='Exact workspace name')
    remove_p.add_argument('--cancel', action='store_true', help='Cancel a pending removal before it commits')
    remove_p.add_argument('--dry-run', action='store_true', help='Preview indexed file removal without making changes')
    remove_p.add_argument('--yes', action='store_true', help='Approve the resolved changes without prompting')
    remove_p.add_argument('--json', action='store_true', help=JSON_RESULT_HELP)


def _wire_lifecycle_verbs(sub):
    """Installation lifecycle and host wiring: setup, uninstall, relocate, disable."""
    # Setup's own parser in daecore.setup.cli prints its page.
    sub.add_parser('setup', help=summary('setup'), add_help=False)
    uninstall_p = _command(sub, 'uninstall')
    uninstall_p.add_argument(
        '--purge',
        action='store_true',
        help="Remove everything, memory included: the store, index, configuration, the rest of Daecore's "
             'folder and the Daecore files left in folders it moved from. Interactive use asks you to type '
             'PURGE; unattended use needs --yes --confirm-purge PURGE',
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
    relocate_p = _command(sub, 'relocate')
    destination = relocate_p.add_mutually_exclusive_group(required=True)
    destination.add_argument('path', nargs='?', metavar='PATH',
                             help='Folder to move Daecore to, on a fixed local drive; required unless --to gives it')
    destination.add_argument('--to', metavar='PATH', help='The same folder, as an option')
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
    disable_p = _command(sub, 'disable')
    disable_p.add_argument(
        'workspace',
        nargs='?',
        help='Registered workspace (name or NAME@SUFFIX) to disable; '
             'omit to disable the whole installation',
    )


def _wire_versioning_verbs(sub, *, classifier_installed: bool = False):
    """Update, daemon restart & diagnostics: update,
    restart, enable, status, doctor."""
    update_p = _command(sub, 'update')
    update_p.add_argument(
        '--source', metavar='PATH',
        help='Install from a local source tree instead of the published package',
    )
    # The launcher's handover names the plan it wrote; people never type this.
    update_p.add_argument('--handover', metavar='PLAN', help=argparse.SUPPRESS)
    update_p.add_argument(
        '--models', action='store_true',
        help="Only repair the installed version's models: download missing or "
             'damaged files and test each model. With GPU acceleration a running '
             'Daecore stops for the repair and then starts again. Not allowed '
             'with --source',
    )
    # The optional classifier is experimental: no help shows its switch until it is
    # installed, though the options still work when typed.
    update_p.add_argument(
        '--classifier', choices=('install', 'remove'),
        help=('Install or remove optional classifier labels and tools; requires --models'
              if classifier_installed else argparse.SUPPRESS),
    )
    update_p.add_argument(
        '--yes', action='store_true',
        help='Approve classifier removal without prompting' if classifier_installed else argparse.SUPPRESS,
    )
    _command(sub, 'restart')

    enable_p = _command(sub, 'enable')
    enable_p.add_argument(
        'workspace',
        nargs='?',
        help='Registered workspace (name or NAME@SUFFIX) to enable; '
             'omit to enable the whole installation',
    )

    status_p = _command(sub, 'status')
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

    sources_p = _command(sub, 'sources')
    _workspace_option(sources_p, 'Workspace name or NAME@SUFFIX (default: all workspaces)')
    detail = sources_p.add_mutually_exclusive_group()
    detail.add_argument('--review', action='store_true', help='Show suggested exclusions and their evidence')
    detail.add_argument('--test-ignore', action='append', metavar='LINE',
                        help='Preview one candidate ignore line per option without saving changes')
    detail.add_argument('--path', help='Show the current rule for a file or folder and any recorded file state. '
                                       'Paths are relative to the current folder, or to the workspace root with -w')
    detail.add_argument('--all', action='store_true',
                        help='Show all recorded file decisions and unlisted folders; '
                             'requires -w WORKSPACE')
    sources_p.add_argument('-v', '--verbose', action='store_true',
                           help="Also show source folders and connection details")
    sources_p.add_argument('--json', action='store_true', help=JSON_RESULT_HELP)
    sources_p.set_defaults(_skip_autonomous_housekeeping=True)

    # --- Diagnostics ----------------------------------------------------------
    doctor_p = _command(sub, 'doctor')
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
            'clients such as Claude Code and Codex then share one warm '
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

    search_p = _command(sub, 'search')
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
    _workspace_option(search_scope, 'Workspace name or NAME@SUFFIX; repeat to include more workspaces',
                      action='append')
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
        help='Show only saved and agent memory (memory) or only workspace files (corpus)',
    )
    search_p.add_argument(
        '--include-bodies',
        action='store_true',
        help='With --inspect, include the wording of every other memory in its correction history',
    )
    search_p.add_argument(
        '--cursor',
        help="With --inspect, show the next page of a result's history",
    )
    search_p.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Also show which workspaces were searched and how results were ranked',
    )
    search_p.add_argument(
        '--json',
        action='store_true',
        help=JSON_RESULT_HELP,
    )
    search_p.set_defaults(_skip_autonomous_housekeeping=True)


def _wire_memory_root_verbs(sub):
    """Memory root verbs: remember, forget."""
    remember_p = _command(sub, 'remember')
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

    forget_p = _command(sub, 'forget')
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
    _workspace_option(forget_p, 'Erase every memory saved from this workspace (name, NAME@SUFFIX, or its '
                                'origin ID after removal)')
    forget_p.add_argument(
        '--all',
        action='store_true',
        help='Erase all memory Daecore owns',
    )
    forget_p.add_argument(
        '--filter', metavar='JSON|@FILE',
        help=('Select memories with a JSON filter, such as {"created_by":{"client":"cursor"}}; '
              'current versions only unless the filter sets "state"'),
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
