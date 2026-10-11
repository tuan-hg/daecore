"""Noun-group wiring: store, reports, models, and memory.

Each function attaches one group's subcommands to its subparsers handle in the
group's canonical registration order (the order its help inventory renders in).
Top-level ordering is owned by ``builder.build_parser``; a group's internal
order is independent of where its members were wired historically.
"""
from __future__ import annotations

from argparse import ArgumentTypeError

from daecore.cli.handlers import LazyHandler as lazy


def _positive_days(value: str) -> int:
    try:
        days = int(value)
    except ValueError as exc:
        raise ArgumentTypeError('days must be a positive integer') from exc
    if days < 1:
        raise ArgumentTypeError('days must be at least 1; use --all for all history')
    return days


def _wire_group_parents(sub):
    """Create the store, reports, and models noun-group parents."""
    store_p = sub.add_parser(
        'store',
        help='Back up, restore, export/import, and prune the memory store',
    )
    store_sub = store_p.add_subparsers(dest='store_cmd', required=True)
    reports_p = sub.add_parser(
        'reports',
        help='Read-only corpus, source, memory, and audit reports',
    )
    reports_sub = reports_p.add_subparsers(
        dest='reports_cmd',
        required=True,
    )
    models_p = sub.add_parser(
        'models',
        help='Recover the local model bundles',
    )
    models_sub = models_p.add_subparsers(dest='models_cmd', required=True)
    return store_sub, reports_sub, models_sub


def _wire_store(store_sub):
    """Store group, internal order: prune, export, import, backup, restore,
    relocate."""
    prune_p = store_sub.add_parser(
        'prune',
        help='Reclaim superseded backup/staging artifacts (dry-run by default)',
    )
    prune_p.add_argument(
        '--apply', action='store_true',
        help='Execute the plan (default only prints it)',
    )
    prune_p.set_defaults(store_func=lazy('commands.prune', 'cmd_prune'))
    # --- Continuity transfer & backup ----------------------------------------
    export_p = store_sub.add_parser(
        'export',
        help='Send this installation\'s memory to a waiting destination',
    )
    export_p.add_argument(
        'receive_file',
        help='Receive file created by `daecore store import` on the destination',
    )
    export_p.add_argument(
        '--json', action='store_true',
        help='Emit one stable machine-readable result object',
    )
    export_p.set_defaults(store_func=lazy('commands.memory.transfer', 'cmd_export'))
    import_p = store_sub.add_parser(
        'import',
        help='Receive memory from another installation into this empty one',
    )
    import_p.add_argument(
        'receive_file',
        help='Path where the receive file is created; it must not exist yet',
    )
    import_p.add_argument(
        '--listen',
        required=True,
        metavar='HOST[:PORT]',
        help='Address of this machine that the source can reach; the port is '
             'chosen by the system when omitted',
    )
    import_p.add_argument(
        '--json', action='store_true',
        help='Emit one stable machine-readable result object',
    )
    import_p.set_defaults(store_func=lazy('commands.memory.transfer', 'cmd_import'))
    backup_p = store_sub.add_parser(
        'backup',
        help='Create an encrypted canonical-state checkpoint directory',
    )
    backup_p.add_argument('path', help='Output backup directory path')
    backup_p.add_argument(
        '--json', action='store_true',
        help='Emit one stable machine-readable result object',
    )
    backup_p.set_defaults(store_func=lazy('commands.memory.backup', 'cmd_backup'))
    restore_p = store_sub.add_parser(
        'restore',
        help='Restore an encrypted canonical-state checkpoint directory',
    )
    restore_p.add_argument('path', help='Checkpoint directory path')
    restore_p.add_argument(
        '--yes', action='store_true',
        help='Approve the resolved replacement plan non-interactively',
    )
    restore_p.add_argument(
        '--json', action='store_true',
        help=(
            'Emit one stable machine-readable result object. Non-interactive, '
            'so an actual restore also requires --yes.'
        ),
    )
    restore_p.set_defaults(store_func=lazy('commands.memory.backup', 'cmd_restore'))
    relocate_p = store_sub.add_parser(
        'relocate',
        help='Move the active Daecore home to a local-only path',
    )
    relocate_p.add_argument('--to', required=True, help='New Daecore home path')
    relocate_p.add_argument(
        '--dry-run', action='store_true',
        help='Render the resolved plan without moving or activating anything',
    )
    relocate_p.add_argument(
        '--yes', action='store_true',
        help='Approve the resolved relocation plan non-interactively',
    )
    relocate_p.add_argument(
        '--json', action='store_true',
        help=(
            'Emit one stable machine-readable result object. Non-interactive, '
            'so an actual relocation also requires --yes.'
        ),
    )
    relocate_p.set_defaults(
        store_func=lazy('commands.relocate.move', 'cmd_relocate_home'),
    )


def _wire_reports(reports_sub):
    """Reports group: typed public observations, then hidden diagnostics."""
    stats_p = reports_sub.add_parser(
        'stats',
        help='Show installation corpus totals and workspace details',
    )
    stats_scope = stats_p.add_mutually_exclusive_group()
    stats_scope.add_argument(
        '-w', '--workspace',
        help='Workspace name or NAME@SUFFIX (default: workspace containing cwd)',
    )
    stats_scope.add_argument(
        '--all', action='store_true',
        help='Show details for every registered and indexed workspace',
    )
    stats_p.add_argument(
        '--json',
        action='store_true',
        help='Emit a versioned machine-readable corpus snapshot',
    )
    stats_p.set_defaults(
        reports_func=lazy('commands.reports.observations', 'cmd_stats'),
        _skip_autonomous_housekeeping=True,
    )
    audit_p = reports_sub.add_parser(
        'audit',
        help='Read the verified assurance and governance event history',
    )
    audit_range = audit_p.add_mutually_exclusive_group()
    audit_range.add_argument(
        '--limit',
        type=int,
        default=100,
        help='Show the newest N events after verifying the complete chain (default: 100)',
    )
    audit_range.add_argument(
        '--complete',
        action='store_true',
        help='Emit the complete verified history instead of the bounded recent view',
    )
    audit_p.add_argument(
        '--format',
        choices=('text', 'json', 'jsonl'),
        default='text',
        help='Output format (default: text)',
    )
    audit_p.set_defaults(
        reports_func=lazy('commands.reports.assurance', 'cmd_audit'),
        _skip_autonomous_housekeeping=True,
    )
    monitoring_p = reports_sub.add_parser(
        'monitoring',
        help='Read provider freshness, findings, repairs, and breach state',
    )
    monitoring_p.add_argument(
        '--json',
        action='store_true',
        help='Emit a machine-readable monitoring report',
    )
    monitoring_p.set_defaults(
        reports_func=lazy('commands.reports.assurance', 'cmd_monitoring'),
        _skip_autonomous_housekeeping=True,
    )
    sources_p = reports_sub.add_parser(
        'sources',
        help='Show one workspace\'s stored discovery and admission decisions',
    )
    sources_p.add_argument(
        '-w', '--workspace',
        help='Workspace name or NAME@SUFFIX (default: workspace containing cwd)',
    )
    sources_detail = sources_p.add_mutually_exclusive_group()
    sources_detail.add_argument(
        '--path',
        help='Show evidence for one exact repository-relative path',
    )
    sources_detail.add_argument(
        '--all',
        action='store_true',
        help='Show all stored file evidence; the default is a bounded attention list',
    )
    sources_p.add_argument(
        '--json',
        action='store_true',
        help='Emit a versioned machine-readable source snapshot',
    )
    sources_p.set_defaults(
        reports_func=lazy('commands.reports.observations', 'cmd_sources'),
        _skip_autonomous_housekeeping=True,
    )
    memory_p = reports_sub.add_parser(
        'memory',
        help='Show content-free memory, history, relationship, and activity totals',
    )
    memory_p.add_argument(
        '--json',
        action='store_true',
        help='Emit a versioned machine-readable memory snapshot',
    )
    memory_p.set_defaults(
        reports_func=lazy('commands.reports.observations', 'cmd_memory'),
        _skip_autonomous_housekeeping=True,
    )
    telemetry_p = reports_sub.add_parser(
        'telemetry',
        help='Read bounded retrieval activity and routing telemetry',
    )
    telemetry_window = telemetry_p.add_mutually_exclusive_group()
    telemetry_window.add_argument(
        '--days', type=_positive_days, default=30,
        help='Report the last N days (default: 30)',
    )
    telemetry_window.add_argument(
        '--all', action='store_true',
        help='Read all retained telemetry, including sealed archive segments',
    )
    telemetry_p.add_argument(
        '--json', action='store_true',
        help='Emit a versioned machine-readable telemetry snapshot',
    )
    telemetry_p.set_defaults(
        reports_func=lazy('commands.reports.observations', 'cmd_telemetry'),
        _skip_autonomous_housekeeping=True,
    )
def _wire_models(models_sub):
    """Models group, single member: the exact `prepare` recovery route."""
    models_prepare_p = models_sub.add_parser(
        'prepare',
        help='Restore missing or corrupt release model bundles',
    )
    # `prepare` runs inside install/update flows through the new runtime — it
    # may not carry the dispatch-time forget sweep's durable deletions or the
    # drift-snapshot write as a side effect.
    models_prepare_p.set_defaults(
        models_func=lazy('commands.models', 'cmd_models_prepare'),
        _skip_autonomous_housekeeping=True,
    )


def _wire_memory(memory_sub):
    """Wire the owned-memory commands."""
    memory_tier_p = memory_sub.add_parser(
        'tier',
        help="Set a memory's tier mode (auto or an explicit long pin)",
    )
    memory_tier_p.add_argument(
        'id',
        metavar='REF',
        help='exact full current owned mem_ reference',
    )
    memory_tier_p.add_argument(
        'mode', choices=['auto', 'long'],
        help='auto recomputes from retained evidence; long pins the tier',
    )
    memory_tier_p.add_argument(
        '--json', action='store_true',
        help='Emit the stable machine-readable result',
    )
    memory_tier_p.set_defaults(
        memory_func=lazy('commands.memory.verbs', 'cmd_memory_tier'),
    )

    memory_reclassify_p = memory_sub.add_parser(
        'reclassify',
        help='Resume an owed classifier transition',
        description=(
            'Validate and resume an interrupted classifier transition from '
            'its durable journal. This is a recovery command, not a general '
            'classifier workflow.'
        ),
    )
    memory_reclassify_p.add_argument(
        '--dry-run', action='store_true',
        help='Validate and report the owed transition without mutation',
    )
    memory_reclassify_p.add_argument(
        '--json', action='store_true',
        help='Emit the stable machine-readable result',
    )
    memory_reclassify_p.set_defaults(
        memory_func=lazy('commands.memory.reclassify', 'cmd_reclassify'),
    )

    memory_revert_p = memory_sub.add_parser(
        'revert-correction',
        help='Undo a supersession (restore the corrected memory)',
    )
    memory_revert_p.add_argument('correction_id', help='The correction id to revert')
    memory_revert_p.add_argument('--reason', help='Optional reason recorded on the authorship chain')
    memory_revert_p.set_defaults(
        memory_func=lazy('commands.memory.verbs', 'cmd_correction_revert'),
    )
