"""Noun-group wiring: store, reports, runtime, models, maintenance, verify, and memory.

Each function attaches one group's subcommands to its subparsers handle in the
group's canonical registration order (the order its help inventory renders in).
Top-level ordering is owned by ``builder.build_parser``; a group's internal
order is independent of where its members were wired historically.
"""
from __future__ import annotations

from argparse import ArgumentTypeError

from daecore.cli.parser.handlers import LazyHandler as lazy
from daecore.cli.parser.visibility import _unstable_json_help


def _positive_days(value: str) -> int:
    try:
        days = int(value)
    except ValueError as exc:
        raise ArgumentTypeError('days must be a positive integer') from exc
    if days < 1:
        raise ArgumentTypeError('days must be at least 1; use --all for all history')
    return days


def _wire_group_parents(sub):
    """Create the noun-group parent parsers (top-level order: store, reports,
    runtime, models, maintenance, and verify) and the maintenance leaves.

    Maintenance is complete on return — its two leaves are wired here — so its
    subparsers handle is not part of the returned wiring set.
    """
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
        maintenance_func=lazy('maintenance_commands', 'cmd_maintenance_status'),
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
        maintenance_func=lazy('maintenance_commands', 'cmd_maintenance_recover'),
    )
    verify_p = sub.add_parser(
        'verify',
        help='Verify transparency-log integrity: events, chain, inclusion, '
             'checkpoint, anchor',
    )
    verify_sub = verify_p.add_subparsers(dest='verify_cmd', required=True)
    return store_sub, reports_sub, models_sub, verify_sub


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
    prune_p.set_defaults(store_func=lazy('prune_commands', 'cmd_prune'))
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
    export_p.set_defaults(store_func=lazy('portable_commands', 'cmd_export'))
    import_p = store_sub.add_parser(
        'import',
        help='Import a portable generated-memory archive',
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
    import_archive_p.set_defaults(store_func=lazy('portable_commands', 'cmd_import'))
    backup_p = store_sub.add_parser(
        'backup',
        help='Create an encrypted canonical-state checkpoint directory',
    )
    backup_p.add_argument(
        '--force',
        action='store_true',
        help='Replace an existing verified checkpoint directory',
    )
    backup_p.add_argument('path', help='Output backup directory path')
    backup_p.set_defaults(store_func=lazy('backup_commands', 'cmd_backup'))
    restore_p = store_sub.add_parser(
        'restore',
        help='Restore an encrypted canonical-state checkpoint directory',
    )
    restore_p.add_argument('path', help='Checkpoint directory path')
    restore_p.add_argument(
        '--force',
        action='store_true',
        help='Replace existing canonical state',
    )
    restore_p.set_defaults(store_func=lazy('backup_commands', 'cmd_restore'))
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
    relocate_p.set_defaults(
        store_func=lazy('relocate_commands.move', 'cmd_relocate_home'),
    )


def _wire_reports(reports_sub):
    """Reports group: typed public observations, then hidden diagnostics."""
    stats_p = reports_sub.add_parser(
        'stats',
        help='Show corpus-generation truth for one workspace or all workspaces',
    )
    stats_scope = stats_p.add_mutually_exclusive_group()
    stats_scope.add_argument(
        '-w', '--workspace',
        help='Workspace name or NAME@SUFFIX (default: workspace containing cwd)',
    )
    stats_scope.add_argument(
        '--all', action='store_true',
        help='Report every registered and indexed workspace',
    )
    stats_p.add_argument(
        '--json',
        action='store_true',
        help='Emit a versioned machine-readable corpus snapshot',
    )
    stats_p.set_defaults(
        reports_func=lazy('report_commands.observations', 'cmd_stats'),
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
        reports_func=lazy('report_commands.assurance', 'cmd_audit'),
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
        reports_func=lazy('report_commands.assurance', 'cmd_monitoring'),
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
        reports_func=lazy('report_commands.observations', 'cmd_sources'),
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
        reports_func=lazy('report_commands.observations', 'cmd_memory'),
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
        reports_func=lazy('report_commands.observations', 'cmd_telemetry'),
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
        models_func=lazy('models_commands', 'cmd_models_prepare'),
        _skip_autonomous_housekeeping=True,
    )


def _wire_verify(verify_sub):
    """Verify group, internal order: events, chain, inclusion, checkpoint, anchor."""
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
    verify_events_p.set_defaults(
        verify_func=lazy('event_commands', 'cmd_verify_events'),
    )

    verify_chain_p = verify_sub.add_parser(
        'chain',
        help='Verify the encrypted assurance ledger and its projections',
    )
    verify_chain_p.add_argument('--home', help='Daecore home directory (default: DAECORE_HOME or ~/.daecore)')
    verify_chain_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help('markdown'),
    )
    verify_chain_p.set_defaults(
        verify_func=lazy('verify_commands', 'cmd_verify_chain'),
    )

    verify_inclusion_p = verify_sub.add_parser(
        'inclusion',
        help='Verify that one assurance event is covered by a signed checkpoint',
    )
    verify_inclusion_p.add_argument('--event-id', required=True, help='Assurance event id')
    verify_inclusion_p.add_argument('--home', help='Daecore home directory')
    verify_inclusion_p.add_argument(
        '--against',
        help='Path to an exported offline anchor JSON to cross-verify the proof root against',
    )
    verify_inclusion_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help('markdown'),
    )
    verify_inclusion_p.set_defaults(
        verify_func=lazy('verify_commands', 'cmd_verify_inclusion'),
    )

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
    verify_checkpoint_p.set_defaults(
        verify_func=lazy('verify_commands', 'cmd_verify_checkpoint'),
    )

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
    verify_anchor_p.set_defaults(
        verify_func=lazy('verify_commands', 'cmd_anchor_export'),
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
        memory_func=lazy('memory_commands.verbs', 'cmd_memory_tier'),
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
        memory_func=lazy('memory_commands.reclassify', 'cmd_reclassify'),
    )

    memory_revert_p = memory_sub.add_parser(
        'revert-correction',
        help='Undo a supersession (restore the corrected memory)',
    )
    memory_revert_p.add_argument('correction_id', help='The correction id to revert')
    memory_revert_p.add_argument('--reason', help='Optional reason recorded on the authorship chain')
    memory_revert_p.set_defaults(
        memory_func=lazy('memory_commands.verbs', 'cmd_correction_revert'),
    )
