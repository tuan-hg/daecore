"""Noun-group wiring: store, reports, runtime, models, maintenance, verify, and memory.

Each function attaches one group's subcommands to its subparsers handle in the
group's canonical registration order (the order its help inventory renders in).
Top-level ordering is owned by ``builder.build_parser``; a group's internal
order is independent of where its members were wired historically.
"""
from __future__ import annotations

import argparse

from daecore.cli.parser.handlers import LazyHandler as lazy
from daecore.cli.parser.visibility import _help_for, _unstable_json_help


def _wire_group_parents(sub):
    """Create the noun-group parent parsers (top-level order: store, reports,
    runtime, models, maintenance, and verify) and the maintenance leaves."""
    store_p = sub.add_parser(
        'store',
        help='Back up, restore, export/import, forget, and prune the memory store',
    )
    store_sub = store_p.add_subparsers(dest='store_cmd', required=True)
    reports_p = sub.add_parser(
        'reports',
        # Names only what the default help lists; `telemetry` and
        # `near-dup-shadow` are DEV_ONLY, so advertising them here would point
        # at rows the operator cannot see.
        help='Read-only reports: health, audit history, ingestion, and retrieval evidence',
    )
    reports_sub = reports_p.add_subparsers(dest='reports_cmd')
    reports_p.add_argument(
        '--json',
        action='store_true',
        help='Emit the default stats report as machine-readable JSON',
    )
    reports_p.set_defaults(
        reports_cmd='stats',
        reports_func=lazy('retrieval_commands.reports', 'cmd_stats'),
    )
    runtime_p = sub.add_parser(
        'runtime',
        # `hosts` is DEV_ONLY, so the description names only the rows the
        # default help renders.
        help='Manage side-by-side runtime targets',
    )
    runtime_sub = runtime_p.add_subparsers(dest='runtime_cmd', required=True)
    models_p = sub.add_parser(
        'models',
        help='Inspect and prepare the local model bundles',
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
        help=_help_for(
            'verify',
            'Verify transparency-log integrity: events, chain, inclusion, '
            'checkpoint, anchor',
        ),
    )
    verify_sub = verify_p.add_subparsers(dest='verify_cmd', required=True)
    return store_sub, reports_sub, runtime_sub, models_sub, maintenance_sub, verify_sub


def _wire_store(store_sub):
    """Store group, internal order: prune, export, import, backup, restore,
    forget, recover, relocate."""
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
    import_list_p.set_defaults(
        store_func=lazy('native_import_commands', 'cmd_store_import_list'),
    )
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
    import_detach_p.set_defaults(
        store_func=lazy('native_import_commands', 'cmd_store_import_detach'),
    )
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
    forget_p.set_defaults(store_func=lazy('forget_commands', 'cmd_forget'))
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
    recover_p.set_defaults(store_func=lazy('forget_commands', 'cmd_recover'))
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
    """Reports group, internal order: stats, audit, monitoring, then domain views."""
    stats_p = reports_sub.add_parser(
        'stats',
        help='Index health, active retrieval behavior, and strategy advice',
    )
    stats_p.add_argument(
        '--verbose', action='store_true',
        help='List every source; the default shows the 20 largest',
    )
    stats_p.add_argument(
        '--json',
        action='store_true',
        help='Emit a machine-readable capability and index report. `ok` reports '
             'whether the report was produced; the EXIT CODE reports whether the '
             'state is healthy, so a missing or unreadable index exits non-zero '
             'with a complete payload',
    )
    stats_p.set_defaults(
        reports_func=lazy('retrieval_commands.reports', 'cmd_stats'),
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
    )
    ingestion_p = reports_sub.add_parser(
        'ingestion',
        help='Verify and inspect stored discovery, admission, and parser evidence',
    )
    ingestion_p.add_argument(
        '--workspace',
        help='Restrict the report to one workspace id',
    )
    ingestion_detail = ingestion_p.add_mutually_exclusive_group()
    ingestion_detail.add_argument(
        '--path',
        help='Show evidence for one exact repository-relative path',
    )
    ingestion_detail.add_argument(
        '--all',
        action='store_true',
        help='Show all stored file evidence; the default is a bounded attention list',
    )
    ingestion_p.add_argument(
        '--json',
        action='store_true',
        help='Emit a machine-readable ingestion report',
    )
    ingestion_p.set_defaults(
        reports_func=lazy('retrieval_commands.reports', 'cmd_ingestion_report'),
    )
    # --- Telemetry (DEV_ONLY tuning instrumentation) --------------------------
    telemetry_p = reports_sub.add_parser(
        'telemetry',
        help='Query-log tuning views: recall routing, reset',
    )
    telemetry_mode = telemetry_p.add_mutually_exclusive_group(required=True)
    telemetry_mode.add_argument(
        '--routing', action='store_true',
        help='How agents route recalls — focus and browse share (from the query log)',
    )
    telemetry_mode.add_argument(
        '--reset', action='store_true',
        help='Clear the query log (telemetry reset)',
    )
    telemetry_p.add_argument(
        '--days', type=int, default=None,
        help='Window in days; 0 means all logged (default: all logged)',
    )
    telemetry_p.add_argument(
        '--include-archive', action='store_true',
        help='Also decrypt graduated telemetry archive segments '
             '(default: the live window — active log plus rotation rolls)',
    )
    telemetry_p.set_defaults(
        reports_func=lazy('retrieval_commands.reports', 'cmd_telemetry_report'),
    )
    # The lazy binding keeps report-only code out of unrelated CLI startup.
    near_dup_shadow_p = reports_sub.add_parser(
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
    near_dup_shadow_p.set_defaults(
        reports_func=lazy('near_dup_shadow_commands', 'cmd_report_near_dup_shadow'),
    )
    # --- Evidence inspection & lifecycle -------------------------------------
    inspect_p = reports_sub.add_parser(
        'inspect',
        help='Inspect retained evidence behind one recall reference',
    )
    inspect_p.add_argument(
        'inspect_target',
        help=(
            'An exact evidence reference (memory_id or chunk_id from a '
            'recall), "record" (record <memory_id>), or "salience" (recent '
            'salience fire/nudge/skip decisions)'
        ),
    )
    inspect_p.add_argument(
        'memory_id',
        nargs='?',
        help='Memory id when using `daecore reports inspect record <memory_id>`',
    )
    inspect_p.add_argument(
        '--include-bodies',
        action='store_true',
        help='expand exact predecessor/successor bodies on an owned chain',
    )
    inspect_p.add_argument(
        '--cursor',
        default=None,
        help=(
            'opaque continuation token from a previous response, to read the '
            'next page of retained events'
        ),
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
    inspect_p.set_defaults(reports_func=lazy('inspect_commands', 'cmd_inspect'))
    # --- Memory & retrieval verbs ---------------------------------------------
    explain_p = reports_sub.add_parser(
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
    explain_p.set_defaults(
        reports_func=lazy('retrieval_commands.reports', 'cmd_explain'),
    )


def _wire_models(models_sub):
    """Models group, internal order: status, prepare."""
    models_status_p = models_sub.add_parser(
        'status',
        help='Report each configured model role: identity, location, readiness',
    )
    models_status_p.add_argument(
        '--json', action='store_true',
        help='Emit the per-role model status as a versioned JSON object',
    )
    # `status` is contracted read-only (agents may poll `--json`), and
    # `prepare` runs inside install/update flows through the new runtime —
    # neither may carry the dispatch-time forget sweep's durable deletions or
    # the drift-snapshot write as a side effect.
    models_status_p.set_defaults(
        models_func=lazy('models_commands', 'cmd_models_status'),
        _skip_autonomous_housekeeping=True,
    )
    models_prepare_p = models_sub.add_parser(
        'prepare',
        help='Download, verify, and probe the configured model bundles',
    )
    models_prepare_p.set_defaults(
        models_func=lazy('models_commands', 'cmd_models_prepare'),
        _skip_autonomous_housekeeping=True,
    )


def _wire_runtime(runtime_sub):
    """Runtime group, internal order: rollback, versions, diagnostics, hosts."""
    runtime_rollback_p = runtime_sub.add_parser(
        'rollback',
        help='Flip the active runtime back to the previously-installed target',
    )
    runtime_rollback_p.set_defaults(
        runtime_func=lazy('runtime_commands', 'cmd_runtime_rollback'),
    )
    runtime_versions_p = runtime_sub.add_parser(
        'versions',
        help='List installed side-by-side runtime targets and recent update history',
    )
    runtime_versions_p.add_argument(
        '--json', action='store_true',
        help='Emit the runtime target list and update history as a versioned '
             'JSON object',
    )
    # Carried over from the retired `version --limit`: this verb inherited the
    # update history, so it inherits the ability to ask for more of it.
    runtime_versions_p.add_argument(
        '--limit', type=int, default=None,
        help='How many update-history entries to show (default: 5)',
    )
    runtime_versions_p.set_defaults(
        runtime_func=lazy('runtime_commands', 'cmd_runtime_versions'),
    )

    hosts_p = runtime_sub.add_parser('hosts', help='Detect or repair Daecore MCP host config drift')
    hosts_p.add_argument(
        '--host-config', action='append', default=[], dest='host_configs',
        help=(
            'MCP host config file to check or align (.mcp.json, Codex '
            'config.toml, ...); repeatable. This is a host-wiring path, not '
            'the Daecore configuration authority.'
        ),
    )
    hosts_p.add_argument('--apply', action='store_true', help='Rewrite supported drifted host configs')
    hosts_p.add_argument(
        '--format', choices=['text', 'json'], default='text',
        help=_unstable_json_help(),
    )
    hosts_p.set_defaults(runtime_func=lazy('align_commands', 'cmd_hosts'))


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
    """Memory group in canonical order (search … maintain)."""
    memory_search_p = memory_sub.add_parser('search', help='Search generated memory')
    memory_search_p.add_argument('query')
    memory_search_p.add_argument('--tier', choices=['short', 'long'])
    memory_search_p.add_argument('--limit', type=int, default=10)
    memory_search_p.add_argument(
        '--exclude-dormant',
        action='store_true',
        help='exclude dormant current memories (searchable by default)',
    )
    memory_search_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help(),
    )
    memory_search_p.set_defaults(
        memory_func=lazy('memory_commands.verbs', 'cmd_memory_search'),
    )

    memory_assess_p = memory_sub.add_parser(
        'assess',
        help='Record an attributed operator assessment against a memory',
    )
    memory_assess_p.add_argument('id')
    memory_assess_p.add_argument(
        '--event',
        choices=['used', 'validated', 'contradicted'],
        default='used',
        help=(
            'validated is a qualifying lifecycle event; used and contradicted '
            'are retained evidence without automatic lifecycle credit'
        ),
    )
    memory_assess_p.add_argument('--reason')
    memory_assess_p.add_argument('--coactivate', action='append', default=[])
    memory_assess_p.set_defaults(
        memory_func=lazy('memory_commands.verbs', 'cmd_memory_assess'),
    )

    memory_tier_p = memory_sub.add_parser(
        'tier',
        help="Set a memory's tier mode (auto, or an explicit short/long pin)",
    )
    memory_tier_p.add_argument('id')
    memory_tier_p.add_argument(
        'mode', choices=['auto', 'short', 'long'],
        help='auto recomputes from retained evidence; short/long pin the tier',
    )
    memory_tier_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help(),
    )
    memory_tier_p.set_defaults(
        memory_func=lazy('memory_commands.verbs', 'cmd_memory_tier'),
    )

    memory_revive_p = memory_sub.add_parser(
        'revive',
        help="Reset a memory's attention deadline without changing its tier",
    )
    memory_revive_p.add_argument('id')
    memory_revive_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help(),
    )
    memory_revive_p.set_defaults(
        memory_func=lazy('memory_commands.verbs', 'cmd_memory_revive'),
    )

    memory_map_p = memory_sub.add_parser(
        'map',
        help=(
            'Show current memory health, composition, lifecycle, and graph — '
            'or list filtered records'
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
        choices=['active', 'dormant'],
        help='Filter by derived attention state',
    )
    memory_map_p.add_argument(
        '--tier-mode',
        choices=['auto', 'pinned_short', 'pinned_long'],
        help='Filter by tier mode',
    )
    memory_map_p.add_argument(
        '--workspace',
        help="Filter by origin workspace (id or display name; "
             "'(unattributed)' selects records with no origin workspace)",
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
    memory_map_p.set_defaults(
        memory_func=lazy('memory_commands.inventory', 'cmd_memory_map'),
    )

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
    memory_sync_native_p.set_defaults(
        memory_func=lazy('memory_commands.verbs', 'cmd_memory_sync_native'),
    )

    memory_reclassify_p = memory_sub.add_parser(
        'reclassify',
        help='Re-stamp all generated memory and the current corpus workspace; '
             '--all widens the corpus side',
        description=(
            'Recompute classification facets without rebuilding text or '
            'vectors. Generated memory is installation-global and is always '
            're-stamped; the default also updates the current registered '
            'corpus workspace, while --all updates every corpus workspace. '
            'The operation is backup-first and runs under exclusive '
            'maintenance.'
        ),
    )
    memory_reclassify_p.add_argument(
        '--dry-run', action='store_true',
        help='Report memory records and corpus chunks that would be re-stamped '
             'without changing either surface',
    )
    memory_reclassify_p.add_argument(
        '--all', '--global',
        dest='all_workspaces',
        action='store_true',
        help='also re-stamp corpus chunks from every workspace (including '
             'unattributed); generated memory is always installation-global',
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

    memory_erase_query_p = memory_sub.add_parser(
        'erase-query',
        help='Erase one retained delivered-query record (operator-only)',
    )
    memory_erase_query_p.add_argument(
        'occurrence_id',
        help='Occurrence id from `daecore reports inspect <memory-id>`',
    )
    memory_erase_query_p.add_argument(
        '--yes', action='store_true',
        help='Confirm the erasure; without it the command only previews',
    )
    memory_erase_query_p.add_argument(
        '--format', choices=['markdown', 'json'], default='markdown',
        help=_unstable_json_help(),
    )
    memory_erase_query_p.set_defaults(
        memory_func=lazy('memory_commands.verbs', 'cmd_memory_erase_query'),
    )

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
    memory_maintain_p.set_defaults(
        memory_func=lazy('memory_commands.verbs', 'cmd_maintain'),
    )
