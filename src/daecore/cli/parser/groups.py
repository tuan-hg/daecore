"""Noun-group wiring: store, report, runtime, maintenance, verify, archon, memory.

Each function attaches one group's subcommands to its subparsers handle in the
group's canonical registration order (the order its help inventory renders in).
Top-level ordering is owned by ``builder.build_parser``; a group's internal
order is independent of where its members were wired historically.
"""
from __future__ import annotations

import argparse

from daecore.cli.parser.dispatch import _cmd_observability
from daecore.cli.parser.visibility import _help_for, _unstable_json_help


def _wire_group_parents(sub, _cli):
    """Create the noun-group parent parsers (top-level order: store, report,
    runtime, maintenance, verify, archon) and the maintenance leaves."""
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
    return store_sub, report_sub, runtime_sub, maintenance_sub, verify_sub, archon_sub


def _wire_store(store_sub, _cli):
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
    prune_p.set_defaults(store_func=_cli.cmd_prune)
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


def _wire_report(report_sub, _cli):
    """Report group, internal order: stats, ingestion, oci, routing, observability,
    near-dup-shadow, inspect, info, explain."""
    stats_p = report_sub.add_parser('stats', help='Index health and strategy advice')
    stats_p.add_argument(
        '--verbose', action='store_true',
        help='List every source; the default shows the 20 largest',
    )
    stats_p.set_defaults(report_func=_cli.cmd_stats)
    ingestion_p = report_sub.add_parser(
        'ingestion',
        help='Verify and inspect stored discovery, admission, and parser evidence',
    )
    ingestion_p.add_argument(
        '--workspace',
        help='Restrict the report to one workspace id',
    )
    ingestion_p.add_argument(
        '--path',
        help='Show evidence for one exact repository-relative path',
    )
    ingestion_p.add_argument(
        '--json',
        action='store_true',
        help='Emit a versioned machine-readable ingestion report',
    )
    ingestion_p.set_defaults(report_func=_cli.cmd_ingestion_report)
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
    # No brace-wall on this 3rd-level group either; the batch finalize in
    # build_parser reaches only the top-level and its direct groups.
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


def _wire_runtime(runtime_sub, _cli):
    """Runtime group, internal order: rollback, versions, warm, diagnostics, hosts."""
    # rollback + versions bind their handlers by direct module reference
    # (runtime_commands) rather than through the daecore.cli namespace — the
    # "runtime precedent" the report near-dup-shadow wiring cites.
    from daecore.cli.runtime_commands import (
        cmd_runtime_rollback as _cmd_runtime_rollback,
    )
    from daecore.cli.runtime_commands import (
        cmd_runtime_versions as _cmd_runtime_versions,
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
    warm_p = runtime_sub.add_parser(
        'warm',
        help='Warm the local cache with the embedder + reranker model bundles',
    )
    warm_p.set_defaults(runtime_func=_cli.cmd_warm)
    from daecore.cli.reranker_diagnostics import cmd_reranker_diagnostics

    reranker_diagnostics_p = runtime_sub.add_parser(
        'reranker-diagnostics',
        help='Inspect local reranker backends and optionally run conformance checks',
    )
    reranker_diagnostics_p.add_argument(
        '--qualify',
        action='store_true',
        help='Run the frozen numerical and latency gate; this does not activate '
             'a profile or mint a qualification receipt',
    )
    reranker_diagnostics_p.add_argument(
        '--format',
        choices=['text', 'json'],
        default='text',
        help=_unstable_json_help(),
    )
    reranker_diagnostics_p.add_argument(
        '--export',
        help='Write the local diagnostics payload to a new JSON file',
    )
    reranker_diagnostics_p.set_defaults(runtime_func=cmd_reranker_diagnostics)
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


def _wire_verify(verify_sub, _cli):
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


def _wire_archon(archon_sub, _cli):
    """Archon group, internal order: log, breach, acknowledge."""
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


def _wire_memory(memory_sub, _cli, *, cmd_memory_map, cmd_memory_clear_flag):
    """Memory group in canonical order (search … maintain).

    ``cmd_memory_map`` / ``cmd_memory_clear_flag`` are passed in by the builder
    (imported from their owning module rather than the ``_cli`` namespace —
    the hand-maintained re-export list does not carry them).
    """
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
