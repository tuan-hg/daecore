"""Noun-group wiring: memory and hidden storage/model recovery.

Each function attaches one group's subcommands to its subparsers handle in the
group's canonical registration order (the order its help inventory renders in).
Top-level ordering is owned by ``builder.build_parser``; a group's internal
order is independent of where its members were wired historically.
"""
from __future__ import annotations

from daecore.cli.handlers import LazyHandler as lazy


def _wire_group_parents(sub):
    """Create the hidden storage and model recovery groups."""
    store_p = sub.add_parser(
        'store',
        help='Recover storage space or move the installation',
    )
    store_sub = store_p.add_subparsers(dest='store_cmd', required=True)
    models_p = sub.add_parser(
        'models',
        help='Recover the local model bundles',
    )
    models_sub = models_p.add_subparsers(dest='models_cmd', required=True)
    return store_sub, models_sub


def _wire_store(store_sub):
    """Exact recovery commands, disclosed only by relevant findings."""
    prune_p = store_sub.add_parser(
        'prune',
        help='Reclaim superseded backup/staging artifacts (dry-run by default)',
    )
    prune_p.add_argument(
        '--apply', action='store_true',
        help='Execute the plan (default only prints it)',
    )
    prune_p.set_defaults(store_func=lazy('commands.prune', 'cmd_prune'))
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
        help='Approve the resolved changes without prompting',
    )
    relocate_p.add_argument(
        '--json', action='store_true',
        help=(
            'Emit a versioned JSON result. Non-interactive, '
            'so an actual relocation also requires --yes.'
        ),
    )
    relocate_p.set_defaults(
        store_func=lazy('commands.relocate', 'cmd_relocate_home'),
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
    """Wire backup, transfer, correction and exact memory recovery."""
    # --- Continuity transfer & backup ----------------------------------------
    send_p = memory_sub.add_parser(
        'send',
        help='Send this installation\'s memory to a waiting destination',
    )
    send_p.add_argument(
        'receive_file',
        metavar='RECEIVE_FILE', help='Connection invitation from the destination; contains no memories',
    )
    send_p.add_argument(
        '--json', action='store_true',
        help='Emit a versioned JSON result',
    )
    send_p.set_defaults(memory_func=lazy('commands.memory.transfer', 'cmd_send'))
    receive_p = memory_sub.add_parser(
        'receive',
        help='Receive memory from another installation into this empty one',
    )
    receive_p.add_argument(
        'receive_file',
        metavar='RECEIVE_FILE', help='Create a connection invitation here; contains no memories',
    )
    receive_p.add_argument(
        '--listen',
        required=True,
        metavar='HOST[:PORT]',
        help='Address of this machine that the source can reach; the port is '
             'chosen by the system when omitted',
    )
    receive_p.add_argument(
        '--json', action='store_true',
        help='Emit a versioned JSON result',
    )
    receive_p.set_defaults(memory_func=lazy('commands.memory.transfer', 'cmd_receive'))
    backup_p = memory_sub.add_parser(
        'backup',
        help='Back up saved memories and their history',
    )
    backup_p.add_argument('path', help='Output backup directory path')
    backup_p.add_argument(
        '--json', action='store_true',
        help='Emit a versioned JSON result',
    )
    backup_p.set_defaults(memory_func=lazy('commands.memory.backup', 'cmd_backup'))
    restore_p = memory_sub.add_parser(
        'restore',
        help='Recover from a verified backup; replaces current memory state',
    )
    restore_p.add_argument('path', help='Checkpoint directory path')
    restore_p.add_argument('--dry-run', action='store_true', help='Verify the backup and preview replacement without restoring')
    restore_p.add_argument(
        '--yes', action='store_true',
        help='Approve the resolved changes without prompting',
    )
    restore_p.add_argument(
        '--json', action='store_true',
        help=(
            'Emit a versioned JSON result. Non-interactive, '
            'so an actual restore also requires --yes.'
        ),
    )
    restore_p.set_defaults(memory_func=lazy('commands.memory.backup', 'cmd_restore'))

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
        help='Emit a versioned JSON result',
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
        help='Emit a versioned JSON result',
    )
    memory_reclassify_p.set_defaults(
        memory_func=lazy('commands.memory.reclassify', 'cmd_reclassify'),
    )

    memory_revert_p = memory_sub.add_parser(
        'revert',
        help='Undo a correction and restore the earlier memory',
    )
    memory_revert_p.add_argument('correction_id', help='The correction id to revert')
    memory_revert_p.add_argument('--reason', help='Optional reason recorded on the authorship chain')
    memory_revert_p.set_defaults(
        memory_func=lazy('commands.memory.verbs', 'cmd_correction_revert'),
    )
