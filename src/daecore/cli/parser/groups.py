"""Noun-group wiring: memory.

Each function attaches one group's subcommands to its subparsers handle in the
group's canonical registration order (the order its help inventory renders in).
Top-level ordering is owned by ``builder.build_parser``; a group's internal
order is independent of where its members were wired historically.
"""
from __future__ import annotations

from daecore.cli.handlers import LazyHandler as lazy
from daecore.cli.machine import JSON_RESULT_HELP


def _wire_memory(memory_sub):
    """Wire memory health, backup, transfer, correction and exact memory recovery."""
    # --- What needs attention, and how memory is made up ----------------------
    health_p = memory_sub.add_parser(
        'health',
        help='Show which memories need attention and how memory is made up',
        description='Show which memories need attention and how memory is made up',
        examples=('daecore memory health', 'daecore memory health -v'),
    )
    health_p.set_defaults(_skip_autonomous_housekeeping=True)
    health_p.add_argument('-v', '--verbose', action='store_true',
                          help='List every memory with citations to recheck')
    health_p.add_argument('--json', action='store_true', help=JSON_RESULT_HELP)
    health_p.set_defaults(memory_func=lazy('commands.memory.health', 'cmd_health'))

    # --- Backup and its recovery ---------------------------------------------
    backup_p = memory_sub.add_parser(
        'backup',
        help='Back up saved memories and their history',
    )
    backup_p.add_argument('path', help='Directory to write the backup to')
    backup_p.add_argument(
        '--json', action='store_true',
        help=JSON_RESULT_HELP,
    )
    backup_p.set_defaults(memory_func=lazy('commands.memory.backup', 'cmd_backup'))
    restore_p = memory_sub.add_parser(
        'restore',
        help='Recover from a verified backup; replaces current memory state',
    )
    restore_p.add_argument(
        'path', nargs='?',
        help='Backup folder, or the name of a checkpoint Daecore keeps; omit to choose one',
    )
    restore_p.add_argument('--dry-run', action='store_true', help='Verify the backup and preview replacement without restoring')
    restore_p.add_argument(
        '--yes', action='store_true',
        help='Approve the resolved changes without prompting',
    )
    restore_p.add_argument(
        '--json', action='store_true',
        help=(
            JSON_RESULT_HELP + '; restoring also requires --yes'
        ),
    )
    restore_p.set_defaults(memory_func=lazy('commands.memory.backup', 'cmd_restore'))

    # --- Continuity transfer -------------------------------------------------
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
        help=JSON_RESULT_HELP,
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
        help=JSON_RESULT_HELP,
    )
    receive_p.set_defaults(memory_func=lazy('commands.memory.transfer', 'cmd_receive'))

    memory_reclassify_p = memory_sub.add_parser(
        'reclassify',
        help='Label memories and documents that are not labeled yet',
        description=(
            'Label memories and documents that are not labeled yet, here and now. '
            'Daecore does the same work in the background; while it is labeling, '
            'this command shows its progress instead.'
        ),
    )
    memory_reclassify_p.add_argument(
        '--dry-run', action='store_true',
        help='Report what is not labeled yet without labeling anything',
    )
    memory_reclassify_p.add_argument(
        '--json', action='store_true',
        help=JSON_RESULT_HELP,
    )
    memory_reclassify_p.set_defaults(
        memory_func=lazy('commands.memory.reclassify', 'cmd_reclassify'),
    )

    memory_word_index_p = memory_sub.add_parser(
        'rebuild-word-index',
        help='Rebuild the word index that exact-word search reads',
        description=(
            'Compare the word index that exact-word search reads with the stored memories, and '
            'rebuild it from them if they differ. The index holds no text of its own, so no memory '
            'changes. `daecore doctor` names this command when the two disagree.'
        ),
    )
    memory_word_index_p.add_argument(
        '--check', action='store_true',
        help='Report whether the index matches, including its words, without rebuilding it',
    )
    memory_word_index_p.set_defaults(
        memory_func=lazy('commands.memory.word_index', 'cmd_rebuild_word_index'),
    )

    memory_correct_p = memory_sub.add_parser(
        'correct',
        help='Replace, retire or merge memories after reviewing them',
        description=(
            'Replace one memory with corrected text, retire one from recall, or merge two or more '
            'memories that state one fact into one. It shows the current text first and asks before '
            'applying; the earlier memories stay retained, and `daecore memory revert` undoes it.'
        ),
    )
    memory_correct_p.add_argument('ids', nargs='+', metavar='ID',
                                  help='The memory to correct, or for --merge each one to merge')
    correct_operation = memory_correct_p.add_mutually_exclusive_group(required=True)
    correct_operation.add_argument('--replace', metavar='TEXT', help='Replace the memory with this text')
    correct_operation.add_argument('--retire', action='store_true',
                                   help='Retire the memory from recall without a replacement')
    correct_operation.add_argument('--merge', metavar='TEXT',
                                   help='Merge the memories into one memory with this text')
    memory_correct_p.add_argument('--reason', required=True, help='Why, in at most 256 characters')
    memory_correct_p.add_argument(
        '--yes', action='store_true',
        help='Apply the correction without prompting',
    )
    memory_correct_p.add_argument(
        '--json', action='store_true',
        help=JSON_RESULT_HELP + '; requires --yes',
    )
    memory_correct_p.set_defaults(
        memory_func=lazy('commands.memory.verbs', 'cmd_memory_correct'),
    )

    memory_revert_p = memory_sub.add_parser(
        'revert',
        help='Undo a correction and restore the earlier memory',
    )
    memory_revert_p.add_argument('correction_id', help='The correction ID to revert')
    memory_revert_p.add_argument(
        '--json', action='store_true',
        help=JSON_RESULT_HELP,
    )
    memory_revert_p.set_defaults(
        memory_func=lazy('commands.memory.verbs', 'cmd_correction_revert'),
    )
