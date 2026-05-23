"""Full backup and restore CLI commands."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore.backup import (
    BackupRestoreError,
    create_full_backup,
    restore_full_backup,
)
from daecore.cli.common import _load_config


def _yes_no(value: bool) -> str:
    return 'yes' if value else 'no'


def cmd_backup(args) -> int:
    config = _load_config(args)
    try:
        result = create_full_backup(
            config,
            Path(args.path),
            force=bool(args.force),
        )
    except BackupRestoreError as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    print(
        'daecore backup: wrote full backup to '
        f'{result.path} '
        f'(index={_yes_no(result.index_included)}, '
        f'memory={_yes_no(result.memory_included)}, '
        f'app_wal={_yes_no(result.app_wal_included)})'
    )
    return 0


def cmd_restore(args) -> int:
    config = _load_config(args)
    try:
        result = restore_full_backup(
            config,
            Path(args.path),
            force=bool(args.force),
            confirm_key_migration=bool(args.confirm_key_migration),
        )
    except BackupRestoreError as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    print(
        'daecore restore: restored full backup from '
        f'{result.path} '
        f'(index={_yes_no(result.index_restored)}, '
        f'memory={_yes_no(result.memory_restored)}, '
        f'app_wal={_yes_no(result.app_wal_restored)})'
    )
    if result.key_migration_required:
        print('daecore restore: key migration confirmation recorded')
    return 0
