"""Full backup and restore CLI commands."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import term
from daecore.backup import (
    BackupRestoreError,
    create_full_backup,
    restore_full_backup,
)
from daecore.cli import exit_codes
from daecore.cli.common import _load_config


def _yes_no(value: bool) -> str:
    return 'yes' if value else 'no'


def _component_step(label: str, included: bool) -> None:
    """One ``✓/‒ component  yes|no`` line per backup/restore component.

    The ``component=yes`` token is preserved as the detail so a captured
    transcript stays grep-able for the same substrings the styled line shows.
    """
    status = 'ok' if included else 'skip'
    term.step(status, label, detail=f'{label}={_yes_no(included)}', stream=sys.stdout)


def _render_failure(label: str, exc: Exception, *, fix: str) -> None:
    term.step('fail', label, detail=str(exc), stream=sys.stderr)
    term.fix_hint(fix, stream=sys.stderr)


def cmd_backup(args) -> int:
    config = _load_config(args)
    # The snapshot copies the SQLite index, the memory store (a per-project
    # WAL-checkpoint + encrypted byte copy when SQLCipher is active), and the
    # App-WAL — seconds to minutes on a large home. A live spinner keeps a slow
    # copy from looking like a hang; the work is one indeterminate blocking op,
    # so term.task (not a counted Progress bar) is the right indicator.
    from daecore.storage.fs_safety import StoreFsUnsafeError
    with term.lifecycle('daecore store backup', stream=sys.stdout) as flow:
        flow.stage('resolved', 'Resolve backup target', detail=str(Path(args.path)))
        flow.stage(
            'apply',
            'Validate and snapshot store',
            detail='WAL checkpoint + index + memory + app_wal',
        )
        try:
            with term.task('snapshot index · memory · app_wal', stream=sys.stdout) as t:
                result = create_full_backup(
                    config,
                    Path(args.path),
                    force=bool(args.force),
                )
                t.stop(detail='captured')
        except StoreFsUnsafeError as exc:
            _render_failure(
                'backup failed',
                exc,
                fix='daecore store relocate --to <safe-path>',
            )
            flow.finish(
                'failed',
                detail='backup destination did not pass filesystem safety checks',
            )
            return exit_codes.FAILED
        except BackupRestoreError as exc:
            _render_failure('backup failed', exc, fix='daecore doctor')
            flow.finish('failed', detail='backup did not produce a receipt')
            return exit_codes.FAILED
        flow.stage('verify', 'Verify backup receipt', detail=str(result.path))
        _component_step('index', result.index_included)
        _component_step('memory', result.memory_included)
        _component_step('app_wal', result.app_wal_included)
        flow.finish('complete', detail=f'backup written to {result.path}')
        return exit_codes.OK


def cmd_restore(args) -> int:
    config = _load_config(args)
    # Restore snapshots the destination for rollback, then re-lays the index,
    # memory store (decrypt-verify-rename per project under SQLCipher), and
    # App-WAL — the same seconds-to-minutes blocking copy as backup. One
    # indeterminate op → a term.task spinner.
    from daecore.storage.fs_safety import StoreFsUnsafeError
    with term.lifecycle('daecore store restore', stream=sys.stdout) as flow:
        flow.stage('resolved', 'Resolve restore source', detail=str(Path(args.path)))
        flow.stage(
            'apply',
            'Validate and restore snapshot',
            detail='rollback-protected destination replacement',
        )
        try:
            with term.task('restore index · memory · app_wal', stream=sys.stdout) as t:
                result = restore_full_backup(
                    config,
                    Path(args.path),
                    force=bool(args.force),
                    confirm_key_migration=bool(args.confirm_key_migration),
                )
                t.stop(detail='applied')
        except StoreFsUnsafeError as exc:
            _render_failure(
                'restore failed',
                exc,
                fix='daecore store relocate --to <safe-path>',
            )
            flow.finish(
                'failed',
                detail='restore source did not pass filesystem safety checks',
            )
            return exit_codes.FAILED
        except BackupRestoreError as exc:
            _render_failure('restore failed', exc, fix='daecore doctor')
            flow.finish('failed', detail='restore rolled back or was refused')
            return exit_codes.FAILED
        flow.stage('verify', 'Verify restore receipt', detail=str(result.path))
        _component_step('index', result.index_restored)
        _component_step('memory', result.memory_restored)
        _component_step('app_wal', result.app_wal_restored)
        if result.key_migration_required:
            term.step(
                'info',
                'key migration confirmation recorded',
                persistent=True,
                stream=sys.stdout,
            )
        flow.finish('complete', detail=f'restored from {result.path}')
        return exit_codes.OK
