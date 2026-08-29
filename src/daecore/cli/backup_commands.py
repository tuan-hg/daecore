"""Canonical checkpoint backup and rollback-protected restore."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import term
from daecore.backup import BackupRestoreError
from daecore.backup.checkpoint import CanonicalCheckpointEngine, CheckpointError
from daecore.backup.core import resolve_encrypted_master_key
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
    term.step(
        status,
        label,
        detail=f'{label}={_yes_no(included)}',
        persistent=True,
        stream=sys.stdout,
    )


def _render_failure(label: str, exc: Exception, *, fix: str) -> None:
    term.step('fail', label, detail=str(exc), stream=sys.stderr)
    term.fix_hint(fix, stream=sys.stderr)


def _checkpoint_home(config) -> Path:
    from daecore.assurance.access import resolve_assurance_home

    return resolve_assurance_home(config_override=config)


def _checkpoint_engine(config) -> CanonicalCheckpointEngine:
    from daecore.security.keys import encrypted_artifacts_present

    checkpoint_home = _checkpoint_home(config)
    master_key = (
        resolve_encrypted_master_key(config)
        if encrypted_artifacts_present(checkpoint_home)
        else None
    )
    return CanonicalCheckpointEngine(checkpoint_home, master_key)


def cmd_backup(args) -> int:
    config = _load_config(args)
    from daecore.storage.fs_safety import StoreFsUnsafeError
    with term.lifecycle('Backup', stream=sys.stdout) as flow:
        flow.stage('resolved', 'Resolving backup target', detail=str(Path(args.path)))
        flow.stage(
            'apply',
            'Validating and checkpointing canonical state',
            detail='encrypted canonical stores + key envelopes; derived index excluded',
        )
        try:
            with term.task('Creating canonical snapshot', stream=sys.stdout) as t:
                result = _checkpoint_engine(config).create_explicit(
                    Path(args.path),
                    force=bool(args.force),
                )
                t.stop(detail='captured and scratch-verified')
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
        except (BackupRestoreError, CheckpointError) as exc:
            _render_failure('backup failed', exc, fix='daecore doctor')
            flow.finish('failed', detail='backup did not produce a receipt')
            return exit_codes.FAILED
        flow.stage('verify', 'Verifying backup receipt', detail=str(result.path))
        _component_step(
            'canonical state',
            result.meta_included or result.project_count > 0,
        )
        term.step(
            'info',
            'checkpoint contents',
            detail=(
                f'projects={result.project_count}, records={result.record_count}, '
                f'key_envelopes={result.key_envelope_count}'
            ),
            stream=sys.stdout,
        )
        _component_step('derived index', False)
        flow.finish('complete', detail=f'backup written to {result.path}')
        return exit_codes.OK


def cmd_restore(args) -> int:
    config = _load_config(args)
    from daecore.storage.fs_safety import StoreFsUnsafeError
    with term.lifecycle('Restore', stream=sys.stdout) as flow:
        flow.stage('resolved', 'Resolving restore source', detail=str(Path(args.path)))
        flow.stage(
            'apply',
            'Validating and restoring snapshot',
            detail='rollback-protected destination replacement',
        )
        try:
            with term.task('Restoring canonical state', stream=sys.stdout) as t:
                result = _checkpoint_engine(config).restore_explicit(
                    config,
                    Path(args.path),
                    force=bool(args.force),
                )
                t.stop(detail='verified and applied')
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
        except (BackupRestoreError, CheckpointError) as exc:
            _render_failure('restore failed', exc, fix='daecore doctor')
            flow.finish('failed', detail='restore rolled back or was refused')
            return exit_codes.FAILED
        flow.stage('verify', 'Verifying restore receipt', detail=str(result.path))
        _component_step(
            'canonical state',
            result.meta_restored or result.project_count > 0,
        )
        _component_step('derived index', result.index_rebuilt)
        term.step(
            'info',
            'index contents',
            detail=f'chunks={result.index_chunk_count}',
            stream=sys.stdout,
        )
        if result.erasure_refused_count:
            term.step(
                'info',
                'permanently erased memory withheld',
                detail=(
                    f'{result.erasure_refused_count} checkpoint record(s) '
                    'matched completed erasures and were not restored'
                ),
                persistent=True,
                stream=sys.stdout,
            )
        flow.finish('complete', detail=f'restored from {result.path}')
        return exit_codes.OK
