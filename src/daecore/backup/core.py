"""Encrypted-store snapshot and checkpoint-restore primitives."""
from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any

from daecore.operations.rollback_snapshot import (
    RollbackSnapshotFamily,
    rollback_journal_hash,
)
from daecore.paths import home as default_home
from daecore.sqlite_identity import semantic_database_digest

_LOG = logging.getLogger(__name__)


class BackupRestoreError(RuntimeError):
    """An encrypted snapshot or restore primitive could not complete safely."""


class _RestoreRecoveryRequired(BackupRestoreError):
    """The rollback snapshot must remain for operation-specific recovery."""


_RESTORE_ROLLBACK_FAMILY = RollbackSnapshotFamily(
    label='restore',
    operation_type='daecore.cli.store.restore',
    error=BackupRestoreError,
)


def _config_path(config, attr: str) -> Path | None:
    value = getattr(config, attr, None)
    return Path(value) if value else None


def _daecore_home(config) -> Path:
    memory_root = _config_path(config, 'memory_root')
    if memory_root is not None:
        return memory_root.parent
    return default_home()


def _store_access_for(config, *, operation: str):
    """Hold the installation-wide canonical-store lease for this operation.

    Anchored at the home root rather than through a ``MemoryStore``: opening
    one here would provision ``store.enc`` as a side effect and make a restore
    onto a fresh home report an existing store, and its lock file sits inside
    the very directory an encrypted restore replaces.
    """
    from daecore.memory.access_lock import store_access

    return store_access(_daecore_home(config), operation=operation)


def _remove_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def _discard_rollback_dir(path: Path) -> None:
    """Drop a rollback snapshot without ever failing the caller.

    Runs as the fence's ``finalize`` callback, i.e. after verification and
    before reopen: raising there aborts the reopen and arms an
    installation-wide RECOVERY_REQUIRED fence over a restore that already
    succeeded. On Windows a lingering handle on a copied `store.enc` or
    `index.db-wal` makes `rmtree` raise exactly that way. A leaked snapshot
    directory is a disk-space cost; a stranded fence stops every command.
    """
    shutil.rmtree(path, ignore_errors=True)


def _copy_existing(source: Path, target: Path) -> bool:
    target.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        return False
    shutil.copy2(source, target)
    return True


def resolve_encrypted_master_key(config) -> bytes:
    from daecore.security.sqlcipher_keystore import resolve_key

    try:
        verdict = resolve_key(
            config=config,
            encryption_required=True,
            create=False,
            existing_store=True,
        )
    except Exception as exc:
        raise BackupRestoreError(
            f'could not resolve encrypted-store key for backup/restore: {exc}'
        ) from exc
    if verdict.key is None:
        raise BackupRestoreError(
            'keystore returned no encrypted-store key for backup/restore'
        )
    return bytes(verdict.key)


def _index_sidecars(path: Path) -> list[Path]:
    return [path, path.with_name(path.name + '-wal'), path.with_name(path.name + '-shm')]


def _restore_rollback_dir(config, journal_id: str) -> Path:
    root = _daecore_home(config)
    root.mkdir(parents=True, exist_ok=True)
    normalized = str(journal_id).strip()
    if not normalized or any(ch not in '0123456789abcdef' for ch in normalized):
        raise BackupRestoreError('restore journal id is invalid')
    path = _restore_rollback_dir_path(config, normalized)
    if path.exists():
        raise BackupRestoreError('restore recovery snapshot already exists')
    path.mkdir()
    return path


def _restore_rollback_dir_path(config, journal_id: str) -> Path:
    return _RESTORE_ROLLBACK_FAMILY.rollback_dir_path(
        _daecore_home(config), journal_id,
    )


def _restore_stage_dir_path(config, journal_id: str) -> Path:
    normalized = str(journal_id).strip()
    if not normalized or any(ch not in '0123456789abcdef' for ch in normalized):
        raise BackupRestoreError('restore journal id is invalid')
    return _daecore_home(config) / 'recovery' / f'.restore-stage-{normalized}'


def _restore_snapshot_sha256(rollback_dir: Path) -> str:
    return _RESTORE_ROLLBACK_FAMILY.snapshot_sha256(rollback_dir)


def _load_restore_rollback_manifest(
    rollback_dir: Path,
    *,
    journal_id: str,
) -> dict[str, Any]:
    manifest = _RESTORE_ROLLBACK_FAMILY.load_manifest_header(
        rollback_dir,
        journal_id=journal_id,
    )
    for section in ('index', 'index_control', 'canonical_files'):
        rows = manifest.get(section)
        if not isinstance(rows, list):
            raise BackupRestoreError(
                f'restore recovery journal section {section} is invalid'
            )
        for row in rows:
            if (
                not isinstance(row, dict)
                or not isinstance(row.get('name'), str)
                or not isinstance(row.get('target'), str)
                or type(row.get('existed')) is not bool
            ):
                raise BackupRestoreError(
                    f'restore recovery journal section {section} is invalid'
                )
            if row['existed']:
                source = rollback_dir / section.replace('_', '-') / row['name']
                if not source.is_file() or source.is_symlink():
                    raise BackupRestoreError(
                        f'restore recovery snapshot is incomplete: {source}'
                    )
    projects = manifest.get('projects')
    if (
        not isinstance(projects, dict)
        or not isinstance(projects.get('target'), str)
        or type(projects.get('existed')) is not bool
    ):
        raise BackupRestoreError('restore recovery journal target metadata is invalid')
    if projects['existed'] and not (rollback_dir / 'projects').is_dir():
        raise BackupRestoreError('restore recovery projects snapshot is incomplete')
    keystore = manifest.get('keystore')
    if (
        not isinstance(keystore, dict)
        or not isinstance(keystore.get('target'), str)
        or type(keystore.get('existed')) is not bool
    ):
        raise BackupRestoreError('restore recovery keystore metadata is invalid')
    if keystore['existed'] and not (rollback_dir / 'keystore').is_dir():
        raise BackupRestoreError('restore recovery keystore snapshot is incomplete')
    return manifest


def _snapshot_restore_targets(
    config,
    rollback_dir: Path,
    *,
    journal_id: str,
) -> Path:
    """Snapshot destination files so a failed restore can be rolled back."""

    from daecore.storage.index_generations import (
        generation_activation_marker,
        pointer_path,
        resolve_index_path,
    )
    manifest: dict[str, Any] = {
        'schema_version': 1,
        'operation_type': 'daecore.cli.store.restore',
        'journal_id': journal_id,
        'index': [],
        'index_control': [],
        'canonical_files': [],
    }

    index_base = _config_path(config, 'index_path')
    if index_base is not None:
        # Snapshot the CURRENTLY-SERVED generation's sidecars (not the
        # unresolved base path, which may not exist under a pointer layout).
        index_path = resolve_index_path(index_base)
        for source in _index_sidecars(index_path):
            backup_name = source.name
            existed = _copy_existing(source, rollback_dir / 'index' / backup_name)
            manifest['index'].append({
                'name': backup_name,
                'target': str(source),
                'existed': existed,
            })
        for source in (
            pointer_path(index_base),
            generation_activation_marker(index_base),
        ):
            backup_name = source.name
            existed = _copy_existing(
                source, rollback_dir / 'index-control' / backup_name,
            )
            manifest['index_control'].append({
                'name': backup_name,
                'target': str(source),
                'existed': existed,
            })

    home = _daecore_home(config)
    for source in _index_sidecars(home / 'meta.enc'):
        backup_name = source.name
        existed = _copy_existing(
            source,
            rollback_dir / 'canonical-files' / backup_name,
        )
        manifest['canonical_files'].append({
            'name': backup_name,
            'target': str(source),
            'existed': existed,
        })
    projects = home / 'projects'
    projects_existed = projects.exists()
    if projects_existed:
        shutil.copytree(projects, rollback_dir / 'projects')
    manifest['projects'] = {
        'target': str(projects),
        'existed': projects_existed,
    }
    keystore = home / '.keystore'
    keystore_existed = keystore.exists()
    if keystore_existed:
        if not keystore.is_dir() or keystore.is_symlink():
            raise BackupRestoreError('restore target keystore is not a trusted directory')
        shutil.copytree(keystore, rollback_dir / 'keystore')
    manifest['keystore'] = {
        'target': str(keystore),
        'existed': keystore_existed,
    }

    manifest['journal_hash'] = rollback_journal_hash(manifest)
    manifest_path = rollback_dir / 'manifest.json'
    from daecore._atomic_file import atomic_write_bytes

    payload = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode('utf-8')
    if not atomic_write_bytes(manifest_path, payload):
        raise BackupRestoreError('restore recovery journal could not be published')
    return manifest_path


def _restore_rollback(config, rollback_dir: Path, *, journal_id: str) -> None:
    manifest = _load_restore_rollback_manifest(
        rollback_dir,
        journal_id=journal_id,
    )

    for item in manifest.get('index', []):
        target = Path(item['target'])
        source = rollback_dir / 'index' / item['name']
        if item.get('existed'):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        else:
            target.unlink(missing_ok=True)

    for item in manifest.get('index_control', []):
        target = Path(item['target'])
        source = rollback_dir / 'index-control' / item['name']
        if item.get('existed'):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        else:
            target.unlink(missing_ok=True)

    for item in manifest.get('canonical_files', []):
        target = Path(item['target'])
        source = rollback_dir / 'canonical-files' / item['name']
        if item.get('existed'):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        else:
            target.unlink(missing_ok=True)

    projects = manifest.get('projects') or {}
    if isinstance(projects, dict):
        target = Path(projects['target'])
        if target.exists():
            shutil.rmtree(target)
        if projects.get('existed'):
            shutil.copytree(rollback_dir / 'projects', target)

    keystore = manifest.get('keystore') or {}
    if isinstance(keystore, dict):
        target = Path(keystore['target'])
        if target.exists():
            shutil.rmtree(target)
        if keystore.get('existed'):
            shutil.copytree(rollback_dir / 'keystore', target)


class _StoreRestoreRecoveryAdapter:
    """Interpret and apply only the rollback snapshot bound to one restore."""

    @staticmethod
    def inspect(config, request):
        from daecore.operations.recovery import (
            OperationRecoveryError,
            OperationRecoveryPlan,
        )

        if (
            request.operation_type != 'daecore.cli.store.restore'
            or request.journal_kind != 'store-restore-v1'
        ):
            raise OperationRecoveryError('restore recovery lineage is invalid')
        rollback_dir = _restore_rollback_dir_path(config, request.journal_id)
        try:
            _load_restore_rollback_manifest(
                rollback_dir,
                journal_id=request.journal_id,
            )
            artifact_sha256 = _restore_snapshot_sha256(rollback_dir)
        except BackupRestoreError as exc:
            raise OperationRecoveryError(str(exc)) from exc
        return OperationRecoveryPlan(
            request=request,
            disposition='roll_back',
            resume_phase='rollback',
            expected_identity_sha256=request.frozen_identity_sha256,
            artifact_sha256=artifact_sha256,
            reason='the bound restore predecessor snapshot is complete',
        )

    @staticmethod
    def apply(config, plan, *, operation_context, recovery_fence=None) -> None:
        del recovery_fence
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.errors import OperationAuthorityError
        from daecore.operations.recovery import OperationRecoveryError

        if operation_context.descriptor.operation_type != plan.request.operation_type:
            raise OperationRecoveryError(
                'restore recovery context belongs to another operation'
            )
        try:
            operation_context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
            operation_context.require(Authority.INDEX_GENERATION, Effect.REPLACE)
            operation_context.require(Authority.RECOVERY_ARTIFACT, Effect.MUTATE)
            operation_context.require(Authority.KEY_MATERIAL, Effect.MUTATE)
            rollback_dir = _restore_rollback_dir_path(
                config,
                plan.request.journal_id,
            )
            with _store_access_for(config, operation='store restore recovery'):
                _restore_rollback(
                    config,
                    rollback_dir,
                    journal_id=plan.request.journal_id,
                )
                _remove_dir(_restore_stage_dir_path(config, plan.request.journal_id))
        except (BackupRestoreError, OperationAuthorityError, OSError) as exc:
            raise OperationRecoveryError(
                f'restore rollback could not be applied: {exc}'
            ) from exc

    @staticmethod
    def finalize(config, plan, *, operation_context) -> None:
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.errors import OperationAuthorityError
        from daecore.operations.recovery import OperationRecoveryError

        if operation_context.descriptor.operation_type != plan.request.operation_type:
            raise OperationRecoveryError(
                'restore recovery context belongs to another operation'
            )
        try:
            operation_context.require(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
            _remove_dir(
                _restore_rollback_dir_path(config, plan.request.journal_id)
            )
            _remove_dir(_restore_stage_dir_path(config, plan.request.journal_id))
        except (BackupRestoreError, OperationAuthorityError, OSError) as exc:
            raise OperationRecoveryError(
                f'restore recovery snapshot could not be finalized: {exc}'
            ) from exc


STORE_RESTORE_RECOVERY_ADAPTER = _StoreRestoreRecoveryAdapter()


def _remove_encrypted_snapshot_stage(path: Path) -> None:
    for candidate in (
        path,
        Path(str(path) + '-wal'),
        Path(str(path) + '-shm'),
    ):
        candidate.unlink(missing_ok=True)


def backup_encrypted_store(
    source_path: Path,
    dest_path: Path,
    key: bytes,
) -> Path:
    """Create a consistent SQLCipher online snapshot and publish it atomically.

    A source read transaction pins one database snapshot. SQLCipher's online
    backup API copies that snapshot into a separately keyed destination, so a
    writer may continue committing without a split main-file/WAL race. The
    destination is checkpointed, cipher-verified, and compared with the pinned
    source using a full user-table semantic digest before ``os.replace``.
    Ciphertext bytes are not expected to match because the destination has its
    own page encryption state.

    Raises :class:`BackupRestoreError` if the source does not exist, the online
    snapshot/checkpoint fails, or the destination fails integrity or semantic
    verification.
    """
    from daecore.storage.encrypted import open_encrypted_db, verify_page_integrity
    from daecore.storage.fs_safety import StoreFsUnsafeError

    source_path = Path(source_path)
    dest_path = Path(dest_path)

    if not source_path.exists():
        raise BackupRestoreError(f'encrypted store not found: {source_path}')

    partial_path = dest_path.with_suffix(dest_path.suffix + '.partial')
    dest_wal = Path(str(dest_path) + '-wal')
    dest_shm = Path(str(dest_path) + '-shm')
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    _remove_encrypted_snapshot_stage(partial_path)

    source_digest: str | None = None
    try:
        source = open_encrypted_db(source_path, key, mode='recovery-ro')
        try:
            source.execute('BEGIN')
            source_digest = semantic_database_digest(source)
            destination = open_encrypted_db(
                partial_path,
                key,
                durability='full',
            )
            try:
                source.backup(destination)
                checkpoint = destination.execute(
                    'PRAGMA wal_checkpoint(TRUNCATE)'
                ).fetchone()
                if checkpoint is None or len(checkpoint) < 3:
                    raise BackupRestoreError(
                        'destination WAL checkpoint returned no completion verdict'
                    )
                busy, log_frames, checkpointed = (int(value) for value in checkpoint[:3])
                if busy or (log_frames >= 0 and checkpointed < log_frames):
                    raise BackupRestoreError(
                        'destination WAL checkpoint did not complete: '
                        f'busy={busy}, log={log_frames}, checkpointed={checkpointed}'
                    )
            finally:
                destination.close()
        finally:
            if source.in_transaction:
                source.rollback()
            source.close()
    except StoreFsUnsafeError as exc:
        _remove_encrypted_snapshot_stage(partial_path)
        raise BackupRestoreError(
            'source store filesystem is unsafe; relocate with '
            '`daecore store relocate` before backing up: '
            f'{exc}'
        ) from exc
    except BackupRestoreError:
        _remove_encrypted_snapshot_stage(partial_path)
        raise
    except Exception as exc:
        _remove_encrypted_snapshot_stage(partial_path)
        raise BackupRestoreError(
            f'online SQLCipher snapshot of {source_path} failed: {exc}'
        ) from exc

    # Verify both physical cipher integrity and logical snapshot equivalence.
    try:
        conn_verify = open_encrypted_db(partial_path, key, mode='recovery-ro')
        try:
            if not verify_page_integrity(conn_verify):
                raise BackupRestoreError(
                    f'cipher_integrity_check failed on backup at {partial_path}'
                )
            destination_digest = semantic_database_digest(conn_verify)
            if destination_digest != source_digest:
                raise BackupRestoreError(
                    'backup semantic digest differs from the pinned source snapshot'
                )
        finally:
            conn_verify.close()
    except BackupRestoreError:
        _remove_encrypted_snapshot_stage(partial_path)
        raise
    except Exception as exc:
        _remove_encrypted_snapshot_stage(partial_path)
        raise BackupRestoreError(
            f'post-backup integrity verification failed for {partial_path}: {exc}'
        ) from exc

    # The staged database is self-contained; no independently-copied WAL is
    # published alongside it.
    try:
        os.replace(partial_path, dest_path)
    except OSError as exc:
        _remove_encrypted_snapshot_stage(partial_path)
        raise BackupRestoreError(
            f'atomic rename of {partial_path} to {dest_path} failed: {exc}'
        ) from exc
    for sidecar in (
        dest_wal,
        dest_shm,
        Path(str(partial_path) + '-wal'),
        Path(str(partial_path) + '-shm'),
    ):
        try:
            sidecar.unlink(missing_ok=True)
        except OSError as exc:
            # The verified main database is already published. A transient
            # scanner/AV lock on cleanup is not an atomic-publication failure;
            # later opens/checkpoints can retire the inert sidecar.
            _LOG.warning(
                "encrypted backup published but sidecar cleanup failed for %s: %s",
                sidecar,
                type(exc).__name__,
            )

    return dest_path


def restore_encrypted_store(
    backup_path: Path,
    dest_path: Path,
    key: bytes,
) -> Path:
    """Copy an encrypted backup back to ``dest_path`` and verify it opens.

    Plain OS-level copy is the symmetric inverse of :func:`backup_encrypted_store`.
    Raises :class:`BackupRestoreError` if the backup file does not exist or the
    restored copy fails integrity verification.
    """
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.setup.fs_probe import read_virtualization_ack
    from daecore.storage.encrypted import (
        open_encrypted_db,
        store_home_for_db,
        verify_page_integrity,
    )
    from daecore.storage.fs_safety import ensure_active_store_fs

    require_operation_authority(Authority.CANONICAL_STORE, Effect.REPLACE)
    backup_path = Path(backup_path)
    dest_path = Path(dest_path)

    if not backup_path.exists():
        raise BackupRestoreError(f'backup file not found: {backup_path}')

    ensure_active_store_fs(
        store_home_for_db(dest_path),
        ack_present=read_virtualization_ack() is not None,
    )
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = dest_path.with_suffix(dest_path.suffix + '.partial')
    partial_wal = Path(str(partial_path) + '-wal')
    backup_wal = Path(str(backup_path) + '-wal')
    dest_wal = Path(str(dest_path) + '-wal')
    try:
        shutil.copy2(str(backup_path), str(partial_path))
        if backup_wal.exists():
            shutil.copy2(str(backup_wal), str(partial_wal))
    except OSError as exc:
        partial_path.unlink(missing_ok=True)
        partial_wal.unlink(missing_ok=True)
        raise BackupRestoreError(
            f'copy of backup {backup_path} to {partial_path} failed: {exc}'
        ) from exc

    try:
        conn_verify = open_encrypted_db(partial_path, key, mode='recovery-ro')
        try:
            if not verify_page_integrity(conn_verify):
                raise BackupRestoreError(
                    f'cipher_integrity_check failed on restored copy at {partial_path}'
                )
        finally:
            conn_verify.close()
    except BackupRestoreError:
        partial_path.unlink(missing_ok=True)
        partial_wal.unlink(missing_ok=True)
        raise
    except Exception as exc:
        partial_path.unlink(missing_ok=True)
        partial_wal.unlink(missing_ok=True)
        raise BackupRestoreError(
            f'integrity verification failed for restored copy {partial_path}: {exc}'
        ) from exc

    try:
        os.replace(partial_path, dest_path)
        if partial_wal.exists():
            os.replace(partial_wal, dest_wal)
        else:
            dest_wal.unlink(missing_ok=True)
    except OSError as exc:
        partial_path.unlink(missing_ok=True)
        partial_wal.unlink(missing_ok=True)
        raise BackupRestoreError(
            f'atomic rename of {partial_path} to {dest_path} failed: {exc}'
        ) from exc

    return dest_path
