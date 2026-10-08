"""Encrypted-store snapshot and checkpoint-restore primitives."""
from __future__ import annotations

import contextlib
import json
import logging
import shutil
from pathlib import Path
from typing import Any

from daecore._durable_file import durable_replace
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
    from daecore.memory.canonical.access_lock import store_access

    return store_access(_daecore_home(config), operation=operation)


def _copy_existing(source: Path, target: Path) -> bool:
    target.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        return False
    shutil.copy2(source, target)
    return True


def resolve_encrypted_master_key(config) -> bytes:
    from daecore.security.key_material import resolve_master

    try:
        return bytes(
            resolve_master(config=config, home=_daecore_home(config)).key
        )
    except Exception as exc:
        raise BackupRestoreError(
            f'could not resolve encrypted-store key for backup/restore: {exc}'
        ) from exc


def _index_sidecars(path: Path) -> list[Path]:
    return [path, path.with_name(path.name + '-wal'), path.with_name(path.name + '-shm')]


def _restore_rollback_dir_path(config, journal_id: str) -> Path:
    return _RESTORE_ROLLBACK_FAMILY.rollback_dir_path(
        _daecore_home(config), journal_id,
    )


def _restore_snapshot_sha256(rollback_dir: Path) -> str:
    return _RESTORE_ROLLBACK_FAMILY.snapshot_sha256(rollback_dir)


def _load_restore_rollback_manifest(
    rollback_dir: Path,
    *,
    journal_id: str,
    family: RollbackSnapshotFamily = _RESTORE_ROLLBACK_FAMILY,
) -> dict[str, Any]:
    manifest = family.load_manifest_header(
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


def snapshot_restore_targets(
    config,
    rollback_dir: Path,
    *,
    journal_id: str,
    family: RollbackSnapshotFamily = _RESTORE_ROLLBACK_FAMILY,
) -> Path:
    """Snapshot destination files so a failed restore can be rolled back."""

    from daecore.storage.index.pointer import (
        generation_activation_marker,
        pointer_path,
        resolve_index_path,
    )
    manifest: dict[str, Any] = {
        'schema_version': 1,
        'operation_type': family.operation_type,
        'journal_id': journal_id,
        'index': [],
        'index_control': [],
        'canonical_files': [],
    }

    index_base = _config_path(config, 'index_path')
    if index_base is not None:
        from daecore.storage.index.snapshots import snapshot_family

        # Export one committed metadata snapshot, with independent shared
        # protection. Its WAL is folded into the snapshot rather than copied
        # beside a descriptor that names another generation's payload root.
        index_path = resolve_index_path(index_base)
        manifest['index'] = snapshot_family(index_path, rollback_dir / 'index')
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
    from daecore._atomic_file import publish_bytes

    payload = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode('utf-8')
    try:
        publish_bytes(manifest_path, payload, owner_home=home)
    except OSError as exc:
        raise BackupRestoreError('restore recovery journal could not be published') from exc
    return manifest_path


def restore_rollback(
    config, rollback_dir: Path, *, journal_id: str,
    family: RollbackSnapshotFamily = _RESTORE_ROLLBACK_FAMILY,
) -> None:
    manifest = _load_restore_rollback_manifest(
        rollback_dir,
        journal_id=journal_id,
        family=family,
    )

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

    # Restore custody before opening the encrypted rollback descriptor.
    from daecore.storage.index.snapshots import restore_families

    restore_families(manifest.get('index', []), rollback_dir / 'index')
    for item in manifest.get('index_control', []):
        target = Path(item['target'])
        source = rollback_dir / 'index-control' / item['name']
        if item.get('existed'):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        else:
            target.unlink(missing_ok=True)


class _StoreRestoreRecoveryAdapter:
    """Interpret and apply only the rollback snapshot bound to one restore."""

    @staticmethod
    def inspect(config, request):
        from daecore.operations.recovery_contracts import (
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
            with _RESTORE_ROLLBACK_FAMILY.read(_daecore_home(config), request.journal_id):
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
        from daecore.operations.recovery_contracts import OperationRecoveryError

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
            with _store_access_for(config, operation='store restore recovery'), _RESTORE_ROLLBACK_FAMILY.read(_daecore_home(config), plan.request.journal_id):
                restore_rollback(
                    config,
                    rollback_dir,
                    journal_id=plan.request.journal_id,
                )
        except (BackupRestoreError, OperationAuthorityError, OSError) as exc:
            raise OperationRecoveryError(
                f'restore rollback could not be applied: {exc}'
            ) from exc

    @staticmethod
    def finalize(config, plan, *, operation_context) -> None:
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.errors import OperationAuthorityError
        from daecore.operations.recovery_contracts import OperationRecoveryError

        if operation_context.descriptor.operation_type != plan.request.operation_type:
            raise OperationRecoveryError(
                'restore recovery context belongs to another operation'
            )
        try:
            operation_context.require(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
        except (BackupRestoreError, OperationAuthorityError, OSError) as exc:
            raise OperationRecoveryError(
                f'restore recovery snapshot could not be finalized: {exc}'
            ) from exc

    @staticmethod
    def release_verified_work(home: Path, journal_id: str):
        return (_RESTORE_ROLLBACK_FAMILY.release(Path(home), journal_id),)


STORE_RESTORE_RECOVERY_ADAPTER = _StoreRestoreRecoveryAdapter()


class EncryptedStoreSnapshot:
    """Pin a read view before copying it, without retaining a caller's writer lock.

    The caller must prevent store replacement for this context's lifetime.
    Checkpoint creation does so through operation admission; ordinary WAL
    writers can commit after every database in the checkpoint has been pinned.
    """

    def __init__(self, source_path: Path, key: bytes):
        self.path, self._key = Path(source_path), key
        self._connection = None

    def __enter__(self):
        from daecore.storage.database import StoreFsUnsafeError, open_encrypted_db

        if self._connection is not None:
            raise BackupRestoreError('encrypted snapshot is already open')
        if not self.path.exists():
            raise BackupRestoreError(f'encrypted store not found: {self.path}')
        try:
            self._connection = open_encrypted_db(self.path, self._key, mode='recovery-ro')
            self._connection.execute('BEGIN')
            # BEGIN alone is deferred. Read a page now so every later digest
            # and online backup sees this exact snapshot, including its WAL.
            self._connection.execute('SELECT rootpage FROM sqlite_master LIMIT 1').fetchone()
        except BaseException as exc:
            self.__exit__(None, None, None)
            if not isinstance(exc, Exception):
                raise
            if isinstance(exc, StoreFsUnsafeError):
                raise BackupRestoreError(
                    'source store filesystem is unsafe; relocate with '
                    f'`daecore store relocate` before backing up: {exc}'
                ) from exc
            raise BackupRestoreError(f'could not pin encrypted snapshot of {self.path}: {exc}') from exc
        return self

    def __exit__(self, *_exc):
        source, self._connection = self._connection, None
        if source is not None:
            try:
                if source.in_transaction:
                    source.rollback()
            finally:
                source.close()

    def backup_to(self, destination: Path, *, owner_home: Path | None = None) -> Path:
        if self._connection is None:
            raise BackupRestoreError('encrypted snapshot is not open')
        return _copy_encrypted_store(
            self._connection, self.path, destination, self._key, owner_home=owner_home,
        )


def backup_encrypted_store(
    source_path: Path,
    dest_path: Path,
    key: bytes,
    *,
    owner_home: Path | None = None,
) -> Path:
    """Create a consistent SQLCipher online snapshot and publish it atomically.

    A source read transaction pins one database snapshot. SQLCipher's online
    backup API copies that snapshot into a separately keyed destination, so a
    writer may continue committing without a split main-file/WAL race. The
    destination is checkpointed, cipher-verified, and compared with the pinned
    source using a full user-table semantic digest before durable publication.
    Ciphertext bytes are not expected to match because the destination has its
    own page encryption state.

    Raises :class:`BackupRestoreError` if the source does not exist, the online
    snapshot/checkpoint fails, or the destination fails integrity or semantic
    verification.
    """
    source_path = Path(source_path)
    if not source_path.exists():
        raise BackupRestoreError(f'encrypted store not found: {source_path}')
    return _copy_encrypted_store(None, source_path, dest_path, key, owner_home=owner_home)


def _copy_encrypted_store(source, source_path: Path, dest_path: Path, key: bytes,
                          *, owner_home: Path | None) -> Path:
    from daecore.storage.database import open_encrypted_db, verify_page_integrity

    dest_path = Path(dest_path)

    from daecore._atomic_file import publication_area
    from daecore._exclusive_lock import LockHeldError
    from daecore.work import WorkArea, WorkError

    if source_path.resolve() == dest_path.resolve() or (
        dest_path.exists() and source_path.samefile(dest_path)
    ):
        raise BackupRestoreError('the snapshot destination is the source database')
    # Replacing a database while an older WAL can still replay is unsafe.
    # The caller must close/checkpoint the destination before replacement.
    target_wal = Path(str(dest_path) + '-wal')
    if target_wal.exists() and target_wal.stat().st_size:
        raise BackupRestoreError('snapshot destination has a WAL; close and checkpoint it first')
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        area = (WorkArea.for_publication(owner_home, dest_path)
                if owner_home is not None else publication_area(dest_path))
        with area.allocate('encrypted-snapshot', reason='unpublished encrypted snapshot') as work, contextlib.ExitStack() as readers:
            work.payload.mkdir()
            partial_path = work.payload / 'snapshot.enc'
            dest_wal = Path(str(dest_path) + '-wal')
            dest_shm = Path(str(dest_path) + '-shm')

            source_digest: str | None = None
            try:
                if source is None:
                    source = readers.enter_context(EncryptedStoreSnapshot(source_path, key))._connection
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
            except BackupRestoreError:
                raise
            except Exception as exc:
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
                raise
            except Exception as exc:
                raise BackupRestoreError(
                    f'post-backup integrity verification failed for {partial_path}: {exc}'
                ) from exc

            # The staged database is self-contained; no independently-copied WAL is
            # published alongside it.
            try:
                durable_replace(partial_path, dest_path)
            except OSError as exc:
                raise BackupRestoreError(
                    f'backup publication to {dest_path} could not confirm durability; '
                    f'the destination may already contain the verified snapshot: {exc}'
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
    except (OSError, WorkError, LockHeldError) as exc:
        raise BackupRestoreError(f'encrypted snapshot work could not be acquired: {exc}') from exc
