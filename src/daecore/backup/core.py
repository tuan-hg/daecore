"""Checkpoint-restore rollback primitives and the store-restore recovery adapter."""
from __future__ import annotations

import json
import shutil
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from daecore import disk_capacity, file_probe
from daecore.operations.rollback_snapshot import (
    RollbackSnapshotFamily,
    rollback_journal_hash,
)
from daecore.paths import home as default_home
from daecore.storage.database import database_family_paths
from daecore.storage.encrypted_snapshot import BackupRestoreError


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
    if not file_probe.path_exists(source):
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
                if not file_probe.path_is_file(source) or file_probe.path_is_symlink(source):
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
    if projects['existed'] and not file_probe.path_is_dir(rollback_dir / 'projects'):
        raise BackupRestoreError('restore recovery projects snapshot is incomplete')
    keystore = manifest.get('keystore')
    if (
        not isinstance(keystore, dict)
        or not isinstance(keystore.get('target'), str)
        or type(keystore.get('existed')) is not bool
    ):
        raise BackupRestoreError('restore recovery keystore metadata is invalid')
    if keystore['existed'] and not file_probe.path_is_dir(rollback_dir / 'keystore'):
        raise BackupRestoreError('restore recovery keystore snapshot is incomplete')
    return manifest


def snapshot_restore_targets(
    config,
    rollback_dir: Path,
    *,
    journal_id: str,
    family: RollbackSnapshotFamily = _RESTORE_ROLLBACK_FAMILY,
    measure_index=nullcontext,
) -> Path:
    """Snapshot destination files so a failed restore can be rolled back.

    ``measure_index`` wraps the index export, so a caller can time it apart
    from the plain file copies.
    """

    from daecore.artifact_cleanup import prepare_capacity
    from daecore.storage.index.pointer import (
        generation_activation_marker,
        pointer_path,
        resolve_index_path,
    )
    home = _daecore_home(config)
    index_base = _config_path(config, 'index_path')
    rollback_dir.mkdir(parents=True, exist_ok=True)

    def inspect_capacity():
        paths = database_family_paths(home / 'meta.enc')
        for directory in (home / 'projects', home / '.keystore'):
            if file_probe.path_is_dir(directory):
                paths.extend(path for path in file_probe.path_rglob(directory, '*') if file_probe.path_is_file(path))
        required = disk_capacity.logical_file_bytes(paths) + 1024 * 1024
        if index_base is not None:
            # A settled SQL snapshot can temporarily hold main and WAL; shared
            # payload objects stay pinned in place, rather than being recopied.
            required += 3 * disk_capacity.logical_file_bytes(database_family_paths(resolve_index_path(index_base)))
            required += disk_capacity.logical_file_bytes((pointer_path(index_base), generation_activation_marker(index_base)))
        return disk_capacity.assess_capacity([(rollback_dir, required)])

    try:
        capacity = prepare_capacity(home, inspect=inspect_capacity, fits=lambda plan: plan.sufficient,
                                    index_path=index_base).after
    except OSError as exc:
        raise BackupRestoreError(f'rollback copy storage cannot be measured: {exc}') from exc
    if capacity.sufficient is not True:
        shortfall = capacity.shortfall
        detail = (f'{shortfall.required_bytes} additional bytes needed; {shortfall.free_bytes} are free'
                  if shortfall is not None else f'capacity unavailable: {capacity.error}')
        raise BackupRestoreError(f'rollback copy cannot fit under {rollback_dir}: {detail}')
    manifest: dict[str, Any] = {
        'schema_version': 1,
        'operation_type': family.operation_type,
        'journal_id': journal_id,
        'index': [],
        'index_control': [],
        'canonical_files': [],
    }

    if index_base is not None:
        from daecore.storage.index.snapshots import snapshot_family

        # Export one committed metadata snapshot, with independent shared
        # protection. Its WAL is folded into the snapshot rather than copied
        # beside a descriptor that names another generation's payload root.
        index_path = resolve_index_path(index_base)
        with measure_index():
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

    for source in database_family_paths(home / 'meta.enc'):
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
    projects_existed = file_probe.path_exists(projects)
    if projects_existed:
        shutil.copytree(projects, rollback_dir / 'projects')
    manifest['projects'] = {
        'target': str(projects),
        'existed': projects_existed,
    }
    keystore = home / '.keystore'
    keystore_existed = file_probe.path_exists(keystore)
    if keystore_existed:
        if not file_probe.path_is_dir(keystore) or file_probe.path_is_symlink(keystore):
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
        if file_probe.path_exists(target):
            shutil.rmtree(target)
        if projects.get('existed'):
            shutil.copytree(rollback_dir / 'projects', target)

    keystore = manifest.get('keystore') or {}
    if isinstance(keystore, dict):
        target = Path(keystore['target'])
        if file_probe.path_exists(target):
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
            with _store_access_for(config, operation='memory restore recovery'), _RESTORE_ROLLBACK_FAMILY.read(_daecore_home(config), plan.request.journal_id):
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
    def release_verified_work(home: Path, completion):
        return (_RESTORE_ROLLBACK_FAMILY.release(Path(home), completion.operation_journal_id),)


STORE_RESTORE_RECOVERY_ADAPTER = _StoreRestoreRecoveryAdapter()
