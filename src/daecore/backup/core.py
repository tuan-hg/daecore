"""Checkpoint-restore rollback snapshots and the store-restore recovery adapter."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

from daecore import disk_capacity, file_probe
from daecore.operations.rollback_snapshot import RollbackSnapshotFamily, SnapshotLayout
from daecore.paths import home as default_home
from daecore.storage.database import database_family_paths
from daecore.storage.encrypted_snapshot import BackupRestoreError


class _RestoreRecoveryRequired(BackupRestoreError):
    """The rollback snapshot must remain for operation-specific recovery."""


RESTORE_ROLLBACK_FAMILY = RollbackSnapshotFamily(
    label='restore',
    operation_type='daecore.cli.store.restore',
    error=BackupRestoreError,
)
#: The home state a restore or runtime update may replace: the served index with
#: its pointer and activation marker, the canonical store files, projects and keys.
_HOME_LAYOUT = SnapshotLayout(
    rows=('index', 'index_control', 'canonical_files'),
    trees=('projects', 'keystore'),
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


def _require_rollback_capacity(home: Path, index_base: Path | None, rollback_dir: Path, *, error) -> None:
    """Refuse a rollback copy that cannot fit, after at most one eligible cleanup pass."""
    from daecore.artifact_cleanup import prepare_capacity
    from daecore.storage.index.pointer import (
        generation_activation_marker,
        pointer_path,
        resolve_index_path,
    )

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
        raise error(f'rollback copy storage cannot be measured: {exc}') from exc
    if capacity.sufficient is not True:
        shortfall = capacity.shortfall
        detail = (f'{shortfall.required_bytes} additional bytes needed; {shortfall.free_bytes} are free'
                  if shortfall is not None else f'capacity unavailable: {capacity.error}')
        raise error(f'rollback copy cannot fit under {rollback_dir}: {detail}')


def snapshot_restore_targets(
    config,
    rollback_dir: Path,
    *,
    journal_id: str,
    family: RollbackSnapshotFamily = RESTORE_ROLLBACK_FAMILY,
    measure_index=nullcontext,
) -> Path:
    """Snapshot the home state a restore replaces so a failed restore can be rolled back.

    ``measure_index`` wraps the index export, so a caller can time it apart
    from the plain file copies.
    """
    from daecore.storage.index.pointer import (
        generation_activation_marker,
        pointer_path,
        resolve_index_path,
    )
    from daecore.storage.index.snapshots import snapshot_family

    home = _daecore_home(config)
    index_base = _config_path(config, 'index_path')
    capture = family.capture(rollback_dir, _HOME_LAYOUT, journal_id=journal_id, owner_home=home)
    _require_rollback_capacity(home, index_base, rollback_dir, error=family.error)
    if index_base is not None:
        # Export one committed metadata snapshot, with independent shared
        # protection. Its WAL is folded into the snapshot rather than copied
        # beside a descriptor that names another generation's payload root.
        with measure_index():
            capture.record('index', snapshot_family(resolve_index_path(index_base), capture.section('index')))
        capture.copy_files('index_control', (pointer_path(index_base), generation_activation_marker(index_base)))
    capture.copy_files('canonical_files', database_family_paths(home / 'meta.enc'))
    capture.copy_tree('projects', home / 'projects')
    keystore = home / '.keystore'
    if file_probe.path_exists(keystore) and (
        not file_probe.path_is_dir(keystore) or file_probe.path_is_symlink(keystore)
    ):
        raise family.error(f'{family.label} target keystore is not a trusted directory')
    capture.copy_tree('keystore', keystore)
    return capture.seal()


def restore_rollback(
    config,
    rollback_dir: Path,
    *,
    journal_id: str,
    family: RollbackSnapshotFamily = RESTORE_ROLLBACK_FAMILY,
) -> None:
    """Put back the home state a restore snapshot recorded."""
    from daecore.storage.index.snapshots import restore_families

    snapshot = family.load(rollback_dir, _HOME_LAYOUT, journal_id=journal_id, owner_home=_daecore_home(config))
    snapshot.restore_files('canonical_files')
    snapshot.restore_tree('projects')
    snapshot.restore_tree('keystore')
    # Restore custody before opening the encrypted rollback descriptor.
    restore_families(snapshot.rows('index'), snapshot.section('index'))
    snapshot.restore_files('index_control')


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
        home = _daecore_home(config)
        rollback_dir = RESTORE_ROLLBACK_FAMILY.rollback_dir_path(home, request.journal_id)
        try:
            with RESTORE_ROLLBACK_FAMILY.read(home, request.journal_id):
                RESTORE_ROLLBACK_FAMILY.load(rollback_dir, _HOME_LAYOUT, journal_id=request.journal_id, owner_home=home)
                artifact_sha256 = RESTORE_ROLLBACK_FAMILY.snapshot_sha256(rollback_dir)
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
            home = _daecore_home(config)
            rollback_dir = RESTORE_ROLLBACK_FAMILY.rollback_dir_path(home, plan.request.journal_id)
            with (_store_access_for(config, operation='memory restore recovery'),
                  RESTORE_ROLLBACK_FAMILY.read(home, plan.request.journal_id)):
                restore_rollback(config, rollback_dir, journal_id=plan.request.journal_id)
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
        return (RESTORE_ROLLBACK_FAMILY.release(Path(home), completion.operation_journal_id),)


STORE_RESTORE_RECOVERY_ADAPTER = _StoreRestoreRecoveryAdapter()
