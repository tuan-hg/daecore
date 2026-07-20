"""Full same-host backup and restore helpers."""
from __future__ import annotations

import json
import os
import platform
import shutil
import sys
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore.memory.store import ECS_MARKER_FILENAME, MemoryStore
from daecore.operations.rollback_snapshot import (
    RollbackSnapshotFamily,
    rollback_journal_hash,
)
from daecore.paths import home as default_home
from daecore.sqlite_identity import semantic_database_digest

BACKUP_SCHEMA_VERSION = 2
BACKUP_KIND = 'daecore_full_backup'
INDEX_BACKUP_NAME = 'index.db'
MEMORY_BACKUP_DIR = 'memory'


@dataclass(frozen=True)
class FullBackupResult:
    path: Path
    manifest: Path
    index_included: bool
    memory_included: bool


@dataclass(frozen=True)
class FullRestoreResult:
    path: Path
    manifest: Path
    index_restored: bool
    memory_restored: bool
    replaced_existing: bool
    key_migration_required: bool


class BackupRestoreError(RuntimeError):
    """Raised when a full backup or restore cannot be completed safely."""


_RESTORE_ROLLBACK_FAMILY = RollbackSnapshotFamily(
    label='restore',
    operation_type='daecore.cli.store.restore',
    error=BackupRestoreError,
)


def _utc_now_text() -> str:
    return datetime.now(UTC).isoformat().replace('+00:00', 'Z')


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


def _source_info(config) -> dict[str, Any]:
    return {
        'repo_root': str(_config_path(config, 'repo_root') or ''),
        'memory_root': str(_config_path(config, 'memory_root') or ''),
        'daecore_home': str(_daecore_home(config)),
        'platform': sys.platform,
        'machine': platform.node(),
    }


def _validate_backup_target(target: Path, *, force: bool) -> None:
    if target.exists():
        if target.is_dir():
            has_entries = any(target.iterdir())
            if has_entries and not force:
                raise BackupRestoreError(
                    f'backup target is not empty: {target}; pass --force to replace it'
                )
            if force and has_entries:
                if not _has_backup_manifest(target):
                    raise BackupRestoreError(
                        f'backup target is not a Daecore backup directory: {target}'
                    )
        else:
            raise BackupRestoreError(
                f'backup target exists and is not a directory: {target}'
            )


def _unused_sibling(path: Path, marker: str) -> Path:
    for attempt in range(1000):
        candidate = path.with_name(f'.{path.name}.{marker}.{os.getpid()}.{attempt}')
        if not candidate.exists():
            return candidate
    raise BackupRestoreError(f'could not allocate temporary backup path near {path}')


def _stage_backup_dir(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = _unused_sibling(target, 'tmp')
    stage.mkdir()
    return stage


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


def _commit_staged_backup(stage: Path, target: Path) -> None:
    rollback: Path | None = None
    if target.exists():
        rollback = _unused_sibling(target, 'rollback')
        target.rename(rollback)
    try:
        stage.rename(target)
    except Exception:
        if rollback is not None and rollback.exists() and not target.exists():
            rollback.rename(target)
        raise
    if rollback is not None:
        _remove_dir(rollback)


def _has_backup_manifest(path: Path) -> bool:
    manifest_path = path / 'manifest.json'
    if not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(manifest, dict) and manifest.get('kind') == BACKUP_KIND


def _backup_sqlite_index(config, target: Path) -> bool:
    from daecore.storage import snapshot_index_copy
    from daecore.storage.index_generations import resolve_index_path

    index_path = _config_path(config, 'index_path')
    if index_path is None:
        return False
    # Resolve to the currently-installed generation so the backup captures
    # what is actually served, not a legacy base path a pointer has moved on
    # from.
    index_path = resolve_index_path(index_path)
    if not index_path.exists():
        return False
    snapshot_index_copy(index_path, target)
    return True


def _copy_file_or_empty(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.exists():
        shutil.copy2(source, target)
    else:
        target.write_text('', encoding='utf-8', newline='\n')


def _encrypted_project_stores(root: Path) -> list[tuple[str, Path]]:
    projects = root / 'projects'
    if not projects.is_dir():
        return []
    return [
        (project_dir.name, project_dir / 'store.enc')
        for project_dir in sorted(projects.iterdir())
        if project_dir.is_dir() and (project_dir / 'store.enc').is_file()
    ]


def _resolve_encrypted_master_key(config) -> bytes:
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


def _snapshot_encrypted_memory_store(config, target: Path) -> bool:
    from daecore.security.keys import derive_project_key

    daecore_home = _daecore_home(config)
    projects = _encrypted_project_stores(daecore_home)
    if not projects:
        return False

    master_key = _resolve_encrypted_master_key(config)
    for project_id, store_path in projects:
        project_key = derive_project_key(master_key, project_id)
        backup_encrypted_store(
            store_path,
            target / 'projects' / project_id / 'store.enc',
            project_key,
        )
    return True


def _snapshot_memory_store(config, target: Path) -> bool:
    from daecore.storage.fs_safety import StoreFsUnsafeError

    try:
        store = MemoryStore(config)
    except StoreFsUnsafeError:
        # Store home refused for active use. A JSONL store is a pure-read
        # snapshot (no WAL), so a read-only construction can still back it up
        # in place. An encrypted store's snapshot below performs a WAL
        # checkpoint -- a write the unsafe filesystem is exactly what the guard
        # blocks -- so backup_encrypted_store re-raises there and cmd_backup
        # directs the operator to relocate to a local path first.
        store = MemoryStore(config, recovery_ro=True)
    if getattr(store, 'backend_kind', None) == 'sqlcipher':
        return _snapshot_encrypted_memory_store(config, target)
    with store._locked():
        _copy_file_or_empty(store.records_path, target / 'records.jsonl')
        _copy_file_or_empty(store.events_path, target / 'events.jsonl')
        _copy_file_or_empty(store.edges_path, target / 'edges.jsonl')
    return True


def _write_manifest(
    config,
    target: Path,
    *,
    index_included: bool,
    memory_included: bool,
) -> Path:
    memory_store = _memory_store_manifest(
        target / MEMORY_BACKUP_DIR,
        included=memory_included,
    )
    manifest = {
        'schema_version': BACKUP_SCHEMA_VERSION,
        'kind': BACKUP_KIND,
        'created_at': _utc_now_text(),
        'source': _source_info(config),
        'sqlite_index': {
            'included': index_included,
            'path': INDEX_BACKUP_NAME if index_included else None,
            'encrypted': (
                not _index_backup_is_plaintext(target / INDEX_BACKUP_NAME)
                if index_included else None
            ),
        },
        'memory_store': memory_store,
    }
    manifest_path = target / 'manifest.json'
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
        newline='\n',
    )
    return manifest_path


def _index_backup_is_plaintext(path: Path) -> bool:
    from daecore.storage.index_key import is_plaintext_sqlite

    return is_plaintext_sqlite(path)


def _memory_store_manifest(memory_dir: Path, *, included: bool) -> dict[str, Any]:
    base: dict[str, Any] = {
        'included': included,
        'path': MEMORY_BACKUP_DIR,
    }
    projects_root = memory_dir / 'projects'
    if projects_root.is_dir():
        projects = [
            {
                'id': project_dir.name,
                'path': f'projects/{project_dir.name}/store.enc',
            }
            for project_dir in sorted(projects_root.iterdir())
            if project_dir.is_dir() and (project_dir / 'store.enc').is_file()
        ]
        return {
            **base,
            'backend': 'sqlcipher',
            'projects': projects,
        }
    return {
        **base,
        'backend': 'jsonl',
        'files': ['records.jsonl', 'events.jsonl', 'edges.jsonl'],
    }


def create_full_backup(
    config,
    path: str | Path,
    *,
    force: bool = False,
) -> FullBackupResult:
    """Create a same-host backup of the index and canonical memory store."""
    target = Path(path)
    _validate_backup_target(target, force=force)
    stage = _stage_backup_dir(target)
    committed = False
    try:
        # One lease across BOTH artifacts. The index is derived from the store,
        # so copying them independently lets a concurrent write land in the
        # store copy after the index copy was taken and after its projection
        # obligation was completed against the live index — the pair would then
        # restore a record present in the store with no index row and no
        # obligation to produce one, leaving acknowledged content unfindable.
        with _store_access_for(config, operation='store backup'):
            index_included = _backup_sqlite_index(config, stage / INDEX_BACKUP_NAME)
            memory_included = _snapshot_memory_store(config, stage / MEMORY_BACKUP_DIR)
        _write_manifest(
            config,
            stage,
            index_included=index_included,
            memory_included=memory_included,
        )
        _commit_staged_backup(stage, target)
        committed = True
    finally:
        if not committed:
            _remove_dir(stage)
    return FullBackupResult(
        path=target,
        manifest=target / 'manifest.json',
        index_included=index_included,
        memory_included=memory_included,
    )


def _load_manifest(path: Path) -> tuple[Path, dict[str, Any]]:
    manifest_path = path / 'manifest.json'
    if not manifest_path.exists():
        raise BackupRestoreError(f'backup manifest not found: {manifest_path}')
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as exc:
        raise BackupRestoreError(
            f'backup manifest is not valid JSON: {manifest_path}: {exc}'
        ) from exc
    if not isinstance(manifest, dict):
        raise BackupRestoreError('backup manifest must be a JSON object')
    if manifest.get('kind') != BACKUP_KIND:
        raise BackupRestoreError(
            f"unsupported backup kind {manifest.get('kind')!r}; "
            f'expected {BACKUP_KIND!r}'
        )
    schema_version = int(manifest.get('schema_version', 0))
    if schema_version != BACKUP_SCHEMA_VERSION:
        raise BackupRestoreError(
            f'unsupported backup schema_version {schema_version}; this runtime '
            f'restores only schema_version {BACKUP_SCHEMA_VERSION}. Create a '
            'fresh backup after completing the one-time local store cutover.'
        )
    return manifest_path, manifest


def _key_migration_required(manifest: dict[str, Any]) -> bool:
    source = manifest.get('source') or {}
    if not isinstance(source, dict):
        return False
    source_machine = source.get('machine')
    if not source_machine:
        return False
    return str(source_machine) != platform.node()


def _preflight_restore_inputs(config, backup_dir: Path, manifest: dict[str, Any]) -> None:
    """Validate restore inputs before mutating any destination file."""

    memory_info = manifest.get('memory_store') or {}
    memory_backend = (
        memory_info.get('backend') if isinstance(memory_info, dict) else None
    ) or 'jsonl'
    memory_dir = backup_dir / MEMORY_BACKUP_DIR
    memory_included = bool(
        isinstance(memory_info, dict) and memory_info.get('included')
    )
    if memory_included and not memory_dir.exists():
        raise BackupRestoreError(f'backup memory directory missing: {memory_dir}')
    if memory_included and memory_backend == 'sqlcipher':
        projects = memory_info.get('projects') if isinstance(memory_info, dict) else None
        if not isinstance(projects, list) or not projects:
            raise BackupRestoreError('encrypted backup manifest has no project stores')
        for item in projects:
            if not isinstance(item, dict):
                raise BackupRestoreError('encrypted backup project entry is invalid')
            rel_path = item.get('path')
            if not rel_path:
                raise BackupRestoreError('encrypted backup project entry missing path')
            source = memory_dir / str(rel_path)
            if not source.is_file():
                raise BackupRestoreError(f'encrypted backup store missing: {source}')
    elif memory_included and memory_backend == 'jsonl':
        for filename in ('records.jsonl', 'events.jsonl', 'edges.jsonl'):
            source = memory_dir / filename
            if source.exists() and not source.is_file():
                raise BackupRestoreError(f'backup memory path is not a file: {source}')
    elif memory_included:
        raise BackupRestoreError(f'unsupported memory backup backend: {memory_backend!r}')

    sqlite_info = manifest.get('sqlite_index') or {}
    if isinstance(sqlite_info, dict) and sqlite_info.get('included'):
        source_name = sqlite_info.get('path') or INDEX_BACKUP_NAME
        source = backup_dir / str(source_name)
        if not source.exists():
            raise BackupRestoreError(f'backup index file missing: {source}')
        if _config_path(config, 'index_path') is None:
            raise BackupRestoreError('config has no index_path for restore')


def _index_sidecars(path: Path) -> list[Path]:
    return [path, path.with_name(path.name + '-wal'), path.with_name(path.name + '-shm')]


def _restore_rollback_dir(config, journal_id: str | None = None) -> Path:
    root = _daecore_home(config)
    root.mkdir(parents=True, exist_ok=True)
    if journal_id is None:
        path = _unused_sibling(root / 'restore', 'rollback')
    else:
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
    for section in ('index', 'index_control', 'memory'):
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
    marker = manifest.get('ecs_marker')
    if (
        not isinstance(projects, dict)
        or not isinstance(projects.get('target'), str)
        or type(projects.get('existed')) is not bool
        or not isinstance(marker, dict)
        or not isinstance(marker.get('target'), str)
        or type(marker.get('existed')) is not bool
    ):
        raise BackupRestoreError('restore recovery journal target metadata is invalid')
    if projects['existed'] and not (rollback_dir / 'projects').is_dir():
        raise BackupRestoreError('restore recovery projects snapshot is incomplete')
    if marker['existed'] and not (rollback_dir / ECS_MARKER_FILENAME).is_file():
        raise BackupRestoreError('restore recovery marker snapshot is incomplete')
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
    from daecore.storage.index_key import index_activation_marker

    manifest: dict[str, Any] = {
        'schema_version': 1,
        'operation_type': 'daecore.cli.store.restore',
        'journal_id': journal_id,
        'index': [],
        'index_control': [],
        'memory': [],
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
            index_activation_marker(index_base),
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

    memory_root = _config_path(config, 'memory_root')
    if memory_root is not None:
        for filename in ('records.jsonl', 'events.jsonl', 'edges.jsonl'):
            source = memory_root / filename
            existed = _copy_existing(source, rollback_dir / 'memory' / filename)
            manifest['memory'].append({
                'name': filename,
                'target': str(source),
                'existed': existed,
            })

    home = _daecore_home(config)
    projects = home / 'projects'
    projects_existed = projects.exists()
    if projects_existed:
        shutil.copytree(projects, rollback_dir / 'projects')
    manifest['projects'] = {
        'target': str(projects),
        'existed': projects_existed,
    }

    marker = home / ECS_MARKER_FILENAME
    marker_existed = _copy_existing(marker, rollback_dir / ECS_MARKER_FILENAME)
    manifest['ecs_marker'] = {
        'target': str(marker),
        'existed': marker_existed,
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

    for item in manifest.get('memory', []):
        target = Path(item['target'])
        source = rollback_dir / 'memory' / item['name']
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

    marker = manifest.get('ecs_marker') or {}
    if isinstance(marker, dict):
        target = Path(marker['target'])
        source = rollback_dir / ECS_MARKER_FILENAME
        if marker.get('existed'):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        else:
            target.unlink(missing_ok=True)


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
    def apply(config, plan, *, operation_context) -> None:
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
        except (BackupRestoreError, OperationAuthorityError, OSError) as exc:
            raise OperationRecoveryError(
                f'restore recovery snapshot could not be finalized: {exc}'
            ) from exc


STORE_RESTORE_RECOVERY_ADAPTER = _StoreRestoreRecoveryAdapter()


def _restore_sqlite_index(config, backup_dir: Path, manifest: dict[str, Any]) -> bool:
    sqlite_info = manifest.get('sqlite_index') or {}
    if not isinstance(sqlite_info, dict) or not sqlite_info.get('included'):
        return False
    source_name = sqlite_info.get('path') or INDEX_BACKUP_NAME
    source = backup_dir / str(source_name)
    if not source.exists():
        raise BackupRestoreError(f'backup index file missing: {source}')
    dest = _config_path(config, 'index_path')
    if dest is None:
        raise BackupRestoreError('config has no index_path for restore')
    from daecore import storage
    from daecore.storage.index_generations import (
        begin_generation,
        commit_generation,
        generation_lease,
        generation_may_be_referenced,
        prune_generations,
    )
    from daecore.storage.index_key import (
        index_encryption_expected,
        is_plaintext_sqlite,
    )

    built: Path | None = None
    try:
        with generation_lease(dest):
            from daecore.storage.index_generations import (
                quarantine_next_generation_candidate,
            )

            quarantine_next_generation_candidate(dest)
            built = begin_generation(dest)
            encrypted_target = (
                not is_plaintext_sqlite(source)
                or index_encryption_expected(dest)
            )
            storage.snapshot_index_copy(
                source,
                built,
                encrypt_target=encrypted_target,
            )
            commit_generation(dest, built)
            prune_generations(dest)
    except Exception as exc:
        # A commit failure at or after the pointer replacement may leave the
        # pointer naming the restored generation; unlinking it would strand
        # every reader on a dangling pointer. Only a provably pre-commit
        # failure cleans up the restore target.
        if built is not None and not generation_may_be_referenced(exc):
            for residue in _index_sidecars(built):
                residue.unlink(missing_ok=True)
        raise BackupRestoreError(
            f'could not restore SQLite index as a verified generation at {dest}: {exc}'
        ) from exc
    return True


def _restore_memory_store(config, backup_dir: Path, *, force: bool) -> tuple[bool, bool]:
    manifest_path, manifest = _load_manifest(backup_dir)
    _ = manifest_path
    memory_info = manifest.get('memory_store') or {}
    if not (
        isinstance(memory_info, dict) and memory_info.get('included')
    ):
        return False, False
    memory_backend = (
        memory_info.get('backend') if isinstance(memory_info, dict) else None
    ) or 'jsonl'
    if memory_backend == 'sqlcipher':
        return _restore_encrypted_memory_store(
            config,
            backup_dir,
            memory_info,
            force=force,
        )
    if memory_backend != 'jsonl':
        raise BackupRestoreError(f'unsupported memory backup backend: {memory_backend!r}')

    memory_dir = backup_dir / MEMORY_BACKUP_DIR
    if not memory_dir.exists():
        raise BackupRestoreError(f'backup memory directory missing: {memory_dir}')
    store = MemoryStore(config)
    with store._locked():
        existing = store._backend._read_records()
        if existing and not force:
            raise BackupRestoreError(
                'memory store is non-empty; pass --force to replace it'
            )
        for filename, dest in (
            ('records.jsonl', store.records_path),
            ('events.jsonl', store.events_path),
            ('edges.jsonl', store.edges_path),
        ):
            source = memory_dir / filename
            text = source.read_text(encoding='utf-8') if source.exists() else ''
            store._backend._atomic_write_text(dest, text)
    return True, bool(existing)


def _restore_encrypted_memory_store(
    config,
    backup_dir: Path,
    memory_info: dict[str, Any],
    *,
    force: bool,
) -> tuple[bool, bool]:
    from daecore.cli.migrate_commands import _write_marker
    from daecore.security.keys import derive_project_key

    daecore_home = _daecore_home(config)
    existing = _encrypted_project_stores(daecore_home)
    if existing and not force:
        raise BackupRestoreError(
            'memory store is non-empty; pass --force to replace it'
        )

    projects = memory_info.get('projects')
    if not isinstance(projects, list) or not projects:
        raise BackupRestoreError('encrypted backup manifest has no project stores')

    if force and (daecore_home / 'projects').exists():
        shutil.rmtree(daecore_home / 'projects')

    master_key = _resolve_encrypted_master_key(config)
    memory_dir = backup_dir / MEMORY_BACKUP_DIR
    for item in projects:
        if not isinstance(item, dict):
            raise BackupRestoreError('encrypted backup project entry is invalid')
        project_id = str(item.get('id') or '')
        rel_path = str(item.get('path') or '')
        if not project_id or not rel_path:
            raise BackupRestoreError('encrypted backup project entry is incomplete')
        source = memory_dir / rel_path
        dest = daecore_home / 'projects' / project_id / 'store.enc'
        project_key = derive_project_key(master_key, project_id)
        restore_encrypted_store(source, dest, project_key)

    _write_marker(daecore_home)
    return True, bool(existing)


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
        dest_wal.unlink(missing_ok=True)
        dest_shm.unlink(missing_ok=True)
    except OSError as exc:
        _remove_encrypted_snapshot_stage(partial_path)
        raise BackupRestoreError(
            f'atomic rename of {partial_path} to {dest_path} failed: {exc}'
        ) from exc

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


def restore_full_backup(
    config,
    path: str | Path,
    *,
    force: bool = False,
    confirm_key_migration: bool = False,
) -> FullRestoreResult:
    """Restore a full backup through the installation operation fence."""
    from daecore.daemon.maintenance.fence import MaintenanceFenceError
    from daecore.operations.errors import (
        OperationAuthorityError,
        OperationRefusedError,
    )

    try:
        return _restore_full_backup_fenced(
            config,
            path,
            force=force,
            confirm_key_migration=confirm_key_migration,
        )
    except (
        MaintenanceFenceError,
        OperationAuthorityError,
        OperationRefusedError,
    ) as exc:
        raise BackupRestoreError(str(exc)) from exc


def _restore_full_backup_fenced(
    config,
    path: str | Path,
    *,
    force: bool = False,
    confirm_key_migration: bool = False,
) -> FullRestoreResult:
    """Restore a full backup through the installation operation fence."""
    from daecore.daemon.maintenance.fence import enter_offline_maintenance
    from daecore.daemon.maintenance.manifest import MaintenancePhase
    from daecore.operations.runtime import domain_operation_scope

    operation_type = 'daecore.cli.store.restore'
    journal_id = uuid.uuid4().hex
    rollback_dir = _restore_rollback_dir_path(config, journal_id)
    with domain_operation_scope(operation_type) as operation:
        fence = enter_offline_maintenance(
            config,
            operation_context=operation,
            operation_journal_kind='store-restore-v1',
            operation_journal_id=journal_id,
        )
        with fence:
            try:
                result = _restore_full_backup_owned(
                    config,
                    path,
                    force=force,
                    confirm_key_migration=confirm_key_migration,
                    journal_id=journal_id,
                    fence=fence,
                )
            except BaseException as exc:
                if fence.manifest.phase in {
                    MaintenancePhase.FENCED,
                    MaintenancePhase.ROLLBACK,
                } and not isinstance(exc, _RestoreRecoveryRequired):
                    fence.verify_frozen_and_reopen(
                        evidence={
                            'schema_version': 1,
                            'operation_type': operation_type,
                            'journal_id': journal_id,
                            'outcome': (
                                'preflight-refused'
                                if fence.manifest.phase is MaintenancePhase.FENCED
                                else 'rolled-back'
                            ),
                            'error_type': type(exc).__name__,
                        },
                        finalize=lambda: _discard_rollback_dir(rollback_dir),
                    )
                raise
            fence.verify_current_and_reopen(
                evidence={
                    'schema_version': 1,
                    'operation_type': operation_type,
                    'journal_id': journal_id,
                    'outcome': 'restored',
                    'index_restored': result.index_restored,
                    'memory_restored': result.memory_restored,
                    'replaced_existing': result.replaced_existing,
                },
                finalize=lambda: _discard_rollback_dir(rollback_dir),
            )
            return result


class _RestoreRecoveryRequired(BackupRestoreError):
    """The rollback snapshot must remain for operation-specific recovery."""


def _restore_full_backup_owned(
    config,
    path: str | Path,
    *,
    force: bool = False,
    confirm_key_migration: bool = False,
    journal_id: str,
    fence,
) -> FullRestoreResult:
    """Restore after the domain adapter owns the offline fence."""
    backup_dir = Path(path)
    manifest_path, manifest = _load_manifest(backup_dir)
    key_required = _key_migration_required(manifest)
    if key_required and not confirm_key_migration:
        raise BackupRestoreError(
            'backup was created on another machine; rerun with '
            '--confirm-key-migration after migrating local encryption keys'
    )
    _preflight_restore_inputs(config, backup_dir, manifest)
    from daecore.paths import effective_home
    from daecore.paths import home as system_home
    from daecore.setup.fs_probe import read_virtualization_ack
    from daecore.storage.fs_safety import ensure_active_store_fs

    ack_present = read_virtualization_ack() is not None
    guarded_homes: list[Path] = []
    for candidate in (system_home(), effective_home(config)):
        if candidate not in guarded_homes:
            guarded_homes.append(candidate)
            ensure_active_store_fs(candidate, ack_present=ack_present)
    rollback_dir = _restore_rollback_dir(config, journal_id)
    # The lease spans snapshot -> replace -> rollback as one unit. The daemon
    # is already excluded (maintenance refuses while it holds daemon.lock), so
    # the writer this closes over is a standalone process: without the lease it
    # could commit and acknowledge a record after the rollback snapshot is
    # taken and before the store is replaced, leaving that record in neither
    # the restored data nor the snapshot that is supposed to recover it.
    from daecore.memory.access_lock import StoreAccessBusyError

    try:
        with _store_access_for(config, operation='store restore'):
            try:
                _snapshot_restore_targets(
                    config,
                    rollback_dir,
                    journal_id=journal_id,
                )
                fence.mark_cutover()
                from daecore.operations.contract import Authority, Effect

                fence.operation_context.require(
                    Authority.CANONICAL_STORE,
                    Effect.REPLACE,
                )
                fence.operation_context.require(
                    Authority.INDEX_GENERATION,
                    Effect.REPLACE,
                )
                memory_restored, replaced_existing = _restore_memory_store(
                    config,
                    backup_dir,
                    force=force,
                )
                index_restored = _restore_sqlite_index(config, backup_dir, manifest)
            except BaseException as exc:
                try:
                    if (rollback_dir / 'manifest.json').exists():
                        fence.begin_rollback(
                            reason=f'{type(exc).__name__}: restore did not commit'
                        )
                        _restore_rollback(
                            config,
                            rollback_dir,
                            journal_id=journal_id,
                        )
                except BaseException as rollback_exc:
                    from daecore.storage.recovery import rollback_preserved_message

                    raise _RestoreRecoveryRequired(rollback_preserved_message(
                        'restore', exc, rollback_exc, rollback_dir,
                    )) from rollback_exc
                if not isinstance(exc, Exception):
                    raise
                raise BackupRestoreError(f'restore failed and rolled back: {exc}') from exc
    except StoreAccessBusyError as exc:
        raise BackupRestoreError(
            f'restore refused: {exc}. Stop other daecore processes and retry.'
        ) from exc
    return FullRestoreResult(
        path=backup_dir,
        manifest=manifest_path,
        index_restored=index_restored,
        memory_restored=memory_restored,
        replaced_existing=replaced_existing,
        key_migration_required=key_required,
    )
