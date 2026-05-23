"""Full same-host backup and restore helpers."""
from __future__ import annotations

import json
import os
import platform
import shutil
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore.memory.store import MemoryStore
from daecore.paths import home as default_home

BACKUP_SCHEMA_VERSION = 1
BACKUP_KIND = 'daecore_full_backup'
INDEX_BACKUP_NAME = 'index.db'
MEMORY_BACKUP_DIR = 'memory'
APP_WAL_NAME = 'write_queue.wal.jsonl'
APP_WAL_TOMBSTONE_NAME = 'write_queue.wal.tombstone'


@dataclass(frozen=True)
class FullBackupResult:
    path: Path
    manifest: Path
    index_included: bool
    memory_included: bool
    app_wal_included: bool


@dataclass(frozen=True)
class FullRestoreResult:
    path: Path
    manifest: Path
    index_restored: bool
    memory_restored: bool
    app_wal_restored: bool
    replaced_existing: bool
    key_migration_required: bool


class BackupRestoreError(RuntimeError):
    """Raised when a full backup or restore cannot be completed safely."""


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
    index_path = _config_path(config, 'index_path')
    if index_path is None or not index_path.exists():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    source_uri = f'file:{index_path.resolve().as_posix()}?mode=ro'
    with closing(sqlite3.connect(source_uri, uri=True)) as source:
        with closing(sqlite3.connect(target)) as dest:
            source.backup(dest)
    return True


def _copy_file_or_empty(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.exists():
        shutil.copy2(source, target)
    else:
        target.write_text('', encoding='utf-8', newline='\n')


def _snapshot_memory_store(config, target: Path) -> bool:
    store = MemoryStore(config)
    with store._locked():
        _copy_file_or_empty(store.records_path, target / 'records.jsonl')
        _copy_file_or_empty(store.events_path, target / 'events.jsonl')
        _copy_file_or_empty(store.edges_path, target / 'edges.jsonl')
    return True


def _complete_line_bytes(path: Path) -> bytes:
    data = path.read_bytes()
    if not data or data.endswith(b'\n'):
        return data
    last_newline = data.rfind(b'\n')
    if last_newline < 0:
        return b''
    return data[:last_newline + 1]


def _snapshot_app_wal(config, target: Path) -> bool:
    source_home = _daecore_home(config)
    included = False
    for name in (APP_WAL_NAME, APP_WAL_TOMBSTONE_NAME):
        source = source_home / name
        if not source.exists():
            continue
        (target / name).write_bytes(_complete_line_bytes(source))
        included = True
    return included


def _write_manifest(
    config,
    target: Path,
    *,
    index_included: bool,
    memory_included: bool,
    app_wal_included: bool,
) -> Path:
    manifest = {
        'schema_version': BACKUP_SCHEMA_VERSION,
        'kind': BACKUP_KIND,
        'created_at': _utc_now_text(),
        'source': _source_info(config),
        'sqlite_index': {
            'included': index_included,
            'path': INDEX_BACKUP_NAME if index_included else None,
        },
        'memory_store': {
            'included': memory_included,
            'path': MEMORY_BACKUP_DIR,
            'files': ['records.jsonl', 'events.jsonl', 'edges.jsonl'],
        },
        'app_wal': {
            'included': app_wal_included,
            'files': [APP_WAL_NAME, APP_WAL_TOMBSTONE_NAME],
        },
    }
    manifest_path = target / 'manifest.json'
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
        newline='\n',
    )
    return manifest_path


def create_full_backup(
    config,
    path: str | Path,
    *,
    force: bool = False,
) -> FullBackupResult:
    """Create a same-host backup of SQLite index, memory JSONL, and App-WAL."""
    target = Path(path)
    _validate_backup_target(target, force=force)
    stage = _stage_backup_dir(target)
    committed = False
    try:
        index_included = _backup_sqlite_index(config, stage / INDEX_BACKUP_NAME)
        memory_included = _snapshot_memory_store(config, stage / MEMORY_BACKUP_DIR)
        app_wal_included = _snapshot_app_wal(config, stage)
        _write_manifest(
            config,
            stage,
            index_included=index_included,
            memory_included=memory_included,
            app_wal_included=app_wal_included,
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
        app_wal_included=app_wal_included,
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
    if schema_version > BACKUP_SCHEMA_VERSION:
        raise BackupRestoreError(
            f'backup schema_version {schema_version} is newer than this '
            f'runtime supports ({BACKUP_SCHEMA_VERSION})'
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

    memory_dir = backup_dir / MEMORY_BACKUP_DIR
    if not memory_dir.exists():
        raise BackupRestoreError(f'backup memory directory missing: {memory_dir}')
    for filename in ('records.jsonl', 'events.jsonl', 'edges.jsonl'):
        source = memory_dir / filename
        if source.exists() and not source.is_file():
            raise BackupRestoreError(f'backup memory path is not a file: {source}')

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


def _restore_rollback_dir(config) -> Path:
    root = _daecore_home(config)
    root.mkdir(parents=True, exist_ok=True)
    path = _unused_sibling(root / 'restore', 'rollback')
    path.mkdir()
    return path


def _snapshot_restore_targets(config, rollback_dir: Path) -> Path:
    """Snapshot destination files so a failed restore can be rolled back."""

    manifest: dict[str, Any] = {'index': [], 'memory': [], 'app_wal': []}

    index_path = _config_path(config, 'index_path')
    if index_path is not None:
        for source in _index_sidecars(index_path):
            backup_name = source.name
            existed = _copy_existing(source, rollback_dir / 'index' / backup_name)
            manifest['index'].append({
                'name': backup_name,
                'target': str(source),
                'existed': existed,
            })

    store = MemoryStore(config)
    with store._locked():
        for filename, source in (
            ('records.jsonl', store.records_path),
            ('events.jsonl', store.events_path),
            ('edges.jsonl', store.edges_path),
        ):
            existed = _copy_existing(source, rollback_dir / 'memory' / filename)
            manifest['memory'].append({
                'name': filename,
                'target': str(source),
                'existed': existed,
            })

    home = _daecore_home(config)
    for filename in (APP_WAL_NAME, APP_WAL_TOMBSTONE_NAME):
        source = home / filename
        existed = _copy_existing(source, rollback_dir / 'app_wal' / filename)
        manifest['app_wal'].append({
            'name': filename,
            'target': str(source),
            'existed': existed,
        })

    manifest_path = rollback_dir / 'manifest.json'
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
        newline='\n',
    )
    return manifest_path


def _restore_rollback(config, rollback_dir: Path) -> None:
    manifest = json.loads((rollback_dir / 'manifest.json').read_text(encoding='utf-8'))

    for item in manifest.get('index', []):
        target = Path(item['target'])
        source = rollback_dir / 'index' / item['name']
        if item.get('existed'):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        else:
            target.unlink(missing_ok=True)

    store = MemoryStore(config)
    with store._locked():
        for item in manifest.get('memory', []):
            target = Path(item['target'])
            source = rollback_dir / 'memory' / item['name']
            if item.get('existed'):
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
            else:
                target.unlink(missing_ok=True)

    for item in manifest.get('app_wal', []):
        target = Path(item['target'])
        source = rollback_dir / 'app_wal' / item['name']
        if item.get('existed'):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        else:
            target.unlink(missing_ok=True)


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
    dest.parent.mkdir(parents=True, exist_ok=True)
    for sidecar in _index_sidecars(dest):
        try:
            sidecar.unlink(missing_ok=True)
        except OSError as exc:
            raise BackupRestoreError(
                f'could not remove existing SQLite sidecar {sidecar}: {exc}'
            ) from exc
    try:
        shutil.copy2(source, dest)
    except OSError as exc:
        raise BackupRestoreError(f'could not restore SQLite index to {dest}: {exc}') from exc
    return True


def _restore_memory_store(config, backup_dir: Path, *, force: bool) -> tuple[bool, bool]:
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


def _restore_app_wal(config, backup_dir: Path) -> bool:
    dest_home = _daecore_home(config)
    dest_home.mkdir(parents=True, exist_ok=True)
    restored = False
    for name in (APP_WAL_NAME, APP_WAL_TOMBSTONE_NAME):
        source = backup_dir / name
        dest = dest_home / name
        if source.exists():
            shutil.copy2(source, dest)
            restored = True
        else:
            dest.unlink(missing_ok=True)
    return restored


def restore_full_backup(
    config,
    path: str | Path,
    *,
    force: bool = False,
    confirm_key_migration: bool = False,
) -> FullRestoreResult:
    """Restore a full same-host backup into the configured Daecore home."""
    backup_dir = Path(path)
    manifest_path, manifest = _load_manifest(backup_dir)
    key_required = _key_migration_required(manifest)
    if key_required and not confirm_key_migration:
        raise BackupRestoreError(
            'backup was created on another machine; rerun with '
            '--confirm-key-migration after migrating local encryption keys'
    )
    _preflight_restore_inputs(config, backup_dir, manifest)
    rollback_dir = _restore_rollback_dir(config)
    try:
        _snapshot_restore_targets(config, rollback_dir)
        memory_restored, replaced_existing = _restore_memory_store(
            config,
            backup_dir,
            force=force,
        )
        index_restored = _restore_sqlite_index(config, backup_dir, manifest)
        app_wal_restored = _restore_app_wal(config, backup_dir)
    except Exception as exc:
        try:
            if (rollback_dir / 'manifest.json').exists():
                _restore_rollback(config, rollback_dir)
        except Exception as rollback_exc:
            raise BackupRestoreError(
                f'restore failed ({exc}); rollback also failed ({rollback_exc})'
            ) from exc
        if isinstance(exc, BackupRestoreError):
            raise
        raise BackupRestoreError(f'restore failed: {exc}') from exc
    finally:
        _remove_dir(rollback_dir)
    return FullRestoreResult(
        path=backup_dir,
        manifest=manifest_path,
        index_restored=index_restored,
        memory_restored=memory_restored,
        app_wal_restored=app_wal_restored,
        replaced_existing=replaced_existing,
        key_migration_required=key_required,
    )
