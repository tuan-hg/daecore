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

from daecore.memory.store import ECS_MARKER_FILENAME, MemoryStore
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


def _complete_line_bytes(path: Path) -> bytes:
    data = path.read_bytes()
    if not data or data.endswith(b'\n'):
        return data
    last_newline = data.rfind(b'\n')
    if last_newline < 0:
        return b''
    return data[:last_newline + 1]


def _app_wal_relative_paths() -> tuple[str, ...]:
    """Relative (to home) paths of every application-WAL artifact a backup
    covers. The daemon derives its queue root from the ACTIVE store's
    memory_dir parent: ``<home>`` for a plaintext store (``<home>/memory``),
    ``<home>/projects`` for an encrypted one (``<home>/projects/<id>``) —
    both roots are covered so acknowledged pending writes survive restore on
    either backend."""
    return (
        APP_WAL_NAME,
        APP_WAL_TOMBSTONE_NAME,
        f'projects/{APP_WAL_NAME}',
        f'projects/{APP_WAL_TOMBSTONE_NAME}',
    )


def _snapshot_app_wal(config, target: Path) -> list[str]:
    """Snapshot the app-WAL artifacts from both queue roots; returns the
    relative paths actually included (empty when none exist)."""
    source_home = _daecore_home(config)
    included: list[str] = []
    for rel in _app_wal_relative_paths():
        source = source_home / rel
        if not source.exists():
            continue
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(_complete_line_bytes(source))
        included.append(rel)
    return included


def _write_manifest(
    config,
    target: Path,
    *,
    index_included: bool,
    memory_included: bool,
    app_wal_files: list[str],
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
        },
        'memory_store': memory_store,
        'app_wal': {
            'included': bool(app_wal_files),
            # The relative paths actually snapshotted — both queue roots are
            # covered (home-level for a plaintext store, projects-level for
            # an encrypted one).
            'files': list(app_wal_files),
        },
    }
    manifest_path = target / 'manifest.json'
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
        newline='\n',
    )
    return manifest_path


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
    """Create a same-host backup of SQLite index, memory JSONL, and App-WAL."""
    target = Path(path)
    _validate_backup_target(target, force=force)
    stage = _stage_backup_dir(target)
    committed = False
    try:
        index_included = _backup_sqlite_index(config, stage / INDEX_BACKUP_NAME)
        memory_included = _snapshot_memory_store(config, stage / MEMORY_BACKUP_DIR)
        app_wal_files = _snapshot_app_wal(config, stage)
        app_wal_included = bool(app_wal_files)
        _write_manifest(
            config,
            stage,
            index_included=index_included,
            memory_included=memory_included,
            app_wal_files=app_wal_files,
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

    memory_info = manifest.get('memory_store') or {}
    memory_backend = (
        memory_info.get('backend') if isinstance(memory_info, dict) else None
    ) or 'jsonl'
    memory_dir = backup_dir / MEMORY_BACKUP_DIR
    if not memory_dir.exists():
        raise BackupRestoreError(f'backup memory directory missing: {memory_dir}')
    if memory_backend == 'sqlcipher':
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
    elif memory_backend == 'jsonl':
        for filename in ('records.jsonl', 'events.jsonl', 'edges.jsonl'):
            source = memory_dir / filename
            if source.exists() and not source.is_file():
                raise BackupRestoreError(f'backup memory path is not a file: {source}')
    else:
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


def _restore_rollback_dir(config) -> Path:
    root = _daecore_home(config)
    root.mkdir(parents=True, exist_ok=True)
    path = _unused_sibling(root / 'restore', 'rollback')
    path.mkdir()
    return path


def _snapshot_restore_targets(config, rollback_dir: Path) -> Path:
    """Snapshot destination files so a failed restore can be rolled back."""

    from daecore.storage.index_generations import resolve_index_path

    manifest: dict[str, Any] = {'index': [], 'memory': [], 'app_wal': []}

    index_path = _config_path(config, 'index_path')
    if index_path is not None:
        # Snapshot the CURRENTLY-SERVED generation's sidecars (not the
        # unresolved base path, which may not exist under a pointer layout).
        index_path = resolve_index_path(index_path)
        for source in _index_sidecars(index_path):
            backup_name = source.name
            existed = _copy_existing(source, rollback_dir / 'index' / backup_name)
            manifest['index'].append({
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

    for item in manifest.get('app_wal', []):
        target = Path(item['target'])
        source = rollback_dir / 'app_wal' / item['name']
        if item.get('existed'):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        else:
            target.unlink(missing_ok=True)


def _clear_stale_index_generations(base: Path) -> None:
    """Drop any pointer + generation files left from a prior generational
    install so they cannot shadow the legacy single file a restore just
    wrote to ``base``.

    Best-effort, mirroring `index_generations.prune_generations`: a file
    held open (e.g. a Windows sharing violation) is skipped rather than
    failing the restore. The restored install is the legacy single-file
    layout; the next `daecore refresh` re-creates generations from it.
    """
    from daecore.storage.index_generations import pointer_path

    try:
        pointer_path(base).unlink(missing_ok=True)
    except OSError:
        pass
    prefix = base.name + '.gen-'
    for cand in base.parent.glob(base.name + '.gen-*'):
        tail = cand.name[len(prefix):]
        if not tail.isdigit():
            continue
        for victim in (cand, cand.with_name(cand.name + '-wal'), cand.with_name(cand.name + '-shm')):
            try:
                victim.unlink(missing_ok=True)
            except OSError:
                pass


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
    # A restore always lands the legacy single-file layout at the BASE
    # index_path (`dest`, unresolved above): clear any pointer + generation
    # files left over from a generational install so they cannot shadow the
    # just-restored file. The next `daecore refresh` re-creates generations.
    _clear_stale_index_generations(dest)
    return True


def _restore_memory_store(config, backup_dir: Path, *, force: bool) -> tuple[bool, bool]:
    manifest_path, manifest = _load_manifest(backup_dir)
    _ = manifest_path
    memory_info = manifest.get('memory_store') or {}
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


def _restore_app_wal(config, backup_dir: Path) -> bool:
    dest_home = _daecore_home(config)
    dest_home.mkdir(parents=True, exist_ok=True)
    restored = False
    for rel in _app_wal_relative_paths():
        source = backup_dir / rel
        dest = dest_home / rel
        if source.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
            restored = True
        else:
            dest.unlink(missing_ok=True)
    return restored


def backup_encrypted_store(
    source_path: Path,
    dest_path: Path,
    key: bytes,
) -> Path:
    """Produce a semantically-equivalent encrypted copy of ``source_path`` at ``dest_path``.

    The key stays in the keychain; no decryption occurs during the copy.
    Encryption is preserved because the copy is done at the raw-bytes level
    after a WAL checkpoint flushes all committed frames into the main file.

    Operator promise: the destination decrypts and yields the same committed
    records, events, edges, bindings, and conversations as the source at the
    moment the checkpoint completes.  Encrypted byte sequences of source and
    destination are NOT guaranteed to be identical — see the race note below.

    Why file-copy rather than ``Connection.backup()``?  SQLCipher's
    ``Connection.backup()`` copies pages but writes a *new* random IV into page
    1 of the destination, making the dest file byte-divergent from the source.
    A raw OS-level copy after ``PRAGMA wal_checkpoint(TRUNCATE)`` avoids the
    IV-rotation problem while keeping the copy path simple and auditable.
    ``Connection.backup()`` is suitable for cross-database merges or cross-key
    migrations but should not be used for same-host encrypted snapshots.

    Race window — WAL sidecar divergence: ``wal_checkpoint(TRUNCATE)`` and
    ``shutil.copy2`` are not atomic.  A concurrent writer may extend the WAL
    sidecar between the moment the checkpoint completes and the moment the WAL
    file is copied.  This means the encrypted byte sequences of source and
    destination may differ after a concurrent write — the destination is still a
    valid, consistent SQLCipher store (the post-backup integrity check on the
    ``.partial`` confirms structural validity), but a byte-level comparison
    against the source is not a meaningful correctness test.  Tests must verify
    semantic equivalence (decrypted row sets) rather than byte identity.

    WAL safety:  ``PRAGMA wal_checkpoint(TRUNCATE)`` runs on a *separate*
    connection so the call succeeds even when another connection holds an active
    write transaction.  If the checkpoint reports busy frames (a writer holds an
    exclusive lock), the copy proceeds anyway -- SQLite guarantees that the main
    DB file is always consistent without the WAL; any committed frames not yet
    folded into the main file are captured in the WAL sidecar which is also
    copied alongside the main file.

    Atomicity:  the copy is staged to ``<dest_path>.partial`` and renamed into
    place via ``os.replace`` so a crash between copy and rename leaves the
    destination either fully present or absent.  Any ``<dest_path>.partial``
    leftover on startup is a half-written artefact and safe to remove.

    Raises :class:`BackupRestoreError` if the source does not exist, the
    checkpoint or copy fails, or the destination fails post-backup integrity
    verification.
    """
    from daecore.storage.encrypted import open_encrypted_db, verify_page_integrity
    from daecore.storage.fs_safety import StoreFsUnsafeError

    source_path = Path(source_path)
    dest_path = Path(dest_path)

    if not source_path.exists():
        raise BackupRestoreError(f'encrypted store not found: {source_path}')

    # Step 1: checkpoint the source WAL on a dedicated short-lived connection.
    # TRUNCATE flushes all committed frames into the main file and zeroes the WAL.
    # If a writer holds the lock the checkpoint is partial (busy > 0) but does not
    # fail -- the main file is always a consistent snapshot.
    try:
        conn_chk = open_encrypted_db(source_path, key)
        try:
            conn_chk.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        finally:
            conn_chk.close()
    except StoreFsUnsafeError as exc:
        raise BackupRestoreError(
            'source store filesystem is unsafe; relocate with '
            '`daecore store relocate` before backing up: '
            f'{exc}'
        ) from exc
    except Exception as exc:
        raise BackupRestoreError(
            f'WAL checkpoint on {source_path} failed: {exc}'
        ) from exc

    # Step 2: atomic copy via .partial staging.
    partial_path = dest_path.with_suffix(dest_path.suffix + '.partial')
    partial_wal = Path(str(partial_path) + '-wal')
    dest_wal = Path(str(dest_path) + '-wal')
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(str(source_path), str(partial_path))
        # Copy WAL sidecar if it still exists after checkpoint (partial-busy case).
        wal_src = Path(str(source_path) + '-wal')
        if wal_src.exists():
            shutil.copy2(str(wal_src), str(partial_wal))
    except OSError as exc:
        partial_path.unlink(missing_ok=True)
        partial_wal.unlink(missing_ok=True)
        raise BackupRestoreError(f'copy of {source_path} to {partial_path} failed: {exc}') from exc

    # Step 3: verify the partial copy is intact before committing.
    try:
        conn_verify = open_encrypted_db(partial_path, key, mode='recovery-ro')
        try:
            if not verify_page_integrity(conn_verify):
                raise BackupRestoreError(
                    f'cipher_integrity_check failed on backup at {partial_path}'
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
            f'post-backup integrity verification failed for {partial_path}: {exc}'
        ) from exc

    # Step 4: atomic rename into final position.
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
    from daecore.setup.fs_probe import read_virtualization_ack
    from daecore.storage.encrypted import (
        open_encrypted_db,
        store_home_for_db,
        verify_page_integrity,
    )
    from daecore.storage.fs_safety import ensure_active_store_fs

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
