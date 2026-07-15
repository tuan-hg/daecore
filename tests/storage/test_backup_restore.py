"""Full backup and restore behavior."""
from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace

import pytest

from daecore.backup import BackupRestoreError, create_full_backup, restore_full_backup
from daecore.memory import MemoryStore


def _config(root):
    return SimpleNamespace(
        repo_root=root / 'project',
        memory_root=root / 'home' / 'memory',
        index_path=root / 'project' / '.daecore' / 'index.db',
    )


def _encrypted_config(root):
    config = _config(root)
    config.security = SimpleNamespace(encrypt_at_rest=True)
    return config


def _patch_encrypted_key(monkeypatch, key: bytes) -> None:
    from daecore.security import sqlcipher_keystore as sk
    from daecore.security.sqlcipher_keystore import KeystoreBackend, KeystoreVerdict

    monkeypatch.setattr(
        sk,
        'resolve_key',
        lambda **_kwargs: KeystoreVerdict(
            backend=KeystoreBackend.OS_KEYCHAIN,
            key=key,
        ),
    )


def _open_live_wal_index(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute('PRAGMA journal_mode=WAL')
    conn.execute('CREATE TABLE chunks (id TEXT PRIMARY KEY, content TEXT)')
    conn.execute('INSERT INTO chunks VALUES (?, ?)', ('chunk-1', 'from wal index'))
    conn.commit()
    return conn


def test_backup_captures_sqlite_wal_memory_and_app_wal(tmp_path):
    config = _config(tmp_path)
    conn = _open_live_wal_index(config.index_path)
    try:
        record = MemoryStore(config).remember('durable memory record')
        home = config.memory_root.parent
        home.mkdir(parents=True, exist_ok=True)
        (home / 'write_queue.wal.jsonl').write_text(
            json.dumps({
                'id': 'pending-1',
                'content': 'acked pending memory',
                'types': ['observation'],
            }) + '\n',
            encoding='utf-8',
        )
        (home / 'write_queue.wal.tombstone').write_text(
            'flushed-record\n',
            encoding='utf-8',
        )

        result = create_full_backup(config, tmp_path / 'backup')
    finally:
        conn.close()

    backup_dir = tmp_path / 'backup'
    manifest = json.loads((backup_dir / 'manifest.json').read_text(encoding='utf-8'))
    assert result.path == backup_dir
    assert manifest['kind'] == 'daecore_full_backup'
    assert manifest['sqlite_index']['included'] is True
    assert manifest['memory_store']['included'] is True
    assert manifest['app_wal']['included'] is True

    with sqlite3.connect(backup_dir / 'index.db') as backup_conn:
        rows = backup_conn.execute('SELECT id, content FROM chunks').fetchall()
    assert rows == [('chunk-1', 'from wal index')]

    records_text = (backup_dir / 'memory' / 'records.jsonl').read_text(encoding='utf-8')
    assert record.id in records_text
    assert 'durable memory record' in records_text
    assert 'acked pending memory' in (
        backup_dir / 'write_queue.wal.jsonl'
    ).read_text(encoding='utf-8')
    assert (backup_dir / 'write_queue.wal.tombstone').read_text(
        encoding='utf-8',
    ) == 'flushed-record\n'


def test_backup_force_refuses_to_replace_non_backup_directory(tmp_path):
    target = tmp_path / 'important'
    target.mkdir()
    (target / 'notes.txt').write_text('keep me', encoding='utf-8')

    with pytest.raises(BackupRestoreError, match='not a Daecore backup'):
        create_full_backup(_config(tmp_path), target, force=True)

    assert (target / 'notes.txt').read_text(encoding='utf-8') == 'keep me'


def test_backup_force_replaces_existing_backup_directory(tmp_path):
    config = _config(tmp_path)
    target = create_full_backup(config, tmp_path / 'backup').path
    (target / 'stale.txt').write_text('stale', encoding='utf-8')

    create_full_backup(config, target, force=True)

    assert not (target / 'stale.txt').exists()
    assert json.loads((target / 'manifest.json').read_text(encoding='utf-8'))['kind'] == (
        'daecore_full_backup'
    )


def test_failed_forced_backup_keeps_previous_backup(monkeypatch, tmp_path):
    from daecore.backup import core as backup_mod

    config = _config(tmp_path)
    target = create_full_backup(config, tmp_path / 'backup').path
    (target / 'previous.txt').write_text('previous backup', encoding='utf-8')

    def _fail_snapshot(_config, _target):
        raise BackupRestoreError('snapshot failed')

    monkeypatch.setattr(backup_mod, '_snapshot_memory_store', _fail_snapshot)

    with pytest.raises(BackupRestoreError, match='snapshot failed'):
        create_full_backup(config, target, force=True)

    assert (target / 'previous.txt').read_text(encoding='utf-8') == 'previous backup'
    assert json.loads((target / 'manifest.json').read_text(encoding='utf-8'))['kind'] == (
        'daecore_full_backup'
    )


def test_restore_round_trips_index_memory_and_app_wal(tmp_path):
    source = _config(tmp_path / 'source')
    dest = _config(tmp_path / 'dest')
    conn = _open_live_wal_index(source.index_path)
    try:
        source_record = MemoryStore(source).remember('source memory')
        source_home = source.memory_root.parent
        source_home.mkdir(parents=True, exist_ok=True)
        (source_home / 'write_queue.wal.jsonl').write_text(
            json.dumps({
                'id': 'pending-2',
                'content': 'pending restore memory',
                'types': ['observation'],
            }) + '\n',
            encoding='utf-8',
        )
        (source_home / 'write_queue.wal.tombstone').write_text(
            'flushed-2\n',
            encoding='utf-8',
        )
        backup = create_full_backup(source, tmp_path / 'backup').path
    finally:
        conn.close()

    result = restore_full_backup(dest, backup)

    assert result.path == backup
    with sqlite3.connect(dest.index_path) as dest_conn:
        rows = dest_conn.execute('SELECT id, content FROM chunks').fetchall()
    assert rows == [('chunk-1', 'from wal index')]

    records = MemoryStore(dest).list_records(include_inactive=True)
    assert [record.id for record in records] == [source_record.id]
    assert [record.content for record in records] == ['source memory']
    assert 'pending restore memory' in (
        dest.memory_root.parent / 'write_queue.wal.jsonl'
    ).read_text(encoding='utf-8')
    assert (dest.memory_root.parent / 'write_queue.wal.tombstone').read_text(
        encoding='utf-8',
    ) == 'flushed-2\n'


def test_backup_and_restore_cover_the_projects_level_app_wal(tmp_path):
    """An encrypted installation's daemon derives its write queue from the
    active store's memory_dir parent — `<home>/projects/` — so a backup that
    only snapshots the home-level WAL silently drops acknowledged pending
    writes on exactly the installations that route through `projects/`.
    Both queue roots must round-trip."""
    source = _config(tmp_path / 'source')
    dest = _config(tmp_path / 'dest')
    MemoryStore(source).remember('source memory')
    source_home = source.memory_root.parent
    projects = source_home / 'projects'
    projects.mkdir(parents=True, exist_ok=True)
    (projects / 'write_queue.wal.jsonl').write_text(
        json.dumps({
            'id': 'pending-ecs-1',
            'content': 'pending encrypted-route memory',
            'types': ['observation'],
        }) + '\n',
        encoding='utf-8',
    )
    (projects / 'write_queue.wal.tombstone').write_text(
        'flushed-ecs-1\n', encoding='utf-8',
    )

    backup = create_full_backup(source, tmp_path / 'backup').path

    manifest = json.loads((backup / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['app_wal']['included'] is True
    assert 'projects/write_queue.wal.jsonl' in manifest['app_wal']['files']
    assert (backup / 'projects' / 'write_queue.wal.jsonl').exists()

    restore_full_backup(dest, backup)

    dest_projects = dest.memory_root.parent / 'projects'
    assert 'pending encrypted-route memory' in (
        dest_projects / 'write_queue.wal.jsonl'
    ).read_text(encoding='utf-8')
    assert (dest_projects / 'write_queue.wal.tombstone').read_text(
        encoding='utf-8',
    ) == 'flushed-ecs-1\n'


def test_restore_refuses_unsafe_destination_before_creating_rollback(
    monkeypatch,
    tmp_path,
):
    from daecore.storage.fs_safety import StoreFsUnsafeError

    source = _config(tmp_path / 'source')
    MemoryStore(source).remember('source memory')
    backup = create_full_backup(source, tmp_path / 'backup').path
    dest = _config(tmp_path / 'dest')
    system_home = tmp_path / 'dest-system-home'
    calls = []

    monkeypatch.setattr('daecore.paths.home', lambda: system_home)

    def refuse(path, *, ack_present=False):
        calls.append((path, ack_present))
        raise StoreFsUnsafeError('rule=cloud-tag; relocate first')

    monkeypatch.setattr('daecore.storage.fs_safety.ensure_active_store_fs', refuse)

    with pytest.raises(StoreFsUnsafeError, match='cloud-tag'):
        restore_full_backup(dest, backup)

    assert calls
    assert not system_home.exists()
    assert not dest.memory_root.parent.exists()
    assert not (dest.memory_root.parent / 'restore').exists()


def test_direct_encrypted_restore_refuses_before_creating_destination_parent(
    monkeypatch,
    tmp_path,
):
    from daecore.backup import core
    from daecore.storage.fs_safety import StoreFsUnsafeError

    backup = tmp_path / 'source' / 'backup.enc'
    backup.parent.mkdir()
    backup.write_bytes(b'encrypted')
    destination = tmp_path / 'unsafe-dest' / 'store.enc'

    def refuse(_path, *, ack_present=False):
        raise StoreFsUnsafeError('rule=drive-remote')

    monkeypatch.setattr('daecore.storage.fs_safety.ensure_active_store_fs', refuse)

    with pytest.raises(StoreFsUnsafeError, match='drive-remote'):
        core.restore_encrypted_store(backup, destination, b'k' * 32)

    assert not destination.parent.exists()


def test_restore_refuses_non_empty_memory_without_force(tmp_path):
    source = _config(tmp_path / 'source')
    dest = _config(tmp_path / 'dest')
    MemoryStore(source).remember('source memory')
    existing = MemoryStore(dest).remember('existing destination memory')
    backup = create_full_backup(source, tmp_path / 'backup').path

    with pytest.raises(BackupRestoreError, match='non-empty'):
        restore_full_backup(dest, backup)

    records = MemoryStore(dest).list_records(include_inactive=True)
    assert [record.id for record in records] == [existing.id]
    assert [record.content for record in records] == ['existing destination memory']


def test_restore_requires_key_migration_confirmation_for_other_machine(tmp_path):
    source = _config(tmp_path / 'source')
    dest = _config(tmp_path / 'dest')
    source_record = MemoryStore(source).remember('source memory')
    backup = create_full_backup(source, tmp_path / 'backup').path
    manifest_path = backup / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['source']['machine'] = 'other-machine'
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )

    with pytest.raises(BackupRestoreError, match='another machine'):
        restore_full_backup(dest, backup)

    result = restore_full_backup(dest, backup, confirm_key_migration=True)

    records = MemoryStore(dest).list_records(include_inactive=True)
    assert result.key_migration_required is True
    assert [record.id for record in records] == [source_record.id]


def test_force_restore_replaces_existing_memory_and_clears_stale_sidecars(tmp_path):
    source = _config(tmp_path / 'source')
    dest = _config(tmp_path / 'dest')
    conn = _open_live_wal_index(source.index_path)
    try:
        source_record = MemoryStore(source).remember('source replacement memory')
        backup = create_full_backup(source, tmp_path / 'backup').path
    finally:
        conn.close()
    MemoryStore(dest).remember('existing destination memory')
    dest.index_path.parent.mkdir(parents=True, exist_ok=True)
    dest.index_path.write_text('stale db placeholder', encoding='utf-8')
    dest_wal = dest.index_path.with_name(dest.index_path.name + '-wal')
    dest_shm = dest.index_path.with_name(dest.index_path.name + '-shm')
    dest_wal.write_text('stale wal', encoding='utf-8')
    dest_shm.write_text('stale shm', encoding='utf-8')
    dest_home = dest.memory_root.parent
    dest_home.mkdir(parents=True, exist_ok=True)
    (dest_home / 'write_queue.wal.jsonl').write_text('stale app wal\n', encoding='utf-8')
    (dest_home / 'write_queue.wal.tombstone').write_text('stale tombstone\n', encoding='utf-8')

    result = restore_full_backup(dest, backup, force=True)

    assert result.replaced_existing is True
    assert [record.id for record in MemoryStore(dest).list_records(include_inactive=True)] == [
        source_record.id,
    ]
    assert not dest_wal.exists()
    assert not dest_shm.exists()
    assert not (dest_home / 'write_queue.wal.jsonl').exists()
    assert not (dest_home / 'write_queue.wal.tombstone').exists()


def test_restore_missing_index_does_not_replace_memory(tmp_path):
    source = _config(tmp_path / 'source')
    dest = _config(tmp_path / 'dest')
    conn = _open_live_wal_index(source.index_path)
    try:
        MemoryStore(source).remember('source memory')
        backup = create_full_backup(source, tmp_path / 'backup').path
    finally:
        conn.close()
    (backup / 'index.db').unlink()
    existing = MemoryStore(dest).remember('existing destination memory')

    with pytest.raises(BackupRestoreError, match='backup index file missing'):
        restore_full_backup(dest, backup, force=True)

    records = MemoryStore(dest).list_records(include_inactive=True)
    assert [record.id for record in records] == [existing.id]
    assert [record.content for record in records] == ['existing destination memory']


def test_restore_rolls_back_memory_when_index_copy_fails(monkeypatch, tmp_path):
    from daecore.backup import core as backup_mod

    source = _config(tmp_path / 'source')
    dest = _config(tmp_path / 'dest')
    conn = _open_live_wal_index(source.index_path)
    try:
        MemoryStore(source).remember('source memory')
        backup = create_full_backup(source, tmp_path / 'backup').path
    finally:
        conn.close()
    existing = MemoryStore(dest).remember('existing destination memory')
    original_copy2 = backup_mod.shutil.copy2

    def _fail_index_copy(source_path, dest_path, *args, **kwargs):
        if source_path == backup / 'index.db' and dest_path == dest.index_path:
            raise OSError('simulated index copy failure')
        return original_copy2(source_path, dest_path, *args, **kwargs)

    monkeypatch.setattr(backup_mod.shutil, 'copy2', _fail_index_copy)

    with pytest.raises(BackupRestoreError, match='simulated index copy failure'):
        restore_full_backup(dest, backup, force=True)

    records = MemoryStore(dest).list_records(include_inactive=True)
    assert [record.id for record in records] == [existing.id]
    assert [record.content for record in records] == ['existing destination memory']


def test_encrypted_full_backup_round_trips_project_store(monkeypatch, tmp_path):
    key = b'\x45' * 32
    _patch_encrypted_key(monkeypatch, key)
    source = _encrypted_config(tmp_path / 'source')
    dest = _encrypted_config(tmp_path / 'dest')

    source_record = MemoryStore(source).remember('encrypted source memory')
    backup = create_full_backup(source, tmp_path / 'encrypted-backup').path

    manifest = json.loads((backup / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['memory_store']['backend'] == 'sqlcipher'
    assert manifest['memory_store']['projects'] == [
        {'id': 'default', 'path': 'projects/default/store.enc'},
    ]
    assert (backup / 'memory' / 'projects' / 'default' / 'store.enc').is_file()
    assert not (backup / 'memory' / 'records.jsonl').exists()

    result = restore_full_backup(dest, backup)

    assert result.memory_restored is True
    assert (dest.memory_root.parent / '.daecore_ecs_enabled').is_file()
    records = MemoryStore(dest).list_records(include_inactive=True)
    assert [record.id for record in records] == [source_record.id]
    assert [record.content for record in records] == ['encrypted source memory']


def test_encrypted_restore_refuses_non_empty_project_without_force(
    monkeypatch,
    tmp_path,
):
    key = b'\x46' * 32
    _patch_encrypted_key(monkeypatch, key)
    source = _encrypted_config(tmp_path / 'source')
    dest = _encrypted_config(tmp_path / 'dest')
    MemoryStore(source).remember('encrypted source memory')
    existing = MemoryStore(dest).remember('existing encrypted destination')
    backup = create_full_backup(source, tmp_path / 'encrypted-backup').path

    with pytest.raises(BackupRestoreError, match='non-empty'):
        restore_full_backup(dest, backup)

    records = MemoryStore(dest).list_records(include_inactive=True)
    assert [record.id for record in records] == [existing.id]
    assert [record.content for record in records] == ['existing encrypted destination']
