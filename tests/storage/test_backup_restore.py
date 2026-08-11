"""Full backup and restore behavior."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from daecore.backup import BackupRestoreError, create_full_backup, restore_full_backup
from daecore.memory.store import MemoryStore


@pytest.fixture(autouse=True)
def _isolate_installation_lock(tmp_path, monkeypatch):
    """Restore tests must never contend with or create the operator's live lock."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    from daecore.scripts import mcp_launcher

    monkeypatch.setattr(
        mcp_launcher,
        'daemon_endpoint_alive',
        lambda *_args, **_kwargs: False,
    )


def _config(root):
    return SimpleNamespace(
        repo_root=root / 'project',
        memory_root=root / 'home' / 'memory',
        index_path=root / 'project' / '.daecore' / 'index.db',
    )


def _encrypted_config(root):
    return _config(root)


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
    from daecore import storage

    path.parent.mkdir(parents=True, exist_ok=True)
    conn = storage.open_db(path)
    conn.execute('PRAGMA journal_mode=WAL')
    conn.execute('CREATE TABLE chunks (id TEXT PRIMARY KEY, content TEXT)')
    conn.execute('INSERT INTO chunks VALUES (?, ?)', ('chunk-1', 'from wal index'))
    conn.commit()
    return conn


def test_backup_captures_sqlite_wal_and_canonical_memory(tmp_path):
    config = _config(tmp_path)
    conn = _open_live_wal_index(config.index_path)
    try:
        record = MemoryStore(config).remember('durable memory record')
        result = create_full_backup(config, tmp_path / 'backup')
    finally:
        conn.close()

    backup_dir = tmp_path / 'backup'
    manifest = json.loads((backup_dir / 'manifest.json').read_text(encoding='utf-8'))
    assert result.path == backup_dir
    assert manifest['kind'] == 'daecore_full_backup'
    assert manifest['sqlite_index']['included'] is True
    assert manifest['memory_store']['included'] is True
    assert 'app_wal' not in manifest

    from daecore import storage

    backup_conn = storage.open_db_readonly(backup_dir / 'index.db')
    try:
        rows = [
            tuple(row)
            for row in backup_conn.execute('SELECT id, content FROM chunks').fetchall()
        ]
    finally:
        backup_conn.close()
    assert rows == [('chunk-1', 'from wal index')]

    assert manifest['sqlite_index']['encrypted'] is True
    assert manifest['memory_store']['projects'] == [
        {'id': 'default', 'path': 'projects/default/store.enc'},
    ]
    assert (backup_dir / 'memory' / 'projects' / 'default' / 'store.enc').is_file()
    assert record.id


def test_restore_refuses_a_live_daemon_before_mutating_destination(tmp_path):
    from daecore.daemon.lock import acquire_exclusive

    source = _config(tmp_path / 'source')
    MemoryStore(source).remember('backup source record')
    backup = create_full_backup(source, tmp_path / 'backup').path

    dest = _config(tmp_path / 'dest')
    existing = MemoryStore(dest).remember('destination must survive refusal')
    lock_path = tmp_path / 'home' / 'daemon.lock'
    with acquire_exclusive(lock_path):
        with pytest.raises(BackupRestoreError, match='daemon.lock held'):
            restore_full_backup(dest, backup, force=True)

    assert MemoryStore(dest).get(existing.id) is not None


def _sqlite_index_manifest():
    return {'sqlite_index': {'included': True, 'path': 'index.db'}}


def _seed_backup_index(backup_dir):
    # A real (non-empty) encrypted database: restore copies the backup index
    # through snapshot_index_copy, which refuses plaintext sources.
    from daecore import storage

    backup_dir.mkdir(parents=True, exist_ok=True)
    source = backup_dir / 'index.db'
    conn = storage.open_db(source)
    try:
        conn.execute('CREATE TABLE chunks (id TEXT PRIMARY KEY, content TEXT)')
        conn.execute('INSERT INTO chunks VALUES (?, ?)', ('chunk-1', 'restored'))
        conn.commit()
        conn.execute('PRAGMA journal_mode=DELETE')
    finally:
        conn.close()
    return source


@pytest.mark.usefixtures('generation_publication_authority')
def test_restore_keeps_a_generation_the_pointer_names_when_commit_fails_after_it(
    tmp_path, monkeypatch,
):
    """A committed commit failure must not unlink the restored generation.

    ``_restore_sqlite_index`` cleans up its target on failure. When the commit
    failed AFTER the pointer replacement, that target is the generation the
    pointer now serves; unlinking it leaves a dangling pointer whose every read
    fails closed. The restore must report the failure and destroy nothing.

    Killing mutation: make the cleanup unconditional again — the pointer then
    dangles and both the existence and resolve assertions fail.
    """
    from pathlib import Path

    from daecore.backup import core as backup_core
    from daecore.storage import index_generations as gens

    config = _config(tmp_path)
    dest = Path(config.index_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    _seed_backup_index(tmp_path / 'backup')

    real_commit = gens.commit_generation

    def _flip_then_fail(base, built):
        real_commit(base, built)
        raise gens.PointerDurabilityError(
            'injected readback failure after the replacement', committed=True,
        )

    monkeypatch.setattr(gens, 'commit_generation', _flip_then_fail)

    with pytest.raises(BackupRestoreError) as excinfo:
        backup_core._restore_sqlite_index(
            config, tmp_path / 'backup', _sqlite_index_manifest(),
        )

    # Guard against a different (pre-commit) failure being masked by the broad
    # BackupRestoreError wrapper: the chain must carry the injected error.
    assert isinstance(excinfo.value.__cause__, gens.PointerDurabilityError)
    assert excinfo.value.__cause__.committed is True

    built = gens.generation_path(dest, 1)
    assert built.exists(), 'the generation the pointer names must survive'
    assert gens.read_pointer(dest).generation == 1
    assert gens.resolve_index_path(dest) == built
    from daecore import storage

    storage.open_db_readonly(built).close()


@pytest.mark.usefixtures('generation_publication_authority')
def test_restore_still_cleans_up_the_target_on_a_pre_commit_failure(
    tmp_path, monkeypatch,
):
    # A provably pre-commit failure leaves the pointer untouched; the target is
    # unreferenced debris and the restore must not leak it.
    from pathlib import Path

    from daecore.backup import core as backup_core
    from daecore.storage import index_generations as gens

    config = _config(tmp_path)
    dest = Path(config.index_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    _seed_backup_index(tmp_path / 'backup')

    def _fail_before(base, built):
        raise gens.PointerDurabilityError('injected staging failure', committed=False)

    monkeypatch.setattr(gens, 'commit_generation', _fail_before)

    with pytest.raises(BackupRestoreError):
        backup_core._restore_sqlite_index(
            config, tmp_path / 'backup', _sqlite_index_manifest(),
        )

    assert not gens.generation_path(dest, 1).exists()
    assert gens.read_pointer(dest) is None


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


def test_restore_refuses_retired_backup_schema_instead_of_dropping_legacy_wal(
    tmp_path,
):
    from daecore.backup import core as backup_mod

    backup = tmp_path / 'old-backup'
    backup.mkdir()
    (backup / 'manifest.json').write_text(
        json.dumps({
            'schema_version': 1,
            'kind': 'daecore_full_backup',
            'app_wal': {'included': True},
        }),
        encoding='utf-8',
    )

    with pytest.raises(BackupRestoreError, match='schema_version 1'):
        backup_mod._load_manifest(backup)


def test_restore_round_trips_index_and_canonical_memory(tmp_path):
    source = _config(tmp_path / 'source')
    dest = _config(tmp_path / 'dest')
    conn = _open_live_wal_index(source.index_path)
    try:
        source_record = MemoryStore(source).remember('source memory')
        backup = create_full_backup(source, tmp_path / 'backup').path
    finally:
        conn.close()

    result = restore_full_backup(dest, backup)

    assert result.path == backup
    from daecore import storage
    from daecore.storage.index_generations import resolve_index_path

    dest_conn = storage.open_db_readonly(resolve_index_path(dest.index_path))
    try:
        rows = [
            tuple(row)
            for row in dest_conn.execute('SELECT id, content FROM chunks').fetchall()
        ]
    finally:
        dest_conn.close()
    assert rows == [('chunk-1', 'from wal index')]

    records = MemoryStore(dest).list_records(include_inactive=True)
    assert [record.id for record in records] == [source_record.id]
    assert [record.content for record in records] == ['source memory']


def test_restore_keyboard_interrupt_rolls_destination_back(monkeypatch, tmp_path):
    """Ctrl-C is not allowed to discard the rollback snapshot."""
    from daecore.backup import core as backup_mod

    source = _config(tmp_path / 'source')
    MemoryStore(source).remember('source memory')
    backup = create_full_backup(source, tmp_path / 'backup').path

    dest = _config(tmp_path / 'dest')
    seed = MemoryStore(dest)
    existing = seed.remember('destination memory')
    # Close before the restore: an open store handle blocks the destination
    # file replacement on Windows.
    seed.close()

    def _mutate_then_interrupt(config, _backup_dir, *, force):
        _ = force
        store = MemoryStore(config)
        try:
            store.remember('mutation the rollback must revert')
        finally:
            # Close before raising: an open store handle would block the
            # rollback's file replacement on Windows.
            store.close()
        raise KeyboardInterrupt

    monkeypatch.setattr(backup_mod, '_restore_memory_store', _mutate_then_interrupt)

    with pytest.raises(KeyboardInterrupt):
        restore_full_backup(dest, backup, force=True)

    rolled_back = MemoryStore(dest)
    try:
        restored = rolled_back.get(existing.id)
        assert restored is not None
        assert restored.content == 'destination memory'
        contents = [
            record.content
            for record in rolled_back.list_records(include_inactive=True)
        ]
    finally:
        rolled_back.close()
    assert 'mutation the rollback must revert' not in contents


def test_restore_preserves_snapshot_when_automatic_rollback_fails(
    monkeypatch,
    tmp_path,
):
    """A failed rollback must not delete the operator's only recovery copy."""
    from daecore.backup import core as backup_mod

    source = _config(tmp_path / 'source')
    MemoryStore(source).remember('source memory')
    backup = create_full_backup(source, tmp_path / 'backup').path

    dest = _config(tmp_path / 'dest')
    MemoryStore(dest).remember('destination memory')
    recovery = tmp_path / 'preserved-restore-rollback'

    def _fixed_recovery_dir(_config, _journal_id=None):
        recovery.mkdir()
        return recovery

    monkeypatch.setattr(backup_mod, '_restore_rollback_dir', _fixed_recovery_dir)
    monkeypatch.setattr(
        backup_mod,
        '_restore_sqlite_index',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError('publish failed')),
    )
    monkeypatch.setattr(
        backup_mod,
        '_restore_rollback',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError('rollback failed')),
    )

    with pytest.raises(
        BackupRestoreError,
        match=r'rollback also failed.*recovery snapshot preserved',
    ) as raised:
        restore_full_backup(dest, backup, force=True)

    assert str(recovery) in str(raised.value)
    assert (recovery / 'manifest.json').is_file()


def test_restore_recovery_adapter_restores_only_its_bound_snapshot(
    tmp_path,
):
    from daecore.backup import core as backup_mod
    from daecore.operations.recovery import OperationRecoveryRequest

    config = _config(tmp_path / 'adapter')
    # The rollback snapshot captures the home's projects tree; a text stand-in
    # at a snapshotted path is enough to prove the bound round-trip.
    records = config.memory_root.parent / 'projects' / 'default' / 'store.enc'
    records.parent.mkdir(parents=True)
    records.write_text('before\n', encoding='utf-8')
    journal_id = 'a' * 32
    rollback = backup_mod._restore_rollback_dir(config, journal_id)
    backup_mod._snapshot_restore_targets(
        config,
        rollback,
        journal_id=journal_id,
    )
    request = OperationRecoveryRequest(
        operation_type='daecore.cli.store.restore',
        journal_kind='store-restore-v1',
        journal_id=journal_id,
        manifest_hash='b' * 64,
        manifest_phase='cutover',
        frozen_identity_sha256='c' * 64,
    )

    plan = backup_mod.STORE_RESTORE_RECOVERY_ADAPTER.inspect(config, request)
    records.write_text('after\n', encoding='utf-8')

    from daecore.operations.admission import admit_operation
    from daecore.operations.context import activate_operation_context
    from daecore.operations.contract import Initiator
    from daecore.operations.lease import acquire_operation_admission_lease

    operation = admit_operation(
        'daecore.cli.store.restore',
        initiator=Initiator.RECOVERY,
    )
    lease = acquire_operation_admission_lease(exclusive=True)
    assert lease is not None
    operation.bind_admission_lease(lease)
    operation._set_offline_phase('rollback')
    try:
        with activate_operation_context(operation):
            backup_mod.STORE_RESTORE_RECOVERY_ADAPTER.apply(
                config,
                plan,
                operation_context=operation,
            )
            assert records.read_text(encoding='utf-8') == 'before\n'
            backup_mod.STORE_RESTORE_RECOVERY_ADAPTER.finalize(
                config,
                plan,
                operation_context=operation,
            )
    finally:
        operation.close()
    assert not rollback.exists()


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
    assert sorted(path.name for path in system_home.iterdir()) == [
        '.daemon_events.jsonl.lock',
        'daemon.lock',
        'daemon_events.jsonl',
    ]
    assert not dest.memory_root.parent.exists()
    assert not (dest.memory_root.parent / 'restore').exists()


def test_direct_encrypted_restore_refuses_before_creating_destination_parent(
    monkeypatch,
    tmp_path,
    offline_store_replacement_authority,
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
    seed = MemoryStore(dest)
    seed.remember('existing destination memory')
    seed.close()  # an open handle blocks the forced replacement on Windows
    dest.index_path.parent.mkdir(parents=True, exist_ok=True)
    dest.index_path.write_text('stale db placeholder', encoding='utf-8')
    dest_wal = dest.index_path.with_name(dest.index_path.name + '-wal')
    dest_shm = dest.index_path.with_name(dest.index_path.name + '-shm')
    dest_wal.write_text('stale wal', encoding='utf-8')
    dest_shm.write_text('stale shm', encoding='utf-8')
    result = restore_full_backup(dest, backup, force=True)

    assert result.replaced_existing is True
    assert [record.id for record in MemoryStore(dest).list_records(include_inactive=True)] == [
        source_record.id,
    ]
    assert not dest_wal.exists()
    assert not dest_shm.exists()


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
    source = _config(tmp_path / 'source')
    dest = _config(tmp_path / 'dest')
    conn = _open_live_wal_index(source.index_path)
    try:
        MemoryStore(source).remember('source memory')
        backup = create_full_backup(source, tmp_path / 'backup').path
    finally:
        conn.close()
    seed = MemoryStore(dest)
    existing = seed.remember('existing destination memory')
    seed.close()  # an open handle blocks the destination replacement on Windows
    monkeypatch.setattr(
        'daecore.storage.snapshot_index_copy',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            OSError('simulated index copy failure')
        ),
    )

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
    assert manifest['memory_store']['projects'] == [
        {'id': 'default', 'path': 'projects/default/store.enc'},
    ]
    assert (backup / 'memory' / 'projects' / 'default' / 'store.enc').is_file()

    result = restore_full_backup(dest, backup)

    assert result.memory_restored is True
    records = MemoryStore(dest).list_records(include_inactive=True)
    assert [record.id for record in records] == [source_record.id]
    assert [record.content for record in records] == ['encrypted source memory']


def test_encrypted_full_backup_restores_index_end_to_end(
    monkeypatch,
    tmp_path,
):
    from daecore.security.keys import derive_index_key
    from daecore.storage.encrypted import open_encrypted_db
    from daecore.storage.index_generations import resolve_index_path
    from daecore.storage.index_key import plain_sqlite_can_read

    master_key = b'\x47' * 32
    _patch_encrypted_key(monkeypatch, master_key)
    monkeypatch.setattr('daecore.paths.home', lambda: tmp_path / 'system-home')
    source = _encrypted_config(tmp_path / 'source')
    dest = _encrypted_config(tmp_path / 'dest')

    index_key = derive_index_key(master_key)
    source.index_path.parent.mkdir(parents=True, exist_ok=True)
    conn = open_encrypted_db(source.index_path, index_key, durability='full')
    try:
        conn.execute('CREATE TABLE chunks (id TEXT PRIMARY KEY, content TEXT)')
        conn.execute('INSERT INTO chunks VALUES (?, ?)', ('c1', 'encrypted chunk'))
        conn.commit()
    finally:
        conn.close()

    backup = create_full_backup(source, tmp_path / 'encrypted-index-backup').path
    manifest = json.loads((backup / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['sqlite_index']['encrypted'] is True
    assert not plain_sqlite_can_read(backup / 'index.db')

    result = restore_full_backup(dest, backup)

    assert result.index_restored is True
    restored_path = resolve_index_path(dest.index_path)
    assert not plain_sqlite_can_read(restored_path)
    restored = open_encrypted_db(restored_path, index_key, mode='recovery-ro')
    try:
        assert [
            tuple(row)
            for row in restored.execute('SELECT id, content FROM chunks').fetchall()
        ] == [
            ('c1', 'encrypted chunk'),
        ]
    finally:
        restored.close()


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
