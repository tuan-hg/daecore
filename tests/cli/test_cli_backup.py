"""CLI behavior for full backup and restore commands."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore.backup import BackupRestoreError, FullBackupResult, FullRestoreResult
from daecore.cli import backup_commands


def test_cmd_backup_creates_full_backup(monkeypatch, tmp_path, capsys):
    config = SimpleNamespace()
    backup_dir = tmp_path / 'backup'
    calls: dict[str, object] = {}

    def _create(config_arg, path_arg, *, force):
        calls['create'] = (config_arg, path_arg, force)
        return FullBackupResult(
            path=path_arg,
            manifest=path_arg / 'manifest.json',
            index_included=True,
            memory_included=True,
        )

    monkeypatch.setattr(backup_commands, '_load_config', lambda _args: config)
    monkeypatch.setattr(backup_commands, 'create_full_backup', _create)

    args = SimpleNamespace(config=None, path=str(backup_dir), force=True)

    assert backup_commands.cmd_backup(args) == 0
    assert calls['create'] == (config, backup_dir, True)
    out = capsys.readouterr().out
    assert f'backup written to {backup_dir}' in out
    assert out.count('lifecycle: daecore store backup') == 1
    assert out.count('  Success! —') == 1


def test_cmd_backup_reports_fs_unsafe_error_cleanly(monkeypatch, tmp_path, capsys):
    from daecore.storage.fs_safety import StoreFsUnsafeError

    def _create(_config, _path, *, force):
        raise StoreFsUnsafeError('rule=cloud-tag; remediation: relocate first')

    monkeypatch.setattr(backup_commands, '_load_config', lambda _args: SimpleNamespace())
    monkeypatch.setattr(backup_commands, 'create_full_backup', _create)
    args = SimpleNamespace(config=None, path=str(tmp_path / 'b'), force=False)

    # A guard-refused home surfaces a clean error + exit 1, never a traceback.
    assert backup_commands.cmd_backup(args) == 1
    err = capsys.readouterr().err
    assert 'backup failed' in err and 'relocate first' in err
    assert 'fix: daecore store relocate' in err
    assert 'ERROR:' not in err


def test_cmd_restore_reports_fs_unsafe_error_cleanly(monkeypatch, tmp_path, capsys):
    from daecore.storage.fs_safety import StoreFsUnsafeError

    def _restore(_config, _path, *, force, confirm_key_migration):
        raise StoreFsUnsafeError('rule=unc; remediation: relocate first')

    monkeypatch.setattr(backup_commands, '_load_config', lambda _args: SimpleNamespace())
    monkeypatch.setattr(backup_commands, 'restore_full_backup', _restore)
    args = SimpleNamespace(
        config=None, path=str(tmp_path / 'b'), force=False, confirm_key_migration=False,
    )

    assert backup_commands.cmd_restore(args) == 1
    assert 'relocate first' in capsys.readouterr().err


def test_snapshot_memory_store_falls_back_to_recovery_ro_for_jsonl(monkeypatch, tmp_path):
    import contextlib

    from daecore.backup import core
    from daecore.storage.fs_safety import StoreFsUnsafeError

    recovery_flags: list[bool] = []

    class _FakeStore:
        backend_kind = 'jsonl'

        def __init__(self, _config, *, recovery_ro=False):
            recovery_flags.append(recovery_ro)
            if not recovery_ro:
                raise StoreFsUnsafeError('active refused')
            self.records_path = tmp_path / 'records.jsonl'
            self.events_path = tmp_path / 'events.jsonl'
            self.edges_path = tmp_path / 'edges.jsonl'
            self.records_path.write_text('{"id": "r1"}\n', encoding='utf-8')
            self.events_path.write_text('', encoding='utf-8')
            self.edges_path.write_text('', encoding='utf-8')

        def _locked(self):
            return contextlib.nullcontext()

    monkeypatch.setattr(core, 'MemoryStore', _FakeStore)
    target = tmp_path / 'out'
    target.mkdir()

    # A JSONL store on a guard-refused home still backs up: active construction
    # is tried first, then the read-only fallback (pure read, no WAL).
    assert core._snapshot_memory_store(SimpleNamespace(), target) is True
    assert recovery_flags == [False, True]
    assert (target / 'records.jsonl').read_text(encoding='utf-8') == '{"id": "r1"}\n'


def test_encrypted_backup_verifies_partial_in_recovery_ro(monkeypatch, tmp_path):
    from daecore.backup import core
    from daecore.storage import encrypted

    source = tmp_path / 'source.enc'
    destination = tmp_path / 'backup.enc'
    key = b'k' * 32
    seed = encrypted.open_encrypted_db(source, key)
    seed.execute('CREATE TABLE proof (value TEXT)')
    seed.execute("INSERT INTO proof VALUES ('committed')")
    seed.commit()
    seed.close()
    opens: list[tuple[object, str]] = []
    real_open = encrypted.open_encrypted_db

    def fake_open(path, key_arg, *, mode='active', **kwargs):
        opens.append((path, mode))
        return real_open(path, key_arg, mode=mode, **kwargs)

    monkeypatch.setattr(encrypted, 'open_encrypted_db', fake_open)

    assert core.backup_encrypted_store(source, destination, key) == destination
    assert opens == [
        (source, 'recovery-ro'),
        (destination.with_suffix('.enc.partial'), 'active'),
        (destination.with_suffix('.enc.partial'), 'recovery-ro'),
    ]


def test_encrypted_restore_verifies_partial_in_recovery_ro(
    monkeypatch,
    tmp_path,
    offline_store_replacement_authority,
):
    from daecore.backup import core
    from daecore.storage import encrypted

    backup = tmp_path / 'backup.enc'
    destination = tmp_path / 'restored.enc'
    backup.write_bytes(b'encrypted-store')
    opens: list[tuple[object, str]] = []

    class _FakeConn:
        def close(self):
            pass

    def fake_open(path, _key, *, mode='active'):
        opens.append((path, mode))
        return _FakeConn()

    monkeypatch.setattr(encrypted, 'open_encrypted_db', fake_open)
    monkeypatch.setattr(encrypted, 'verify_page_integrity', lambda _conn: True)

    assert core.restore_encrypted_store(backup, destination, b'k' * 32) == destination
    assert opens == [(destination.with_suffix('.enc.partial'), 'recovery-ro')]


def test_encrypted_backup_reports_unsafe_source_before_checkpoint(
    monkeypatch,
    tmp_path,
):
    from daecore.backup import core
    from daecore.storage import encrypted
    from daecore.storage.fs_safety import StoreFsUnsafeError

    source = tmp_path / 'source.enc'
    source.write_bytes(b'encrypted-store')

    def refuse(_path, _key, *, mode='active'):
        raise StoreFsUnsafeError('rule=cloud-tag; final_path=unsafe')

    monkeypatch.setattr(encrypted, 'open_encrypted_db', refuse)

    with pytest.raises(
        BackupRestoreError,
        match='source store filesystem is unsafe.*daecore store relocate',
    ):
        core.backup_encrypted_store(source, tmp_path / 'backup.enc', b'k' * 32)


def test_cmd_restore_passes_force_and_key_migration_confirmation(
    monkeypatch,
    tmp_path,
    capsys,
):
    config = SimpleNamespace()
    backup_dir = tmp_path / 'backup'
    calls: dict[str, object] = {}

    def _restore(config_arg, path_arg, *, force, confirm_key_migration):
        calls['restore'] = (config_arg, path_arg, force, confirm_key_migration)
        return FullRestoreResult(
            path=path_arg,
            manifest=path_arg / 'manifest.json',
            index_restored=True,
            memory_restored=True,
            replaced_existing=True,
            key_migration_required=True,
        )

    monkeypatch.setattr(backup_commands, '_load_config', lambda _args: config)
    monkeypatch.setattr(backup_commands, 'restore_full_backup', _restore)

    args = SimpleNamespace(
        config=None,
        path=str(backup_dir),
        force=True,
        confirm_key_migration=True,
    )

    assert backup_commands.cmd_restore(args) == 0
    assert calls['restore'] == (config, backup_dir, True, True)
    out = capsys.readouterr().out
    assert f'restored from {backup_dir}' in out
    assert 'key migration confirmation recorded' in out
    assert out.count('lifecycle: daecore store restore') == 1
    assert out.count('  Success! —') == 1


def test_cmd_restore_reports_restore_errors(monkeypatch, tmp_path, capsys):
    config = SimpleNamespace()

    def _restore(_config, _path, *, force, confirm_key_migration):
        raise BackupRestoreError('memory store is non-empty')

    monkeypatch.setattr(backup_commands, '_load_config', lambda _args: config)
    monkeypatch.setattr(backup_commands, 'restore_full_backup', _restore)

    args = SimpleNamespace(
        config=None,
        path=str(tmp_path / 'backup'),
        force=False,
        confirm_key_migration=False,
    )

    assert backup_commands.cmd_restore(args) == 1
    assert 'memory store is non-empty' in capsys.readouterr().err
