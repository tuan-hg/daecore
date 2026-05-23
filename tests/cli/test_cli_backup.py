"""CLI behavior for full backup and restore commands."""
from __future__ import annotations

from types import SimpleNamespace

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
            app_wal_included=True,
        )

    monkeypatch.setattr(backup_commands, '_load_config', lambda _args: config)
    monkeypatch.setattr(backup_commands, 'create_full_backup', _create)

    args = SimpleNamespace(config=None, path=str(backup_dir), force=True)

    assert backup_commands.cmd_backup(args) == 0
    assert calls['create'] == (config, backup_dir, True)
    assert 'index=yes' in capsys.readouterr().out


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
            app_wal_restored=False,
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
    assert 'key migration confirmation recorded' in capsys.readouterr().out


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
