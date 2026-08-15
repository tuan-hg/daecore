"""Public CLI behavior owned by the canonical checkpoint engine."""
from __future__ import annotations

from types import SimpleNamespace

from daecore.backup import BackupRestoreError
from daecore.backup.checkpoint import CheckpointRestoreResult, CheckpointResult
from daecore.cli import backup_commands, exit_codes


def test_cmd_backup_creates_canonical_checkpoint(monkeypatch, tmp_path, capsys):
    config = SimpleNamespace()
    backup_dir = tmp_path / "backup"
    calls: dict[str, object] = {}

    def _create(path_arg, *, force):
        calls["create"] = (path_arg, force)
        return CheckpointResult(
            path=path_arg,
            checkpoint_id="cp-test",
            manifest_digest="a" * 64,
            source_digest="b" * 64,
            meta_included=True,
            project_count=1,
            record_count=2,
            key_envelope_count=1,
            empty=False,
        )

    def _engine(config_arg):
        calls["config"] = config_arg
        return SimpleNamespace(create_explicit=_create)

    monkeypatch.setattr(backup_commands, "_load_config", lambda _args: config)
    monkeypatch.setattr(backup_commands, "_checkpoint_engine", _engine)

    args = SimpleNamespace(config=None, path=str(backup_dir), force=True)
    assert backup_commands.cmd_backup(args) == exit_codes.OK
    assert calls == {"config": config, "create": (backup_dir, True)}
    out = capsys.readouterr().out
    assert f"backup written to {backup_dir}" in out
    assert out.count("lifecycle: Backup") == 1
    assert out.count("  Success! —") == 1


def test_backup_failure_has_designed_error_and_next_action(monkeypatch, tmp_path, capsys):
    def _fail(*_args, **_kwargs):
        raise BackupRestoreError("snapshot could not be verified")

    monkeypatch.setattr(backup_commands, "_load_config", lambda _args: SimpleNamespace())
    monkeypatch.setattr(
        backup_commands,
        "_checkpoint_engine",
        lambda _config: SimpleNamespace(create_explicit=_fail),
    )

    rc = backup_commands.cmd_backup(
        SimpleNamespace(config=None, path=str(tmp_path / "backup"), force=False)
    )

    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    assert "backup failed" in captured.err
    assert "snapshot could not be verified" in captured.err
    assert "fix:" in captured.err
    assert "ERROR:" not in captured.err


def test_backup_filesystem_refusal_points_to_relocation(monkeypatch, tmp_path, capsys):
    from daecore.storage.fs_safety import StoreFsUnsafeError

    def _refuse(*_args, **_kwargs):
        raise StoreFsUnsafeError("rule=cloud-tag; remediation: relocate first")

    monkeypatch.setattr(backup_commands, "_load_config", lambda _args: SimpleNamespace())
    monkeypatch.setattr(
        backup_commands,
        "_checkpoint_engine",
        lambda _config: SimpleNamespace(create_explicit=_refuse),
    )

    rc = backup_commands.cmd_backup(
        SimpleNamespace(config=None, path=str(tmp_path / "backup"), force=False)
    )

    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    assert "relocate first" in captured.err
    assert "fix: daecore store relocate" in captured.err


def test_cmd_restore_uses_checkpoint_engine_then_rebuilds_derived_index(
    monkeypatch,
    tmp_path,
    capsys,
) -> None:
    config = SimpleNamespace()
    checkpoint = tmp_path / "checkpoint"
    calls: list[tuple] = []

    def _restore(config_arg, path_arg, *, force):
        calls.append(("restore", config_arg, path_arg, force))
        return CheckpointRestoreResult(
            path=path_arg,
            checkpoint_id="cp-test",
            manifest_digest="a" * 64,
            meta_restored=True,
            project_count=1,
            record_count=2,
            key_envelope_count=1,
            replaced_existing=True,
            index_rebuilt=True,
            index_chunk_count=14,
        )

    monkeypatch.setattr(backup_commands, "_load_config", lambda _args: config)
    monkeypatch.setattr(
        backup_commands,
        "_checkpoint_engine",
        lambda _config: SimpleNamespace(restore_explicit=_restore),
    )
    args = SimpleNamespace(config=None, path=str(checkpoint), force=True)
    assert backup_commands.cmd_restore(args) == exit_codes.OK

    assert calls == [
        ("restore", config, checkpoint, True),
    ]
    output = capsys.readouterr().out
    assert "canonical state=yes" in output
    assert "derived index=yes" in output


def test_restore_filesystem_refusal_points_to_relocation(monkeypatch, tmp_path, capsys):
    from daecore.storage.fs_safety import StoreFsUnsafeError

    def _refuse(*_args, **_kwargs):
        raise StoreFsUnsafeError("rule=unc; remediation: relocate first")

    monkeypatch.setattr(backup_commands, "_load_config", lambda _args: SimpleNamespace())
    monkeypatch.setattr(
        backup_commands,
        "_checkpoint_engine",
        lambda _config: SimpleNamespace(restore_explicit=_refuse),
    )

    rc = backup_commands.cmd_restore(
        SimpleNamespace(config=None, path=str(tmp_path / "checkpoint"), force=False)
    )

    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    assert "relocate first" in captured.err
    assert "fix: daecore store relocate" in captured.err


def test_restore_checkpoint_error_is_a_designed_failure(monkeypatch, tmp_path, capsys):
    def _refuse(*_args, **_kwargs):
        raise BackupRestoreError("canonical state already exists")

    monkeypatch.setattr(backup_commands, "_load_config", lambda _args: SimpleNamespace())
    monkeypatch.setattr(
        backup_commands,
        "_checkpoint_engine",
        lambda _config: SimpleNamespace(restore_explicit=_refuse),
    )

    rc = backup_commands.cmd_restore(
        SimpleNamespace(config=None, path=str(tmp_path / "checkpoint"), force=False)
    )

    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    assert "canonical state already exists" in captured.err
    assert "fix: daecore doctor" in captured.err
