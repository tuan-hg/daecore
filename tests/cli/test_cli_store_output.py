"""Output-boundary evidence for store lifecycle and migration leaves."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.backup import BackupRestoreError
from daecore.cli import exit_codes


@pytest.fixture(autouse=True)
def _isolate_daemon_endpoint(monkeypatch):
    """Fence-entering leaves must never quiesce or probe the live daemon."""
    from daecore.scripts import mcp_launcher

    monkeypatch.setattr(
        mcp_launcher,
        'daemon_endpoint_alive',
        lambda *_args, **_kwargs: False,
    )

_OWNED_MODULES = (
    "backup_commands.py",
    "forget_commands.py",
    "migrate_commands.py",
    "migration_v2_commands.py",
    "portable_commands.py",
    "prune_commands.py",
    "relocate_commands.py",
)


def test_owned_store_modules_have_no_direct_output_calls():
    """Human chrome uses term; serialized stdout uses the data boundary."""
    cli_root = Path(__file__).resolve().parents[2] / "src" / "daecore" / "cli"
    offenders: list[str] = []
    for name in _OWNED_MODULES:
        path = cli_root / name
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name) and node.func.id == "print":
                offenders.append(f"{name}:{node.lineno}:print")
                continue
            if not isinstance(node.func, ast.Attribute) or node.func.attr != "write":
                continue
            owner = node.func.value
            if (
                isinstance(owner, ast.Attribute)
                and isinstance(owner.value, ast.Name)
                and owner.value.id == "sys"
                and owner.attr in {"stdout", "stderr"}
            ):
                offenders.append(f"{name}:{node.lineno}:sys.{owner.attr}.write")
    assert not offenders, "direct output calls require classification:\n" + "\n".join(
        offenders
    )


def test_backup_failure_has_designed_error_and_next_action(monkeypatch, tmp_path, capsys):
    from daecore.cli import backup_commands

    monkeypatch.setattr(backup_commands, "_load_config", lambda _args: SimpleNamespace())
    monkeypatch.setattr(
        backup_commands,
        "create_full_backup",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            BackupRestoreError("snapshot could not be verified")
        ),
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


def test_forget_exact_phrase_is_collected_by_term_prompt(monkeypatch):
    from daecore.cli import forget_commands
    from daecore.memory.forget import ForgetPlan, required_confirmation_phrase

    phrase = required_confirmation_phrase(2)
    plan = ForgetPlan(
        selector={"type": "workspace", "workspace_id": "repo"},
        record_ids=["mem_1", "mem_2"],
        record_count=2,
        confirmation_phrase=phrase,
    )
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(forget_commands, "_load_config", lambda _args: SimpleNamespace())
    monkeypatch.setattr(forget_commands, "plan_forget", lambda *_args: plan)
    monkeypatch.setattr("builtins.input", lambda *_args: "wrong")
    monkeypatch.setattr(
        forget_commands.term,
        "typed_confirm",
        lambda prompt, expected, **_kwargs: calls.append((prompt, expected)) or False,
    )

    rc = forget_commands.cmd_forget(
        SimpleNamespace(
            workspace="repo",
            before=None,
            by="created_at",
            all=False,
            status=None,
            cancel=None,
            execute_due=False,
        )
    )

    assert rc == exit_codes.FAILED
    assert calls == [("Confirm scheduled destruction", phrase)]


def test_forget_prompt_interrupts_before_scheduling(monkeypatch):
    from daecore.cli import forget_commands
    from daecore.memory.forget import ForgetPlan, required_confirmation_phrase

    phrase = required_confirmation_phrase(1)
    plan = ForgetPlan(
        selector={"type": "workspace", "workspace_id": "repo"},
        record_ids=["mem_1"],
        record_count=1,
        confirmation_phrase=phrase,
    )
    scheduled: list[object] = []
    monkeypatch.setattr(forget_commands, "_load_config", lambda _args: SimpleNamespace())
    monkeypatch.setattr(forget_commands, "plan_forget", lambda *_args: plan)
    monkeypatch.setattr(
        forget_commands,
        "schedule_forget",
        lambda *_args, **_kwargs: scheduled.append(object()),
    )
    monkeypatch.setattr(
        forget_commands.term,
        "typed_confirm",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(KeyboardInterrupt),
    )

    with pytest.raises(KeyboardInterrupt):
        forget_commands.cmd_forget(
            SimpleNamespace(
                workspace="repo",
                before=None,
                by="created_at",
                all=False,
                status=None,
                cancel=None,
                execute_due=False,
            )
        )

    assert scheduled == []


def test_encrypted_export_confirmation_uses_term_prompt(monkeypatch, tmp_path):
    from daecore.cli import portable_commands

    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(portable_commands, "_stdout_is_tty", lambda: True)
    monkeypatch.setattr(portable_commands, "_stdin_is_tty", lambda: True)
    monkeypatch.setattr(
        portable_commands,
        "resolve_key",
        lambda **_kwargs: SimpleNamespace(key=b"k" * 32),
    )
    monkeypatch.setattr(
        portable_commands.term,
        "typed_confirm",
        lambda prompt, expected, **_kwargs: calls.append((prompt, expected)) or False,
    )

    rc = portable_commands._cmd_export_encrypted(
        SimpleNamespace(
            archive=str(tmp_path / "export.tar.gz"),
            non_interactive=False,
            confirm_decrypt_export=False,
            exclude_conversations=False,
        ),
        SimpleNamespace(),
        flow=SimpleNamespace(stage=lambda *_args, **_kwargs: None),
    )

    assert rc == exit_codes.FAILED
    assert calls == [
        ("Authorize decrypted portable export", portable_commands.EXPORT_CONFIRMATION_SENTENCE)
    ]
    assert not (tmp_path / "export.tar.gz").exists()


def test_encrypted_export_prompt_interrupts_before_archive_build(monkeypatch, tmp_path):
    from daecore.cli import portable_commands

    built: list[object] = []
    archive = tmp_path / "export.tar.gz"
    monkeypatch.setattr(portable_commands, "_stdout_is_tty", lambda: True)
    monkeypatch.setattr(portable_commands, "_stdin_is_tty", lambda: True)
    monkeypatch.setattr(
        portable_commands,
        "resolve_key",
        lambda **_kwargs: SimpleNamespace(key=b"k" * 32),
    )
    monkeypatch.setattr(
        portable_commands.term,
        "typed_confirm",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(KeyboardInterrupt),
    )
    monkeypatch.setattr(
        portable_commands,
        "_build_encrypted_archive",
        lambda **_kwargs: built.append(object()),
    )

    with pytest.raises(KeyboardInterrupt):
        portable_commands._cmd_export_encrypted(
            SimpleNamespace(
                archive=str(archive),
                non_interactive=False,
                confirm_decrypt_export=False,
                exclude_conversations=False,
            ),
            SimpleNamespace(),
            flow=SimpleNamespace(stage=lambda *_args, **_kwargs: None),
        )

    assert built == []
    assert not archive.exists()


def test_relocate_json_payload_uses_data_emitter(monkeypatch, tmp_path):
    from daecore.cli import data, relocate_commands

    payload = {"moved": False, "dry_run": True, "target": str(tmp_path / "target")}
    result = SimpleNamespace(moved=False, dry_run=True, to_dict=lambda: payload)
    emitted: list[dict[str, object]] = []
    monkeypatch.setattr(relocate_commands, "relocate_home", lambda *_args, **_kwargs: result)
    monkeypatch.setattr(data, "emit_json", lambda value, **_kwargs: emitted.append(value))

    rc = relocate_commands.cmd_relocate_home(
        SimpleNamespace(
            from_path=str(tmp_path / "source"),
            to=str(tmp_path / "target"),
            update_profile=False,
            dry_run=True,
            format="json",
        )
    )

    assert rc == exit_codes.OK
    assert emitted == [payload]


def test_relocate_json_payload_is_pipe_clean(monkeypatch, tmp_path, capsys):
    from daecore.cli import relocate_commands

    payload = {"moved": False, "dry_run": True, "target": str(tmp_path / "target")}
    result = SimpleNamespace(moved=False, dry_run=True, to_dict=lambda: payload)
    monkeypatch.setattr(relocate_commands, "relocate_home", lambda *_args, **_kwargs: result)

    rc = relocate_commands.cmd_relocate_home(
        SimpleNamespace(
            from_path=str(tmp_path / "source"),
            to=str(tmp_path / "target"),
            update_profile=False,
            dry_run=True,
            format="json",
        )
    )

    captured = capsys.readouterr()
    assert rc == exit_codes.OK
    assert json.loads(captured.out) == payload
    assert "\x1b[" not in captured.out
    assert "lifecycle:" not in captured.out
    assert captured.err == ""


def test_content_rekey_backup_is_rendered_as_apply_not_preflight(
    monkeypatch,
    tmp_path,
    capsys,
):
    from daecore.cli import common, migration_v2_commands
    from daecore.memory.migrations import content_migration
    from daecore.memory.migrations import content_rekey as content_rekey_module

    class _RecordingFlow:
        def __init__(self):
            self.stages = []

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def stage(self, kind, label, *, detail=None):
            self.stages.append((kind, label, detail))

        def finish(self, _status, *, detail=None):
            return None

    store = SimpleNamespace(memory_dir=tmp_path)
    recording = _RecordingFlow()
    monkeypatch.setattr(common, '_load_config', lambda _args: object())
    monkeypatch.setattr('daecore.memory.MemoryStore', lambda _config: store)
    monkeypatch.setattr(migration_v2_commands.term, 'lifecycle', lambda *_a, **_kw: recording)
    monkeypatch.setattr(content_migration, 'backup_store', lambda *_args: [tmp_path / 'b'])
    monkeypatch.setattr(
        content_rekey_module,
        'content_rekey',
        lambda _store, *, apply: {
            'applied': apply,
            'merge_groups': 0,
            'records_removed': 0,
            'records_rekeyed': 0,
            'manual_review': [],
        },
    )

    rc = migration_v2_commands.cmd_migrate_content_rekey(
        SimpleNamespace(config=None, apply=True),
    )

    captured = capsys.readouterr()
    assert rc == exit_codes.OK
    assert 'memory-store backup' in captured.out
    assert (
        'apply',
        'Create recovery backup',
        'before content rekey mutation',
    ) in recording.stages
    assert not any(
        kind == 'preflight' and 'backup' in label.lower()
        for kind, label, _detail in recording.stages
    )


def test_content_rekey_backup_path_survives_the_real_lifecycle_rail(
    monkeypatch,
    tmp_path,
    capsys,
):
    from daecore.cli import common, migration_v2_commands
    from daecore.memory.migrations import content_migration
    from daecore.memory.migrations import content_rekey as content_rekey_module

    store = SimpleNamespace(memory_dir=tmp_path)
    backup = tmp_path / 'backups' / 'content-rekey' / 'records.jsonl.123'
    monkeypatch.setattr(common, '_load_config', lambda _args: object())
    monkeypatch.setattr('daecore.memory.MemoryStore', lambda _config: store)
    monkeypatch.setattr(content_migration, 'backup_store', lambda *_args: [backup])
    monkeypatch.setattr(
        content_rekey_module,
        'content_rekey',
        lambda _store, *, apply: {
            'applied': apply,
            'merge_groups': 0,
            'records_removed': 0,
            'records_rekeyed': 0,
            'manual_review': [],
        },
    )

    rc = migration_v2_commands.cmd_migrate_content_rekey(
        SimpleNamespace(config=None, apply=True),
    )

    rendered = capsys.readouterr().out
    assert rc == exit_codes.OK
    assert 'memory-store backup' in rendered
    assert str(backup) in rendered
    assert rendered.count('  Success! —') == 1


def test_content_rekey_persists_each_manual_review_group(
    monkeypatch,
    tmp_path,
    capsys,
):
    from daecore.cli import common, migration_v2_commands
    from daecore.memory.migrations import content_rekey as content_rekey_module

    store = SimpleNamespace(memory_dir=tmp_path)
    monkeypatch.setattr(common, '_load_config', lambda _args: object())
    monkeypatch.setattr('daecore.memory.MemoryStore', lambda _config: store)
    monkeypatch.setattr(
        content_rekey_module,
        'content_rekey',
        lambda _store, *, apply: {
            'applied': apply,
            'merge_groups': 1,
            'records_removed': 1,
            'records_rekeyed': 2,
            'manual_review': [{
                'survivor_id': 'mem_survivor',
                'final_state': 'superseded',
                'final_lifecycle_state': 'refuted',
                'members': [{'id': 'mem_a'}, {'id': 'mem_b'}],
            }],
        },
    )

    rc = migration_v2_commands.cmd_migrate_content_rekey(
        SimpleNamespace(config=None, apply=False),
    )

    rendered = capsys.readouterr().out
    assert rc == exit_codes.OK
    assert '1 merge group(s) require review' in rendered
    assert 'survivor mem_survivor' in rendered
    assert "members=['mem_a', 'mem_b']" in rendered
    assert rendered.count('  Success! —') == 1
