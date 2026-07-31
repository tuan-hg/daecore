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
    "portable_commands.py",
    "prune_commands.py",
    "relocate_commands",
)


def test_owned_store_modules_have_no_direct_output_calls():
    """Human chrome uses term; serialized stdout uses the data boundary."""
    cli_root = Path(__file__).resolve().parents[2] / "src" / "daecore" / "cli"
    offenders: list[str] = []
    for name in _OWNED_MODULES:
        path = cli_root / name
        targets = sorted(path.rglob("*.py")) if path.is_dir() else [path]
        assert targets, f"{name} matched no source files"
        for target in targets:
            label = (
                f"{name}/{target.relative_to(path).as_posix()}"
                if path.is_dir()
                else name
            )
            tree = ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                if isinstance(node.func, ast.Name) and node.func.id == "print":
                    offenders.append(f"{label}:{node.lineno}:print")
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
                    offenders.append(f"{label}:{node.lineno}:sys.{owner.attr}.write")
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
