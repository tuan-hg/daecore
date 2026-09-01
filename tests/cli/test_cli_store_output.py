"""Output-boundary evidence for store lifecycle and migration leaves."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.cli import exit_codes
from tests._helpers.evidence_ids import mem_ref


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


def _forget_args(**overrides):
    base = {
        'cmd': 'forget', 'target': None, 'request': None,
        'workspace': None, 'all': False, 'yes': False, 'json': False,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_forget_exact_phrase_is_collected_by_term_prompt(monkeypatch):
    from daecore.cli import forget_commands
    from daecore.memory.forget import ForgetPlan, required_confirmation_phrase

    phrase = required_confirmation_phrase(2)
    plan = ForgetPlan(
        scope={'kind': 'workspace', 'workspace_id': 'repo'},
        record_ids=(mem_ref('1'), mem_ref('2')),
        incarnation_ids=('1' * 64, '2' * 64),
        confirmation_phrase=phrase,
    )
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(forget_commands, '_load_config', lambda _args: SimpleNamespace())
    monkeypatch.setattr(forget_commands, 'plan_forget', lambda *_a, **_k: plan)
    monkeypatch.setattr(
        forget_commands.term,
        'typed_confirm',
        lambda prompt, expected, **_kwargs: calls.append((prompt, expected)) or False,
    )

    rc = forget_commands.cmd_forget(_forget_args(workspace='repo'))

    assert rc == exit_codes.FAILED
    assert calls == [('Confirm permanent erasure', phrase)]


def test_forget_prompt_interrupts_before_scheduling(monkeypatch):
    from daecore.cli import forget_commands
    from daecore.memory.forget import ForgetPlan, required_confirmation_phrase

    phrase = required_confirmation_phrase(1)
    plan = ForgetPlan(
        scope={'kind': 'workspace', 'workspace_id': 'repo'},
        record_ids=(mem_ref('1'),),
        incarnation_ids=('1' * 64,),
        confirmation_phrase=phrase,
    )
    scheduled: list[object] = []
    monkeypatch.setattr(forget_commands, '_load_config', lambda _args: SimpleNamespace())
    monkeypatch.setattr(forget_commands, 'plan_forget', lambda *_a, **_k: plan)
    monkeypatch.setattr(
        forget_commands,
        'schedule_forget',
        lambda *_args, **_kwargs: scheduled.append(object()),
    )
    monkeypatch.setattr(
        forget_commands.term,
        'typed_confirm',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(KeyboardInterrupt),
    )

    with pytest.raises(KeyboardInterrupt):
        forget_commands.cmd_forget(_forget_args(workspace='repo'))

    assert scheduled == []


def test_encrypted_export_confirmation_uses_term_prompt(monkeypatch, tmp_path):
    from daecore.cli import portable_commands

    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(portable_commands, "_stdout_is_tty", lambda: True)
    monkeypatch.setattr(portable_commands, "_stdin_is_tty", lambda: True)
    monkeypatch.setattr(
        portable_commands, "_daecore_home_dir", lambda _config: tmp_path,
    )
    monkeypatch.setattr(
        portable_commands,
        "resolve_master",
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
        portable_commands, "_daecore_home_dir", lambda _config: tmp_path,
    )
    monkeypatch.setattr(
        portable_commands,
        "resolve_master",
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


def _relocate_args(tmp_path, **overrides):
    fields = {
        "to": str(tmp_path / "target"),
        "dry_run": True,
        "json": True,
        "yes": False,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _patch_relocate_seams(monkeypatch, tmp_path, payload):
    """Pin the two routed seams the JSON path calls, and the resolved home."""
    from daecore.cli import relocate_commands

    plan = SimpleNamespace(
        allowed=True,
        source=tmp_path / "source",
        target=tmp_path / "target",
        reason="",
    )
    result = SimpleNamespace(
        moved=False,
        dry_run=True,
        recovery_required=False,
        successful=True,
        to_dict=lambda: payload,
    )
    monkeypatch.setattr(
        relocate_commands.move, "daecore_home", lambda: tmp_path / "source"
    )
    monkeypatch.setattr(relocate_commands, "plan_relocate_home", lambda *_a, **_k: plan)
    monkeypatch.setattr(relocate_commands, "relocate_home", lambda *_a, **_k: result)
    return result


def test_relocate_json_payload_uses_data_emitter(monkeypatch, tmp_path):
    from daecore.cli import data, relocate_commands

    payload = {"schema_version": 1, "ok": True, "moved": False, "dry_run": True}
    _patch_relocate_seams(monkeypatch, tmp_path, payload)
    emitted: list[dict[str, object]] = []
    monkeypatch.setattr(data, "emit_json", lambda value, **_kwargs: emitted.append(value))

    rc = relocate_commands.cmd_relocate_home(_relocate_args(tmp_path))

    assert rc == exit_codes.OK
    assert emitted == [payload]


def test_relocate_json_payload_is_pipe_clean(monkeypatch, tmp_path, capsys):
    from daecore.cli import relocate_commands

    payload = {"schema_version": 1, "ok": True, "moved": False, "dry_run": True}
    _patch_relocate_seams(monkeypatch, tmp_path, payload)

    rc = relocate_commands.cmd_relocate_home(_relocate_args(tmp_path))

    captured = capsys.readouterr()
    assert rc == exit_codes.OK
    assert json.loads(captured.out) == payload
    assert "[" not in captured.out
    assert "lifecycle:" not in captured.out
    assert captured.err == ""


def test_relocate_json_refuses_a_live_move_without_an_approval(
    monkeypatch, tmp_path, capsys
):
    """--json cannot carry an approval, so a live move must refuse, not proceed."""
    from daecore.cli import relocate_commands

    moved: list[bool] = []
    monkeypatch.setattr(
        relocate_commands.move, "daecore_home", lambda: tmp_path / "source"
    )
    monkeypatch.setattr(
        relocate_commands,
        "_relocate_home_fenced",
        lambda *_a, **_k: moved.append(True),
    )

    rc = relocate_commands.cmd_relocate_home(
        _relocate_args(tmp_path, dry_run=False, yes=False)
    )

    payload = json.loads(capsys.readouterr().out)
    assert rc == exit_codes.USAGE
    assert payload["ok"] is False
    assert payload["moved"] is False
    assert "--yes" in payload["detail"]
    assert moved == []
