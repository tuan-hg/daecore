"""Output-boundary evidence for daemon/setup/update/runtime/console leaves."""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.cli import exit_codes

_OWNED_MODULES = (
    "daemon_commands",  # package: every module inside is owned
    "restart_commands.py",
    "runtime_commands.py",
    "setup_commands.py",
    "update_commands.py",
    "reconcile_commands.py",
    "ui_commands.py",
)


def test_batch4_owned_modules_have_no_direct_output_calls():
    """Human chrome uses term; plain payloads use the data boundary."""
    cli_root = Path(__file__).resolve().parents[2] / "src" / "daecore" / "cli"
    offenders: list[str] = []
    for name in _OWNED_MODULES:
        path = cli_root / name
        targets = sorted(path.rglob("*.py")) if path.is_dir() else [path]
        for target in targets:
            label = target.relative_to(cli_root).as_posix()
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


def test_console_remote_refusal_uses_designed_failure_and_exact_safe_verb(capsys):
    from daecore.cli.ui_commands import cmd_ui

    args = SimpleNamespace(
        host="0.0.0.0",
        port=7423,
        allow_remote=False,
        demo=False,
        dev=False,
        no_open=True,
    )

    with pytest.raises(SystemExit) as exc:
        cmd_ui(args)

    captured = capsys.readouterr()
    assert exc.value.code == exit_codes.USAGE
    assert "remote console bind refused" in captured.err
    assert "fix: daecore console" in captured.err
    assert "ERROR:" not in captured.err
    assert captured.out == ""


def test_console_dev_missing_pnpm_names_bootstrap_that_does_not_require_pnpm(
    monkeypatch,
    capsys,
):
    import shutil

    from daecore.cli.ui_commands import _spawn_vite_dev_server

    monkeypatch.setattr(shutil, "which", lambda _name: None)

    assert _spawn_vite_dev_server() is None

    captured = capsys.readouterr()
    assert "fix: npm install --global pnpm" in captured.err
    assert "fix: pnpm install" not in captured.err
    assert captured.out == ""


def test_console_missing_bundle_names_managed_repair(monkeypatch, tmp_path, capsys):
    import uvicorn

    import daecore.ui as ui
    from daecore.cli import ui_commands

    monkeypatch.setattr(ui_commands, '__file__', str(tmp_path / 'cli' / 'ui_commands.py'))
    monkeypatch.setattr(ui, 'create_app', lambda: object())
    monkeypatch.setattr(uvicorn, 'run', lambda *_args, **_kwargs: None)
    args = SimpleNamespace(
        host='127.0.0.1',
        port=7423,
        allow_remote=False,
        demo=False,
        dev=False,
        no_open=True,
    )

    assert ui_commands.cmd_ui(args) == exit_codes.OK

    captured = capsys.readouterr()
    assert 'fix: daecore update --full' in captured.err
    assert 'pip install --upgrade' not in captured.err
    assert captured.out == ''


def test_update_quiet_failure_tail_remains_plain_pipe_safe_data(monkeypatch, capsys):
    from daecore.cli import update_commands

    monkeypatch.setattr(
        update_commands.subprocess,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            args=["tool"],
            returncode=1,
            stdout="tool stdout\n",
            stderr="tool stderr\n",
        ),
    )

    rc = update_commands._run(["tool"], check=False, quiet=True)

    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == ""
    assert captured.err == "tool stdout\ntool stderr\n"
    assert "\x1b[" not in captured.err
