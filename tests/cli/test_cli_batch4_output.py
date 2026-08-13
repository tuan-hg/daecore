"""Output-boundary evidence for daemon, setup, update, and runtime leaves."""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

_OWNED_MODULES = (
    "daemon_commands",  # package: every module inside is owned
    "restart_commands.py",
    "runtime_commands.py",
    "setup_commands.py",
    "update_commands.py",
    "drift_commands.py",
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
