"""Durable lifecycle-disabled state must fence every daemon start surface."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import daecore.cli.commands.serve as serve_command
import daecore.daemon.serve as daemon_serve
from daecore import exit_codes
from daecore.daemon import spawn_guard

ROOT = Path(__file__).resolve().parents[2]
SESSION_AUTOSTART_HOOK = (
    ROOT
    / "src"
    / "daecore"
    / "setup"
    / "templates"
    / "claude-code"
    / "hooks"
    / "session"
    / "session-start-daecore-daemon.js"
)


def test_user_disabled_state_is_a_non_retryable_spawn_refusal(
    tmp_path, monkeypatch,
):
    home = tmp_path / "home"
    home.mkdir()
    (home / "disabled").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setattr(spawn_guard, "uninstall_spawn_refusal", lambda **_kw: None)
    monkeypatch.setattr(
        spawn_guard,
        "read_lifecycle_decision",
        lambda: SimpleNamespace(active=False),
    )

    refusal = spawn_guard.daemon_spawn_refusal()

    assert refusal is not None
    assert refusal.operation == "disable"
    assert refusal.retryable is False
    assert "enable" in refusal.reason


def test_project_disabled_state_does_not_fence_user_wide_daemon_spawn(
    tmp_path, monkeypatch,
):
    home = tmp_path / "home"
    project = tmp_path / "project"
    home.mkdir()
    (project / ".daecore").mkdir(parents=True)
    (project / ".daecore" / "disabled").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.chdir(project)
    monkeypatch.setattr(spawn_guard, "uninstall_spawn_refusal", lambda **_kw: None)
    monkeypatch.setattr(
        spawn_guard,
        "read_lifecycle_decision",
        lambda: SimpleNamespace(active=False),
    )

    assert spawn_guard.daemon_spawn_refusal() is None


def test_direct_serve_exits_cleanly_before_startup_when_user_disabled(
    tmp_path, monkeypatch, capsys,
):
    home = tmp_path / "home"
    home.mkdir()
    (home / "disabled").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setattr(
        daemon_serve,
        '_serve_with_lifecycle_lease',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("disabled serve must not enter daemon startup")
        ),
    )

    code = serve_command.cmd_serve(SimpleNamespace())

    assert code == exit_codes.OK
    assert "disabled" in capsys.readouterr().err.lower()
