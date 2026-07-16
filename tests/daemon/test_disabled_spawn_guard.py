"""Durable lifecycle-disabled state must fence every daemon start surface."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from shutil import which
from types import SimpleNamespace

import pytest

from daecore.cli import daemon_commands, exit_codes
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
        daemon_commands,
        "_cmd_serve_with_lifecycle_lease",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("disabled serve must not enter daemon startup")
        ),
    )

    code = daemon_commands.cmd_serve(SimpleNamespace())

    assert code == exit_codes.OK
    assert "disabled" in capsys.readouterr().err.lower()


@pytest.mark.skipif(which("node") is None, reason="node not on PATH")
@pytest.mark.parametrize("scope", ["user", "project"])
def test_session_hook_direct_spawn_refuses_disabled_scope(
    scope,
    tmp_path,
):
    home = tmp_path / "home"
    project = tmp_path / "project"
    home.mkdir()
    project.mkdir()
    marker = home / "disabled" if scope == "user" else project / ".daecore" / "disabled"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("{}", encoding="utf-8")
    env = os.environ.copy()
    env["DAECORE_HOME"] = str(home)
    env["CLAUDE_PROJECT_DIR"] = str(project)
    env["DAECORE_CLI"] = "must-not-be-resolved-while-disabled"
    script = (
        f"const hook = require({json.dumps(str(SESSION_AUTOSTART_HOOK))});"
        "process.stdout.write(JSON.stringify(hook.spawnDaemon()));"
    )

    result = subprocess.run(
        [which("node"), "-e", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["spawned"] is False
    assert payload["disabled"] is True
    assert "disabled" in payload["error"].lower()
