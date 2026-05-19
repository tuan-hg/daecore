"""Tests for template rendering — specifically the Claude Code mcp.json.patch (Item 6).

Verifies that the rendered `command` field is the absolute launcher script path
(matching Codex parity) rather than the bare console-script name `daecore-mcp`,
which fails under GUI-launched Claude on Windows where PATH is not inherited.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.setup.render import build_render_params, render  # noqa: E402


def _load_claude_mcp_template() -> str:
    template_path = (
        ROOT / "src" / "daecore" / "setup" / "templates" / "claude-code" / "mcp.json.patch"
    )
    return template_path.read_text(encoding="utf-8")


def test_claude_mcp_command_is_launcher_script_not_console_script():
    """Rendered Claude Code mcp.json command must be the launcher script path, not 'daecore-mcp'."""
    config_path = ROOT / "daecore.toml"
    params = build_render_params(
        daecore_version="0.0.0-test",
        config_path=str(config_path),
    )
    template = _load_claude_mcp_template()
    rendered = render(template, params)

    # Path values use forward slashes (render.py normalises them for JSON safety).
    data = json.loads(rendered)
    patches = data["patches"]
    assert len(patches) >= 1, "expected at least one patch entry"

    value = patches[0]["value"]
    command = value["command"]
    args = value.get("args", [])
    env = value.get("env", {})

    # command must be an absolute Python executable path, NOT the bare console-script name
    assert command != "daecore-mcp", (
        "command must not be the bare console-script 'daecore-mcp'; "
        "GUI-launched Claude on Windows does not inherit PATH"
    )
    # Normalise to OS-native separators for is_absolute() check
    assert Path(command.replace("/", "\\") if sys.platform == "win32" else command).is_absolute(), (
        f"command must be an absolute path (got {command!r})"
    )

    # args[0] must be the launcher script path
    assert len(args) >= 1, "args must contain the launcher script path"
    launcher = args[0]
    assert "daecore_mcp_launcher" in launcher, (
        f"args[0] must reference daecore_mcp_launcher.py (got {launcher!r})"
    )
    assert Path(launcher.replace("/", "\\") if sys.platform == "win32" else launcher).is_absolute(), (
        f"launcher path in args must be absolute (got {launcher!r})"
    )
    assert env["DAECORE_CONFIG"] == str(config_path).replace("\\", "/")
    assert env["DAECORE_DAEMON_PORT"] == "7424"
