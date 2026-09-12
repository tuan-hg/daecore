"""Shared loader for tests of the source-checkout MCP launcher."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LAUNCHER = ROOT / "src" / "daecore" / "scripts" / "mcp_launcher.py"


def load_launcher(monkeypatch, tmp_path):
    """Load a fresh launcher copy against an isolated Daecore home."""
    old_cwd = Path.cwd()
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    spec = importlib.util.spec_from_file_location("mcp_launcher_under_test", LAUNCHER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    try:
        spec.loader.exec_module(module)
    finally:
        os.chdir(old_cwd)
    return module


def assert_action_hint(stderr: str) -> None:
    assert "action_hint:" in stderr
    assert "daecore restart" in stderr


__all__ = [
    "LAUNCHER",
    "ROOT",
    "assert_action_hint",
    "load_launcher",
]
