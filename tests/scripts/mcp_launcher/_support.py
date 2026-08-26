"""Shared loader for tests of the source-checkout MCP launcher."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from daecore.daemon.pidfile import PidfileRead

ROOT = Path(__file__).resolve().parents[3]
LAUNCHER = ROOT / "src" / "daecore" / "scripts" / "mcp_launcher.py"


def load_launcher(monkeypatch, tmp_path):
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


def load_launcher_isolated(tmp_home: Path, *, module_name: str):
    """Load one launcher copy without leaking cwd or home to sibling tests."""
    old_cwd = Path.cwd()
    old_home = os.environ.get("DAECORE_HOME")
    os.environ["DAECORE_HOME"] = str(tmp_home)
    spec = importlib.util.spec_from_file_location(module_name, LAUNCHER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    try:
        spec.loader.exec_module(module)
    finally:
        os.chdir(old_cwd)
        if old_home is None:
            os.environ.pop("DAECORE_HOME", None)
        else:
            os.environ["DAECORE_HOME"] = old_home
    return module


def pidfile_record(fields: dict, *, kind: str = "current") -> PidfileRead:
    """Build the classified pidfile shape consumed by launcher tests."""
    payload = dict(fields)
    pid = payload.get("pid")
    return PidfileRead(
        kind=kind,
        schema=2 if kind == "current" else None,
        state=str(payload.get("state") or "running"),
        pid=pid if isinstance(pid, int) and not isinstance(pid, bool) else None,
        fields=payload,
    )


def assert_action_hint(stderr: str) -> None:
    assert "action_hint:" in stderr
    assert "daecore doctor --fix" in stderr


__all__ = [
    "LAUNCHER",
    "ROOT",
    "assert_action_hint",
    "load_launcher",
    "load_launcher_isolated",
    "pidfile_record",
]
