"""Launcher entry, source-checkout bootstrap, and the lifecycle gate.

Daemon liveness, identity, and spawn belong to the process-control owner and
are proved in ``tests/daemon/test_process_control_*``; the launcher tests
here drive the public entry points and observe the transport seams.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from daecore.relay_support import identity
from tests.scripts.mcp_launcher._support import LAUNCHER, ROOT, load_launcher

SOURCE_ENTRYPOINT = ROOT / "scripts" / "mcp_launcher.py"


def test_user_disabled_launcher_exits_before_proxy_or_spawn(monkeypatch, tmp_path, capsys):
    launcher = load_launcher(monkeypatch, tmp_path)
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "disabled").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        identity, "tcp_alive", lambda *_args, **_kwargs: pytest.fail("disabled launcher must not probe"),
    )

    with pytest.raises(SystemExit) as exc:
        launcher.main()

    assert exc.value.code == 0
    assert "disabled" in capsys.readouterr().err.lower()


def test_project_disabled_launcher_exits_without_stopping_shared_daemon(
    monkeypatch, tmp_path, capsys,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    project = tmp_path / "project"
    (project / ".daecore").mkdir(parents=True)
    (project / ".daecore" / "disabled").write_text("{}", encoding="utf-8")
    monkeypatch.chdir(project)
    monkeypatch.setattr(
        identity, "tcp_alive", lambda *_args, **_kwargs: pytest.fail("disabled project must not proxy"),
    )

    with pytest.raises(SystemExit) as exc:
        launcher.main()

    assert exc.value.code == 0
    assert "disabled" in capsys.readouterr().err.lower()


def test_source_checkout_launcher_exports_src_root_to_child_env(monkeypatch, tmp_path):
    # The bootstrap is the launcher's own source-checkout seam; no public
    # entry reaches it without also routing to a daemon.
    monkeypatch.setenv("PYTHONPATH", "existing-path")
    launcher = load_launcher(monkeypatch, tmp_path)
    old_cwd = Path.cwd()
    try:
        launcher._bootstrap_source_checkout(LAUNCHER)
    finally:
        os.chdir(old_cwd)

    parts = os.environ["PYTHONPATH"].split(os.pathsep)
    assert parts[0] == str(ROOT / "src")
    assert "existing-path" in parts


def test_source_checkout_launcher_imports_without_installed_daecore(tmp_path):
    """Repo-root launcher must bootstrap before importing daecore internals."""
    code = (
        "import importlib.util, pathlib; "
        f"p = pathlib.Path({str(LAUNCHER)!r}); "
        "spec = importlib.util.spec_from_file_location('probe_launcher', p); "
        "m = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(m); "
        "print('loaded')"
    )
    env = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "DAECORE_HOME": str(tmp_path / "home"),
    }
    result = subprocess.run(
        [sys.executable, "-S", "-c", code],
        cwd=str(ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "loaded"


def test_module_execution_uses_installed_main_when_no_source_root(monkeypatch, tmp_path):
    launcher = load_launcher(monkeypatch, tmp_path)
    calls = []
    monkeypatch.setattr(launcher, "main", lambda: calls.append("main"))

    launcher.run_source_entrypoint(
        tmp_path / "site-packages" / "daecore" / "scripts" / "mcp_launcher.py"
    )

    assert calls == ["main"]


def test_repo_root_entrypoint_preserves_source_checkout_config_discovery(monkeypatch):
    """The thin root entry point must retain the packaged source dispatcher."""
    from daecore.scripts import mcp_launcher as packaged_launcher

    spec = importlib.util.spec_from_file_location(
        "mcp_source_entrypoint_under_test",
        SOURCE_ENTRYPOINT,
    )
    entrypoint = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(entrypoint)

    calls = []
    monkeypatch.setattr(
        packaged_launcher,
        "run_source_entrypoint",
        lambda path: calls.append(path),
    )

    entrypoint._main()

    assert calls == [SOURCE_ENTRYPOINT]
