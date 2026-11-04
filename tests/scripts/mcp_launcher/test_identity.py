"""Launcher entry, source-checkout bootstrap, and the lifecycle gate.

Daemon identity and spawn have their own owners and are proved in
``tests/daemon/test_daemon_trust.py`` and ``test_daemon_spawning.py``; the
launcher tests here drive the public entry points and observe the transport
seams.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from daecore.relay_support import identity
from daecore.relay_support.protocol import TURNED_OFF_NOTICE
from tests._helpers.workspace_marker import write_workspace_marker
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
    assert TURNED_OFF_NOTICE in capsys.readouterr().err


def test_project_disabled_launcher_exits_without_stopping_shared_daemon(
    monkeypatch, tmp_path, capsys,
):
    launcher = load_launcher(monkeypatch, tmp_path)
    project = tmp_path / "project"
    write_workspace_marker(tmp_path / "home", project)
    monkeypatch.chdir(project)
    monkeypatch.setattr(
        identity, "tcp_alive", lambda *_args, **_kwargs: pytest.fail("disabled project must not proxy"),
    )

    with pytest.raises(SystemExit) as exc:
        launcher.main()

    assert exc.value.code == 0
    assert TURNED_OFF_NOTICE in capsys.readouterr().err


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


def test_module_execution_cannot_discover_an_ancestor_source_checkout(tmp_path):
    """An installed module must not authorize a nearby src/daecore tree."""
    ancestor = tmp_path / 'ancestor'
    (ancestor / 'src' / 'daecore').mkdir(parents=True)
    package = ancestor / 'site-packages' / 'daecore'
    scripts = package / 'scripts'
    scripts.mkdir(parents=True)
    (package / '__init__.py').write_text(f'__path__.append({str(ROOT / "src" / "daecore")!r})\n')
    (scripts / '__init__.py').touch()
    (scripts / 'mcp_launcher.py').write_bytes(LAUNCHER.read_bytes())
    home = tmp_path / 'home'
    home.mkdir()
    (home / 'disabled').write_text('{}')
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    code = (f'import os, runpy, sys; sys.path.insert(0, {str(package.parent)!r})\n'
            'try: runpy.run_module("daecore.scripts.mcp_launcher", run_name="__main__")\n'
            'finally: print(os.getcwd())\n')
    result = subprocess.run([sys.executable, '-I', '-X', 'utf8', '-c', code], cwd=workspace,
                            env={**os.environ, 'DAECORE_HOME': str(home)},
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert TURNED_OFF_NOTICE in result.stderr
    assert Path(result.stdout.strip()) == workspace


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
