"""Install-global configuration for the shared daemon idle timeout."""
import os
from pathlib import Path

from daecore.cli.daemon_commands.serve import _resolve_idle_timeout


def _write_config(root: Path, idle_timeout: int) -> Path:
    docs = root / 'docs'
    docs.mkdir(parents=True)
    config_path = root / 'daecore.toml'
    config_path.write_text(
        'schema_version = 1\n'
        '[[sources]]\nname = "x"\npath = "docs"\n'
        f'[daemon]\nidle_timeout_sec = {idle_timeout}\n',
        encoding='utf-8',
    )
    return config_path


def test_global_config_beats_command_default(monkeypatch, tmp_path):
    daecore_home = tmp_path / 'daecore-home'
    _write_config(daecore_home, 14400)
    monkeypatch.delenv('DAECORE_IDLE_TIMEOUT_SEC', raising=False)
    monkeypatch.delenv('DAECORE_CONFIG', raising=False)
    monkeypatch.setenv('DAECORE_HOME', str(daecore_home))

    assert _resolve_idle_timeout(28800) == 14400


def test_zero_in_global_config_disables_idle_shutdown(monkeypatch, tmp_path):
    daecore_home = tmp_path / 'daecore-home'
    _write_config(daecore_home, 0)
    monkeypatch.delenv('DAECORE_IDLE_TIMEOUT_SEC', raising=False)
    monkeypatch.delenv('DAECORE_CONFIG', raising=False)
    monkeypatch.setenv('DAECORE_HOME', str(daecore_home))

    assert _resolve_idle_timeout(28800) == 0


def test_workspace_config_env_does_not_govern_shared_daemon(
    monkeypatch, tmp_path,
):
    workspace = tmp_path / 'workspace'
    workspace_config = _write_config(workspace, 600)
    empty_home = tmp_path / 'empty-daecore-home'
    empty_home.mkdir()
    monkeypatch.delenv('DAECORE_IDLE_TIMEOUT_SEC', raising=False)
    monkeypatch.setenv('DAECORE_CONFIG', str(workspace_config))
    monkeypatch.setenv('DAECORE_HOME', str(empty_home))

    assert _resolve_idle_timeout(28800) == 28800
    assert Path(os.environ['DAECORE_CONFIG']) == workspace_config


def test_launch_directory_config_does_not_govern_shared_daemon(
    monkeypatch, tmp_path,
):
    workspace = tmp_path / 'workspace'
    _write_config(workspace, 600)
    empty_home = tmp_path / 'empty-daecore-home'
    empty_home.mkdir()
    monkeypatch.chdir(workspace)
    monkeypatch.delenv('DAECORE_IDLE_TIMEOUT_SEC', raising=False)
    monkeypatch.delenv('DAECORE_CONFIG', raising=False)
    monkeypatch.setenv('DAECORE_HOME', str(empty_home))

    assert _resolve_idle_timeout(28800) == 28800
