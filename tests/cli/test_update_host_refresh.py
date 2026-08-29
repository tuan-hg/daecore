"""Managed update host-refresh scope regression coverage."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from daecore.cli import update_commands as up

pytestmark = pytest.mark.usefixtures('runtime_replacement_authority')


def test_installed_runtime_environment_cannot_be_shadowed_by_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('PYTHONPATH', 'C:/source/src')
    monkeypatch.setenv('PYTHONHOME', 'C:/source/.venv')
    monkeypatch.setenv('DAECORE_HOME', 'C:/operator/.daecore')

    env = up._isolated_runtime_env()

    assert 'PYTHONPATH' not in env
    assert 'PYTHONHOME' not in env
    assert env['DAECORE_HOME'] == 'C:/operator/.daecore'  # rest survives


def test_template_probe_uses_the_same_empty_project_context_as_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_cwd: Path | None = None
    monkeypatch.setenv('PYTHONPATH', 'C:/source/src')

    def capture_run(command, **kwargs):
        nonlocal observed_cwd
        observed_cwd = Path(kwargs['cwd'])
        assert command == ['C:/runtime/daecore.exe', 'setup', '--check']
        assert observed_cwd.is_dir()
        assert list(observed_cwd.iterdir()) == []
        assert observed_cwd.resolve() != Path.cwd().resolve()
        assert 'PYTHONPATH' not in kwargs['env']
        return SimpleNamespace(returncode=0)

    with mock.patch.object(up.subprocess, 'run', side_effect=capture_run):
        current = up._templates_current('C:/runtime/daecore.exe')

    assert current is True
    assert observed_cwd is not None
    assert not observed_cwd.exists()


def test_refresh_host_configs_uses_an_empty_project_context() -> None:
    observed_cwd: Path | None = None

    def capture_run(command, **kwargs):
        nonlocal observed_cwd
        observed_cwd = Path(kwargs['cwd'])
        assert observed_cwd.is_dir()
        assert list(observed_cwd.iterdir()) == []
        assert observed_cwd.resolve() != Path.cwd().resolve()
        return 7

    with mock.patch.object(up, '_run', side_effect=capture_run) as run:
        result = up._refresh_host_configs('C:/runtime/daecore.exe')

    assert result == 7
    assert observed_cwd is not None
    assert not observed_cwd.exists()
    run.assert_called_once_with(
        [
            'C:/runtime/daecore.exe',
            'setup',
            '--refresh-templates',
            '--yes',
            '--force',
        ],
            check=False,
            quiet=True,
            env={'DAECORE_UPDATE_CONVERGENCE': '1'},
            isolated_python=True,
        cwd=mock.ANY,
    )
