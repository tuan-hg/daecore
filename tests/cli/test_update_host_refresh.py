"""Managed update host-refresh scope regression coverage."""
from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from daecore.cli.commands.update import installed_runtime

pytestmark = pytest.mark.usefixtures('runtime_replacement_authority')


def test_installed_runtime_environment_cannot_be_shadowed_by_source(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setenv('PYTHONPATH', 'C:/source/src')
    monkeypatch.setenv('PYTHONHOME', 'C:/source/.venv')
    home = str(tmp_path / 'operator' / '.daecore')
    monkeypatch.setenv('DAECORE_HOME', home)

    env = installed_runtime.isolated_environment()

    assert 'PYTHONPATH' not in env
    assert 'PYTHONHOME' not in env
    assert env['DAECORE_HOME'] == home  # rest survives


def test_template_probe_runs_the_selected_runtime_without_temporary_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('PYTHONPATH', 'C:/source/src')
    monkeypatch.setattr('daecore.operation_files.work_area.WorkArea.allocate', lambda *_a, **_kw: pytest.fail('setup needs no temporary project'))

    def capture_run(command, **kwargs):
        assert command == ['C:/runtime/daecore.exe', 'setup', '--check']
        assert 'cwd' not in kwargs
        assert 'PYTHONPATH' not in kwargs['env']
        return SimpleNamespace(returncode=0)

    with mock.patch.object(subprocess, 'run', side_effect=capture_run):
        current = installed_runtime.connections_current('C:/runtime/daecore.exe')

    assert current is True


def test_behind_a_finished_uninstall_update_does_not_restart_daecore(monkeypatch) -> None:
    from daecore.daemon.update import completion
    from tests.setup.test_install_liveness import finished_uninstall

    finished_uninstall()
    monkeypatch.setattr('daecore.daemon.runtime_switch.restart_runtime_daemon',
                        lambda *_a: pytest.fail('Daecore must not start behind the block'))
    journal = SimpleNamespace(selected_profile=None, request={'restart_daemon': True}, forward=True,
                              state={'daemon_was_running': True}, selected_runtime=Path('runtime'), id='update-1')

    assert completion.complete_service(journal, {}, restart_service=True).restarted is False


@pytest.mark.parametrize('proof', [{}, {'DAECORE_UPDATE_CONVERGENCE': 'validated-original-owner'}])
def test_agent_files_are_rewritten_by_the_selected_runtime_under_the_updates_own_lock(proof, monkeypatch) -> None:
    monkeypatch.setenv('PYTHONPATH', 'C:/source/src')
    with (mock.patch.object(subprocess, 'run', return_value=SimpleNamespace(returncode=7)) as run,
          mock.patch('daecore.daemon.update.ownership.update_convergence_environment', return_value=proof)):
        result = installed_runtime.rewrite_connections('C:/runtime/daecore.exe')

    assert result == 7
    run.assert_called_once()
    assert run.call_args.args == (['C:/runtime/daecore.exe', 'setup', '--refresh-templates', '--yes'],)
    environment = run.call_args.kwargs['env']
    assert proof.items() <= environment.items()
    assert 'PYTHONPATH' not in environment
