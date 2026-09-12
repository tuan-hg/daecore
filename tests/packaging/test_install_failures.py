"""Installer policy and diagnostics stay correct beyond one accelerator wheel."""
import subprocess
import sys

import pytest

from daecore import package_install
from daecore.cli import update_commands


def test_full_runtime_install_preserves_pip_policy_and_has_no_accelerator_deadline(monkeypatch):
    commands = []
    monkeypatch.setattr(package_install, 'uv_executable', lambda _: '/available/uv')
    monkeypatch.setenv('PIP_INDEX_URL', 'https://packages.example.invalid/simple')

    def run(command, **kwargs):
        commands.append(command)
        assert kwargs.get('timeout') is None
        assert kwargs.get('capture_output') is not True
        assert kwargs['stdout'].fileno() >= 0
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(package_install.subprocess, 'run', run)
    package_install.install_packages('/target/python', ('daecore==0.2.0',))
    assert commands == [['/target/python', '-m', 'pip', 'install', 'daecore==0.2.0']]


def test_failed_steps_keep_distinct_complete_logs(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    for message in ('original compiler failure', 'later setup failure'):
        command = [sys.executable, '-c', f"print({message!r}); raise SystemExit(1)"]
        assert update_commands._run(command, check=False, quiet=True) == 1
        assert message in capsys.readouterr().err
    logs = list((tmp_path / 'update-errors').glob('*.log'))
    assert len(logs) == 2
    assert {log.read_text(encoding='utf-8').strip() for log in logs} == {
        'original compiler failure', 'later setup failure',
    }


def test_diagnostic_home_failure_preserves_the_actual_command_error(monkeypatch, capsys):
    from daecore import paths

    def unavailable():
        raise RuntimeError('home resolution failed')

    monkeypatch.setattr(paths, 'home', unavailable)
    with pytest.raises(RuntimeError, match='command failed .*exit 3'):
        update_commands._run([sys.executable, '-c', "print('compiler failed'); raise SystemExit(3)"], quiet=True)
    assert 'compiler failed' in capsys.readouterr().err


def test_quiet_failure_without_output_creates_no_empty_log(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    assert update_commands._run([sys.executable, '-c', 'raise SystemExit(1)'], check=False, quiet=True) == 1
    assert capsys.readouterr().err == ''
    assert not list(tmp_path.rglob('*.log'))


def test_installer_timeout_preserves_its_output_without_retry(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    original = subprocess.run
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return original([sys.executable, '-u', '-c', "import time; print('download stalled'); time.sleep(3)"], **kwargs)

    monkeypatch.setattr(package_install.subprocess, 'run', run)
    with pytest.raises(RuntimeError, match='timed out') as error:
        package_install.install_packages(sys.executable, ('test-package',), timeout=.5)
    assert isinstance(error.value.__cause__, subprocess.TimeoutExpired)
    assert 'download stalled' in str(error.value) and len(calls) == 1
    [log] = (tmp_path / 'update-errors').glob('*.log')
    assert log.read_text(encoding='utf-8').strip() == 'download stalled'


def test_failure_log_retention_and_partial_write_cleanup(tmp_path, monkeypatch):
    import io

    from daecore import subprocesses

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    for number in range(subprocesses.FAILURE_LOGS_KEPT + 2):
        subprocesses.failure_output(io.BytesIO(f'failure {number}'.encode()))
    directory = tmp_path / 'update-errors'
    before = set(directory.iterdir())
    assert len(before) == subprocesses.FAILURE_LOGS_KEPT
    assert {path.read_text() for path in before} == {f'failure {i}' for i in range(2, 7)}
    monkeypatch.setattr('shutil.copyfileobj', lambda *_: (_ for _ in ()).throw(OSError('disk full')))
    detail = subprocesses.failure_output(io.BytesIO(b'original error'))
    assert detail.startswith('original error\nFull output could not be saved: disk full')
    assert set(directory.iterdir()) == before
