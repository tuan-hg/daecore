"""Installer policy and diagnostics stay correct beyond one accelerator wheel."""
import subprocess
import sys
from pathlib import Path

import pytest

from daecore import package_install
from daecore.cli.commands.update import command as update_commands


def test_full_runtime_install_uses_uv_and_has_no_accelerator_deadline(monkeypatch):
    commands = []
    monkeypatch.setattr(package_install, 'uv_executable', lambda _: '/available/uv')

    def run(command, **kwargs):
        commands.append(command)
        assert kwargs.get('timeout') is None
        assert kwargs.get('capture_output') is not True
        assert kwargs['stdout'].fileno() >= 0
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(package_install.subprocess, 'run', run)
    package_install.install_packages('/target/python', ('daecore==0.2.0',))
    assert commands == [[
        '/available/uv', 'pip', 'install', '--resolution', 'highest', '--python', '/target/python', 'daecore==0.2.0',
    ]]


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
    monkeypatch.setattr(package_install, 'uv_executable', lambda _: '/available/uv')
    original = subprocess.run
    calls, held = [], []

    def run(command, **kwargs):
        calls.append(command)
        # A helper the stopped installer started can still hold its folder, as a stopped launcher's
        # exiting interpreter does on a hosted runner; Windows then refuses to delete the folder.
        held.append(open(Path(kwargs['cwd']) / 'held-by-a-helper', 'w'))  # noqa: SIM115 - closed below
        return original([sys.executable, '-u', '-c', "import time; print('download stalled'); time.sleep(3)"], **kwargs)

    monkeypatch.setattr(package_install.subprocess, 'run', run)
    try:
        with pytest.raises(RuntimeError, match='timed out') as error:
            package_install.install_packages(sys.executable, ('test-package',), timeout=.5)
    finally:
        for handle in held:
            handle.close()
    assert isinstance(error.value.__cause__, subprocess.TimeoutExpired)
    assert 'download stalled' in str(error.value) and len(calls) == 1
    [log] = (tmp_path / 'update-errors').glob('*.log')
    assert log.read_text(encoding='utf-8').strip() == 'download stalled'


def test_failure_log_retention_and_partial_write_cleanup(tmp_path, monkeypatch):
    import io

    from daecore import subprocesses

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(subprocesses.time, 'time_ns', lambda: 1_800_000_000_000_000_000)
    for number in range(subprocesses.FAILURE_LOGS_KEPT + 2):
        subprocesses.failure_output(io.BytesIO(f'failure {number}'.encode()))
    directory = tmp_path / 'update-errors'
    before = set(directory.glob('*.log'))
    assert len(before) == subprocesses.FAILURE_LOGS_KEPT
    assert {path.read_text() for path in before} == {f'failure {i}' for i in range(2, 7)}
    monkeypatch.setattr('shutil.copyfileobj', lambda *_: (_ for _ in ()).throw(OSError('disk full')))
    detail = subprocesses.failure_output(io.BytesIO(b'original error'))
    assert detail.startswith('original error\nFull output could not be saved: disk full')
    assert set(directory.glob('*.log')) == before


def test_concurrent_failure_logs_are_complete_and_keep_the_last_five(tmp_path, monkeypatch):
    import io
    from concurrent.futures import ThreadPoolExecutor

    from daecore import subprocesses

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(subprocesses.time, 'time_ns', lambda: 1_800_000_000_000_000_000)
    messages = [f'failure {number}\n' * 1000 for number in range(16)]
    with ThreadPoolExecutor(max_workers=8) as workers:
        details = list(workers.map(lambda message: subprocesses.failure_output(io.BytesIO(message.encode())), messages))
    assert all('Full output: ' in detail for detail in details)
    logs = sorted((tmp_path / 'update-errors').glob('*.log'))
    assert len(logs) == 5
    assert all(path.read_text() in messages for path in logs)
    assert len({path.read_text() for path in logs}) == 5
    # A backwards wall clock still places the newest publication last.
    monkeypatch.setattr(subprocesses.time, 'time_ns', lambda: 1)
    last = subprocesses.failure_output(io.BytesIO(b'newest failure'))
    newest = max((tmp_path / 'update-errors').glob('*.log'))
    assert str(newest) in last
    assert newest.read_text() == 'newest failure'


def test_failed_diagnostic_retention_retries_without_another_command(tmp_path, monkeypatch):
    import io
    from pathlib import Path

    from daecore.subprocesses import collect_failure_logs, failure_output

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    failure_output(io.BytesIO(b'oldest failure'))
    [oldest] = (tmp_path / 'update-errors').glob('*.log')
    unlink = Path.unlink

    def busy(path, *args, **kwargs):
        if path == oldest:
            raise PermissionError('diagnostic is still open')
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(Path, 'unlink', busy)
        for number in range(5):
            detail = failure_output(io.BytesIO(f'newer failure {number}'.encode()))
        assert 'Full output: ' in detail
        assert 'cleanup is pending' in detail
        assert oldest.read_bytes() == b'oldest failure'
        assert collect_failure_logs(tmp_path)[0].status == 'failed'
    assert collect_failure_logs(tmp_path)[0].status == 'removed'
    assert not oldest.exists()
    assert {p.read_text() for p in oldest.parent.glob('*.log')} == {
        f'newer failure {number}' for number in range(5)
    }
    assert collect_failure_logs(tmp_path) == ()


def test_diagnostic_cleanup_drains_an_overfull_directory_in_pages(tmp_path, monkeypatch):
    from daecore import subprocesses

    directory = tmp_path / 'update-errors'
    directory.mkdir()
    logs = []
    for number in range(14):
        path = directory / f'failure-{number:020d}.log'
        path.write_text(f'failure {number}')
        logs.append(path)
    protected = {path: path.read_bytes() for path in logs[-5:]}
    unknown = directory / 'notes.txt'
    unknown.write_text('keep')
    monkeypatch.setattr(subprocesses, '_MAX_FAILURE_LOGS', 8)
    first = subprocesses.collect_failure_logs(tmp_path)
    assert any(item.status == 'deferred' for item in first)
    assert any(item.status == 'removed' for item in first)
    for _ in range(6):
        subprocesses.collect_failure_logs(tmp_path)
    assert set(directory.glob('*.log')) == set(protected)
    assert all(path.read_bytes() == data for path, data in protected.items())
    assert unknown.read_text() == 'keep'


def test_failure_output_does_not_wait_for_operation_allocation(tmp_path, monkeypatch):
    import io

    from daecore._exclusive_lock import acquire_lease
    from daecore.operation_files import WorkArea
    from daecore.subprocesses import failure_output

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    with WorkArea(tmp_path).allocate('snapshot', reason='unrelated operation'):
        pass
    with acquire_lease(tmp_path / 'work' / '.allocation.lock', exclusive=True):
        detail = failure_output(io.BytesIO(b'compiler failed'))
    assert 'Full output: ' in detail
    [log] = (tmp_path / 'update-errors').glob('*.log')
    assert log.read_bytes() == b'compiler failed'


def test_interrupted_diagnostic_copy_is_owned_and_reclaimed(tmp_path, monkeypatch):
    import os

    from daecore.operation_files import WorkArea
    from daecore.subprocesses import failure_output

    code = '''import io, os, shutil
from daecore.subprocesses import failure_output
def crash(source, destination):
    destination.write(source.read(5))
    destination.flush()
    os._exit(79)
shutil.copyfileobj = crash
failure_output(io.BytesIO(b'unfinished diagnostic'))
'''
    child = subprocess.run([sys.executable, '-c', code], env={**os.environ, 'DAECORE_HOME': str(tmp_path)},
                           capture_output=True, text=True, timeout=15)
    assert child.returncode == 79, child.stderr
    assert not list((tmp_path / 'update-errors').glob('*.log'))
    assert len(list((tmp_path / 'work').glob('atomic-file-*.tmp'))) == 1
    results = WorkArea(tmp_path).collect()
    assert any(item.status == 'removed' and item.bytes_removed == 5 for item in results)
    assert not list((tmp_path / 'work').glob('atomic-file-*.tmp'))
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    import io
    assert 'Full output: ' in failure_output(io.BytesIO(b'retry diagnostic'))
