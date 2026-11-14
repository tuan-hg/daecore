"""The update worker exposes progress before it exits; receipts own outcomes."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from daecore.subprocesses import no_window_kwargs


@pytest.mark.skipif(os.name != 'nt', reason='Windows NUL is a tty without proving a console')
def test_consoleless_nul_dispatch_cannot_allocate_a_console(tmp_path, monkeypatch):
    import contextlib
    import ctypes
    from types import SimpleNamespace
    from unittest.mock import Mock

    from daecore import term
    from daecore.daemon import runtime_switch
    from daecore.daemon.update import dispatch as update_dispatch
    from daecore.daemon.update import journal as update_journal
    from daecore.daemon.update import ownership as update_ownership
    from daecore.operations import runtime

    request = {'id': 'test', 'candidate': str(tmp_path), 'home': str(tmp_path)}
    monkeypatch.setattr(update_journal, 'read_request', lambda _: (request, tmp_path))
    monkeypatch.setattr(update_ownership, 'update_lock_path', lambda: tmp_path / 'update.lock')
    monkeypatch.setattr(runtime_switch, 'candidate_exe', lambda *args: sys.executable)
    monkeypatch.setattr(runtime, 'yield_operation_admission', contextlib.nullcontext)
    monkeypatch.setattr(term, 'suspend_live_output', lambda **kwargs: contextlib.nullcontext())
    monkeypatch.setattr(ctypes.windll.kernel32, 'GetConsoleWindow', Mock(return_value=0))
    run = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(subprocess, 'run', run)
    with open(os.devnull, 'w') as output, monkeypatch.context() as child:
        assert output.isatty()
        child.setattr(sys, 'stdout', output)
        child.setattr(sys, 'stderr', output)
        child.setattr(sys, 'stdin', None)
        outcome = update_dispatch.dispatch(update_lock=SimpleNamespace(is_held=True, path=tmp_path / 'update.lock'))
        assert outcome.status == 'restoration-failed'
        assert run.call_args.kwargs['creationflags'] == subprocess.CREATE_NO_WINDOW
        assert run.call_args.kwargs['stdin'] == subprocess.DEVNULL
        assert run.call_args.kwargs['stdout'] is output
        assert run.call_args.kwargs['stderr'] is output


def test_worker_output_arrives_before_completion(tmp_path):
    # A real grandchild waits for the test to acknowledge its output. Capturing
    # that output in dispatch would deadlock until the child's bounded timeout.
    child = r'''
import json, sys, time
from pathlib import Path
directory = Path(sys.argv[1])
print('worker-progress-before-exit', flush=True)
print('worker-diagnostic-before-exit', file=sys.stderr, flush=True)
deadline = time.monotonic() + 15
while not (directory / 'ack').exists():
    if time.monotonic() > deadline:
        raise RuntimeError('parent hid progress until completion')
    time.sleep(.01)
(directory / 'result.json').write_text(json.dumps({
    'id': 'test', 'request_sha256': sys.argv[2], 'status': 'committed',
    'detail': 'verified', 'daemon_restarted': False,
}))
'''
    parent = r'''
import contextlib, json, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from daecore.daemon.update import journal as update_journal
from daecore.daemon.update import protocol as update_protocol
from daecore.daemon.update import transaction as tx
from daecore.daemon.update import dispatch as update_dispatch
directory = Path(sys.argv[1])
request = {'id': 'test', 'candidate': str(directory), 'home': str(directory)}
run = subprocess.run
def worker(command, **kwargs):
    assert '-u' in command
    return run([sys.executable, '-u', '-c', sys.argv[2], str(directory), update_protocol.digest(request)], **kwargs)
with patch.object(update_journal, 'read_request', return_value=(request, directory)), \
     patch('daecore.daemon.update.ownership.update_lock_path', return_value=directory/'update.lock'), \
     patch('daecore.daemon.runtime_switch.candidate_exe', return_value=sys.executable), \
     patch('daecore.operations.runtime.yield_operation_admission', contextlib.nullcontext), \
     patch.object(subprocess, 'run', worker):
    result = update_dispatch.dispatch(update_lock=SimpleNamespace(is_held=True, path=directory/'update.lock'))
    assert result.status == 'committed', result
print('parent-receipt-verified', flush=True)
'''
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join((
        str(Path(__file__).resolve().parents[2] / 'src'), env.get('PYTHONPATH', ''),
    ))
    with subprocess.Popen(
        [sys.executable, '-u', '-c', parent, str(tmp_path), child],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding='utf-8',
        **no_window_kwargs(),
    ) as process:
        try:
            assert process.stdout is not None
            first = process.stdout.readline()
            if first.strip() != 'worker-progress-before-exit':
                tail, _ = process.communicate(timeout=20)
                raise AssertionError(first + tail)
            second = process.stdout.readline()
            assert second.strip() == 'worker-diagnostic-before-exit', second
            assert not (tmp_path / 'result.json').exists()
            (tmp_path / 'ack').touch()
            tail, _ = process.communicate(timeout=20)
            assert process.returncode == 0, tail
            assert 'parent-receipt-verified' in tail
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()


def test_update_stage_is_visible_without_terminal_controls(capsys):
    from daecore.daemon.update.progress import progress_stage

    progress_stage('Backing up memories and settings')
    out = capsys.readouterr().out
    assert 'Backing up memories and settings' in out
    assert '\x1b' not in out and '\r' not in out


def test_child_stages_stay_visible_when_the_animation_cannot_start(monkeypatch):
    from daecore import term
    from daecore.daemon.update.progress import progress_stage
    from tests.term.streams import ColorTTY

    lifecycle_module = sys.modules['daecore.term.lifecycle']
    output = ColorTTY()
    monkeypatch.setattr(sys, 'stdout', output)
    monkeypatch.setenv('NO_COLOR', '')

    def broken(*args, **kwargs):
        raise RuntimeError('terminal animation unavailable')

    monkeypatch.setattr(lifecycle_module, '_start_state_line', broken)
    with term.ChildFlow(stream=output):
        progress_stage('Preparing acceleration support')
        assert 'Preparing acceleration support' in output.getvalue()
        progress_stage('Backing up memories and settings')
        assert 'Backing up memories and settings' in output.getvalue()


@pytest.mark.parametrize('has_console', [False, True])
def test_successful_exit_without_receipt_cannot_become_success(tmp_path, monkeypatch, has_console):
    import contextlib
    import ctypes
    from tempfile import TemporaryFile
    from types import SimpleNamespace
    from unittest.mock import Mock

    from daecore import term
    from daecore.daemon import runtime_switch
    from daecore.daemon.update import dispatch as update_dispatch
    from daecore.daemon.update import journal as update_journal
    from daecore.daemon.update import ownership as update_ownership
    from daecore.operations import runtime

    request = {'id': 'test', 'candidate': str(tmp_path), 'home': str(tmp_path)}
    monkeypatch.setattr(update_journal, 'read_request', lambda _: (request, tmp_path))
    monkeypatch.setattr(update_ownership, 'update_lock_path', lambda: tmp_path/'update.lock')
    monkeypatch.setattr(runtime_switch, 'candidate_exe', lambda *args: sys.executable)
    monkeypatch.setattr(runtime, 'yield_operation_admission', contextlib.nullcontext)
    monkeypatch.setattr(term, 'suspend_live_output', lambda **kwargs: contextlib.nullcontext())
    if os.name == 'nt':
        monkeypatch.setattr(ctypes.windll.kernel32, 'GetConsoleWindow', Mock(return_value=int(has_console)))
    calls = []

    def execute(*args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, 'run', execute)
    with TemporaryFile() as output, monkeypatch.context() as child:
        child.setattr(sys, 'stdout', output)
        child.setattr(sys, 'stderr', output)
        outcome = update_dispatch.dispatch(update_lock=SimpleNamespace(is_held=True, path=tmp_path/'update.lock'))
        assert outcome.status == 'restoration-failed'
        if os.name == 'nt' and not has_console:
            assert calls[0]['creationflags'] == subprocess.CREATE_NO_WINDOW
            assert calls[0]['stdout'] is output and calls[0]['stderr'] is output
        else:
            if os.name == 'nt':
                # The shared subprocess owner defaults to a hidden console;
                # a visible caller must override that policy explicitly.
                assert calls[0]['creationflags'] == 0
            else:
                assert 'creationflags' not in calls[0]
            assert calls[0]['stdout'] is output and calls[0]['stderr'] is output


def test_a_failure_during_recovery_is_told_once_on_the_stage_it_stopped(monkeypatch):
    """`python -m` runs the transaction file as a second module beside the copy recovery imports,
    and a failure raised in that copy reaches the worker's handler. Progress state kept in the file
    would exist twice: the failure would name the wrong stage and be told again with a crash log."""
    import importlib.util

    from daecore import term
    from daecore.daemon.update import transaction as recovery

    spec = importlib.util.spec_from_file_location('update_worker', recovery.__file__)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    told, crashes = [], []
    monkeypatch.setattr(term, 'step', lambda level, label, **_detail: told.append((level, label)))
    monkeypatch.setattr('daecore.observability.crash_log.write_crash_log', lambda exc, _argv: crashes.append(exc))

    def raised(error):
        try:
            raise error
        except Exception as exc:  # noqa: BLE001 - the handler needs what a real raise leaves behind
            return exc

    worker.update_progress.progress_stage('Recovering the interrupted update')
    recovery.update_progress.progress_stage('Restoring the previous version and data')
    worker.update_progress.show_failure(raised(recovery.update_progress.ShownFailure('shown where it happened')))
    assert 'fail' not in [level for level, _label in told] and crashes == []

    failure = raised(RuntimeError('restore failed'))
    worker.update_progress.show_failure(failure)
    assert told[-1] == ('fail', 'Restoring the previous version and data') and crashes == [failure]
