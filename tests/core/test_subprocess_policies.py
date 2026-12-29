"""Background workers and console handoffs have explicit Windows policies."""
from __future__ import annotations

import json
import multiprocessing
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from daecore import subprocesses


@pytest.mark.skipif(os.name != 'nt', reason='Windows refuses to end a process that is already ending')
def test_a_child_killed_twice_has_ended_when_its_wait_returns():
    import _winapi

    child = subprocess.Popen([sys._base_executable, '-I', '-c', 'input()'], stdin=subprocess.PIPE,
                             **subprocesses.no_window_kwargs())
    with child:
        subprocesses.kill_child(child)
        subprocesses.kill_child(child)
        child.wait(timeout=10)
        assert _winapi.WaitForSingleObject(child._handle, 0) == _winapi.WAIT_OBJECT_0


def test_capture_retains_error_output_and_rejects_oversized_receipt():
    command = [sys.executable, '-c', 'import sys; print("out"); print("failure", file=sys.stderr); sys.exit(3)']
    result = subprocesses.run_captured(command)
    assert (result.returncode, result.stdout.strip(), result.stderr.strip()) == (3, 'out', 'failure')
    with pytest.raises(RuntimeError, match='capture limit'):
        subprocesses.run_captured([sys.executable, '-c', 'print("x" * 10000)'], max_output=100)


def test_capture_preserves_cancellation_and_cleanup_error_after_leader_exit(monkeypatch):
    import signal

    failure = RuntimeError('interrupted after the leader exited')
    waits = iter([failure, 0])

    def wait(**_kwargs):
        result = next(waits)
        if isinstance(result, BaseException):
            raise result
        return result

    def denied_group_kill(*_args):
        raise PermissionError('owned group termination denied')

    child = SimpleNamespace(pid=12345, poll=lambda: 0, wait=wait)
    monkeypatch.setattr(subprocesses.subprocess, 'Popen', lambda *_args, **_kwargs: child)
    monkeypatch.setattr(subprocesses, 'os', SimpleNamespace(name='posix', killpg=denied_group_kill))
    # Linux signals an exited process that is not yet reaped, so a refusal there is a failed cleanup.
    monkeypatch.setattr(subprocesses, 'sys', SimpleNamespace(platform='linux'))
    monkeypatch.setattr(signal, 'SIGKILL', 9, raising=False)
    with pytest.raises(RuntimeError) as caught:
        subprocesses.run_captured(['helper'])
    assert caught.value is failure
    assert any('owned group termination denied' in note for note in getattr(failure, '__notes__', []))


@pytest.mark.parametrize('leader, reported', [('exited', False), ('running', True)])
def test_a_refused_group_stop_on_macos_is_a_failure_only_while_the_leader_runs(monkeypatch, leader, reported):
    import signal

    failure = RuntimeError('interrupted')
    killed = []

    def refused_group_kill(*_args):
        raise PermissionError('group holds an exited process')

    child = SimpleNamespace(pid=12345, poll=lambda: 0 if leader == 'exited' else None,
                            kill=lambda: killed.append(child.pid), wait=lambda **_kwargs: 0)
    monkeypatch.setattr(subprocesses, 'os', SimpleNamespace(name='posix', killpg=refused_group_kill))
    monkeypatch.setattr(subprocesses, 'sys', SimpleNamespace(platform='darwin'))
    monkeypatch.setattr(signal, 'SIGKILL', 9, raising=False)
    subprocesses.stop_process_tree(child, failure)
    notes = getattr(failure, '__notes__', [])
    assert any('group holds an exited process' in note for note in notes) is reported
    # A leader that still runs is stopped directly whatever the group refused.
    assert killed == ([child.pid] if leader == 'running' else [])


def _alive(process) -> bool:
    """Whether an owned process still runs. A killed POSIX process stays a zombie until its parent collects it."""
    import psutil

    try:
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


@pytest.mark.skipif(os.name != 'posix', reason='Real POSIX process-group custody')
def test_capture_cancellation_cleans_group_after_leader_exit(tmp_path, monkeypatch):
    import time

    import psutil

    pidfile = tmp_path / 'descendant.json'
    script = ('import subprocess, sys, json\nfrom pathlib import Path\n'
              'child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])\n'
              'Path(sys.argv[1]).write_text(json.dumps(child.pid))\n')
    real_wait = subprocess.Popen.wait
    failure = RuntimeError('interrupted after exit')
    interrupted = False

    def wait_then_interrupt(child, timeout=None):
        nonlocal interrupted
        code = real_wait(child, timeout=timeout)
        if not interrupted:
            interrupted = True
            raise failure
        return code

    monkeypatch.setattr(subprocess.Popen, 'wait', wait_then_interrupt)
    descendant = None
    try:
        with pytest.raises(RuntimeError) as caught:
            subprocesses.run_captured([sys.executable, '-c', script, str(pidfile)], timeout=10)
        assert caught.value is failure
        try:
            descendant = psutil.Process(json.loads(pidfile.read_text()))
        except psutil.NoSuchProcess:
            return
        deadline = time.monotonic() + 5
        while _alive(descendant) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not _alive(descendant), 'the exited leader left a live owned descendant'
    finally:
        if descendant is None and pidfile.exists():
            try:
                descendant = psutil.Process(json.loads(pidfile.read_text()))
            except psutil.NoSuchProcess:
                pass
        if descendant is not None and _alive(descendant):
            descendant.kill()
            try:
                descendant.wait(timeout=5)
            except (psutil.NoSuchProcess, psutil.TimeoutExpired):
                pass


def _cleanup_fault(monkeypatch, cleanup_fault, pidfile):
    import time

    cleanup = None
    if cleanup_fault == 'pending':
        import threading

        run = subprocess.run

        def request_cleanup(command, **kwargs):
            nonlocal cleanup

            def finish():
                time.sleep(0.2)
                run(command, **kwargs)

            cleanup = threading.Thread(target=finish)
            cleanup.start()
            return subprocess.CompletedProcess(command, 0)

        monkeypatch.setattr(subprocesses.subprocess, 'run', request_cleanup)
    elif cleanup_fault != 'none':
        def fail_cleanup(command, **kwargs):
            assert command[0] == subprocesses.executable_path('taskkill')
            if cleanup_fault == 'late':
                Path(str(pidfile) + '.spawn').touch()
                ready = Path(str(pidfile) + '.ready')
                deadline = time.monotonic() + 5
                while not ready.exists() and time.monotonic() < deadline:
                    time.sleep(.01)
                assert ready.exists()
                assert len(json.loads(pidfile.read_text())) == 3
            if cleanup_fault == 'missing':
                raise OSError('taskkill is unavailable')
            if cleanup_fault == 'timeout':
                raise subprocess.TimeoutExpired(command, 10)
            raise subprocess.CalledProcessError(1, command)
        monkeypatch.setattr(subprocesses.subprocess, 'run', fail_cleanup)
    return cleanup


def _assert_tree_stopped(pidfile):
    import time

    import psutil

    owned = []
    for pid in json.loads(pidfile.read_text()):
        try:
            owned.append(psutil.Process(pid))
        except psutil.NoSuchProcess:
            pass
    if os.name == 'nt':
        # The helper waits for every descendant before it returns, so each handle reads the exit at once.
        running = psutil.wait_procs(owned, timeout=0)[1]
    else:
        # POSIX kills the whole group and collects only the leader: a descendant can still be dying,
        # or a zombie its new parent has not collected, a moment after the helper returns.
        deadline = time.monotonic() + 10
        while (running := [process for process in owned if _alive(process)]) and time.monotonic() < deadline:
            time.sleep(0.02)
    assert running == [], f'owned children still running: {[process.pid for process in running]}'


@pytest.mark.parametrize('cleanup_fault', ['none', 'pending', 'late', 'missing', 'timeout', 'refused'] if os.name == 'nt' else ['none'])
def test_capture_timeout_terminates_the_owned_process_tree(tmp_path, monkeypatch, cleanup_fault):
    import psutil

    pidfile = tmp_path / 'children.json'
    script = ('import subprocess, sys, os, json, time\n'
              'from pathlib import Path\n'
              'child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])\n'
              'Path(sys.argv[1]).write_text(json.dumps([os.getpid(), child.pid]))\n'
              'time.sleep(60)\n')
    if cleanup_fault == 'late':
        script = script.removesuffix('time.sleep(60)\n') + (
            'while not Path(sys.argv[1] + ".spawn").exists(): time.sleep(.01)\n'
            'late = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])\n'
            'staged = Path(sys.argv[1] + ".next")\n'
            'staged.write_text(json.dumps([os.getpid(), child.pid, late.pid]))\n'
            'staged.replace(sys.argv[1])\n'
            'Path(sys.argv[1] + ".ready").touch()\n'
            'time.sleep(60)\n')
    cleanup = _cleanup_fault(monkeypatch, cleanup_fault, pidfile)
    try:
        with pytest.raises(subprocess.TimeoutExpired) as failure:
            subprocesses.run_captured([sys.executable, '-c', script, str(pidfile)], timeout=2)
        assert failure.value.timeout == 2
        _assert_tree_stopped(pidfile)
    finally:
        if cleanup is not None:
            cleanup.join(timeout=15)
        if pidfile.exists():
            for pid in json.loads(pidfile.read_text()):
                try:
                    process = psutil.Process(pid)
                    process.kill()
                    process.wait(timeout=5)
                except psutil.NoSuchProcess:
                    pass


@pytest.mark.skipif(os.name != 'nt', reason='Windows tree termination fallback')
def test_unreadable_descendants_do_not_skip_the_tree_termination_attempt(monkeypatch):
    import psutil

    failure = RuntimeError('interrupted')
    stopped = []
    child = SimpleNamespace(pid=12345, poll=lambda: None, kill=lambda: None, wait=lambda **kw: None)

    def unreadable(*_args, **_kwargs):
        raise psutil.AccessDenied(child.pid)

    monkeypatch.setattr(psutil.Process, 'children', unreadable)
    monkeypatch.setattr(psutil.Process, '__init__', lambda self, pid: None)
    monkeypatch.setattr(subprocesses.subprocess, 'run', lambda command, **kw: stopped.append(command))
    subprocesses.stop_process_tree(child, failure)
    assert stopped == [[subprocesses.executable_path('taskkill'), '/PID', str(child.pid), '/T', '/F']]
    assert any('inventory incomplete' in note for note in failure.__notes__)


@pytest.mark.skipif(os.name != 'nt', reason='Windows worker launch contract')
def test_spawn_preserves_venv_custody_without_global_executable_changes(monkeypatch):
    import _winapi

    captured = []

    def start(*args):
        captured.append(args)
        raise OSError('mocked worker start')

    configured = Mock()
    monkeypatch.setattr(multiprocessing, 'set_executable', configured)
    monkeypatch.setattr(_winapi, 'CreateProcess', start)
    context = subprocesses.windowless_spawn_context()
    process = context.Process()
    try:
        with pytest.raises(OSError, match='mocked worker start'):
            process.start()
    finally:
        process.close()
    configured.assert_not_called()
    assert context.get_start_method() == 'spawn'
    assert captured[0][5] == subprocess.CREATE_NO_WINDOW
    assert captured[0][0] == sys._base_executable
    if sys.executable != sys._base_executable:
        assert captured[0][6]['__PYVENV_LAUNCHER__'] == sys.executable


def test_posix_policies_preserve_executable_and_redirected_streams(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocesses, 'os', SimpleNamespace(name='posix', fstat=os.fstat))
    configured = Mock()
    monkeypatch.setattr(multiprocessing, 'set_executable', configured)
    with (tmp_path / 'output.txt').open('w') as output:
        for name in ('stdin', 'stdout', 'stderr'):
            monkeypatch.setattr(sys, name, output)
        assert subprocesses.console_handoff_kwargs() == dict(stdin=output, stdout=output, stderr=output)
    configured.assert_not_called()


def test_worker_context_preserves_global_spawn_configuration():
    original = multiprocessing.get_context('spawn').Process
    context = subprocesses.windowless_spawn_context()
    assert context.get_start_method() == 'spawn'
    assert context.Process is not original
    assert multiprocessing.get_context('spawn').Process is original


@pytest.mark.skipif(os.name != 'nt', reason='Real Windows multiprocessing handoff')
def test_consoleless_parent_worker_uses_connection_without_stdio(tmp_path):
    script = tmp_path / 'worker_round_trip.py'
    script.write_text('''
import _winapi, ctypes, json, subprocess, sys
from pathlib import Path
from daecore.subprocesses import windowless_spawn_context
from daecore.workspace.probes import probe_workspaces
from daecore.workspace.registry import WorkspaceEntry

def report(pipe):
    sys.stdout = sys.stderr = None
    pipe.send({'console': ctypes.windll.kernel32.GetConsoleWindow(), 'executable': Path(sys.executable).name})
    pipe.close()

if __name__ == '__main__':
    assert ctypes.windll.kernel32.GetConsoleWindow() == 0
    # Safety preflight: never start a worker if the policy is absent/broken.
    create_process = _winapi.CreateProcess
    def preflight(*args):
        assert args[5] & subprocess.CREATE_NO_WINDOW
        raise OSError('preflight')
    _winapi.CreateProcess = preflight
    process = windowless_spawn_context().Process()
    try:
        try:
            process.start()
        except OSError as exc:
            assert str(exc) == 'preflight'
    finally:
        process.close()
        _winapi.CreateProcess = create_process
    context = windowless_spawn_context()
    parent, child = context.Pipe()
    process = context.Process(target=report, args=(child,))
    process.start()
    child.close()
    try:
        assert parent.poll(15)
        result = parent.recv()
        process.join(timeout=5)
        assert process.exitcode == 0
    finally:
        parent.close()
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        process.close()
    output = sys.stdout
    sys.stdout = sys.stderr = None
    root = Path(__file__).parent
    entries = (WorkspaceEntry('ws-success', 'success', str(root)),
               WorkspaceEntry('ws-failure', 'failure', str(root / 'unverified')))
    checks = probe_workspaces(entries)
    assert checks['ws-success'].state == 'present'
    assert checks['ws-failure'].state == 'inaccessible' and checks['ws-failure'].detail
    print(json.dumps(result), file=output, flush=True)
''', encoding='utf-8')
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2] / 'src'),
               PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path, env=env,
        capture_output=True, text=True, encoding='utf-8', timeout=30,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    assert result.returncode == 0, result.stderr
    response = json.loads(result.stdout)
    assert response == {'console': 0, 'executable': Path(sys.executable).name}
