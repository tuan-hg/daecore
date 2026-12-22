"""Real interpreter boundaries for runtime admission and retirement."""
import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from daecore import home_pointer, runtime_use
from daecore.daemon.runtime import enroll_runtime, record_runtime_outcome
from daecore.package_install import create_runtime, runtime_executable
from daecore.relay_support import runtime_selection
from daecore.subprocesses import no_window_kwargs


@pytest.fixture
def managed_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    return make_managed_runtime(tmp_path)


def make_managed_runtime(home):
    root = home / 'runtime' / 'daecore-test'
    create_runtime(root, initialize=enroll_runtime)
    return root


def wait_for(path, child=None):
    deadline = time.monotonic() + 15
    while not path.exists() and time.monotonic() < deadline:
        if child is not None and child.poll() is not None:
            raise AssertionError(f'child exited {child.returncode}: {child.communicate()}')
        time.sleep(.02)
    assert path.exists(), f'timed out waiting for {path}'


def test_child_pins_default_to_no_window_and_preserve_explicit_console_policy():
    with runtime_use.runtime_child([sys.executable]) as options:
        assert options.get('creationflags') == (subprocess.CREATE_NO_WINDOW if os.name == 'nt' else None)
    with runtime_use.runtime_child([sys.executable], creationflags=0) as options:
        assert options['creationflags'] == 0


def test_runtime_admission_and_retirement_exclude_each_other(managed_runtime):
    root = managed_runtime
    with runtime_use.RuntimeUsePin(root):
        with pytest.raises(OSError):
            runtime_use.RuntimeUsePin(root, exclusive=True)
    with runtime_use.RuntimeUsePin(root, exclusive=True):
        with pytest.raises(OSError):
            runtime_use.RuntimeUsePin(root)
        with pytest.raises(OSError):
            runtime_use.RuntimeUsePin(root, exclusive=True)
        root.rename(root.with_name('detached'))


def test_file_checker_holds_its_runtime_until_exit(managed_runtime, monkeypatch):
    from daecore import relay_payload
    from daecore.workspace.probes import RootProbePool
    from daecore.workspace.registry import WorkspaceEntry
    from tests.filesystem._native import checker_program

    program = checker_program()
    monkeypatch.setattr(relay_payload, 'file_checker', lambda _: program)
    monkeypatch.setattr(sys, 'prefix', str(managed_runtime))
    entry = WorkspaceEntry('ws-abcdefgh', 'runtime', str(managed_runtime))
    pool = RootProbePool(workers=1)
    try:
        deadline = time.monotonic() + 20
        while not (result := pool.poll([entry])):
            if time.monotonic() >= deadline:
                pytest.fail('checker did not start')
            time.sleep(.01)
        assert result[0][1].state == 'present'
        with pytest.raises(OSError):
            runtime_use.RuntimeUsePin(managed_runtime, exclusive=True)
    finally:
        pool.close()
    with runtime_use.RuntimeUsePin(managed_runtime, exclusive=True):
        pass


def test_runtime_startup_pins_until_exit_including_late_imports(managed_runtime, tmp_path):
    root = managed_runtime
    (root / 'late_import.py').write_text('answer = 42\n')
    ready, release, result = [tmp_path / name for name in ('ready', 'release', 'result')]
    code = '''
import pathlib,sys,time
root,ready,release,result=map(pathlib.Path,sys.argv[1:])
assert sys._daecore_runtime_pin.root == root
ready.write_text('ready')
while not release.exists(): time.sleep(.02)
sys.path.insert(0,str(root))
import late_import
result.write_text(str(late_import.answer))
'''
    child = subprocess.Popen([str(runtime_executable(root, 'python')), '-I', '-c', code,
                              str(root), str(ready), str(release), str(result)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **no_window_kwargs())
    try:
        wait_for(ready, child)
        with pytest.raises(OSError):
            runtime_use.RuntimeUsePin(root, exclusive=True)
        release.write_text('release')
        stdout, stderr = child.communicate(timeout=15)
        assert child.returncode == 0, stdout + stderr
        assert result.read_text() == '42'
        with runtime_use.RuntimeUsePin(root, exclusive=True):
            root.rename(root.with_name('detached'))
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=15)


def test_inherited_pin_survives_parent_exit_before_child_bootstrap(managed_runtime, tmp_path):
    import psutil

    root = managed_runtime
    ready, release = tmp_path / 'ready', tmp_path / 'release'
    code = '''
import pathlib,sys,time
ready,release=map(pathlib.Path,sys.argv[1:])
ready.write_text('ready')
while not release.exists(): time.sleep(.02)
'''
    parent = '''
import os,sys,subprocess
from daecore.runtime_use import runtime_popen
child=runtime_popen([sys.argv[1],'-I','-S','-c',sys.argv[4],sys.argv[2],sys.argv[3]],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
print(child.pid,flush=True)
os._exit(0)
'''
    result = subprocess.run([sys.executable, '-c', parent, str(runtime_executable(root, 'python')),
                             str(ready), str(release), code], capture_output=True, text=True,
                            timeout=15, **no_window_kwargs())
    assert result.returncode == 0, result.stderr
    child = psutil.Process(int(result.stdout.strip()))
    try:
        wait_for(ready)
        with pytest.raises(OSError):
            runtime_use.RuntimeUsePin(root, exclusive=True)
    finally:
        release.write_text('release')
        child.wait(timeout=15)
    with runtime_use.RuntimeUsePin(root, exclusive=True):
        root.rename(root.with_name('detached'))


def test_unknown_and_malformed_runtime_ownership_never_authorizes_retirement(managed_runtime, tmp_path):
    root = managed_runtime
    path = root / runtime_use.RUNTIME_USE_RECORD
    record = json.loads(path.read_text())
    path.write_text(json.dumps({**record, 'id': 7}))
    with pytest.raises(OSError, match='unsupported'):
        runtime_use.RuntimeUsePin(root, exclusive=True)
    path.write_text(json.dumps({**record, 'added_by_a_later_release': True}))
    runtime_use.RuntimeUsePin(root, exclusive=True).close()
    path.unlink()
    with pytest.raises(OSError, match='no tracked'):
        runtime_use.RuntimeUsePin(root, exclusive=True)
    assert runtime_use.runtime_fallback_problem(root)


def test_only_verified_terminal_runtime_is_fallback_eligible(managed_runtime):
    root = managed_runtime
    assert 'staged' in runtime_use.runtime_fallback_problem(root)
    with runtime_use.RuntimeUsePin(root):
        record_runtime_outcome(root, verified=True)
        assert runtime_use.runtime_fallback_problem(root) is None
        record_runtime_outcome(root, verified=False)
    assert 'failed' in runtime_use.runtime_fallback_problem(root)


def test_startup_refuses_a_changed_ownership_record(managed_runtime):
    root = managed_runtime
    (root / runtime_use.RUNTIME_USE_RECORD).write_text('{"protocol":999}')
    result = subprocess.run([str(runtime_executable(root, 'python')), '-I', '-c', 'print("application ran")'],
                            capture_output=True, text=True, timeout=15, **no_window_kwargs())
    assert result.returncode == 78
    assert 'application ran' not in result.stdout
    assert 'runtime admission failed' in result.stderr


def test_multiprocessing_worker_holds_its_runtime_after_parent_exits(managed_runtime, tmp_path):
    import psutil

    root = managed_runtime
    source = Path(__file__).resolve().parents[2] / 'src'
    worker = tmp_path / 'spawn_worker.py'
    worker.write_text(f'''
import os,pathlib,sys,time
sys.path.insert(0,{str(source)!r})
from daecore.subprocesses import windowless_spawn_context
def work(ready, release):
    assert sys._daecore_runtime_pin.root == pathlib.Path(sys.prefix)
    pathlib.Path(ready).write_text(str(os.getpid()))
    while not pathlib.Path(release).exists(): time.sleep(.02)
if __name__ == '__main__':
    ready,release = sys.argv[1:]
    process = windowless_spawn_context().Process(target=work,args=(ready,release))
    process.start()
    deadline = time.monotonic()+15
    while not pathlib.Path(ready).exists() and time.monotonic()<deadline: time.sleep(.02)
    assert pathlib.Path(ready).exists()
    os._exit(0)
''')
    ready, release = tmp_path / 'ready', tmp_path / 'release'
    log = tmp_path / 'worker.log'
    with log.open('w', encoding='utf-8') as output:
        # A file, not a pipe: the worker outlives its parent and keeps the streams it inherited,
        # so on POSIX a pipe would stay open and this call would wait for it until its time limit.
        result = subprocess.run([str(runtime_executable(root, 'python')), '-I', str(worker), str(ready), str(release)],
                                stdout=output, stderr=subprocess.STDOUT, timeout=20, **no_window_kwargs())
    assert result.returncode == 0, log.read_text(encoding='utf-8')
    child = psutil.Process(int(ready.read_text()))
    try:
        with pytest.raises(OSError):
            runtime_use.RuntimeUsePin(root, exclusive=True)
    finally:
        release.touch()
        child.wait(timeout=15)
    # The worker is not always the last process to leave the runtime: on Linux the hold was
    # seen to free a few milliseconds after the worker exits. Wait for the hold, within a limit.
    deadline = time.monotonic() + 15
    while True:
        try:
            pin = runtime_use.RuntimeUsePin(root, exclusive=True)
            break
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)
    with pin:
        root.rename(root.with_name('detached'))


@pytest.mark.usefixtures('artifact_prune_authority')
def test_scheduled_retirement_waits_for_real_process_then_finishes_without_an_update(managed_runtime, tmp_path):
    from daecore.daemon.runtime_retirement import collect_runtime_artifacts

    old = managed_runtime
    current = old.with_name('daecore-current')
    current.mkdir()
    enroll_runtime(current)
    (old.parent / 'current').write_text(str(current))
    ready, release = tmp_path / 'ready', tmp_path / 'release'
    code = 'import pathlib,sys,time; pathlib.Path(sys.argv[1]).touch();\nwhile not pathlib.Path(sys.argv[2]).exists(): time.sleep(.02)'
    child = subprocess.Popen([str(runtime_executable(old, 'python')), '-I', '-c', code, str(ready), str(release)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **no_window_kwargs())
    try:
        wait_for(ready, child)
        results = collect_runtime_artifacts(tmp_path)
        assert any(item.path == old and item.status == 'retained' for item in results)
        assert (old / 'pyvenv.cfg').exists()
        release.touch()
        stdout, stderr = child.communicate(timeout=15)
        assert child.returncode == 0, stdout + stderr
        assert any(item.status == 'removed' for item in collect_runtime_artifacts(tmp_path))
        assert not old.exists()
        assert current.exists()
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=15)


@pytest.mark.skipif(os.name != 'nt', reason='Windows case-insensitive interpreter paths')
def test_uppercase_interpreter_path_still_acquires_its_startup_pin(managed_runtime):
    executable = str(runtime_executable(managed_runtime, 'python')).upper()
    result = subprocess.run([executable, '-I', '-c',
                             'import sys; print(getattr(sys,"_daecore_runtime_pin",None) is not None)'],
                            capture_output=True, text=True, timeout=15, **no_window_kwargs())
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'True'


@pytest.mark.skipif(os.name != 'nt', reason='Native Windows pre-bootstrap handoff')
@pytest.mark.parametrize('caller', ['direct', 'daemon', 'probe'])
def test_runtime_is_pinned_before_base_or_venv_python_bootstraps(managed_runtime, monkeypatch, caller):
    from daecore.daemon import spawning
    from daecore.inference import probe
    from daecore.relay_support import spawn_tracking

    root = managed_runtime
    executable = str(runtime_executable(root, 'python'))

    def prove(child):
        try:
            assert child.poll() is None
            with pytest.raises(OSError):
                runtime_use.RuntimeUsePin(root, exclusive=True)
        finally:
            child.kill()
            child.wait(timeout=10)

    # CREATE_SUSPENDED prevents .pth from masking a missing inherited pin.
    suspended = subprocess.CREATE_NO_WINDOW | 4
    if caller == 'direct':
        prove(runtime_use.runtime_popen([executable, '-I', '-c', 'pass'], creationflags=suspended))
    elif caller == 'daemon':
        monkeypatch.setattr(runtime_selection, 'select_runtime', lambda _home: runtime_selection.RuntimeSelection(root, True))
        selected = spawning.daemon_interpreter()
        assert selected.pyvenv_launcher == executable
        assert Path(selected.python).parent != root / 'Scripts'
        env = {**os.environ, '__PYVENV_LAUNCHER__': selected.pyvenv_launcher}
        env.pop('DAECORE_SPAWN_OUTCOME', None)
        prove(spawn_tracking.tracked_daemon_popen([selected.python, '-I', '-m', 'daecore.cli', 'serve'],
                                          env=env, creationflags=suspended))
    else:
        launch = runtime_use.runtime_popen

        class Inspected(Exception):
            pass

        def inspect(command, **kwargs):
            assert kwargs['env']['__PYVENV_LAUNCHER__'] == executable
            assert Path(command[0]).parent != root / 'Scripts'
            kwargs['creationflags'] |= 4
            prove(launch(command, **kwargs))
            raise Inspected

        # Keep the production command, environment and launch owner; pause only
        # execution, inspect its admission and cancel this deliberately paused probe.
        monkeypatch.setattr(runtime_use, 'runtime_popen', inspect)
        with pytest.raises(Inspected):
            probe.run_python_probe('pass', python=executable)


def test_relocated_runtime_starts_with_an_independent_process_gate(tmp_path, monkeypatch):
    from daecore.daemon.relocation import coordinator, planning

    source, target = tmp_path / 'source', tmp_path / 'target'
    home_pointer.record_home(source)
    root = make_managed_runtime(source)
    record_runtime_outcome(root, verified=True)
    plan = planning.plan_relocate_home(source, target)
    assert plan.allowed, plan.reason
    with runtime_use.RuntimeUsePin(root) as previous:
        result = coordinator.move_home_payload(plan)
        assert result.moved and source.is_dir()
        moved = target / 'runtime' / root.name
        assert runtime_use.runtime_fallback_problem(moved) is None
        with runtime_use.RuntimeUsePin(moved, exclusive=True) as current:
            assert current.gate != previous.gate
        with pytest.raises(OSError):
            runtime_use.RuntimeUsePin(root, exclusive=True)
        child = subprocess.run([str(runtime_executable(moved, 'python')), '-I', '-c',
                                'import sys; print(getattr(sys,"_daecore_runtime_pin",None) is not None)'],
                               capture_output=True, text=True, timeout=15, **no_window_kwargs())
        assert child.returncode == 0, child.stderr
        assert child.stdout.strip() == 'True'
    with runtime_use.RuntimeUsePin(moved, exclusive=True):
        pass


@pytest.mark.skipif(os.name != 'nt', reason='Windows broker environment and suspended creation')
@pytest.mark.parametrize('different_child_environment', [False, True])
def test_broker_child_and_collector_share_the_enrolled_gate(managed_runtime, tmp_path, monkeypatch, different_child_environment):
    from daecore.relay_support import spawn_tracking

    root = managed_runtime
    pool = Path(runtime_use.runtime_use_record(root)['control'])
    caller = dict(os.environ)
    child_env = {**caller, '__PYVENV_LAUNCHER__': str(runtime_executable(root, 'python'))}
    child_env.pop('DAECORE_SPAWN_OUTCOME', None)
    if different_child_environment:
        child_env['LOCALAPPDATA'] = str(tmp_path / 'child-environment')
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'broker-environment'))
    base = runtime_selection.venv_base_python(root)
    assert base is not None
    command = [str(base), '-I', '-c', 'import sys; print(sys._daecore_runtime_pin.gate.parent)']
    child = spawn_tracking.tracked_daemon_popen(command, env=child_env,
                                        creationflags=subprocess.CREATE_NO_WINDOW | 4)
    try:
        assert child.poll() is None
        monkeypatch.setenv('LOCALAPPDATA', caller['LOCALAPPDATA'])
        with pytest.raises(OSError):
            runtime_use.RuntimeUsePin(root, exclusive=True)
    finally:
        child.kill()
        child.wait(timeout=15)
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'broker-environment'))
    child = spawn_tracking.tracked_daemon_popen(command, env=child_env, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True)
    stdout, stderr = child.communicate(timeout=15)
    assert child.returncode == 0, stderr
    assert Path(stdout.strip()) == pool
    assert not (tmp_path / 'broker-environment').exists()
    assert not (tmp_path / 'child-environment').exists()


@pytest.mark.parametrize('remove_namespace', [False, True], ids=['pool', 'control-parent'])
def test_startup_recreates_missing_bound_control_storage(managed_runtime, tmp_path, remove_namespace):
    root = managed_runtime
    pool = Path(runtime_use.runtime_use_record(root)['control'])
    assert pool.resolve().is_relative_to(tmp_path.parent.resolve())
    # Venv creation itself now uses the enrolled gate. Prove it has no users
    # before simulating loss of this fixture's control storage.
    with runtime_use.RuntimeUsePin(root, exclusive=True) as pin:
        gate = pin.gate
    assert list(pool.iterdir()) == [gate]
    missing = pool.parent if remove_namespace else pool
    preserved = missing.with_name(f'preserved-{missing.name}')
    assert missing.resolve().is_relative_to(tmp_path.parent.resolve())
    assert preserved.resolve().is_relative_to(tmp_path.parent.resolve())
    missing.rename(preserved)
    result = subprocess.run([str(runtime_executable(root, 'python')), '-I', '-c',
                             'import sys; print(sys._daecore_runtime_pin.gate.parent)'],
                            capture_output=True, text=True, timeout=15, **no_window_kwargs())
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()) == pool
    assert pool.is_dir()
    with runtime_use.RuntimeUsePin(root, exclusive=True):
        pass


@pytest.mark.parametrize('kind', ['unowned', 'inside-home', 'nul'])
def test_invalid_control_location_cannot_create_gate_storage(managed_runtime, tmp_path, kind):
    root = managed_runtime
    path = root / runtime_use.RUNTIME_USE_RECORD
    record = json.loads(path.read_text(encoding='utf-8'))
    namespace = 'DaecoreControl' if os.name == 'nt' else 'daecore-control'
    control = tmp_path / namespace / 'control' / 'runtime-use'
    if kind == 'unowned':
        control = tmp_path / 'unrelated'
    elif kind == 'nul':
        control = tmp_path / '\0' / namespace / 'control' / 'runtime-use'
    path.write_text(json.dumps({**record, 'control': str(control)}), encoding='utf-8')
    with pytest.raises(OSError):
        runtime_use.RuntimeUsePin(root)
    assert not (tmp_path / namespace).exists()
    assert not (tmp_path / 'unrelated').exists()


@pytest.mark.skipif(os.name == 'nt', reason='POSIX ownership and directory modes')
@pytest.mark.parametrize('mode', [0o777, 0o500], ids=['writable-ancestor', 'read-only-ancestor'])
def test_existing_pool_checks_ancestor_custody_without_requiring_write_access(managed_runtime, mode):
    root = managed_runtime
    ancestor = Path(runtime_use.runtime_use_record(root)['control']).parent.parent
    original = stat.S_IMODE(ancestor.stat().st_mode)
    try:
        ancestor.chmod(mode)
        if mode == 0o777:
            with pytest.raises(OSError, match='untrusted ancestor'):
                runtime_use.RuntimeUsePin(root)
        else:
            with runtime_use.RuntimeUsePin(root):
                pass
    finally:
        ancestor.chmod(original)
