"""Native exclusion and fairness across real processes, without model assets."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from daecore.inference.execution import MODEL_SCHEDULER
from daecore.lifecycle_gate import process_start_mark
from daecore.subprocesses import no_window_kwargs


@pytest.fixture
def processes(tmp_path):
    owned = []
    children = []

    def launch(label, *, mode='worker', priority='background'):
        env = dict(os.environ, DAECORE_DISABLE_PROFILE_FILE='1')
        # The same regression can execute the immutable baseline in its children.
        source = env.get('DAECORE_SCHEDULER_TEST_SOURCE')
        if source:
            env['PYTHONPATH'] = source
        proc = subprocess.Popen([sys.executable, str(Path(__file__).with_name('_scheduler_process.py')),
                                 mode, label, str(tmp_path), priority], env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, **no_window_kwargs())
        owned.append(proc)
        wait_until(lambda: (tmp_path / f'{label}.owner').exists() or proc.poll() is not None)
        assert proc.poll() is None, proc.stderr.read().decode(errors='replace')
        return proc

    yield launch, tmp_path, children
    for proc in owned:
        if proc.poll() is None:
            try:
                children.extend(psutil.Process(proc.pid).children(recursive=True))
                proc.terminate()
            except psutil.NoSuchProcess:
                pass
        proc.wait(timeout=10)
        proc.stdout.close()
        proc.stderr.close()
    for child in children:
        try:
            if child.is_running():
                child.kill()
            child.wait(timeout=10)
        except psutil.NoSuchProcess:
            pass


def wait_until(predicate, *, seconds=10):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(.005)
    pytest.fail('subprocess did not reach the required boundary')


def read_marker(path):
    # Windows can expose an atomically published name before read access is
    # available. Readiness needs its contents, within the same bounded wait.
    def readable():
        try:
            return path.read_text()
        except (FileNotFoundError, PermissionError):
            return None
    return wait_until(readable)


def entered(root, label):
    return json.loads(read_marker(root / f'{label}.entered'))


def queued(root, label, count=1):
    def ready():
        assert not (root / f'{label}.entered').exists(), 'native work overlapped its predecessor'
        return len(MODEL_SCHEDULER.snapshot()['waiting']) >= count
    wait_until(ready)


def release(root, label):
    (root / f'{label}.release').touch()


def owner(root, label):
    # The Windows venv launcher can be the Popen PID's parent wrapper.
    return psutil.Process(json.loads(read_marker(root / f'{label}.owner'))['pid'])


@pytest.mark.parametrize('second_mode', ['worker', 'cpu'])
def test_worker_excludes_another_worker_and_local_cpu(processes, second_mode):
    launch, root, _children = processes
    first = launch('first')
    first_native = entered(root, 'first')
    second = launch('second', mode=second_mode)
    queued(root, 'second')
    release(root, 'first')
    second_native = entered(root, 'second')
    assert second_native['at'] >= int(read_marker(root / 'first.finished'))
    assert second_native['pid'] != first_native['pid']
    release(root, 'second')
    assert first.wait(timeout=10) == second.wait(timeout=10) == 0


def test_global_fifo_and_strict_interactive_priority(processes):
    launch, root, _children = processes
    launch('blocker', mode='cpu')
    entered(root, 'blocker')
    launch('background', mode='cpu')
    queued(root, 'background')
    for index in range(6):
        launch(f'i{index}', mode='cpu', priority='interactive')
        queued(root, f'i{index}', index + 2)
    release(root, 'blocker')
    expected = ['i0', 'i1', 'i2', 'i3', 'i4', 'i5', 'background']
    observed = []
    for label in expected:
        row = entered(root, label)
        observed.append(row['at'])
        assert sum((root / f'{other}.entered').exists() for other in expected) == len(observed)
        release(root, label)
    assert observed == sorted(observed)


def test_parent_death_cannot_release_a_childs_native_lease(processes):
    launch, root, children = processes
    parent = launch('orphan')
    native = entered(root, 'orphan')
    child = psutil.Process(native['pid'])
    children.append(child)
    executing_parent = owner(root, 'orphan')
    executing_parent.kill()
    executing_parent.wait(timeout=10)
    parent.wait(timeout=10)
    assert child.is_running()
    launch('next', mode='cpu')
    queued(root, 'next')
    release(root, 'orphan')
    assert entered(root, 'next')['at'] >= int(read_marker(root / 'orphan.finished'))
    release(root, 'next')


def test_caller_timeout_preserves_native_exclusion(processes):
    launch, root, _children = processes
    launch('detached', mode='timeout', priority='interactive')
    entered(root, 'detached')
    wait_until((root / 'detached.expired').exists)
    launch('next', mode='cpu')
    queued(root, 'next')
    release(root, 'detached')
    assert entered(root, 'next')['at'] >= int(read_marker(root / 'detached.finished'))
    release(root, 'next')


def test_interactive_registration_precedes_dispatch_into_the_same_worker(processes):
    launch, root, _children = processes
    launch('blocker', mode='cpu')
    entered(root, 'blocker')
    both = launch('shared', mode='multiplex')
    queued(root, 'shared-background')
    (root / 'shared.interactive').touch()
    queued(root, 'shared-interactive', 2)
    release(root, 'blocker')
    entered(root, 'shared-interactive')
    assert not (root / 'shared-background.entered').exists()
    release(root, 'shared-interactive')
    assert entered(root, 'shared-background')['at'] >= int(read_marker(root / 'shared-interactive.finished'))
    release(root, 'shared-background')
    assert both.wait(timeout=10) == 0


def test_dead_executor_releases_its_os_lease_and_next_work_proceeds(processes):
    launch, root, children = processes
    parent = launch('orphan')
    child = psutil.Process(entered(root, 'orphan')['pid'])
    children.append(child)
    executing_parent = owner(root, 'orphan')
    executing_parent.kill()
    executing_parent.wait(timeout=10)
    parent.wait(timeout=10)
    launch('next', mode='cpu')
    queued(root, 'next')
    child.kill()
    child.wait(timeout=10)
    entered(root, 'next')
    assert not (root / 'orphan.finished').exists()
    release(root, 'next')


def test_dead_waiter_is_pruned_without_accumulating_files(processes):
    launch, root, _children = processes
    launch('blocker', mode='cpu')
    entered(root, 'blocker')
    dead = launch('dead', mode='cpu')
    queued(root, 'dead')
    identity = MODEL_SCHEDULER.snapshot()['waiting'][0]['owner']
    executing_owner = owner(root, 'dead')
    assert identity == [executing_owner.pid, process_start_mark(executing_owner)]
    executing_owner.kill()
    executing_owner.wait(timeout=10)
    dead.wait(timeout=10)
    assert MODEL_SCHEDULER.snapshot()['waiting'] == []
    launch('next', mode='cpu')
    queued(root, 'next')
    release(root, 'blocker')
    entered(root, 'next')
    release(root, 'next')
    wait_until(lambda: MODEL_SCHEDULER.snapshot()['active'] is None)
    from daecore.lifecycle_gate import lifecycle_control_dir

    files = list(lifecycle_control_dir().glob('model-execution*'))
    assert len(files) == 3
    assert all(path.is_file() for path in files)
