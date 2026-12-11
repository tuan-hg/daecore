"""Native diagnostics own the real child until it exits, including cancellation."""
import subprocess
import sys
import time

import pytest

from daecore.inference import probe
from daecore.inference.placement import placement_failure


@pytest.mark.parametrize('source', ['cwd', 'pythonpath'])
def test_probe_ignores_ambient_python_modules(tmp_path, monkeypatch, source):
    marker = tmp_path / 'imported'
    shadow = tmp_path / 'shadow'
    shadow.mkdir()
    (shadow / 'json.py').write_text(f'open({str(marker)!r}, "w").close()\nraise RuntimeError("shadow json")\n')
    if source == 'cwd':
        monkeypatch.chdir(shadow)
    else:
        monkeypatch.setenv('PYTHONPATH', str(shadow))
    result = probe.run_python_probe('import sys; print(sys.prefix); print(json.dumps({"ok": True}))')
    assert not marker.exists(), 'workspace code ran inside the trusted probe'
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [sys.prefix, '{"ok": true}']


def test_probe_runs_in_the_selected_python_environment(monkeypatch):
    monkeypatch.setenv('PYTHONIOENCODING', 'cp1252')
    result = probe.run_python_probe('import sys; print(sys.prefix); print("verified · café")')
    assert result.returncode == 0
    assert result.stdout.splitlines() == [sys.prefix, 'verified · café']


def test_probe_reads_onnx_runtimes_wide_coloured_log_as_plain_text():
    # On Windows ONNX Runtime logs in UTF-16LE with terminal colours, between Python's own UTF-8 lines.
    result = probe.run_python_probe(
        'import sys\n'
        'sys.stderr.write("python line\\n")\n'
        'sys.stderr.flush()\n'
        'sys.stderr.buffer.write("\\x1b[0;93mWarning: Disable Intel Vulkan adapter\\x1b[m\\n".encode("utf-16-le"))\n'
        'sys.stderr.flush()\n'
    )
    assert result.returncode == 0
    assert result.stderr.splitlines() == ['python line', 'Warning: Disable Intel Vulkan adapter']


def test_probe_reads_a_localized_wide_log_and_keeps_the_end_of_a_long_one():
    # A log past the diagnostic limit keeps its end, where a failure names its cause.
    result = probe.run_python_probe(
        'import sys\n'
        'sys.stderr.buffer.write(("runtime log line " * 5000 + "\\n").encode())\n'
        'sys.stderr.buffer.write("pilote refus\u00e9\\n".encode("utf-16-le"))\n'
        'sys.stderr.flush()\n'
    )
    assert result.returncode == 0
    assert result.stderr.splitlines()[-1] == 'pilote refus\u00e9'


@pytest.mark.parametrize('reserve', [0, 2])
def test_probe_inherits_gpu_reserve_for_capacity_and_admission(monkeypatch, reserve):
    import json

    from daecore.inference.memory_budget import pin_gpu_reserve_mb

    pin_gpu_reserve_mb(reserve)
    monkeypatch.setenv('DAECORE_VRAM_RESERVE_MB', '999')
    monkeypatch.setenv('DAECORE_RAM_RESERVE_MB', '3')
    result = probe.run_python_probe('''
from daecore.inference.memory_budget import DeviceMemory, MemoryBudget, reserve_bytes
from daecore.inference.hardware import CUDA_PROVIDER, CPU_PROVIDER
sample = DeviceMemory(CUDA_PROVIDER, 'synthetic', 16 << 20, 4 << 20, None, 1 << 20, ('fake',))
capacity = MemoryBudget().observe(CUDA_PROVIDER, reading=sample)
capacity.admit(capacity.available_bytes)
try:
    capacity.admit(capacity.available_bytes + 1)
except AcceleratorError as error:
    refused = error.code
else:
    refused = None
print(json.dumps([capacity.reserve_bytes, capacity.available_bytes, reserve_bytes(CPU_PROVIDER), refused]))
''')
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [reserve << 20, (12 - reserve) << 20, 3 << 20, 'gpu_memory_insufficient']


@pytest.mark.parametrize('code', ['gpu_memory_insufficient', 'gpu_queue_timeout', 'gpu_provider_failed'])
def test_accelerator_cause_survives_the_real_probe_process(code):
    from daecore.inference.failures import AcceleratorError

    with pytest.raises(AcceleratorError) as caught:
        probe.run_python_probe(f'raise AcceleratorError({code!r})')
    assert caught.value.code == code
    assert probe.run_python_probe('print("recovered")').stdout.strip() == 'recovered'


def test_probe_refuses_an_unknown_accelerator_error():
    with pytest.raises(RuntimeError, match='unknown accelerator error'):
        probe.run_python_probe('print(\'{"accelerator_error": "unknown"}\'); raise SystemExit(1)')


def test_a_queue_lock_fault_survives_the_real_probe_process():
    from daecore._exclusive_lock import ExecutionQueueLockError

    with pytest.raises(ExecutionQueueLockError) as caught:
        probe.run_python_probe("raise ExecutionQueueLockError('control', 13, 5)")
    assert (caught.value.lock, caught.value.errno, caught.value.winerror) == ('control', 13, 5)
    with pytest.raises(RuntimeError, match='invalid queue fault'):
        probe.run_python_probe('print(\'{"queue_fault": {"lock": "other"}}\'); raise SystemExit(1)')


def test_probe_owners_report_a_failed_queue_lock_rather_than_a_failed_proof(monkeypatch, tmp_path):
    from daecore._exclusive_lock import ExecutionQueueLockError
    from daecore.inference.accelerator import runtime_install_plan, verify_runtime_provider

    def fault(*_args, **_kwargs):
        raise ExecutionQueueLockError('native', 13, 5)

    monkeypatch.setattr(probe, 'run_python_probe', fault)
    with pytest.raises(ExecutionQueueLockError):
        placement_failure(tmp_path / 'model.onnx', ['CPUExecutionProvider'])
    with pytest.raises(ExecutionQueueLockError):
        verify_runtime_provider(runtime_install_plan('cpu'))


@pytest.mark.parametrize('cancel', [False, True], ids=['timeout', 'interrupt'])
def test_probe_reaps_the_native_child_before_releasing_its_files(monkeypatch, tmp_path, cancel):
    pidfile = tmp_path / 'owner.pid'
    marker = tmp_path / 'owned-file'
    script = ('import os, sys, time\nfrom pathlib import Path\n'
              'held = open(sys.argv[2], "wb")\n'
              # Renamed into place: a plain write shows an empty file first.
              'Path(sys.argv[1] + ".tmp").write_text(str(os.getpid()))\n'
              'os.replace(sys.argv[1] + ".tmp", sys.argv[1])\n'
              'time.sleep(60)\n')
    processes = []
    start = subprocess.Popen

    def record(*args, **kwargs):
        child = start(*args, **kwargs)
        processes.append(child)
        if cancel and len(processes) == 1:
            wait = child.wait
            first = True

            def interrupted(*, timeout):
                nonlocal first
                if first:
                    first = False
                    until = time.monotonic() + 30
                    while not pidfile.exists() and time.monotonic() < until:
                        time.sleep(.01)
                    assert pidfile.exists(), 'real child never reached the held-file boundary'
                    raise KeyboardInterrupt
                return wait(timeout=timeout)

            child.wait = interrupted
        return child

    monkeypatch.setattr(probe.subprocess, 'Popen', record)
    # The whole budget must outlast a paused worker's interpreter start.
    monkeypatch.setattr(probe, 'PROBE_TIMEOUT_SECONDS', 5 if not cancel else 30)
    with pytest.raises(KeyboardInterrupt if cancel else subprocess.TimeoutExpired):
        probe.run_python_probe(script, arguments=(str(pidfile), str(marker)))
    assert int(pidfile.read_text()) == processes[0].pid
    assert processes[0].poll() is not None
    marker.unlink()  # Windows would refuse this while the actual interpreter owns it.
    assert probe.run_python_probe('print("recovered")').stdout.strip() == 'recovered'


def test_cpu_model_probe_executes_a_real_graph(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    graph = helper.make_graph([helper.make_node('Identity', ['x'], ['y'])], 'probe',
                             [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 2])],
                             [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 2])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=9)
    path = tmp_path / 'model.onnx'
    onnx.save(model, path)
    assert placement_failure(path, ['CPUExecutionProvider']) is None
    path.write_bytes(b'not a model')
    failure = placement_failure(path, ['CPUExecutionProvider'])
    assert failure is not None and 'could not run' in failure
    assert str(tmp_path) not in failure


@pytest.mark.parametrize('cleanup', ['transient', 'denied', 'interrupted'])
def test_failed_termination_keeps_child_and_admission_owned_until_exit(tmp_path, monkeypatch, cleanup):
    import threading

    from daecore.operations.contract import Initiator
    from daecore.operations.lease import acquire_operation_admission_lease
    from daecore.operations.runtime import operation_scope

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    pidfile, release, held = (tmp_path / name for name in ('owner.pid', 'release', 'held'))
    script = ('import os, sys, time\nfrom pathlib import Path\n'
              'held = open(sys.argv[3], "wb")\n'
              'Path(sys.argv[1]).write_text(str(os.getpid()))\n'
              'while not Path(sys.argv[2]).exists(): time.sleep(.01)\n')
    start = subprocess.Popen
    children, failures = [], []
    cleanup_started = threading.Event()

    def record(*args, **kwargs):
        child = start(*args, **kwargs)
        children.append(child)
        kill, wait = child.kill, child.wait
        attempts = 0
        first_wait = True
        interruptions_left = 2 if cleanup == 'interrupted' else 0

        def fail_termination():
            nonlocal attempts
            attempts += 1
            cleanup_started.set()
            if cleanup == 'denied' or attempts == 1:
                raise OSError('injected OS termination refusal')
            kill()

        def controlled_wait(*, timeout):
            nonlocal first_wait, interruptions_left
            if first_wait:
                first_wait = False
                until = time.monotonic() + 5
                while not pidfile.exists() and time.monotonic() < until:
                    time.sleep(.01)
                assert pidfile.exists()
                raise subprocess.TimeoutExpired(child.args, timeout)
            if interruptions_left:
                interruptions_left -= 1
                raise KeyboardInterrupt
            return wait(timeout=timeout)

        child.kill, child.wait = fail_termination, controlled_wait
        return child

    monkeypatch.setattr(probe.subprocess, 'Popen', record)

    def run():
        try:
            with operation_scope('daecore.cli.doctor', initiator=Initiator.CLI):
                probe.run_python_probe(script, arguments=(str(pidfile), str(release), str(held)))
        except BaseException as exc:  # noqa: BLE001 - assert worker failure, including Ctrl-C, on the test thread
            failures.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert cleanup_started.wait(5)
        if cleanup == 'denied':
            assert thread.is_alive() and not failures
            assert children[0].poll() is None
            assert acquire_operation_admission_lease(exclusive=False) is None
        release.touch()
        thread.join(5)
        assert not thread.is_alive()
        assert children[0].poll() is not None
        assert len(failures) == 1
        assert isinstance(failures[0], KeyboardInterrupt if cleanup == 'interrupted' else subprocess.TimeoutExpired)
        held.unlink()
        recovered = acquire_operation_admission_lease(exclusive=True)
        assert recovered is not None
        recovered.release()
    finally:
        release.touch()
        # Test cleanup uses the real OS owner, even if an assertion fails.
        for child in children:
            if child.poll() is None:
                start.kill(child)
            start.wait(child, timeout=5)
        thread.join(5)
    monkeypatch.setattr(probe.subprocess, 'Popen', start)
    assert probe.run_python_probe('print("recovered")').stdout.strip() == 'recovered'
