"""CPU sessions run in a worker process of their own, beside the service.

These build real ONNX Runtime sessions in a real spawned worker: the process
boundary, its watchdog and the shared model queue are what is under test.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pytest

from daecore.inference import execution
from daecore.inference.sessions import model_worker as worker
from daecore.inference.sessions import worker_process
from tests._helpers.model_memory import held_sessions, wait_until_released
from tests._helpers.model_queue import busy_model_queue

CPU = 'CPUExecutionProvider'


@pytest.fixture
def counting_model(tmp_path):
    """A graph that adds one per trip, so its run time grows with ``trips``."""
    import onnx
    from onnx import TensorProto, helper

    body = helper.make_graph(
        [helper.make_node('Identity', ['condition'], ['next_condition']),
         helper.make_node('Add', ['count', 'one'], ['next_count'])],
        'count-body',
        [helper.make_tensor_value_info('trip', TensorProto.INT64, []),
         helper.make_tensor_value_info('condition', TensorProto.BOOL, []),
         helper.make_tensor_value_info('count', TensorProto.FLOAT, [])],
        [helper.make_tensor_value_info('next_condition', TensorProto.BOOL, []),
         helper.make_tensor_value_info('next_count', TensorProto.FLOAT, [])],
        [helper.make_tensor('one', TensorProto.FLOAT, [], [1.0])],
    )
    graph = helper.make_graph(
        [helper.make_node('Constant', [], ['keep_going'], value=helper.make_tensor('t', TensorProto.BOOL, [], [True])),
         helper.make_node('Constant', [], ['zero'], value=helper.make_tensor('z', TensorProto.FLOAT, [], [0.0])),
         helper.make_node('Loop', ['trips', 'keep_going', 'zero'], ['count'], body=body)],
        'counting',
        [helper.make_tensor_value_info('trips', TensorProto.INT64, [])],
        [helper.make_tensor_value_info('count', TensorProto.FLOAT, [])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 9
    path = tmp_path / 'counting.onnx'
    onnx.save(model, path)
    return path


def _count(session, trips):
    return float(session.run(None, {'trips': np.array(trips, dtype=np.int64)})[0])


def test_a_cpu_worker_words_the_failure_of_a_call_that_names_no_provider():
    # A queued session release names no provider; its worker supplies its own.
    client = worker._WorkerClient(worker_main=worker_process.serve, provider=CPU)
    try:
        with pytest.raises(worker.ModelWorkerCrashed) as caught:
            client.request('release_session', {'session_id': 'gone'}, timeout_sec=1., start=False, generation=1)
        assert caught.value.provider == CPU and 'GPU' not in str(caught.value)
    finally:
        client.shutdown()


@pytest.mark.skipif(sys.platform == 'darwin', reason='macOS decides itself when freed pages leave this count')
def test_a_cpu_session_gives_back_the_memory_of_a_large_run(tmp_path):
    import onnx
    import onnxruntime
    import psutil
    from onnx import TensorProto, helper

    from daecore.inference.providers import create_session, resident_session_options

    graph = helper.make_graph(
        [helper.make_node('Expand', ['one', 'size'], ['wide']),
         helper.make_node('ReduceSum', ['wide'], ['sum'], keepdims=0)],
        'wide', [helper.make_tensor_value_info('size', TensorProto.INT64, [1])],
        [helper.make_tensor_value_info('sum', TensorProto.FLOAT, [])],
        [helper.make_tensor('one', TensorProto.FLOAT, [1], [1.0])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 9
    onnx.save(model, tmp_path / 'wide.onnx')
    session, _scorer = create_session(onnxruntime, tmp_path / 'wide.onnx', [CPU], resident_session_options, None)

    def run(size):
        return float(session.run(None, {'size': np.array([size], dtype=np.int64)})[0])

    assert run(1) == 1.
    own = psutil.Process()
    before = own.memory_full_info().uss
    assert run(32 << 20) == 32 << 20  # 128 MiB of floats
    assert own.memory_full_info().uss - before < 32 << 20


def test_a_cpu_session_runs_and_accounts_its_memory_in_the_cpu_worker(counting_model):
    gpu_generation = worker._GPU_WORKER.generation
    session = worker.create_resident_session(counting_model, providers=[CPU], intra_op_threads=1)
    try:
        assert _count(session, 3) == 3.
        held = held_sessions()
        # The worker process, not this one, built the session and owns its memory.
        assert len(held) == 1 and all(pid != os.getpid() for pid, _session in held)
        assert worker.recovery_snapshot(CPU)['state'] == 'ready'
        assert worker._GPU_WORKER.generation == gpu_generation, 'CPU work must not start the GPU worker'
    finally:
        session.close()
    # Closing releases the session inside the worker, so the ledger frees its memory.
    wait_until_released(held)


def test_a_cpu_call_past_its_watchdog_stops_only_the_cpu_worker(counting_model, monkeypatch):
    serving = worker.create_resident_session(counting_model, providers=[CPU], intra_op_threads=1)
    stuck = None
    try:
        assert _count(serving, 1) == 1.
        first_generation = serving.execution_identity[1]
        stuck = worker.create_resident_session(counting_model, providers=[CPU], intra_op_threads=1,
                                               operation_timeout_sec=1.5)
        # About 40 seconds of native work on the development machine, far past
        # the 1.5-second watchdog; without one the call finishes and fails here.
        with pytest.raises(worker.AcceleratorError) as caught:
            _count(stuck, 3 * 10 ** 7)
        assert (caught.value.code, caught.value.provider) == ('gpu_execution_timeout', CPU)
        assert worker.recovery_snapshot(CPU)['failure']['code'] == 'gpu_execution_timeout'
        assert worker.recovery_snapshot('CUDAExecutionProvider')['failure'] is None
        # Past the replacement wait, this same process serves the other session
        # again from a new CPU worker, and that real inference ends the fault.
        monkeypatch.setattr(worker._CPU_WORKER.recovery, 'clock', lambda: time.monotonic() + 3600)
        assert _count(serving, 2) == 2.
        assert serving.execution_identity[1] > first_generation
        assert worker.recovery_snapshot(CPU)['failure'] is None
    finally:
        serving.close()
        if stuck is not None:
            stuck.close()


def test_a_cpu_call_waits_its_turn_without_spending_its_watchdog(counting_model):
    warm = worker.create_resident_session(counting_model, providers=[CPU], intra_op_threads=1)
    session = worker.create_resident_session(counting_model, providers=[CPU], intra_op_threads=1,
                                             operation_timeout_sec=1.)
    try:
        generation = session.execution_identity[1]
        with busy_model_queue(execution.MODEL_SCHEDULER, release_after_queued=2.):
            started = time.perf_counter()
            assert _count(session, 4) == 4.
        # It waited in the queue behind another model for longer than its
        # watchdog allows a native call, and its worker kept serving.
        assert time.perf_counter() - started >= 2.
        assert session.execution_identity[1] == generation
        assert worker.recovery_snapshot(CPU)['failure'] is None
    finally:
        session.close()
        warm.close()
