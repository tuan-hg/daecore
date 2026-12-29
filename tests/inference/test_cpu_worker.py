"""CPU sessions run in a worker process of their own, beside the service.

These build real ONNX Runtime sessions in a real spawned worker: the process
boundary, its watchdog and the shared model queue are what is under test.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from daecore import read_posture
from daecore.inference import execution
from daecore.inference.sessions import model_worker as worker
from daecore.inference.sessions import worker_process
from daecore.inference.sessions.locked_session import LockedSession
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


@pytest.fixture
def two_sessions(counting_model):
    sessions = [worker.create_resident_session(counting_model, providers=[CPU], intra_op_threads=1) for _ in range(2)]
    try:
        assert [_count(session, 1) for session in sessions] == [1., 1.]
        yield sessions
    finally:
        for session in sessions:
            session.close()
        wait_until_released(held_sessions())


def test_unused_models_give_back_their_memory_and_the_next_run_loads_them(two_sessions):
    generation, held = two_sessions[0].execution_identity[1], held_sessions()
    recovery = worker.recovery_snapshot(CPU)
    assert not worker.unload_unused_cpu_models(3600), 'they ran a moment ago'
    assert held_sessions() == held

    assert worker.unload_unused_cpu_models(0)
    assert worker.cpu_models_unused_for() is None
    wait_until_released(held)
    assert not worker.unload_unused_cpu_models(0)

    assert [_count(session, 3) for session in two_sessions] == [3., 3.]
    assert {session.execution_identity[1] for session in two_sessions} == {generation + 1}
    # Neither the stop nor the start is a crash that a later fault would add to.
    after = worker.recovery_snapshot(CPU)
    assert (after['history'], after['attempts'], after['state']) == (recovery['history'], recovery['attempts'], 'ready')


def test_only_model_work_counts_as_use(two_sessions):
    begun = time.monotonic()
    _count(two_sessions[0], 2)
    unused = worker.cpu_models_unused_for()
    last_use = time.monotonic() - unused
    assert last_use >= begun
    two_sessions[0].device_memory()
    assert worker.cpu_models_unused_for() >= unused, 'reading the memory would keep the models loaded'


def test_models_stay_loaded_while_another_model_has_the_queue(two_sessions):
    identities, held = [session.execution_identity for session in two_sessions], held_sessions()
    with busy_model_queue(execution.MODEL_SCHEDULER):
        assert not worker.unload_unused_cpu_models(0)
    assert [session.execution_identity for session in two_sessions] == identities
    assert held_sessions() == held


def test_runs_that_meet_an_unload_all_answer(two_sessions):
    done, wrong = threading.Event(), []

    def keep_asking(session):
        while not done.is_set():
            try:
                if (answer := _count(session, 2)) != 2.:
                    wrong.append(answer)
            except Exception as exc:  # noqa: BLE001 - any failure of a run is what this test looks for
                wrong.append(exc)
            time.sleep(.01)

    askers = [threading.Thread(target=keep_asking, args=(session,)) for session in two_sessions]
    for asker in askers:
        asker.start()
    try:
        unloads, until = 0, time.monotonic() + 40
        while unloads < 4 and time.monotonic() < until:
            unloads += worker.unload_unused_cpu_models(0)
            time.sleep(.005)
    finally:
        done.set()
        for asker in askers:
            asker.join(20)
    assert unloads == 4, 'too few unloads found a free turn'
    assert wrong == [] and worker.recovery_snapshot(CPU)['failure'] is None


def test_closing_an_unloaded_session_is_no_fault_and_starts_no_process(two_sessions):
    closed, kept = two_sessions
    generation = kept.execution_identity[1]
    assert worker.unload_unused_cpu_models(0)
    closed.close()
    # Loading what was unloaded waits for that close, and leaves out what its owner has closed since.
    worker.load_unloaded_models()
    assert worker.recovery_snapshot(CPU)['failure'] is None
    assert len(held_sessions()) == 1 and kept.execution_identity[1] == generation + 1
    with pytest.raises(ValueError, match='closed'):
        _count(closed, 1)


def test_a_read_during_an_update_finds_the_models_that_were_unloaded(two_sessions, tmp_path):
    from daecore.server.lifecycle import ServingContext
    from tests._helpers.serving_index import config_for_index

    assert worker.unload_unused_cpu_models(0)
    with read_posture.observation_read(True), pytest.raises(RuntimeError, match='cannot construct'):
        _count(two_sessions[0], 2)
    serving = ServingContext(config_for_index(tmp_path / 'index.db'))
    serving.prepare_frozen_reads(timeout=60.)
    serving.close()
    with read_posture.observation_read(True):
        assert [_count(session, 2) for session in two_sessions] == [2., 2.]


def test_an_update_starts_when_the_unloaded_models_cannot_load(two_sessions, tmp_path, monkeypatch, capsys):
    from daecore._exclusive_lock import ExecutionQueueLockError
    from daecore.server.lifecycle import ServingContext
    from tests._helpers.reranking import RerankerSession, serving_reranker
    from tests._helpers.serving_index import config_for_index

    scorer = RerankerSession()
    scorer.session = LockedSession(two_sessions[0])
    reranker = serving_reranker(monkeypatch, scorer)
    assert not reranker.unloaded
    assert worker.unload_unused_cpu_models(0)
    serving = ServingContext(config_for_index(tmp_path / 'index.db'))
    with monkeypatch.context() as faulty:
        faulty.setattr(worker, 'load_unloaded_models', mock.Mock(side_effect=ExecutionQueueLockError('native', 13, 5)))
        serving.prepare_frozen_reads(timeout=60.)
    assert 'its models did not load' in capsys.readouterr().err
    assert reranker.unloaded, 'a frozen search must see that this model cannot score'
    serving.prepare_frozen_reads(timeout=60.)
    serving.close()
    assert not reranker.unloaded


@pytest.fixture
def idle_service():
    from daecore.daemon_process import services

    stop, threads = threading.Event(), []

    def start(seconds):
        threads.append(services.start_idle_model_unload(seconds, stop_event=stop))
        return threads[-1]

    yield start
    stop.set()
    for thread in filter(None, threads):
        thread.join(10)
        assert not thread.is_alive()


def test_the_service_unloads_unused_models_by_itself(two_sessions, idle_service):
    held = held_sessions()
    assert idle_service(0) is None, 'zero keeps them loaded'
    idle_service(.5)
    wait_until_released(held)
    assert _count(two_sessions[0], 2) == 2.
    # It goes on looking after the first time.
    wait_until_released(held_sessions())


@pytest.mark.parametrize('reason', ['gpu profile', 'maintenance'])
def test_the_service_keeps_models_that_something_else_needs(two_sessions, monkeypatch, idle_service, reason):
    from daecore.daemon import quiescence
    from daecore.inference import profile

    held, unused_for, looks = held_sessions(), worker.cpu_models_unused_for, threading.Semaphore(0)
    monkeypatch.setattr(worker, 'cpu_models_unused_for', lambda: (looks.release(), unused_for())[1])
    if reason == 'gpu profile':
        cuda = SimpleNamespace(profile=profile.profile_for_mode('cuda'))
        monkeypatch.setattr(profile, 'active_profile', lambda: cuda)
    else:
        quiescence.get_quiescence_controller().request_quiescence('an update is about to begin')
    idle_service(.1)
    # The last look has begun, so every earlier one has decided. At least one of them found the models due.
    assert all(looks.acquire(timeout=10) for _ in range(6))
    assert held_sessions() == held
