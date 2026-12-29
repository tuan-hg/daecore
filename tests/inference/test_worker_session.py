"""The session a caller holds: which process serves it, what it survives and when it is replaced or closed."""
from __future__ import annotations

import os
import threading
import time
from functools import partial
from multiprocessing import get_context
from types import SimpleNamespace

import pytest

from daecore.inference import execution
from daecore.inference.sessions import model_worker as worker
from daecore.inference.sessions import worker_process
from tests._helpers.model_workers import delayed_after_ready, echo_after_ready


def _session_on(client, *, provider='CUDAExecutionProvider', session_id='s', generation=1, seconds=2.):
    """A session its process already serves, without the construction a real one needs."""
    session = object.__new__(worker.WorkerSession)
    session._worker, session._requested_providers, session._model_path = client, [provider], 'model'
    session._session_id, session._generation, session._rebuild_required = session_id, generation, False
    session._finalizer, session._operation_timeout_sec = SimpleNamespace(alive=True), seconds
    session._state_lock, session._timing = threading.RLock(), threading.local()
    return session


@pytest.mark.parametrize('providers', [['UnavailableTestExecutionProvider', 'CPUExecutionProvider'],
                                       ['CPUExecutionProvider', 'CUDAExecutionProvider']])
def test_a_chain_no_worker_runs_is_refused_before_any_worker_starts(identity_model, providers):
    # The CPU worker runs only CPU chains, so it never loads accelerator libraries.
    started = (worker._GPU_WORKER.generation, worker._CPU_WORKER.generation)
    with pytest.raises(ValueError, match='no model worker runs'):
        worker.create_resident_session(identity_model, providers=providers)
    assert (worker._GPU_WORKER.generation, worker._CPU_WORKER.generation) == started


def test_native_vulkan_metadata_round_trips_through_the_worker(identity_model):
    import numpy as np

    from daecore.inference.accelerator import available_provider_names

    if 'WebGpuExecutionProvider' not in available_provider_names():
        pytest.skip('requires the Vulkan runtime')
    session = worker.create_resident_session(
        identity_model, providers=['WebGpuExecutionProvider', 'CPUExecutionProvider'],
    )
    try:
        options = session.get_provider_options()
        assert set(options) == set(session.get_providers())
        options.clear()
        assert session.get_provider_options()  # callers cannot mutate stored metadata
        result = session.run(None, {'input': np.array([7], dtype=np.float32)})
        np.testing.assert_array_equal(result[0], [7])
    finally:
        session.close()
        worker.restart_model_workers()


@pytest.mark.parametrize('provider', ['CUDAExecutionProvider', 'WebGpuExecutionProvider', 'CPUExecutionProvider'])
def test_losing_a_worker_invalidates_its_sessions_whatever_their_provider(provider):
    assert worker.needs_session_rebuild(worker.ModelWorkerCrashed(exit_code=1, operation='run_session'), provider)


def _memory_after_ready(connection) -> None:
    import daecore.inference.device_memory as memory

    def probe(provider, *, max_age_seconds):
        return memory.DeviceMemory(
            provider=provider, adapter=str(os.getpid()), total_bytes=8192,
            device_used_bytes=6000, process_budget_bytes=7000,
            process_used_bytes=5000, sources=(f'age={max_age_seconds}',),
        )

    from daecore.inference.memory_budget import MEMORY_BUDGET
    MEMORY_BUDGET.probe = lambda provider: probe(provider, max_age_seconds=0)
    handle = worker_process.handle_request
    resident = SimpleNamespace(provider='WebGpuExecutionProvider', session=SimpleNamespace(
        device_memory=lambda: MEMORY_BUDGET.observe('WebGpuExecutionProvider')))
    worker_process.handle_request = lambda message, **kwargs: handle(message, sessions={'s': resident})
    worker_process.serve(connection)


@pytest.mark.parametrize('reserve_mb', [0, 1])
def test_memory_budget_is_read_in_the_serving_worker_and_stale_proxies_cannot_reuse_it(monkeypatch, tmp_path, reserve_mb):
    from daecore.config import load_config
    from daecore.inference.memory_budget import pin_gpu_reserve_mb

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_VRAM_RESERVE_MB', '999')
    settings = tmp_path / 'daecore.toml'
    settings.write_bytes(f'schema_version = 2\n[resources]\ngpu_reserve_mb = {reserve_mb}\n'.encode())
    pin_gpu_reserve_mb(load_config().resources.gpu_reserve_mb)
    client = worker._WorkerClient(worker_main=_memory_after_ready, start_timeout_sec=5.0)
    try:
        _, generation = client.request('session_memory', {'session_id': 's'}, timeout_sec=5.0, start=True)
        proxy = _session_on(client, provider='WebGpuExecutionProvider', generation=generation, seconds=5.)
        reading = proxy.device_memory()
        assert int(reading.adapter) == client._process.pid != os.getpid()
        assert reading.daecore_bytes == 5000
        assert reading.reserve_bytes == reserve_mb << 20
        assert reading.available_bytes == (2000 if reserve_mb == 0 else 0)
        reading.admit(reading.available_bytes)
        with pytest.raises(worker.AcceleratorError) as refused:
            reading.admit(reading.available_bytes + 1)
        assert refused.value.code == 'gpu_memory_insufficient'
        assert reading.sources == ('age=0',)
        assert proxy.device_memory().sources == ('age=0',), 'admission reads current worker usage'
        client._generation += 1
        assert proxy.device_memory() is None
        assert client._process.is_alive()
        settings.write_bytes(b'schema_version = 2\n[resources]\ngpu_reserve_mb = 17\n')
        assert load_config().resources.gpu_reserve_mb == 17
        client._process.terminate()
        client._process.join(timeout=5)
        replacement, _ = client.request('session_memory', {'session_id': 's'}, timeout_sec=5.0, start=True)
        assert replacement['reserve_bytes'] == reserve_mb << 20
        assert replacement['available_bytes'] == (2000 if reserve_mb == 0 else 0)
    finally:
        client.shutdown()


@pytest.mark.parametrize('providers', [['WebGpuExecutionProvider', 'CPUExecutionProvider'],
                                       ['CUDAExecutionProvider', 'CPUExecutionProvider'],
                                       ['CPUExecutionProvider']])
def test_every_serving_session_is_a_worker_proxy(monkeypatch, providers) -> None:
    captured = {}
    sentinel = object()

    def create(model_path, **kwargs):
        captured["model_path"] = model_path
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(worker, "WorkerSession", create)

    result = worker.create_resident_session(
        "model.onnx",
        providers=list(providers),
        disable_cpu_fallback=False,
    )

    assert result is sentinel
    assert captured["providers"] == providers


@pytest.mark.parametrize('final', [False, True])
def test_first_session_run_recreates_once_after_a_worker_crash(monkeypatch, tmp_path, final):
    import numpy as np

    from tests.inference._worker_recovery_support import faulting_worker

    ctx = get_context('spawn')
    counts, first_pid = ctx.Array('i', [0, 0, 0]), ctx.Value('i', 0)
    client = worker._WorkerClient(worker_main=partial(faulting_worker, first_pid=first_pid, counts=counts, mode='crash'))
    monkeypatch.setattr(worker, '_GPU_WORKER', client)
    session = worker.WorkerSession(tmp_path / 'model.onnx', providers=['WebGpuExecutionProvider'])
    try:
        with execution.inference_batch(final=final):
            result = session.run(None, {'input_ids': np.ones((1, 32), dtype=np.int64)})
        np.testing.assert_array_equal(result[0], [1])
        assert counts[:] == [2, 2, 2 if final else 0]
        assert client.generation == 2
    finally:
        session.close()
        client.shutdown()


def test_persistent_worker_crash_stops_after_one_replacement(monkeypatch, tmp_path):
    import numpy as np

    from tests.inference._worker_recovery_support import faulting_worker

    ctx = get_context('spawn')
    counts, first_pid = ctx.Array('i', [0, 0]), ctx.Value('i', 0)
    client = worker._WorkerClient(worker_main=partial(faulting_worker, first_pid=first_pid, counts=counts, mode='always_crash'))
    monkeypatch.setattr(worker, '_GPU_WORKER', client)
    session = worker.WorkerSession(tmp_path / 'model.onnx', providers=['WebGpuExecutionProvider'])
    try:
        with pytest.raises(worker.ModelWorkerCrashed) as caught:
            session.run(None, {'input_ids': np.ones((1, 32), dtype=np.int64)})
        assert caught.value.exit_code == 37
        assert counts[:] == [2, 2] and client.generation == 2
        assert client.recovery.snapshot()['failed_recoveries'] == 1
    finally:
        session.close()
        client.shutdown()


def test_slow_best_effort_probe_returns_unknown_without_retiring_shared_worker():
    from daecore.inference.execution import inference_request

    client = worker._WorkerClient(worker_main=delayed_after_ready, start_timeout_sec=5.)
    try:
        _, generation = client.request('resident', {}, timeout_sec=2., start=True)
        proxy = _session_on(client, session_id='resident', generation=generation)
        process = client._process
        with inference_request(deadline=time.perf_counter() + 5) as budget:
            budget.wait_remaining = .03
            assert proxy.device_memory() is None
            assert budget.wait_remaining == 0
        assert process.is_alive()
        result, generation = client.request('next', {}, timeout_sec=2., start=False)
        assert result == ['resident', 'session_memory', 'next']
        assert generation == proxy._generation and client._process is process
    finally:
        client.shutdown()


def test_shared_proxy_registers_interactive_work_before_its_instance_lock():
    from concurrent.futures import ThreadPoolExecutor

    from daecore.inference.execution import MODEL_SCHEDULER, inference_request

    order = []

    class Client:
        unloaded_generation = 0

        def request(self, operation, payload, *, ticket, **kwargs):
            with MODEL_SCHEDULER.execute(ticket.identity):
                order.append(payload['feeds']['label'])
                return {'outputs': [], 'native_seconds': 0.0}, 1

    proxy = _session_on(Client())

    def interactive():
        with inference_request(deadline=time.perf_counter() + 10):
            proxy.run(None, {'label': 'interactive'})

    def queued(count):
        until = time.monotonic() + 2
        while time.monotonic() < until:
            if len(MODEL_SCHEDULER.snapshot()['waiting']) == count:
                return
            time.sleep(.005)
        pytest.fail('shared session hid a waiting batch from the scheduler')

    with ThreadPoolExecutor(max_workers=2) as pool:
        with MODEL_SCHEDULER.dispatch():
            background = pool.submit(proxy.run, None, {'label': 'background'})
            queued(1)
            foreground = pool.submit(interactive)
            queued(2)
        background.result(timeout=5)
        foreground.result(timeout=5)
    assert order == ['interactive', 'background']


def _session_after_ready(connection):
    connection.send({'kind': 'ready'})
    while True:
        try:
            message = connection.recv()
        except (EOFError, OSError):
            return
        operation = message['operation']
        if operation == 'create_session':
            result = {'providers': ['CUDAExecutionProvider'], 'provider_options': {}, 'inputs': [], 'outputs': []}
        elif operation == 'run_session':
            from pathlib import Path
            Path(message['feeds']['started']).write_text('started')
            time.sleep(.25)
            result = {'outputs': [7], 'native_seconds': .25}
        else:
            result = None
        connection.send({'request_id': message['request_id'], 'ok': True,
                         'result': result, 'admission_wait': 0., 'hold_seconds': 0., 'admission_seconds': 0.})


def test_close_survives_expired_deadline_and_preserves_started_native_work(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from daecore.inference.execution import inference_request

    client = worker._WorkerClient(worker_main=_session_after_ready)
    monkeypatch.setattr(worker, '_GPU_WORKER', client)
    session = worker.WorkerSession('model.onnx', providers=['CUDAExecutionProvider'])
    native_started = tmp_path / 'started'
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(session.run, None, {'started': str(native_started)})
            deadline = time.monotonic() + 2
            while not native_started.exists():
                assert time.monotonic() < deadline
                time.sleep(.001)
            with inference_request(deadline=time.perf_counter() - 1):
                session.close()
                assert not session._finalizer.alive
                assert not result.done(), 'logical close waited for native execution'
                with pytest.raises(ValueError, match='closed'):
                    session.device_memory()
            assert result.result(timeout=2) == [7]
        assert client._released.wait(2)
        with pytest.raises(ValueError, match='closed'):
            session.run(None, {})
    finally:
        session.close()
        client.shutdown()


def test_spent_measurement_allowance_still_allows_an_immediately_available_single_row(monkeypatch):
    from daecore.inference.execution import inference_request

    client = worker._WorkerClient(worker_main=echo_after_ready, start_timeout_sec=5.)
    proxy = _session_on(client)
    try:
        client._start_locked(deadline=time.perf_counter() + 5)
        with inference_request(deadline=time.perf_counter() + 5) as budget:
            budget.wait_remaining = 0
            assert proxy.device_memory() is None
            # The final worker admission still owns the actual capacity check.
            assert client.request('single-row', {}, timeout_sec=5., start=False)[0] == 'single-row'
    finally:
        client.shutdown()


@pytest.mark.parametrize('code', ['gpu_worker_failed', 'gpu_execution_timeout', 'gpu_provider_failed',
                                 'gpu_request_deadline', 'gpu_queue_timeout', 'gpu_availability_timeout'])
def test_memory_probe_faults_are_unknown_until_the_execution_owner_handles_them(monkeypatch, code):
    client = worker._WorkerClient(worker_main=worker_process.serve)
    proxy = _session_on(client)

    def fail(*args, **kwargs):
        raise worker.AcceleratorError(code)

    monkeypatch.setattr(client, 'request', fail)
    assert proxy.device_memory() is None


def test_close_during_recovery_releases_the_unpublished_replacement(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np

    from tests.inference._worker_recovery_support import faulting_worker

    ctx = get_context('spawn')
    entered, finish = ctx.Event(), ctx.Event()
    counts, first_pid = ctx.Array('i', [0, 0]), ctx.Value('i', 0)
    client = worker._WorkerClient(worker_main=partial(faulting_worker, first_pid=first_pid, counts=counts,
        mode='fatal', create_entered=entered, create_release=finish))
    monkeypatch.setattr(worker, '_GPU_WORKER', client)
    session = worker.WorkerSession(tmp_path / 'model.onnx', providers=['CUDAExecutionProvider'])
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(session.run, None, {'input_ids': np.ones((1, 32), dtype=np.int64)})
            assert entered.wait(5)
            session.close()
            finish.set()
            with pytest.raises(ValueError, match='closed during construction'):
                result.result(timeout=5)
        assert client._released.wait(3)
        assert client.request('resident_count', {}, timeout_sec=3, start=False)[0] == 0
        assert counts[0] == 2
    finally:
        finish.set()
        session.close()
        client.shutdown()


@pytest.mark.parametrize('metadata', [{}, {'providers': [], 'provider_options': [], 'inputs': [], 'outputs': []},
                                     dict(providers=['CUDAExecutionProvider'], provider_options={}, inputs=[],
                                          outputs=[], scorer='unregistered'),
                                     dict(providers=['CPUExecutionProvider'], provider_options={}, inputs=[],
                                          outputs=[], scorer='ettin-cuda-v1'),
                                     dict(providers=['CUDAExecutionProvider'], provider_options={}, inputs=[],
                                          outputs=[], scorer='ettin-vulkan-v1'),
                                     {'providers': [], 'provider_options': {}, 'inputs': [{}], 'outputs': []}])
def test_bad_creation_metadata_releases_the_allocation(monkeypatch, tmp_path, metadata):
    from tests.inference._worker_recovery_support import faulting_worker

    ctx = get_context('spawn')
    counts, first_pid = ctx.Array('i', [0, 0]), ctx.Value('i', 0)
    client = worker._WorkerClient(worker_main=partial(faulting_worker, first_pid=first_pid, counts=counts,
                                                     mode='healthy', metadata=metadata))
    monkeypatch.setattr(worker, '_GPU_WORKER', client)
    try:
        with pytest.raises(worker.ModelWorkerError, match='invalid session metadata') as caught:
            worker.WorkerSession(tmp_path / 'model.onnx', providers=['CUDAExecutionProvider'])
        assert caught.value.fault_kind == 'non_retryable'
        assert client._released.wait(3)
        assert client.request('resident_count', {}, timeout_sec=3, start=False)[0] == 0
        assert counts[0] == 1
    finally:
        client.shutdown()
