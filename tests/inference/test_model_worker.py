"""Native model failures stay outside the daemon process."""
from __future__ import annotations

import os
import sys
import threading
import time
from contextlib import contextmanager
from functools import partial
from multiprocessing import get_context
from types import SimpleNamespace

import pytest

from daecore.inference import execution
from daecore.inference.sessions import model_worker as worker


@pytest.mark.skipif(os.name != 'nt', reason='Windows worker creation flags')
def test_worker_start_uses_windowless_spawn_policy(monkeypatch):
    import _winapi
    import subprocess

    events = []
    def start(*args):
        events.append(args[5])
        raise OSError('mocked worker start')

    monkeypatch.setattr(_winapi, 'CreateProcess', start)
    client = worker._WorkerClient(worker_main=worker._worker_main)
    with pytest.raises(worker.ModelWorkerError, match='mocked worker start'):
        client._start_locked(deadline=time.perf_counter() + 1)
    assert events == [subprocess.CREATE_NO_WINDOW]


def test_worker_failure_uses_connection_with_missing_standard_streams(monkeypatch):
    from unittest.mock import Mock

    connection = Mock()
    connection.recv.side_effect = [
        {'request_id': 1, 'operation': 'unknown-operation', 'admission': None},
        EOFError(),
    ]
    with monkeypatch.context() as child:
        child.setattr(sys, 'stdout', None)
        child.setattr(sys, 'stderr', None)
        worker._worker_main(connection)
    ready, failure = [call.args[0] for call in connection.send.call_args_list]
    assert ready == {'kind': 'ready'}
    assert failure['ok'] is False
    assert failure['error_type'] == 'ValueError'
    # The protocol refuses any request without a dispatch ticket first.
    assert failure['detail'] == 'native execution requires a dispatch ticket'
    connection.close.assert_called_once()


@pytest.fixture
def identity_model(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node('Identity', ['input'], ['output'])],
        'provider-boundary',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 9
    path = tmp_path / 'identity.onnx'
    onnx.save(model, path)
    return path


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
        worker.reset_model_workers_for_tests()


def test_a_native_failure_in_the_worker_is_typed_with_its_cause(identity_model, monkeypatch):
    import numpy as np
    from onnxruntime.capi.onnxruntime_pybind11_state import EPFail

    sessions = {}
    worker._handle_worker_request({
        'request_id': 1, 'operation': 'create_session', 'session_id': 's',
        'model_path': str(identity_model.resolve()), 'providers': ['CPUExecutionProvider'],
        'options': {'disable_cpu_fallback': False, 'log_severity_level': 3, 'intra_op_threads': 1},
        'geometry': None,
    }, sessions=sessions)
    run = {'request_id': 2, 'operation': 'run_session', 'session_id': 's', 'output_names': None,
           'feeds': {'input': np.array([7], dtype=np.float32)}, 'final_batch': True}
    np.testing.assert_array_equal(worker._handle_worker_request(run, sessions=sessions)['outputs'][0], [7])

    class FailedBackend:
        @staticmethod
        def run(*_args):
            raise EPFail('injected native provider failure')

    # Keep ORT's real Python run/retry boundary. If its independent fallback
    # is enabled, it reconstructs CPU and returns success instead of raising.
    monkeypatch.setattr(sessions['s'].session._session, '_sess', FailedBackend())
    with pytest.raises(worker.AcceleratorError, match='injected native provider failure') as caught:
        worker._handle_worker_request(run, sessions=sessions)
    assert isinstance(caught.value.__cause__, EPFail)
    assert caught.value.provider == 'CPUExecutionProvider'


@pytest.mark.parametrize('provider', ['CUDAExecutionProvider', 'WebGpuExecutionProvider', 'CPUExecutionProvider'])
def test_losing_a_worker_invalidates_its_sessions_whatever_their_provider(provider):
    assert worker.needs_session_rebuild(worker.ModelWorkerCrashed(exit_code=1, operation='run_session'), provider)


def test_worker_rejects_cpu_session_before_registering_it(tmp_path, monkeypatch):
    model = tmp_path / 'model.onnx'
    model.write_bytes(b'constructor-double')

    class CpuSession:
        def disable_fallback(self):
            self.fallback_disabled = True

        @staticmethod
        def get_providers():
            return ['CPUExecutionProvider']

    session = CpuSession()
    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace(InferenceSession=lambda *_a, **_k: session))
    monkeypatch.setattr(worker, '_build_session_options', lambda _options, _providers: None)
    sessions = {}
    with pytest.raises(RuntimeError, match='CUDAExecutionProvider did not load'):
        worker._handle_worker_request(
            {'request_id': 1, 'operation': 'create_session', 'session_id': 's',
             'model_path': str(model.resolve()), 'providers': ['CUDAExecutionProvider', 'CPUExecutionProvider'],
             'options': {}, 'geometry': None},
            sessions=sessions,
        )
    assert session.fallback_disabled
    assert sessions == {}


def _crash_after_ready(connection) -> None:
    connection.send({"kind": "ready"})
    connection.recv()
    os._exit(37)


def _hang_after_ready(connection, *, started=None) -> None:
    connection.send({"kind": "ready"})
    connection.recv()
    if started is not None:
        started.set()
    time.sleep(60.0)


def _echo_after_ready(connection) -> None:
    connection.send({"kind": "ready"})
    while True:
        message = connection.recv()
        if message.get("operation") == "shutdown":
            return
        connection.send({
            "request_id": message["request_id"],
            "ok": True,
            "admission_wait": 0.,
            "hold_seconds": 0., "admission_seconds": 0.,
            "result": message["operation"],
        })


@pytest.mark.parametrize('disconnect_at', ['receive', 'send'])
def test_worker_exits_cleanly_when_parent_socket_is_reset(monkeypatch, disconnect_at):
    class Connection:
        closed = False
        sends = 0

        def send(self, payload):
            self.sends += 1
            if self.sends > 1:
                raise ConnectionResetError('parent exited')

        def recv(self):
            if disconnect_at == 'receive':
                raise ConnectionResetError('parent exited')
            return {'request_id': 1}

        def close(self):
            self.closed = True

    connection = Connection()
    monkeypatch.setattr(worker, '_handle_worker_request', lambda *a, **kw: None)
    worker._worker_main(connection)
    assert connection.closed and connection.sends == (1 if disconnect_at == 'receive' else 2)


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
    handle = worker._handle_worker_request
    resident = SimpleNamespace(provider='WebGpuExecutionProvider', session=SimpleNamespace(
        device_memory=lambda: MEMORY_BUDGET.observe('WebGpuExecutionProvider')))
    worker._handle_worker_request = lambda message, **kwargs: handle(message, sessions={'s': resident})
    worker._worker_main(connection)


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
        proxy = object.__new__(worker.WorkerSession)
        proxy._worker = client
        proxy._rebuild_required = False
        proxy._finalizer = SimpleNamespace(alive=True)
        proxy._session_id = 's'
        proxy._generation = generation
        proxy._state_lock = threading.RLock()
        proxy._operation_timeout_sec = 5.0
        proxy._requested_providers = ['WebGpuExecutionProvider']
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


def test_capacity_for_a_model_the_worker_does_not_hold_is_read_in_the_worker(monkeypatch, tmp_path):
    """The restore probe reads the executor's device and the model's cost
    there, and never starts a worker of its own."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    model = tmp_path / 'bundle' / 'model.onnx'
    model.parent.mkdir()
    model.write_bytes(b'graph' * 100)
    client = worker._WorkerClient(worker_main=_memory_after_ready, start_timeout_sec=5.0)
    monkeypatch.setattr(worker, '_GPU_WORKER', client)
    try:
        with pytest.raises(worker.ModelWorkerCrashed):
            worker.device_capacity('CUDAExecutionProvider', model)
        assert client._process is None
        client._start_locked(deadline=time.perf_counter() + 5)
        reading, estimate = worker.device_capacity('CUDAExecutionProvider', model)
        assert int(reading.adapter) == client._process.pid != os.getpid()
        assert reading.known and reading.daecore_bytes == 5000
        assert estimate == model.stat().st_size, 'an unlearned model is estimated at its staged size'
    finally:
        client.shutdown()


@pytest.mark.parametrize('change', [
    {'surprise': True}, {'provider': ''}, {'model_path': 'model.onnx'},
])
def test_capacity_probe_rejects_a_malformed_request_before_reading(monkeypatch, tmp_path, change):
    from daecore.inference.memory_budget import MEMORY_BUDGET

    monkeypatch.setattr(MEMORY_BUDGET, 'observe', lambda *_args, **_kwargs: pytest.fail('read before validation'))
    message = {'request_id': 1, 'operation': 'device_capacity',
               'provider': 'CUDAExecutionProvider', 'model_path': str((tmp_path / 'model.onnx').resolve())}
    with pytest.raises(ValueError):
        worker._handle_worker_request({**message, **change}, sessions={})


def test_native_child_crash_becomes_a_parent_exception() -> None:
    client = worker._WorkerClient(
        worker_main=_crash_after_ready,
        start_timeout_sec=5.0,
    )
    try:
        with pytest.raises(worker.ModelWorkerCrashed) as exc_info:
            client.request(
                "run_session",
                {},
                timeout_sec=5.0,
                start=True,
            )
    finally:
        client.shutdown()

    assert exc_info.value.operation == "run_session"
    assert exc_info.value.exit_code == 37


def test_unresponsive_child_is_terminated_at_an_explicit_boundary() -> None:
    client = worker._WorkerClient(
        worker_main=_hang_after_ready,
        start_timeout_sec=5.0,
    )
    try:
        # Start first so the operation deadline tests a hung native call,
        # independently of Windows process startup time.
        client._start_locked(deadline=time.perf_counter() + 5.)
        with pytest.raises(worker.ModelWorkerError) as caught:
            client.request(
                "embed",
                {},
                timeout_sec=0.05,
                start=True,
            )
        assert caught.value.code == 'gpu_execution_timeout'
    finally:
        client.shutdown()


def test_stale_proxy_does_not_discard_the_restarted_worker() -> None:
    client = worker._WorkerClient(
        worker_main=_echo_after_ready,
        start_timeout_sec=5.0,
    )
    try:
        _result, generation = client.request(
            "first",
            {},
            timeout_sec=5.0,
            start=True,
        )
        process = client._process
        client._generation += 1

        with pytest.raises(worker.ModelWorkerCrashed):
            client.request(
                "stale",
                {},
                timeout_sec=5.0,
                start=False,
                generation=generation,
            )

        assert client._process is process
        assert process is not None and process.is_alive()
    finally:
        client.shutdown()


def test_worker_arms_read_only_models_before_publication(monkeypatch) -> None:
    calls = []

    class _Connection:
        def send(self, payload):
            calls.append(("send", payload))

        @staticmethod
        def recv():
            raise EOFError

        def close(self):
            calls.append(("close", None))

    monkeypatch.setattr(
        "daecore.inference.model.assets.enforce_read_only_model_opens",
        lambda: calls.append(("read-only", None)),
    )

    worker._worker_main(_Connection())

    assert calls[:2] == [
        ("read-only", None),
        ("send", {"kind": "ready"}),
    ]
    assert calls[-1] == ("close", None)


@pytest.mark.parametrize('ticket', [None, 'unregistered'])
def test_worker_refuses_native_work_without_an_admitted_ticket(monkeypatch, ticket):
    native_calls = []
    monkeypatch.setattr(worker, '_handle_worker_request', lambda *args, **kwargs: native_calls.append(args))
    responses = []
    messages = iter([{'request_id': 1,
                      'operation': 'run_session', 'ticket': ticket, 'admission': None}])

    class Connection:
        def send(self, response):
            responses.append(response)

        def recv(self):
            try:
                return next(messages)
            except StopIteration as exc:
                raise EOFError from exc

        def close(self):
            pass

    worker._worker_main(Connection())
    assert not native_calls
    assert responses[-1]['ok'] is False


@pytest.mark.parametrize('limits', [
    {}, {'admission': True}, {'admission': {}},
    {'admission': {'deadline': None}},
    {'admission': {'deadline': None, 'wait_remaining': .1}},
    *({'admission': {'deadline': None, 'wait_remaining': value, 'wait_policy': 'allowance'}}
      for value in [-1, True, float('nan'), float('inf'), 10 ** 400]),
    {'admission': {'deadline': False, 'wait_remaining': .1, 'wait_policy': 'allowance'}},
    *({'admission': {'deadline': None, 'wait_remaining': .1, 'wait_policy': policy}}
      for policy in ['eventually', None, ['never']]),
    {'admission': {'deadline': None, 'wait_remaining': .1, 'wait_policy': 'allowance', 'unknown': 1}},
])
def test_worker_rejects_invalid_admission_limits_before_native_work(monkeypatch, limits):
    from unittest.mock import Mock

    calls = []
    monkeypatch.setattr(worker, '_handle_worker_request', lambda *args, **kwargs: calls.append(args))
    with execution.MODEL_SCHEDULER.dispatch() as ticket:
        connection = Mock()
        connection.recv.side_effect = [
            {'request_id': 1,
             'operation': 'run_session', 'ticket': ticket.identity, **limits},
            EOFError(),
        ]
        worker._worker_main(connection)
        response = connection.send.call_args_list[-1].args[0]
        assert not calls and response['ok'] is False
        assert response['error_type'] == 'ValueError' and 'admission' in response['detail']
        assert response['admission_wait'] == 0.


def _invalid_admission_wait_after_ready(connection):
    connection.send({'kind': 'ready'})
    message = connection.recv()
    connection.send({'request_id': message['request_id'],
                     'ok': True, 'result': None, 'admission_wait': 0., 'hold_seconds': 0., 'admission_seconds': 0.,
                     message['bad_field']: message['bad_value']})
    connection.recv()  # stay alive until the parent retires the invalid owner


@pytest.mark.parametrize('field, spent', [
    *(('admission_wait', value) for value in [None, -1, True, float('nan'), float('inf'), 10 ** 400, .2]),
    # Elapsed admission may exceed the allowance, but never be malformed.
    *(('admission_seconds', value) for value in [None, -1, True, float('nan'), float('inf'), 10 ** 400]),
])
def test_parent_rejects_invalid_worker_wait_accounting(field, spent):
    from daecore.inference.execution import inference_request

    client = worker._WorkerClient(worker_main=_invalid_admission_wait_after_ready)
    try:
        client._start_locked(deadline=time.perf_counter() + 5)
        child = client._process
        with inference_request(deadline=time.perf_counter() + 5) as budget:
            budget.wait_remaining = .1
            with pytest.raises(worker.ModelWorkerError, match='invalid admission wait'):
                client.request('run', {'bad_field': field, 'bad_value': spent}, timeout_sec=5, start=False)
        child.join(2)
        assert not child.is_alive()
        assert execution.MODEL_SCHEDULER.snapshot()['active'] is None
    finally:
        client.shutdown()


def test_worker_session_options_preserve_thread_and_fallback_policy(
    monkeypatch,
) -> None:
    class _Options:
        def __init__(self):
            self.entries = {}
            self.enable_mem_pattern = True
            self.execution_mode = None

        def add_session_config_entry(self, name, value):
            self.entries[name] = value

    monkeypatch.setitem(
        sys.modules,
        'onnxruntime',
        SimpleNamespace(SessionOptions=_Options, ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL='sequential')),
    )

    options = worker._build_session_options({
        "disable_cpu_fallback": True,
        "log_severity_level": 3,
        "intra_op_threads": 2,
    }, ['WebGpuExecutionProvider'])

    assert options.intra_op_num_threads == 2
    assert options.log_severity_level == 3
    assert options.entries == {
        "session.disable_cpu_ep_fallback": "1",
        "session.intra_op.allow_spinning": "0",
        "session.inter_op.allow_spinning": "0",
    }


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


def test_protocol_rejects_unknown_fields_before_native_execution() -> None:
    with pytest.raises(ValueError, match="unexpected fields"):
        worker._handle_worker_request(
            {
                "request_id": 1,
                "operation": "run_session",
                "session_id": "session",
                "output_names": None,
                "feeds": {},
                "surprise": True,
            },
            sessions={"session": object()},

        )


def test_worker_applies_the_required_final_batch_marker_before_native_execution():
    from daecore.inference.execution import final_inference_batch

    seen = []
    session = SimpleNamespace(
        run=lambda *_args: seen.append(final_inference_batch()) or ['scores'],
        last_run_seconds=.01,
    )
    sessions = {'session': SimpleNamespace(session=session, provider='CUDAExecutionProvider', plan=None)}
    message = {'request_id': 1, 'operation': 'run_session',
               'session_id': 'session', 'output_names': None, 'feeds': {}}
    with pytest.raises(ValueError, match='unexpected fields'):
        worker._handle_worker_request(message, sessions=sessions)
    for value in (None, 0, 1, 'false'):
        with pytest.raises(ValueError, match='must be a boolean'):
            worker._handle_worker_request(dict(message, final_batch=value), sessions=sessions)
    assert seen == []
    for value in (False, True):
        assert worker._handle_worker_request(dict(message, final_batch=value), sessions=sessions) == {
            'outputs': ['scores'], 'native_seconds': .01,
        }
        assert final_inference_batch() is True
    assert seen == [False, True]


def _stuck_before_read(connection):
    connection.send({'kind': 'ready'})
    time.sleep(60)


def test_deadline_also_interrupts_a_pipe_send_and_allows_a_fresh_worker():
    import gc

    client = worker._WorkerClient(worker_main=_stuck_before_read, start_timeout_sec=5.)
    try:
        client._start_locked(deadline=time.perf_counter() + 5)
        child = client._process
        with pytest.raises(worker.ModelWorkerError) as caught:
            client.request('run_session', {'large_feed': bytes(2 << 20)}, timeout_sec=.05, start=False)
        assert caught.value.code == 'gpu_execution_timeout'
        child.join(timeout=2)
        assert not child.is_alive()
        client._worker_main = _echo_after_ready
        result, _ = client.request('recovered', {}, timeout_sec=5., start=True)
        assert result == 'recovered' and client._process.pid != child.pid
    finally:
        client.shutdown()
    # Collect the failed send and its retained traceback. Merely observing
    # the timeout missed a later native crash in interrupted Windows pipe I/O.
    del client, caught
    gc.collect()


def _release_order_after_ready(connection):
    connection.send({'kind': 'ready'})
    operations = []
    while True:
        message = connection.recv()
        if message['operation'] == 'shutdown':
            return
        operations.append(message['operation'])
        connection.send({'request_id': message['request_id'],
                         'ok': True, 'result': list(operations), 'admission_wait': 0., 'hold_seconds': 0., 'admission_seconds': 0.})


def test_session_release_survives_an_expired_request_and_precedes_replacement(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from daecore.inference.execution import inference_request

    client = worker._WorkerClient(worker_main=_release_order_after_ready, start_timeout_sec=5.)
    started, allow = threading.Event(), threading.Event()
    drain = client._drain_releases

    def delayed_release():
        started.set()
        assert allow.wait(30)
        drain()

    monkeypatch.setattr(client, '_drain_releases', delayed_release)
    try:
        _, generation = client.request('ready', {}, timeout_sec=5., start=True)
        with inference_request(deadline=time.perf_counter() - 1):
            client.release('release_session', {'session_id': 'released'}, generation=generation)
        assert started.wait(30)
        with ThreadPoolExecutor(max_workers=1) as pool:
            replacement = pool.submit(client.request, 'create_session', {}, timeout_sec=5., start=True)
            time.sleep(.02)
            assert not replacement.done(), 'new allocation must wait for the old allocation to be released'
            allow.set()
            assert replacement.result(timeout=30)[0] == ['ready', 'release_session', 'create_session']
        assert not client._releases
    finally:
        allow.set()
        client.shutdown()


def test_worker_admission_prevents_native_execution_when_memory_drops(monkeypatch, tmp_path):
    from dataclasses import asdict

    import numpy as np
    import onnxruntime as ort

    from daecore.inference.device_memory import DeviceMemory
    from daecore.inference.model.registry import RealizationGeometry

    calls = []
    session = SimpleNamespace(
        run=lambda *a, **kw: calls.append('ran') or [np.array([1.])],
        get_providers=lambda: ['CUDAExecutionProvider'], get_provider_options=lambda: {},
        get_inputs=lambda: [], get_outputs=lambda: [], disable_fallback=lambda: None,
    )
    monkeypatch.setattr(ort, 'InferenceSession', lambda *a, **kw: session)
    monkeypatch.setattr('daecore.inference.memory_budget.device_memory', lambda *a, **kw: None)
    geometry = RealizationGeometry(max_tokens=32, floor_rows=1, max_rows=4, bytes_per_row_token=1, reference_ms_per_row=1,)
    model = tmp_path / 'model.onnx'
    model.touch()
    sessions = {}
    worker._handle_worker_request({
        'request_id': 1, 'operation': 'create_session',
        'session_id': 's', 'model_path': str(model), 'providers': ['CUDAExecutionProvider'],
        'options': {'disable_cpu_fallback': True, 'log_severity_level': 3, 'intra_op_threads': 1},
        'geometry': asdict(geometry),
    }, sessions=sessions)
    message = {'request_id': 1, 'operation': 'run_session',
               'session_id': 's', 'output_names': None, 'feeds': {'input_ids': np.zeros((2, 32), dtype=np.int64)},
               'final_batch': True}
    monkeypatch.setattr('daecore.inference.memory_budget.device_memory',
                        lambda provider, **kw: DeviceMemory(provider, 'device', 100, 100, None, None, ('fixture',)))
    with pytest.raises(worker.AcceleratorError) as caught:
        worker._handle_worker_request(message, sessions=sessions)
    assert caught.value.code == 'gpu_memory_insufficient' and calls == []
    monkeypatch.setattr('daecore.inference.memory_budget.device_memory', lambda *a, **kw: None)
    with pytest.raises(worker.AcceleratorError) as unknown:
        worker._handle_worker_request(message, sessions=sessions)
    assert unknown.value.code == 'gpu_capacity_unknown' and calls == []
    message['feeds']['input_ids'] = np.zeros((1, 32), dtype=np.int64)
    result = worker._handle_worker_request(message, sessions=sessions)
    assert calls == ['ran'] and result['native_seconds'] >= 0
    for feeds in ({'other_input': np.zeros((8, 32))}, {'input_ids': np.zeros(32)}, {'input_ids': []}):
        message['feeds'] = feeds
        with pytest.raises(ValueError, match='two-dimensional input_ids'):
            worker._handle_worker_request(message, sessions=sessions)
    assert calls == ['ran'], 'malformed feeds cannot bypass admission'


def test_worker_loads_cuda_libraries_before_it_builds_a_cuda_session(monkeypatch, tmp_path):
    # Serving builds every CUDA session here, and nowhere else loads the NVIDIA
    # libraries, so without this preload the session fails on a missing DLL.
    from dataclasses import asdict

    import onnxruntime as ort

    from daecore.inference import providers
    from daecore.inference.model.registry import RealizationGeometry

    events = []
    session = SimpleNamespace(
        get_providers=lambda: ['CUDAExecutionProvider'], get_provider_options=lambda: {},
        get_inputs=lambda: [], get_outputs=lambda: [], disable_fallback=lambda: None,
    )
    monkeypatch.setattr(ort, 'preload_dlls', lambda directory=None: events.append('preload'), raising=False)
    monkeypatch.setattr(providers, '_cuda_dlls_preloaded', False)
    monkeypatch.setattr(ort, 'InferenceSession', lambda *a, **kw: events.append('construct') or session)
    monkeypatch.setattr('daecore.inference.memory_budget.device_memory', lambda *a, **kw: None)
    geometry = RealizationGeometry(max_tokens=32, floor_rows=1, max_rows=4, bytes_per_row_token=1, reference_ms_per_row=1)
    model = tmp_path / 'model.onnx'
    model.touch()
    worker._handle_worker_request({
        'request_id': 1, 'operation': 'create_session',
        'session_id': 's', 'model_path': str(model), 'providers': ['CUDAExecutionProvider'],
        'options': {'disable_cpu_fallback': True, 'log_severity_level': 3, 'intra_op_threads': 1},
        'geometry': asdict(geometry),
    }, sessions={})

    assert events == ['preload', 'construct']


def _delayed_after_ready(connection, *, hold=None):
    connection.send({'kind': 'ready'})
    operations = []
    while True:
        message = connection.recv()
        operations.append(message['operation'])
        if hold is not None and message['operation'] in {'run_session', 'create_session'}:
            # Bounded, so a caller that waits for this operation fails instead of hanging.
            hold.wait(10)
        time.sleep(message.get('delay', .25 if message['operation'] == 'session_memory' else 0))
        connection.send({'request_id': message['request_id'],
                         'ok': True, 'result': list(operations), 'admission_wait': 0., 'hold_seconds': 0., 'admission_seconds': 0.})


def test_caller_expiry_preserves_started_work_and_other_resident_sessions():
    from daecore.inference.execution import inference_request

    finish = get_context('spawn').Event()
    client = worker._WorkerClient(worker_main=partial(_delayed_after_ready, hold=finish), start_timeout_sec=5.)
    try:
        _, generation = client.request('resident', {}, timeout_sec=30., start=True)
        process = client._process
        with inference_request(deadline=time.perf_counter() + execution.RESPONSE_RESERVE_SECONDS + 2):
            with pytest.raises(worker.AcceleratorError) as caught:
                client.request('run_session', {}, timeout_sec=30., start=False, provider='CUDAExecutionProvider')
        # The worker holds this operation until `finish`, so the caller came back without it.
        assert caught.value.code == 'gpu_request_deadline' and caught.value.temporary
        assert process.is_alive() and client.generation == generation
        # The same thread's next call cannot reenter the unfinished operation.
        with inference_request(deadline=time.perf_counter() + 5) as budget:
            budget.wait_remaining = 0
            with pytest.raises(worker.AcceleratorError, match='availability-wait'):
                client.request('must-not-run', {}, timeout_sec=2., start=False)
        finish.set()
        result, current = client.request('next', {}, timeout_sec=30., start=False)
        assert result == ['resident', 'run_session', 'next']
        assert current == generation and client._process is process
    finally:
        finish.set()
        client.shutdown()


@contextmanager
def _expire_caller_after(monkeypatch, started):
    """Control caller wait expiry without racing queue or process scheduling."""
    requester, wait = threading.current_thread(), threading.Event.wait

    def expire_started_wait(event, timeout=None):
        if threading.current_thread() is requester and timeout is not None and event is not started:
            assert started.wait(5), 'operation never reached the expiry boundary'
            return False
        return wait(event, timeout)

    with monkeypatch.context() as clock:
        clock.setattr(threading.Event, 'wait', expire_started_wait)
        yield


@pytest.mark.parametrize('frozen', [False, True])
def test_detached_native_stall_still_retires_worker_and_allows_recovery(caplog, monkeypatch, frozen):
    from daecore import read_posture
    from daecore.inference.execution import inference_request

    started = get_context('spawn').Event()
    deadlines = []

    def native_timer(seconds, expire):
        deadlines.append(expire)
        return SimpleNamespace(start=lambda: None, cancel=lambda: None)

    client = worker._WorkerClient(worker_main=partial(_hang_after_ready, started=started), start_timeout_sec=5.)
    try:
        client._start_locked(deadline=time.perf_counter() + 5)
        process, generation = client._process, client.generation
        with _expire_caller_after(monkeypatch, started), monkeypatch.context() as clock, \
                read_posture.bind(object() if frozen else None), \
                inference_request(deadline=time.perf_counter() + 5):
            # Fire the native deadline only after the caller has detached.
            # Elapsed watchdog timing has its own native-hang test above.
            clock.setattr(threading, 'Timer', native_timer)
            with pytest.raises(worker.AcceleratorError, match='request deadline'):
                client.request('run_session', {}, timeout_sec=30., start=False)
        assert process.is_alive()
        assert len(deadlines) == 1
        client._worker_main = _echo_after_ready
        deadlines[0]()
        result, current = client.request('recovered', {}, timeout_sec=2., start=True)
        assert result == 'recovered' and current > generation
        assert not process.is_alive() and client._process.pid != process.pid
        assert ('Detached model work run_session failed' in caplog.text) is not frozen
    finally:
        client.shutdown()


def test_startup_exhaustion_does_not_send_work_or_kill_a_ready_worker(monkeypatch):
    from daecore.inference.execution import inference_request

    client = worker._WorkerClient(worker_main=_echo_after_ready, start_timeout_sec=5.)
    start = client._start_locked
    ready, resume = threading.Event(), threading.Event()

    def late_ready(**kwargs):
        start(deadline=time.perf_counter() + 5)
        ready.set()
        assert resume.wait(5), 'caller did not release completed startup'

    monkeypatch.setattr(client, '_start_locked', late_ready)
    try:
        with _expire_caller_after(monkeypatch, ready), inference_request(deadline=time.perf_counter() + 5):
            with pytest.raises(worker.AcceleratorError) as caught:
                client.request('not-sent', {}, timeout_sec=2., start=True)
        assert caught.value.code == 'gpu_request_deadline'
        assert ready.is_set()
        assert client._request_id == 0 and client._process.is_alive()
        process = client._process
        resume.set()
        assert client.request('next', {}, timeout_sec=5., start=False)[0] == 'next'
        assert client._request_id == 1, 'the abandoned operation must never be sent'
        assert client._process is process
    finally:
        resume.set()
        client.shutdown()


def test_slow_best_effort_probe_returns_unknown_without_retiring_shared_worker():
    from daecore.inference.execution import inference_request

    client = worker._WorkerClient(worker_main=_delayed_after_ready, start_timeout_sec=5.)
    proxy = object.__new__(worker.WorkerSession)
    proxy._worker = client
    proxy._rebuild_required = False
    proxy._finalizer = SimpleNamespace(alive=True)
    proxy._requested_providers = ['CUDAExecutionProvider']
    proxy._state_lock = threading.RLock()
    proxy._operation_timeout_sec = 2.
    proxy._session_id = 'resident'
    try:
        _, proxy._generation = client.request('resident', {}, timeout_sec=2., start=True)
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
        def request(self, operation, payload, *, ticket, **kwargs):
            with MODEL_SCHEDULER.execute(ticket.identity):
                order.append(payload['feeds']['label'])
                return {'outputs': [], 'native_seconds': 0.0}, 1

    proxy = object.__new__(worker.WorkerSession)
    proxy._worker = Client()
    proxy._rebuild_required = False
    proxy._finalizer = SimpleNamespace(alive=True)
    proxy._requested_providers = ['CUDAExecutionProvider']
    proxy._state_lock = threading.RLock()
    proxy._operation_timeout_sec = 2.
    proxy._session_id, proxy._generation = 'shared', 1
    proxy._model_path = 'model'
    proxy._timing = threading.local()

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


def test_abandoned_session_creation_releases_only_its_own_allocation():
    from daecore.inference.execution import inference_request

    finish = get_context('spawn').Event()
    client = worker._WorkerClient(worker_main=partial(_delayed_after_ready, hold=finish), start_timeout_sec=5.)
    try:
        _, generation = client.request('resident', {}, timeout_sec=30., start=True)
        process = client._process
        with inference_request(deadline=time.perf_counter() + execution.RESPONSE_RESERVE_SECONDS + 2):
            with pytest.raises(worker.AcceleratorError) as caught:
                client.request('create_session', {'session_id': 'orphan'}, timeout_sec=30., start=True)
        assert caught.value.code == 'gpu_request_deadline'
        finish.set()
        result, current = client.request('next', {}, timeout_sec=30., start=False)
        assert result == ['resident', 'create_session', 'release_session', 'next']
        assert current == generation and client._process is process
    finally:
        finish.set()
        client.shutdown()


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

    client = worker._WorkerClient(worker_main=_echo_after_ready, start_timeout_sec=5.)
    proxy = object.__new__(worker.WorkerSession)
    proxy._worker = client
    proxy._rebuild_required = False
    proxy._finalizer = SimpleNamespace(alive=True)
    proxy._requested_providers = ['CUDAExecutionProvider']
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
    client = worker._WorkerClient(worker_main=worker._worker_main)
    proxy = object.__new__(worker.WorkerSession)
    proxy._worker = client
    proxy._rebuild_required = False
    proxy._finalizer = SimpleNamespace(alive=True)
    proxy._requested_providers = ['CUDAExecutionProvider']
    proxy._state_lock = threading.RLock()
    proxy._operation_timeout_sec = 1.
    proxy._session_id, proxy._generation = 's', 1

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


@pytest.mark.parametrize('frozen', [False, True])
def test_dispatcher_thread_failure_answers_queued_callers_and_restarts(monkeypatch, caplog, frozen):
    from daecore import read_posture
    client = worker._WorkerClient(worker_main=_echo_after_ready, start_timeout_sec=5.)
    drain = client._drain_calls
    attempts = []

    def fail_once():
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError('unexpected dispatch failure')
        drain()

    monkeypatch.setattr(client, '_drain_calls', fail_once)
    try:
        with read_posture.bind(object() if frozen else None), pytest.raises(
                worker.ModelWorkerError, match='dispatcher stopped'):
            client.request('first', {}, timeout_sec=2., start=True)
        assert client.request('next', {}, timeout_sec=2., start=True)[0] == 'next'
        assert len(attempts) == 2
        assert ('Model worker dispatcher recovered from an unexpected failure' in caplog.text) is not frozen
    finally:
        client.shutdown()


def test_shutdown_terminates_native_work_without_waiting_for_its_full_deadline():
    from concurrent.futures import ThreadPoolExecutor

    client = worker._WorkerClient(worker_main=_hang_after_ready, start_timeout_sec=5.)
    try:
        client._start_locked(deadline=time.perf_counter() + 5)
        process = client._process
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(client.request, 'run_session', {}, timeout_sec=30., start=False)
            deadline = time.perf_counter() + 2
            while client._request_id == 0:
                assert time.perf_counter() < deadline
                time.sleep(.001)
            started = time.perf_counter()
            client.shutdown()
            assert time.perf_counter() - started < 3
            with pytest.raises(worker.ModelWorkerError):
                pending.result(timeout=1)
        assert not process.is_alive()
        client._worker_main = _echo_after_ready
        assert client.request('next', {}, timeout_sec=2., start=True)[0] == 'next'
    finally:
        client.shutdown()


def test_cleanup_thread_start_failure_keeps_the_obligation_and_next_allocation_resumes_it(monkeypatch):
    client = worker._WorkerClient(worker_main=_release_order_after_ready, start_timeout_sec=5.)
    start_thread = threading.Thread.start
    refused = []

    def fail_cleanup_once(thread):
        if thread.name == 'daecore-model-release' and not refused:
            refused.append(True)
            raise RuntimeError('thread resources temporarily unavailable')
        return start_thread(thread)

    try:
        _, generation = client.request('ready', {}, timeout_sec=2., start=True)
        monkeypatch.setattr(threading.Thread, 'start', fail_cleanup_once)
        with pytest.raises(worker.ModelWorkerError, match='obligation remains queued'):
            client.release('release_session', {'session_id': 'old'}, generation=generation)
        assert not client._released.is_set()
        result, _ = client.request('create_session', {}, timeout_sec=2., start=True)
        assert result == ['ready', 'release_session', 'create_session']
        assert client._released.is_set()
    finally:
        client.shutdown()


@pytest.mark.parametrize('frozen', [False, True])
def test_unexpected_release_failure_retires_its_owner_without_stranding_replacements(monkeypatch, caplog, frozen):
    from daecore import read_posture
    client = worker._WorkerClient(worker_main=_echo_after_ready, start_timeout_sec=5.)
    request = client.request

    def fail_release(operation, *args, **kwargs):
        if operation == 'release_session':
            raise RuntimeError('cleanup controller failed')
        return request(operation, *args, **kwargs)

    try:
        _, generation = client.request('ready', {}, timeout_sec=2., start=True)
        old = client._process
        monkeypatch.setattr(client, 'request', fail_release)
        with read_posture.bind(object() if frozen else None):
            client.release('release_session', {'session_id': 'old'}, generation=generation)
        assert client._released.wait(2)
        result, current = client.request('create_session', {}, timeout_sec=2., start=True)
        assert result == 'create_session' and current > generation
        assert not old.is_alive()
        assert ('Model worker dispatcher recovered from an unexpected failure' in caplog.text) is not frozen
    finally:
        client.shutdown()
