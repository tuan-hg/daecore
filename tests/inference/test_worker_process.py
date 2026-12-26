"""The program inside a model process, called directly: what it refuses, reports and hands to the runtime."""
from __future__ import annotations

import ctypes
import sys
import time
from types import SimpleNamespace

import pytest

from daecore import freed_memory
from daecore.inference import execution
from daecore.inference.failures import AcceleratorError
from daecore.inference.sessions import model_worker, worker_process
from tests._helpers.model_workers import leaves_freed_memory, loads_a_gpu_model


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
        worker_process.serve(connection)
    ready, failure = [call.args[0] for call in connection.send.call_args_list]
    assert ready == {'kind': 'ready'}
    assert failure['ok'] is False
    assert failure['error_type'] == 'ValueError'
    # The protocol refuses any request without a dispatch ticket first.
    assert failure['detail'] == 'native execution requires a dispatch ticket'
    connection.close.assert_called_once()


def test_a_native_failure_in_the_worker_is_typed_with_its_cause(identity_model, monkeypatch):
    import numpy as np
    from onnxruntime.capi.onnxruntime_pybind11_state import EPFail

    sessions = {}
    worker_process.handle_request({
        'request_id': 1, 'operation': 'create_session', 'session_id': 's',
        'model_path': str(identity_model.resolve()), 'providers': ['CPUExecutionProvider'],
        'options': {'disable_cpu_fallback': False, 'intra_op_threads': 1},
        'geometry': None,
    }, sessions=sessions)
    run = {'request_id': 2, 'operation': 'run_session', 'session_id': 's', 'output_names': None,
           'feeds': {'input': np.array([7], dtype=np.float32)}, 'final_batch': True}
    np.testing.assert_array_equal(worker_process.handle_request(run, sessions=sessions)['outputs'][0], [7])

    class FailedBackend:
        @staticmethod
        def run(*_args):
            raise EPFail('injected native provider failure')

    # Keep ORT's real Python run/retry boundary. If its independent fallback
    # is enabled, it reconstructs CPU and returns success instead of raising.
    monkeypatch.setattr(sessions['s'].session._session, '_sess', FailedBackend())
    with pytest.raises(AcceleratorError, match='injected native provider failure') as caught:
        worker_process.handle_request(run, sessions=sessions)
    assert isinstance(caught.value.__cause__, EPFail)
    assert caught.value.provider == 'CPUExecutionProvider'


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
    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace(
        InferenceSession=lambda *_a, **_k: session, disable_telemetry_events=lambda: None))
    monkeypatch.setattr(worker_process, 'native_options', lambda _options: None)
    sessions = {}
    with pytest.raises(RuntimeError, match='CUDAExecutionProvider did not load'):
        worker_process.handle_request(
            {'request_id': 1, 'operation': 'create_session', 'session_id': 's',
             'model_path': str(model.resolve()), 'providers': ['CUDAExecutionProvider', 'CPUExecutionProvider'],
             'options': {}, 'geometry': None},
            sessions=sessions,
        )
    assert session.fallback_disabled
    assert sessions == {}


@pytest.mark.parametrize('disconnect_at', ['receive', 'send'])
def test_worker_exits_cleanly_when_parent_socket_is_reset(monkeypatch, disconnect_at):
    class Connection:
        closed = False
        sends = 0

        def send(self, payload):
            self.sends += 1
            if self.sends > 1:
                raise ConnectionResetError('parent exited')

        def poll(self, _seconds):
            return True

        def recv(self):
            if disconnect_at == 'receive':
                raise ConnectionResetError('parent exited')
            return {'request_id': 1}

        def close(self):
            self.closed = True

    connection = Connection()
    monkeypatch.setattr(worker_process, 'handle_request', lambda *a, **kw: None)
    worker_process.serve(connection)
    assert connection.closed and connection.sends == (1 if disconnect_at == 'receive' else 2)


def test_worker_arms_read_only_models_before_publication(monkeypatch) -> None:
    calls = []

    class _Connection:
        def send(self, payload):
            calls.append(("send", payload))

        @staticmethod
        def poll(_seconds):
            return True

        @staticmethod
        def recv():
            raise EOFError

        def close(self):
            calls.append(("close", None))

    monkeypatch.setattr(
        "daecore.inference.model.assets.enforce_read_only_model_opens",
        lambda: calls.append(("read-only", None)),
    )

    worker_process.serve(_Connection())

    assert calls[:2] == [
        ("read-only", None),
        ("send", {"kind": "ready"}),
    ]
    assert calls[-1] == ("close", None)


@pytest.mark.parametrize('ticket', [None, 'unregistered'])
def test_worker_refuses_native_work_without_an_admitted_ticket(monkeypatch, ticket):
    native_calls = []
    monkeypatch.setattr(worker_process, 'handle_request', lambda *args, **kwargs: native_calls.append(args))
    responses = []
    messages = iter([{'request_id': 1,
                      'operation': 'run_session', 'ticket': ticket, 'admission': None}])

    class Connection:
        def send(self, response):
            responses.append(response)

        def poll(self, _seconds):
            return True

        def recv(self):
            try:
                return next(messages)
            except StopIteration as exc:
                raise EOFError from exc

        def close(self):
            pass

    worker_process.serve(Connection())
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
    monkeypatch.setattr(worker_process, 'handle_request', lambda *args, **kwargs: calls.append(args))
    with execution.MODEL_SCHEDULER.dispatch() as ticket:
        connection = Mock()
        connection.recv.side_effect = [
            {'request_id': 1,
             'operation': 'run_session', 'ticket': ticket.identity, **limits},
            EOFError(),
        ]
        worker_process.serve(connection)
        response = connection.send.call_args_list[-1].args[0]
        assert not calls and response['ok'] is False
        assert response['error_type'] == 'ValueError' and 'admission' in response['detail']
        assert response['admission_wait'] == 0.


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
        SimpleNamespace(SessionOptions=_Options, ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL='sequential'),
                        disable_telemetry_events=lambda: None),
    )

    options = worker_process.native_options({
        "disable_cpu_fallback": True,
        "intra_op_threads": 2,
    })

    assert options.intra_op_num_threads == 2
    assert options.entries == {
        "session.disable_cpu_ep_fallback": "1",
        "session.intra_op.allow_spinning": "0",
        "session.inter_op.allow_spinning": "0",
    }


def test_protocol_rejects_unknown_fields_before_native_execution() -> None:
    with pytest.raises(ValueError, match="unexpected fields"):
        worker_process.handle_request(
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
    sessions = {'session': SimpleNamespace(session=session, plan=None, on_gpu=True)}
    message = {'request_id': 1, 'operation': 'run_session',
               'session_id': 'session', 'output_names': None, 'feeds': {}}
    with pytest.raises(ValueError, match='unexpected fields'):
        worker_process.handle_request(message, sessions=sessions)
    for value in (None, 0, 1, 'false'):
        with pytest.raises(ValueError, match='must be a boolean'):
            worker_process.handle_request(dict(message, final_batch=value), sessions=sessions)
    assert seen == []
    for value in (False, True):
        assert worker_process.handle_request(dict(message, final_batch=value), sessions=sessions) == {
            'outputs': ['scores'], 'native_seconds': .01,
        }
        assert final_inference_batch() is True
    assert seen == [False, True]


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
    worker_process.handle_request({
        'request_id': 1, 'operation': 'create_session',
        'session_id': 's', 'model_path': str(model), 'providers': ['CUDAExecutionProvider'],
        'options': {'disable_cpu_fallback': True, 'intra_op_threads': 1},
        'geometry': asdict(geometry),
    }, sessions=sessions)
    message = {'request_id': 1, 'operation': 'run_session',
               'session_id': 's', 'output_names': None, 'feeds': {'input_ids': np.zeros((2, 32), dtype=np.int64)},
               'final_batch': True}
    monkeypatch.setattr('daecore.inference.memory_budget.device_memory',
                        lambda provider, **kw: DeviceMemory(provider, 'device', 100, 100, None, None, ('fixture',)))
    with pytest.raises(AcceleratorError) as caught:
        worker_process.handle_request(message, sessions=sessions)
    assert caught.value.code == 'gpu_memory_insufficient' and calls == []
    monkeypatch.setattr('daecore.inference.memory_budget.device_memory', lambda *a, **kw: None)
    with pytest.raises(AcceleratorError) as unknown:
        worker_process.handle_request(message, sessions=sessions)
    assert unknown.value.code == 'gpu_capacity_unknown' and calls == []
    message['feeds']['input_ids'] = np.zeros((1, 32), dtype=np.int64)
    result = worker_process.handle_request(message, sessions=sessions)
    assert calls == ['ran'] and result['native_seconds'] >= 0
    for feeds in ({'other_input': np.zeros((8, 32))}, {'input_ids': np.zeros(32)}, {'input_ids': []}):
        message['feeds'] = feeds
        with pytest.raises(ValueError, match='two-dimensional input_ids'):
            worker_process.handle_request(message, sessions=sessions)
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
    worker_process.handle_request({
        'request_id': 1, 'operation': 'create_session',
        'session_id': 's', 'model_path': str(model), 'providers': ['CUDAExecutionProvider'],
        'options': {'disable_cpu_fallback': True, 'intra_op_threads': 1},
        'geometry': asdict(geometry),
    }, sessions={})

    assert events == ['preload', 'construct']


def test_freed_memory_goes_back_in_a_pause_and_not_between_two_batches(monkeypatch):
    steps, arrived = [], iter([True, True, False, True, False])

    class Connection:
        def poll(self, seconds):
            assert seconds == 1
            return next(arrived)

        def recv(self):
            if steps.count('batch') == 4:
                raise EOFError
            return {}

        def send(self, message):
            steps.append(message.get('kind', 'batch'))

        def close(self):
            steps.append('closed')

    monkeypatch.setattr(freed_memory, 'is_kept', lambda: True)
    monkeypatch.setattr(freed_memory, 'give_back', lambda: steps.append('returned'))
    worker_process.serve(Connection())
    assert steps == ['ready', 'batch', 'batch', 'returned', 'batch', 'batch', 'returned', 'closed']


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='Daecore returns freed memory on Linux only')
def test_an_idle_model_process_gives_its_freed_memory_back():
    import psutil

    client = model_worker._WorkerClient(worker_main=leaves_freed_memory)
    try:
        client.request('run_session', {}, timeout_sec=5., start=True)
        process = psutil.Process(client._process.pid)
        held = process.memory_full_info().uss
        until = time.monotonic() + 10
        while process.memory_full_info().uss > held - (64 << 20):
            assert time.monotonic() < until, 'the process still holds what its last batch freed'
            time.sleep(.05)
    finally:
        client.shutdown()


@pytest.fixture
def unloads(monkeypatch):
    """A Windows process and what it was asked to take out of RAM."""
    calls = []
    system = SimpleNamespace(K32EmptyWorkingSet=lambda process: calls.append(ctypes.c_ssize_t(process.value).value))
    monkeypatch.setattr(freed_memory, 'sys', SimpleNamespace(platform='win32'))
    monkeypatch.setattr(freed_memory, 'ctypes', SimpleNamespace(c_void_p=ctypes.c_void_p, WinDLL=lambda _name: system))
    freed_memory.give_back()  # what an earlier test in this process left
    calls.clear()
    return calls


def _sessions_on(monkeypatch, tmp_path, provider):
    """Requests to one process whose models all run on ``provider``."""
    import onnxruntime as ort

    model, sessions = tmp_path / 'model.onnx', {}
    model.touch()
    monkeypatch.setattr('daecore.inference.providers.ensure_cuda_ready', lambda _providers: None)
    monkeypatch.setattr('daecore.inference.memory_budget.device_memory', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(ort, 'InferenceSession', lambda *_args, **_kwargs: SimpleNamespace(
        get_providers=lambda: [provider], get_provider_options=lambda: {}, get_inputs=lambda: [],
        get_outputs=lambda: [], disable_fallback=lambda: None, run=lambda *_args, **_kwargs: []))

    def create(name):
        worker_process.handle_request({
            'request_id': 1, 'operation': 'create_session', 'session_id': name, 'model_path': str(model),
            'providers': [provider], 'options': {'disable_cpu_fallback': False, 'intra_op_threads': 1},
            'geometry': None}, sessions=sessions)

    def run(name):
        worker_process.handle_request({
            'request_id': 2, 'operation': 'run_session', 'session_id': name, 'output_names': None, 'feeds': {},
            'final_batch': True}, sessions=sessions)

    return create, run


def test_each_model_on_a_graphics_card_leaves_unused_pages_once(monkeypatch, tmp_path, unloads):
    # One model is enough: with a full card the other runs on the CPU, and may move to the card later.
    create, run = _sessions_on(monkeypatch, tmp_path, 'CUDAExecutionProvider')
    kept = []
    for work, name in ((create, 'a'), (run, 'a'), (run, 'a'), (create, 'b'), (run, 'b'), (run, 'a'), (run, 'b')):
        work(name)
        kept.append(freed_memory.is_kept())
        freed_memory.give_back()
    assert kept == [False, True, False, False, True, False, False]
    assert unloads == [-1, -1]


def test_a_model_on_the_cpu_keeps_its_pages(monkeypatch, tmp_path, unloads):
    create, run = _sessions_on(monkeypatch, tmp_path, 'CPUExecutionProvider')
    create('a')
    run('a')
    assert not freed_memory.is_kept()
    freed_memory.give_back()
    assert unloads == []


def test_a_refused_unload_is_not_tried_again(monkeypatch, unloads):
    def refused(_process):
        unloads.append('refused')
        raise OSError('access denied')

    monkeypatch.setattr(freed_memory.ctypes, 'WinDLL', lambda _name: SimpleNamespace(K32EmptyWorkingSet=refused))
    freed_memory.expect_unused_pages()
    freed_memory.give_back()
    assert not freed_memory.is_kept()
    freed_memory.give_back()
    assert unloads == ['refused']


@pytest.mark.skipif(sys.platform != 'win32', reason='Only Windows takes unused pages out of RAM on request')
def test_an_idle_model_process_gives_back_what_a_gpu_load_left_and_still_answers():
    import psutil

    client = model_worker._WorkerClient(worker_main=loads_a_gpu_model)
    try:
        held, generation = client.request('run_session', {}, timeout_sec=5., start=True)
        process = psutil.Process(client._process.pid)
        until = time.monotonic() + 10
        while process.memory_full_info().uss > held - (64 << 20):
            assert time.monotonic() < until, 'the process still holds what only the load needed'
            time.sleep(.05)
        after, same = client.request('run_session', {}, timeout_sec=5., start=False)
        assert same == generation and after < held - (64 << 20)
    finally:
        client.shutdown()
