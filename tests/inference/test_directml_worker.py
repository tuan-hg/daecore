"""DirectML native failures stay outside the daemon process."""
from __future__ import annotations

import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from daecore.inference import directml_worker as worker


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


def test_native_constructor_refuses_silent_provider_substitution(identity_model):
    with pytest.warns(UserWarning, match='not in available provider names'):
        with pytest.raises(RuntimeError, match='did not load as requested'):
            worker.create_resident_session(
                identity_model,
                providers=['UnavailableTestExecutionProvider', 'CPUExecutionProvider'],
            )


def test_native_directml_metadata_round_trips_through_the_worker(identity_model):
    import numpy as np
    import onnxruntime as ort

    if 'DmlExecutionProvider' not in ort.get_available_providers():
        pytest.skip('requires the DirectML runtime')
    session = worker.create_resident_session(
        identity_model, providers=['DmlExecutionProvider', 'CPUExecutionProvider'],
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
        worker.reset_directml_worker_for_tests()


def test_native_execution_failure_reaches_the_recovery_owner(identity_model, monkeypatch):
    import numpy as np
    from onnxruntime.capi.onnxruntime_pybind11_state import EPFail

    session = worker.create_resident_session(identity_model, providers=['CPUExecutionProvider'])
    np.testing.assert_array_equal(session.run(None, {'input': np.array([7], dtype=np.float32)})[0], [7])

    class FailedBackend:
        @staticmethod
        def run(*_args):
            raise EPFail('injected native provider failure')

    # Keep ORT's real Python run/retry boundary. If its independent fallback
    # is enabled, it reconstructs CPU and returns success instead of raising.
    monkeypatch.setattr(session, '_sess', FailedBackend())
    with pytest.raises(EPFail, match='injected native provider failure'):
        session.run(None, {'input': np.array([7], dtype=np.float32)})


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
    monkeypatch.setattr(worker, '_build_session_options', lambda _options: None)
    sessions = {}
    with pytest.raises(RuntimeError, match='DmlExecutionProvider did not load'):
        worker._handle_worker_request(
            {'schema': worker._PROTOCOL_SCHEMA, 'request_id': 1, 'operation': 'create_session', 'session_id': 's',
             'model_path': str(model.resolve()), 'providers': ['DmlExecutionProvider', 'CPUExecutionProvider'],
             'options': {}},
            sessions=sessions,
        )
    assert session.fallback_disabled
    assert sessions == {}


def _crash_after_ready(connection) -> None:
    connection.send({"schema": worker._PROTOCOL_SCHEMA, "kind": "ready"})
    connection.recv()
    os._exit(37)


def _hang_after_ready(connection) -> None:
    connection.send({"schema": worker._PROTOCOL_SCHEMA, "kind": "ready"})
    connection.recv()
    time.sleep(60.0)


def _echo_after_ready(connection) -> None:
    connection.send({"schema": worker._PROTOCOL_SCHEMA, "kind": "ready"})
    while True:
        message = connection.recv()
        if message.get("operation") == "shutdown":
            return
        connection.send({
            "schema": worker._PROTOCOL_SCHEMA,
            "request_id": message["request_id"],
            "ok": True,
            "result": message["operation"],
        })


def _memory_after_ready(connection) -> None:
    import daecore.inference.device_memory as memory

    def probe(provider, *, max_age_seconds):
        return memory.DeviceMemory(
            provider=provider, adapter=str(os.getpid()), total_bytes=8192,
            device_used_bytes=6000, process_budget_bytes=7000,
            process_used_bytes=5000, sources=(f'age={max_age_seconds}',),
        )

    memory.device_memory = probe
    connection.send({'schema': worker._PROTOCOL_SCHEMA, 'kind': 'ready'})
    while True:
        message = connection.recv()
        if message.get('operation') == 'shutdown':
            return
        result = worker._handle_worker_request(message, sessions={'s': object()})
        connection.send({'schema': worker._PROTOCOL_SCHEMA, 'request_id': message['request_id'], 'ok': True, 'result': result})


def test_memory_budget_is_read_in_the_serving_worker_and_stale_proxies_cannot_reuse_it(monkeypatch):
    client = worker._WorkerClient(worker_main=_memory_after_ready, start_timeout_sec=5.0)
    monkeypatch.setattr(worker, '_CLIENT', client)
    try:
        _, generation = client.request('session_memory', {'session_id': 's', 'fresh': True}, timeout_sec=5.0, start=True)
        proxy = object.__new__(worker.DirectMLSession)
        proxy._session_id = 's'
        proxy._generation = generation
        proxy._state_lock = threading.RLock()
        proxy._operation_timeout_sec = 5.0
        reading = proxy.device_memory(fresh=True)
        assert int(reading.adapter) == client._process.pid != os.getpid()
        assert reading.process_used_bytes == 5000
        assert reading.sources == ('age=0',)
        assert proxy.device_memory().sources == ('age=2.0',)
        client._generation += 1
        assert proxy.device_memory() is None
        assert client._process.is_alive()
    finally:
        client.shutdown()


def test_native_child_crash_becomes_a_parent_exception() -> None:
    client = worker._WorkerClient(
        worker_main=_crash_after_ready,
        start_timeout_sec=5.0,
    )
    try:
        with pytest.raises(worker.DirectMLWorkerCrashed) as exc_info:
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
        with pytest.raises(worker.DirectMLWorkerError, match="timed out"):
            client.request(
                "embed",
                {},
                timeout_sec=0.05,
                start=True,
            )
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

        with pytest.raises(worker.DirectMLWorkerCrashed):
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
            return {"schema": worker._PROTOCOL_SCHEMA, "request_id": 0, "operation": "shutdown"}

        def close(self):
            calls.append(("close", None))

    monkeypatch.setattr(
        "daecore.inference.model.assets.enforce_read_only_model_home",
        lambda: calls.append(("read-only", None)),
    )

    worker._worker_main(_Connection())

    assert calls[:2] == [
        ("read-only", None),
        ("send", {"schema": worker._PROTOCOL_SCHEMA, "kind": "ready"}),
    ]
    assert calls[-1] == ("close", None)


def test_directml_session_options_are_sequential_and_disable_memory_patterns(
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
    })

    assert options.enable_mem_pattern is False
    assert options.execution_mode == 'sequential'
    assert options.entries == {
        "session.disable_cpu_ep_fallback": "1",
        "session.intra_op.allow_spinning": "0",
        "session.inter_op.allow_spinning": "0",
    }


def test_directml_constructor_selects_the_isolated_proxy(monkeypatch) -> None:
    captured = {}
    sentinel = object()

    def create(model_path, **kwargs):
        captured["model_path"] = model_path
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(worker, "DirectMLSession", create)

    result = worker.create_resident_session(
        "model.onnx",
        providers=["DmlExecutionProvider", "CPUExecutionProvider"],
        disable_cpu_fallback=False,
    )

    assert result is sentinel
    assert captured["providers"] == [
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]


def test_first_session_run_recreates_once_after_a_worker_crash(monkeypatch) -> None:
    calls = []

    class _Client:
        def __init__(self):
            self.generation = 0
            self.failed = False

        def request(
            self,
            operation,
            payload,
            *,
            timeout_sec,
            start,
            generation=None,
        ):
            calls.append(operation)
            if operation == "create_session":
                self.generation += 1
                return ({
                    "providers": ["DmlExecutionProvider"],
                    "provider_options": {"DmlExecutionProvider": {}},
                    "inputs": [],
                    "outputs": [],
                }, self.generation)
            if not self.failed:
                self.failed = True
                raise worker.DirectMLWorkerCrashed(
                    exit_code=-1073741819,
                    operation=operation,
                )
            return (["scores"], self.generation)

        def release(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr(worker, "_CLIENT", _Client())
    session = worker.DirectMLSession(
        "model.onnx",
        providers=["DmlExecutionProvider"],
    )

    assert session.run(None, {}) == ["scores"]
    session.close()
    assert calls == [
        "create_session",
        "run_session",
        "create_session",
        "run_session",
    ]


def test_fail_fast_session_surfaces_a_worker_crash_without_recreating(
    monkeypatch,
) -> None:
    calls = []

    class _Client:
        generation = 1

        def request(
            self,
            operation,
            payload,
            *,
            timeout_sec,
            start,
            generation=None,
        ):
            calls.append((operation, timeout_sec, start))
            if operation == "create_session":
                return ({
                    "providers": ["DmlExecutionProvider"],
                    "provider_options": {"DmlExecutionProvider": {}},
                    "inputs": [],
                    "outputs": [],
                }, self.generation)
            raise worker.DirectMLWorkerCrashed(
                exit_code=-1073741819,
                operation=operation,
            )

        def release(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr(worker, "_CLIENT", _Client())
    session = worker.DirectMLSession(
        "model.onnx",
        providers=["DmlExecutionProvider"],
        retry_on_crash=False,
        operation_timeout_sec=10.0,
    )

    with pytest.raises(worker.DirectMLWorkerCrashed):
        session.run(None, {})
    session.close()

    assert calls == [
        ("create_session", 10.0, True),
        ("run_session", 10.0, False),
    ]


def test_protocol_rejects_unknown_fields_before_native_execution() -> None:
    with pytest.raises(ValueError, match="unexpected fields"):
        worker._handle_worker_request(
            {
                "schema": worker._PROTOCOL_SCHEMA,
                "request_id": 1,
                "operation": "run_session",
                "session_id": "session",
                "output_names": None,
                "feeds": {},
                "surprise": True,
            },
            sessions={"session": object()},

        )
