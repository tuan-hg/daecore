"""DirectML native failures stay outside the daemon process."""
from __future__ import annotations

import os
import sys
import time
from types import SimpleNamespace

import pytest

from daecore.inference import directml_worker as worker


def _crash_after_ready(connection) -> None:
    connection.send({"schema": 1, "kind": "ready"})
    connection.recv()
    os._exit(37)


def _hang_after_ready(connection) -> None:
    connection.send({"schema": 1, "kind": "ready"})
    connection.recv()
    time.sleep(60.0)


def _echo_after_ready(connection) -> None:
    connection.send({"schema": 1, "kind": "ready"})
    while True:
        message = connection.recv()
        if message.get("operation") == "shutdown":
            return
        connection.send({
            "schema": 1,
            "request_id": message["request_id"],
            "ok": True,
            "result": message["operation"],
        })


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
            return {"schema": 1, "request_id": 0, "operation": "shutdown"}

        def close(self):
            calls.append(("close", None))

    monkeypatch.setattr(
        "daecore.inference.model.assets.enforce_read_only_model_home",
        lambda: calls.append(("read-only", None)),
    )

    worker._worker_main(_Connection())

    assert calls[:2] == [
        ("read-only", None),
        ("send", {"schema": 1, "kind": "ready"}),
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
        SimpleNamespace(ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL='sequential')),
    )
    monkeypatch.setattr(
        'daecore.inference.providers.resident_session_options',
        lambda **_kwargs: _Options(),
    )

    options = worker._build_session_options({
        "disable_cpu_fallback": True,
        "log_severity_level": 3,
    })

    assert options.enable_mem_pattern is False
    assert options.execution_mode == 'sequential'
    assert options.entries == {"session.disable_cpu_ep_fallback": "1"}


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
                "schema": 1,
                "request_id": 1,
                "operation": "run_session",
                "session_id": "session",
                "output_names": None,
                "feeds": {},
                "surprise": True,
            },
            sessions={"session": object()},
            embedders={},
        )
