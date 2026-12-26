"""The program inside a model process: it builds, runs, measures and releases sessions for the service."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from daecore import freed_memory
from daecore.inference import execution, onnx_runtime
from daecore.inference.execution import (
    NATIVE_OPERATION_SECONDS,
    inference_batch,
    inference_wait,
    request_scope,
)
from daecore.inference.hardware import CPU_PROVIDER

from ._session_interface import describe
from ._worker_protocol import _decode_worker_admission, _worker_failure

_IDLE_SECONDS = 1.


@dataclass
class _Resident:
    session: Any
    plan: Any
    on_gpu: bool


def serve(connection) -> None:
    """Answer one request at a time until the service closes the connection."""
    from daecore.inference.model.assets import enforce_read_only_model_opens

    sessions: dict[str, _Resident] = {}
    try:
        enforce_read_only_model_opens()
        connection.send({'kind': 'ready'})
        while _serve_next(connection, sessions):
            pass
    finally:
        try:
            if sessions:
                with execution.MODEL_SCHEDULER.hold(operation='worker shutdown', background_timeout=None):
                    onnx_runtime.load()  # While its usage events are on, a closing session records its last runs.
                    sessions.clear()
        finally:
            connection.close()


def _serve_next(connection, sessions) -> bool:
    """Answer one request. False once the service has closed the connection."""
    try:
        # Only in a pause. Between two batches the next one would need the memory again.
        if freed_memory.is_kept() and not connection.poll(_IDLE_SECONDS):
            freed_memory.give_back()
        request = _Request(connection.recv())
    except (EOFError, OSError):
        return False
    response = request.answer(sessions)
    try:
        connection.send(response)
    except (EOFError, OSError):
        return False
    return True


class _Request:
    """One message from the service: its admission, its work and the time both took."""

    def __init__(self, message):
        self._message = message
        # What a failure names until the message has named its own.
        self._provider, self._operation = 'GPU', 'inference'
        self._admission, self._allowance = None, 0.
        self._scope = None
        self._received_at, self._admitted_after = time.perf_counter(), None

    def answer(self, sessions) -> dict[str, Any]:
        request_id = self._message.get('request_id') if isinstance(self._message, dict) else None
        try:
            response = {'request_id': request_id, 'ok': True, 'result': self._perform(sessions)}
        except Exception as exc:  # noqa: BLE001 - the service gets every failure as a typed answer
            response = _worker_failure(request_id, exc, provider=self._provider, operation=self._operation)
        return response | self._cost()

    def _perform(self, sessions):
        self._read_names()
        message, ticket, quiet, self._admission, wait_policy = _decode_worker_admission(self._message)
        self._allowance = 0. if self._admission is None else self._admission.wait_remaining
        cleanup = message.get('operation') == 'release_session'
        # This process does the work, so it holds the model lease and publishes its memory use, never the service.
        with inference_wait(wait_policy), \
                execution.MODEL_SCHEDULER.execute(
                    ticket, cleanup=cleanup, budget=self._admission, quiet=quiet, provider=self._provider,
                    background_timeout=None if cleanup else NATIVE_OPERATION_SECONDS) as self._scope, \
                request_scope(self._admission):
            self._admitted_after = time.perf_counter() - self._received_at
            return handle_request(message, sessions=sessions)

    def _read_names(self) -> None:
        if not isinstance(self._message, dict):
            return
        provider = self._message.pop('execution_provider', 'GPU')
        if not isinstance(provider, str) or not 0 < len(provider) <= 256:
            raise ValueError('invalid native execution provider')
        self._provider = provider
        operation = self._message.get('operation')
        if isinstance(operation, str) and operation:
            self._operation = operation[:256]

    def _cost(self) -> dict[str, Any]:
        scope, admission = self._scope, self._admission
        return {
            'hold_seconds': None if scope is None else scope.hold_seconds,
            'memory_decisions': [] if scope is None else scope.memory_decisions,
            'admission_wait': 0. if admission is None else self._allowance - admission.wait_remaining,
            # A required wait can last longer than the allowance it is charged to.
            'admission_seconds': (time.perf_counter() - self._received_at if self._admitted_after is None
                                  else self._admitted_after),
        }


def _require(met: bool, refusal: str) -> None:
    if not met:
        raise ValueError(refusal)


def native_options(options: dict[str, Any]):
    """The runtime's own options for a session, made from the ones the service sent."""
    from daecore.inference.providers import resident_session_options

    _require(set(options) == {'disable_cpu_fallback', 'intra_op_threads'},
             'Model session options do not match the protocol')
    threads, disable_cpu = options['intra_op_threads'], options['disable_cpu_fallback']
    _require(threads is None or is_count(threads), 'Model worker thread count must be a positive integer or null')
    _require(isinstance(disable_cpu, bool), 'Model worker CPU-fallback policy must be boolean')
    native = resident_session_options(intra_op_threads=threads)
    if disable_cpu:
        native.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
    return native


def is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _is_text_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _is_batch(ids: Any) -> bool:
    import numpy as np

    return isinstance(ids, np.ndarray) and ids.ndim == 2 and min(ids.shape) >= 1


def _checked_model_path(value: Any) -> Path:
    path = Path(str(value))
    _require(path.is_absolute() and path.suffix.casefold() == '.onnx',
             'Model session model path must name an absolute ONNX file')
    if not path.is_file():
        raise FileNotFoundError(f'Model is missing: {path}')
    return path


def _require_lead_provider(session: Any, providers: list[str]) -> None:
    """Refuse a session that runs somewhere else than asked.

    ONNX Runtime can quietly build on the CPU instead, and retry there after a failure. CPU parts inside an
    accelerated session are fine.
    """
    session.disable_fallback()
    actual = list(session.get_providers())
    if actual[:1] != providers[:1]:
        raise RuntimeError(f'Execution provider {providers[0]} did not load as requested; realized providers: {actual}')


def _create_session(message, sessions):
    session_id, providers, options = str(message['session_id']), message['providers'], message['options']
    _require(session_id not in {'', *sessions}, 'Model session id is missing or duplicated')
    model_path = _checked_model_path(message['model_path'])
    _require(_is_text_list(providers) and len(providers) > 0, 'Model worker providers must be a non-empty string list')
    _require(isinstance(options, dict), 'Model session options must be an object')
    sessions[session_id], description = _build(model_path, providers, options, message['geometry'])
    return description


def _build(model_path, providers, options, geometry) -> tuple[_Resident, dict[str, Any]]:
    from daecore.inference.batch_geometry import PAD_MULTIPLE, RealizationGeometry, SessionGeometry
    from daecore.inference.memory_budget import ModelMemory
    from daecore.inference.providers import create_session, ensure_cuda_ready
    from daecore.inference.sessions.locked_session import LockedSession

    ensure_cuda_ready(providers)
    plan = SessionGeometry(RealizationGeometry(**geometry), None) if geometry is not None else None
    memory = ModelMemory(providers[0], model_path)
    with memory.construction(workspace_bytes=plan.geometry.batch_bytes(1, PAD_MULTIPLE) if plan else 0) as capacity:
        if plan is not None:
            plan.observe_budget(capacity)
            memory.arena_limit_bytes = plan.memory_limit_bytes()
        session, scorer = create_session(
            onnx_runtime.load(), model_path, providers, lambda: native_options(options), memory.arena_limit_bytes)
        _require_lead_provider(session, providers)
    if plan is not None:
        plan.session_started()
    description = describe(session, scorer)
    resident = _Resident(LockedSession(session, memory=memory, plan=plan), plan, on_gpu=providers[0] != CPU_PROVIDER)
    return resident, description


def _held(message, sessions) -> _Resident:
    resident = sessions.get(str(message['session_id']))
    if resident is None:
        raise RuntimeError('Model session is no longer available')
    return resident


def _run_session(message, sessions):
    _require(isinstance(message['final_batch'], bool), 'Model worker final batch marker must be a boolean')
    resident = _held(message, sessions)
    names, feeds = message['output_names'], message['feeds']
    _require(names is None or _is_text_list(names), 'Model worker output names must be a string list or null')
    _require(isinstance(feeds, dict) and _is_text_list(list(feeds)), 'Model worker feeds must be a string-keyed object')
    _require(resident.plan is None or _is_batch(feeds.get('input_ids')),
             'registered geometry requires nonempty two-dimensional input_ids')
    # A model on the CPU works from RAM, so its pages stay.
    if resident.on_gpu and resident.session.last_run_seconds is None:
        freed_memory.expect_unused_pages()
    with inference_batch(final=message['final_batch']):
        outputs = resident.session.run(names, feeds)
    return {'outputs': outputs, 'native_seconds': resident.session.last_run_seconds}


def _session_memory(message, sessions):
    reading = _held(message, sessions).session.device_memory()
    return None if reading is None else asdict(reading)


def _release_session(message, sessions):
    resident = sessions.pop(str(message['session_id']), None)
    if resident is not None:
        resident.session.close()


_OPERATIONS = {
    'create_session': (_create_session, {'session_id', 'model_path', 'providers', 'options', 'geometry'}),
    'run_session': (_run_session, {'session_id', 'output_names', 'feeds', 'final_batch'}),
    'session_memory': (_session_memory, {'session_id'}),
    'release_session': (_release_session, {'session_id'}),
}


def handle_request(message: dict[str, Any], *, sessions: dict[str, _Resident]) -> Any:
    operation = message.get('operation')
    _require(is_count(message.get('request_id')), 'Model worker request id must be a positive integer')
    _require(isinstance(operation, str) and operation in _OPERATIONS, f'unknown model worker operation: {operation!r}')
    perform, fields = _OPERATIONS[operation]
    _require(set(message) == fields | {'request_id', 'operation'},
             f'Model worker {operation} request has unexpected fields')
    # Windows may have turned the library's usage events back on since the last request.
    onnx_runtime.load()
    return perform(message, sessions)
