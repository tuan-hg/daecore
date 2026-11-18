"""Crash-contained accelerator model sessions.

Accelerators use native execution providers. An access violation bypasses Python
exception handling, so running it inside the daemon can tear down the MCP
connection mid-call. This module keeps one spawn-based child process as the
only owner of serving GPU sessions. Requests use a private socket connection;
native failure closes that connection and becomes a normal Python exception in the
daemon, where the client's shared recovery owner replaces the session or worker.

CPU stays in-process. The worker is not a second daemon, owns no
authority, persists no content, and exits with its parent.
"""
from __future__ import annotations

import atexit
import math
import threading
import time
import uuid
import weakref
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from daecore import read_posture
from daecore.inference import execution
from daecore.inference.execution import (
    GPU_PROVIDERS,
    NATIVE_OPERATION_SECONDS,
    final_inference_batch,
    inference_batch,
    inference_wait,
    request_budget,
    request_lock,
    request_scope,
)
from daecore.inference.failures import AcceleratorError, FailureEvidence, is_capacity_refusal

from ._accelerator_client import _WorkerClient
from ._accelerator_protocol import (
    AcceleratorWorkerCrashed,
    AcceleratorWorkerError,
    _decode_worker_admission,
    _worker_failure,
)
from ._recovery import adequate_minimum, recoverable


def needs_session_rebuild(exc: BaseException, provider: str) -> bool:
    """Worker loss invalidates proxies; Vulkan OOM also rebuilds sessions."""
    if provider not in GPU_PROVIDERS:
        return False
    if isinstance(exc, AcceleratorWorkerCrashed) or isinstance(exc, AcceleratorError) and exc.worker_invalid:
        return True
    preflight = isinstance(exc, AcceleratorError) and exc.preflight_refusal
    return provider == 'WebGpuExecutionProvider' and is_capacity_refusal(exc) and not preflight


@dataclass(frozen=True, slots=True)
class _NodeArg:
    name: str
    shape: list[int | str | None]
    type: str


@dataclass
class _Resident:
    session: Any
    provider: str
    plan: Any


def _plain_shape(shape: Any) -> list[int | str | None]:
    values = list(shape) if isinstance(shape, list | tuple) else []
    return [
        value
        if value is None or isinstance(value, int | str)
        else str(value)
        for value in values
    ]


def _session_metadata(session: Any) -> dict[str, Any]:
    def nodes(values) -> list[dict[str, Any]]:
        return [
            {
                "name": str(node.name),
                "shape": _plain_shape(node.shape),
                "type": str(node.type),
            }
            for node in values
        ]

    return {
        "providers": [str(value) for value in session.get_providers()],
        "provider_options": session.get_provider_options(),
        "inputs": nodes(session.get_inputs()),
        "outputs": nodes(session.get_outputs()),
    }


def _build_session_options(options: dict[str, Any], providers: list[str]):
    from daecore.inference.providers import resident_session_options

    allowed = {
        "disable_cpu_fallback",
        "log_severity_level",
        "intra_op_threads",
    }
    if set(options) != allowed:
        raise ValueError("Accelerator session options do not match the protocol")
    severity = options["log_severity_level"]
    if severity is not None and (
        isinstance(severity, bool) or not isinstance(severity, int)
    ):
        raise ValueError("Accelerator log severity must be an integer or null")
    disable_cpu = options["disable_cpu_fallback"]
    if not isinstance(disable_cpu, bool):
        raise ValueError("Accelerator CPU-fallback policy must be boolean")

    threads = options['intra_op_threads']
    if threads is not None and (isinstance(threads, bool) or not isinstance(threads, int) or threads < 1):
        raise ValueError('Accelerator thread count must be a positive integer or null')
    session_options = resident_session_options(
        log_severity_level=severity, intra_op_threads=threads,
    )
    if disable_cpu:
        session_options.add_session_config_entry(
            "session.disable_cpu_ep_fallback",
            "1",
        )
    return session_options


def _validate_providers(raw: Any) -> list[str]:
    if not isinstance(raw, list) or not raw or not all(
        isinstance(value, str) and value for value in raw
    ):
        raise ValueError("Accelerator providers must be a non-empty string list")
    providers = list(raw)
    if providers[0] not in GPU_PROVIDERS:
        raise ValueError("An accelerator must be the worker's lead provider")
    return providers


def _bind_session_provider(session: Any, providers: list[str]) -> None:
    """Require the requested lead and leave runtime recovery to the role owner.

    ORT can silently substitute CPU during construction and retry on CPU
    after an execution-provider failure. Neither may keep the requested
    accelerated identity. This does not prohibit qualified CPU shape nodes.
    """
    session.disable_fallback()
    actual = session.get_providers()
    if not providers or not actual or actual[0] != providers[0]:
        raise RuntimeError(
            f'Execution provider {providers[0] if providers else "<missing>"} '
            f'did not load as requested; realized providers: {actual}'
        )


def _worker_main(connection) -> None:
    sessions: dict[str, Any] = {}
    try:
        from daecore.inference.model.assets import enforce_read_only_model_opens

        enforce_read_only_model_opens()
        connection.send({"kind": "ready"})
        while True:
            try:
                message = connection.recv()
            except (EOFError, OSError):
                return
            request_id = message.get("request_id") if isinstance(message, dict) else None
            native_scope = None
            provider, operation = 'GPU', 'inference'
            admission = None
            wait_remaining = 0.
            admission_started, admission_seconds = time.perf_counter(), None
            try:
                if isinstance(message, dict):
                    raw = message.pop('execution_provider', 'GPU')
                    if not isinstance(raw, str) or not raw or len(raw) > 256:
                        raise ValueError('invalid native execution provider')
                    provider = raw
                    if isinstance(message.get('operation'), str) and message['operation']:
                        operation = message['operation'][:256]
                message, ticket, quiet, admission, wait_policy = _decode_worker_admission(message)
                wait_remaining = 0. if admission is None else admission.wait_remaining
                # Admission and footprint publication belong inside the lease
                # held by this executor, never its dispatching parent.
                cleanup = message.get('operation') == 'release_session'
                with inference_wait(wait_policy), \
                        execution.MODEL_SCHEDULER.execute(ticket, cleanup=cleanup, budget=admission, quiet=quiet,
                                             background_timeout=None if cleanup else NATIVE_OPERATION_SECONDS) as native_scope, \
                        request_scope(admission):
                    admission_seconds = time.perf_counter() - admission_started
                    result = _handle_worker_request(message, sessions=sessions)
            except Exception as exc:  # noqa: BLE001 - remote boundary returns typed failure
                response = _worker_failure(request_id, exc, provider=provider, operation=operation)
            else:
                response = {
                    "request_id": request_id,
                    "ok": True,
                    "result": result,
                }
            try:
                response['hold_seconds'] = native_scope.hold_seconds if native_scope is not None else None
                response['memory_decisions'] = native_scope.memory_decisions if native_scope is not None else []
                response['admission_wait'] = 0. if admission is None else wait_remaining - admission.wait_remaining
                # Elapsed admission: a required wait can outlast the allowance it charges.
                response['admission_seconds'] = (time.perf_counter() - admission_started
                                                 if admission_seconds is None else admission_seconds)
                connection.send(response)
            except (EOFError, OSError):
                return  # the parent has retired this connection
    finally:
        try:
            if sessions:
                with execution.MODEL_SCHEDULER.hold(operation='worker shutdown', background_timeout=None):
                    sessions.clear()
        finally:
            connection.close()


def _handle_worker_request(
    message: Any,
    *,
    sessions: dict[str, Any],
) -> Any:
    if not isinstance(message, dict):
        raise ValueError("Accelerator worker request must be an object")
    request_id = message.get("request_id")
    if isinstance(request_id, bool) or not isinstance(request_id, int):
        raise ValueError("Accelerator worker request id must be an integer")
    operation = message.get("operation")

    if operation == "create_session":
        return _create_session(message, sessions)


    if operation == "run_session":
        return _run_session(message, sessions)


    if operation == "session_memory":
        return _session_memory(message, sessions)


    if operation == "device_capacity":
        return _device_capacity(message, sessions)


    if operation == "release_session":
        return _release_session(message, sessions)


    raise ValueError(f"unknown Accelerator worker operation: {operation!r}")


def _create_session(message, sessions):
    required = {
        "request_id",
        "operation",
        "session_id",
        "model_path",
        "providers",
        "options",
        "geometry",
    }
    if set(message) != required:
        raise ValueError("Accelerator create-session request has unexpected fields")
    session_id = str(message["session_id"])
    if not session_id or session_id in sessions:
        raise ValueError("Accelerator session id is missing or duplicated")
    model_path = Path(str(message["model_path"]))
    if not model_path.is_absolute() or model_path.suffix.casefold() != ".onnx":
        raise ValueError("Accelerator session model path must name an absolute ONNX file")
    if not model_path.is_file():
        raise FileNotFoundError(f"Accelerator model is missing: {model_path}")
    providers = _validate_providers(message["providers"])
    if not isinstance(message["options"], dict):
        raise ValueError("Accelerator session options must be an object")
    import onnxruntime as ort

    from daecore.inference.batch_geometry import (
        PAD_MULTIPLE,
        RealizationGeometry,
        SessionGeometry,
    )
    from daecore.inference.memory_budget import ModelMemory
    from daecore.inference.providers import ensure_cuda_ready, session_arguments
    from daecore.inference.sessions.locked_session import LockedSession

    ensure_cuda_ready(providers)
    geometry = message['geometry']
    plan = SessionGeometry(RealizationGeometry(**geometry), None) if geometry is not None else None
    memory = ModelMemory(providers[0], model_path)
    with memory.construction(workspace_bytes=plan.geometry.batch_bytes(1, PAD_MULTIPLE) if plan else 0) as capacity:
        if plan is not None:
            plan.observe_budget(capacity)
            memory.arena_limit_bytes = plan.memory_limit_bytes()
        session = ort.InferenceSession(
            str(model_path),
            **session_arguments(providers, options=_build_session_options(message["options"], providers),
                                cuda_memory_limit_bytes=memory.arena_limit_bytes),
        )
        _bind_session_provider(session, providers)
    if plan is not None:
        plan.session_started()
    metadata = _session_metadata(session)
    sessions[session_id] = _Resident(LockedSession(session, memory=memory, plan=plan), providers[0], plan)
    return metadata


def _run_inputs(message, resident):
    output_names = message["output_names"]
    if output_names is not None and not (
        isinstance(output_names, list)
        and all(isinstance(value, str) for value in output_names)
    ):
        raise ValueError("Accelerator output names must be a string list or null")
    feeds = message["feeds"]
    if not isinstance(feeds, dict) or not all(
        isinstance(key, str) for key in feeds
    ):
        raise ValueError("Accelerator feeds must be a string-keyed object")
    if resident.plan is not None:
        import numpy as np

        ids = feeds.get('input_ids')
        if not isinstance(ids, np.ndarray) or ids.ndim != 2 or min(ids.shape) < 1:
            raise ValueError('registered GPU geometry requires nonempty two-dimensional input_ids')
    return output_names, feeds


def _run_session(message, sessions):
    required = {
        "request_id",
        "operation",
        "session_id",
        "output_names",
        "feeds",
        "final_batch",
    }
    if set(message) != required:
        raise ValueError("Accelerator run-session request has unexpected fields")
    if type(message['final_batch']) is not bool:
        raise ValueError('Accelerator final batch marker must be a boolean')
    resident = sessions.get(str(message["session_id"]))
    if resident is None:
        raise RuntimeError("Accelerator session is no longer available")
    output_names, feeds = _run_inputs(message, resident)
    with inference_batch(final=message['final_batch']):
        outputs = resident.session.run(output_names, feeds)
    return {'outputs': outputs, 'native_seconds': resident.session.last_run_seconds}


def _session_memory(message, sessions):
    required = {"request_id", "operation", "session_id"}
    if set(message) != required:
        raise ValueError("Accelerator session-memory request has unexpected fields")
    if str(message["session_id"]) not in sessions:
        raise RuntimeError("Accelerator session is no longer available")
    reading = sessions[str(message['session_id'])].session.device_memory()
    return None if reading is None else asdict(reading)


def _device_capacity(message, sessions):
    required = {"request_id", "operation", "provider", "model_path"}
    if set(message) != required:
        raise ValueError("Accelerator device-capacity request has unexpected fields")
    provider = _validate_providers([message["provider"]])[0]
    model_path = Path(str(message["model_path"]))
    if not model_path.is_absolute() or model_path.suffix.casefold() != ".onnx":
        raise ValueError("Accelerator model path must name an absolute ONNX file")
    from daecore.inference.memory_budget import MEMORY_BUDGET

    capacity = MEMORY_BUDGET.observe(provider)
    return {
        'capacity': asdict(capacity),
        'estimate_bytes': MEMORY_BUDGET.estimate(provider, model_path, adapter=capacity.adapter),
    }


def _release_session(message, sessions):
    required = {"request_id", "operation", "session_id"}
    if set(message) != required:
        raise ValueError("Accelerator release-session request has unexpected fields")
    resident = sessions.pop(str(message["session_id"]), None)
    if resident is not None:
        resident.session.close()
    return None


# One worker process serves every accelerator session. Each worker owns its
# child process, its recovery and its queued releases.
_GPU_WORKER = _WorkerClient(worker_main=_worker_main)


def _worker_for(provider: str) -> _WorkerClient:
    """The worker whose process runs sessions led by ``provider``."""
    if provider in GPU_PROVIDERS:
        return _GPU_WORKER
    raise ValueError(f'no model worker runs {provider} sessions')


def _model_key(model_path) -> str:
    """The model a worker session runs, as recovery tells one model from another."""
    return str(Path(model_path).resolve())


def construction_admitted(provider: str, model_path) -> bool:
    """Whether ``provider``'s worker would admit a new session of this model now; starts nothing."""
    return _worker_for(provider).recovery.construction_due(_model_key(model_path))


def recovery_snapshot(provider: str, model_path=None):
    """The recovery of ``provider``'s worker and, given a model file, that model's own; starts nothing."""
    return _worker_for(provider).recovery.snapshot(None if model_path is None else _model_key(model_path))


def _release_remote_state(
    worker: _WorkerClient,
    operation: str,
    identity_key: str,
    state: dict[str, Any],
) -> None:
    with state['lock']:
        identity = state.pop("identity", None)
        generation = state.pop("generation", None)
    if not isinstance(identity, str) or not isinstance(generation, int):
        return
    worker.release(
        operation,
        {identity_key: identity},
        generation=generation,
    )


def _read_session_metadata(result):
    if not isinstance(result, dict) or set(result) != {
        'providers', 'provider_options', 'inputs', 'outputs',
    }:
        raise ValueError('unexpected fields')
    providers = tuple(str(value) for value in result['providers'])
    options = {name: dict(value) for name, value in result['provider_options'].items()}
    inputs = tuple(_NodeArg(**value) for value in result['inputs'])
    outputs = tuple(_NodeArg(**value) for value in result['outputs'])
    return providers, options, inputs, outputs


class _SessionRetired(Exception):
    """A borrower retired this proxy's session after the caller checked it."""


class AcceleratorSession:
    """InferenceSession-shaped proxy backed by the isolated worker."""

    isolated_accelerator = True

    def __init__(
        self,
        model_path: str | Path,
        *,
        providers: list[str],
        intra_op_threads: int | None = None,
        log_severity_level: int | None = None,
        disable_cpu_fallback: bool = False,
        operation_timeout_sec: float = NATIVE_OPERATION_SECONDS,
        geometry=None,
    ) -> None:
        self._model_path = _model_key(model_path)
        self._requested_providers = list(providers)
        self._worker = _worker_for(self._requested_providers[0])
        self._intra_op_threads = intra_op_threads
        self._log_severity_level = log_severity_level
        self._disable_cpu_fallback = bool(disable_cpu_fallback)
        self._operation_timeout_sec = float(operation_timeout_sec)
        self._geometry = geometry
        self._rebuild_required = True
        self._session_id = self._generation = None
        self._inputs = self._outputs = None
        self._timing = threading.local()
        if not math.isfinite(self._operation_timeout_sec) or self._operation_timeout_sec <= 0:
            raise ValueError("Accelerator operation timeout must be finite and positive")
        self._state_lock = threading.RLock()
        self._release_state: dict[str, Any] = {'lock': threading.Lock()}
        self._finalizer = weakref.finalize(
            self,
            _release_remote_state,
            self._worker,
            "release_session",
            "session_id",
            self._release_state,
        )
        # The client shutdown releases the entire child at interpreter exit;
        # individual finalizers must not start cleanup threads during atexit.
        self._finalizer.atexit = False
        self._create_remote()

    def _create_remote(self):
        return self._worker.recovery.construct(self._build, model=self._model_path)

    def _build(self):
        """Create this proxy's session, unless a concurrent borrower already did.

        Like every native call here, construction takes its model ticket
        before this proxy's lock. Queued releases finish before that ticket:
        their cleanup needs a ticket of its own.
        """
        if not self._rebuild_required:
            return self._session_id
        provider = self._requested_providers[0]
        self._worker.prepare_construction(provider, self._model_path)
        with self._admission('create_session') as ticket, request_lock(
            self._state_lock, provider=provider, availability_wait=False,
        ):
            if not self._rebuild_required:
                return self._session_id
            return self._create_once(ticket)

    def _create_once(self, ticket):
        if not self._finalizer.alive:
            raise ValueError('accelerator session is closed')
        session_id = uuid.uuid4().hex
        payload = {
            "session_id": session_id,
            "model_path": self._model_path,
            "providers": list(self._requested_providers),
            "geometry": asdict(self._geometry) if self._geometry is not None else None,
            "options": {
                "disable_cpu_fallback": self._disable_cpu_fallback,
                "log_severity_level": self._log_severity_level,
                "intra_op_threads": self._intra_op_threads,
            },
        }
        result, generation = self._worker.request(
            "create_session", payload, timeout_sec=self._operation_timeout_sec,
            start=True, provider=self._requested_providers[0], ticket=ticket, model=self._model_path,
        )
        # Own the allocation before interpreting its reply. Closure and reply
        # publication share only this short lock, never a native call's wait.
        with self._release_state['lock']:
            if not self._finalizer.alive:
                self._worker.release('release_session', {'session_id': session_id}, generation=generation)
                raise ValueError('accelerator session was closed during construction')
            self._release_state.update({'identity': session_id, 'generation': generation})
        try:
            providers, options, inputs, outputs = _read_session_metadata(result)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            self._refuse_session('Accelerator worker returned invalid session metadata', exc)
        if self._inputs is not None and (inputs, outputs) != (self._inputs, self._outputs):
            # A replacement rebuilds the same file. The interface its role
            # validated when the first session was built must still hold.
            self._refuse_session('The model interface changed when its session was replaced')
        with self._release_state['lock']:
            if not self._finalizer.alive:
                raise ValueError('accelerator session was closed during construction')
            self._session_id, self._generation = session_id, generation
            self._providers, self._provider_options = providers, options
            self._inputs, self._outputs = inputs, outputs
            self._rebuild_required = False
        return session_id

    def _refuse_session(self, detail, cause=None):
        self.close()
        raise AcceleratorWorkerError(detail, code='gpu_provider_failed', fault_kind='non_retryable',
            provider=self._requested_providers[0], operation='session construction',
            evidence=FailureEvidence(stage='construction')) from cause

    def get_providers(self) -> list[str]:
        return list(self._providers)

    def get_provider_options(self) -> dict[str, dict[str, str]]:
        return {name: dict(options) for name, options in self._provider_options.items()}

    def get_inputs(self) -> list[_NodeArg]:
        return list(self._inputs)

    def get_outputs(self) -> list[_NodeArg]:
        return list(self._outputs)

    @property
    def execution_identity(self):
        if not self._finalizer.alive or not self._worker.generation_is_live(self._generation):
            return None
        if self._rebuild_required:
            return None
        return self._session_id, self._generation

    def _admission(self, operation):
        # Every native call registers with the model scheduler before taking
        # this proxy's lock, so a queued watcher cannot hide an interactive
        # borrower, and a lock holder never waits for the one admitted call.
        # The child still holds the native OS lease.
        return execution.MODEL_SCHEDULER.dispatch(provider=self._requested_providers[0], operation=operation)

    def device_memory(self):
        """Read the serving worker's budget, never the caller's DXGI usage.

        Like local probes this is best-effort. A dead worker is still
        surfaced by run(), where the shared recovery owner handles it.
        """
        from daecore.inference.memory_budget import Capacity

        if not self._finalizer.alive:
            raise ValueError('accelerator session is closed')
        budget = request_budget()
        if budget is not None and budget.wait_remaining <= 0:
            return None  # no measurement allowance; the owner plans one conservative row
        try:
            with self._admission('session_memory') as ticket, request_lock(
                self._state_lock, provider=self._requested_providers[0],
            ):
                if not self._finalizer.alive:
                    raise ValueError('accelerator session is closed')
                if self._rebuild_required:
                    return None  # nothing to measure until the next use builds a session
                result, _generation = self._worker.request(
                    "session_memory",
                    {"session_id": self._session_id},
                    timeout_sec=self._operation_timeout_sec,
                    start=False,
                    generation=self._generation,
                    provider=self._requested_providers[0],
                    **({'ticket': ticket} if ticket is not None else {}),
                )
        except AcceleratorError:
            # This observation never owns model recovery. run() checks both
            # the request deadline and the worker generation before execution.
            return None
        try:
            return None if result is None else Capacity(**result)
        except (TypeError, ValueError):
            return None

    def run(self, output_names, feeds):
        try:
            return self._run_current(output_names, feeds, build=self._create_remote)
        except AcceleratorError as fault:
            failure = fault
        if adequate_minimum(failure):
            # One independent attempt with fresh admission distinguishes a
            # transient refusal from repeated failure of an adequately sized
            # minimum batch. The transport owns escalation and generation fencing.
            self._retire_unusable(failure)
            try:
                return self._run_current(output_names, feeds, build=self._create_remote)
            except AcceleratorError as fault:
                failure = fault
        if not recoverable(failure):
            self._retire_unusable(failure)
            raise failure
        # The retry already runs inside recovery, so it builds directly.
        return self._worker.recovery.attempt(
            failure, self._replace_remote,
            lambda: self._run_current(output_names, feeds, build=self._build),
            model=self._model_path, superseded=self._superseded)

    def _retire_unusable(self, failure):
        if needs_session_rebuild(failure, self._requested_providers[0]) and not read_posture.active():
            # Vulkan can leave an allocation-refused session unusable. The
            # next use builds a fresh one, as part of shrinking the batch. A
            # frozen read keeps the session it holds: it cannot build another.
            self._retire(failure)

    def _run_current(self, output_names, feeds, *, build):
        """Run on the current session, building or joining its replacement first."""
        while True:
            if self._rebuild_required:
                build()
            try:
                return self._run_checked(output_names, feeds)
            except _SessionRetired:
                continue

    def _produced(self, fault):
        """Whether ``fault`` came from this proxy's current session; unknown origin counts."""
        origin = (fault.evidence.session_id, fault.evidence.worker_generation)
        return origin in {(None, None), (self._session_id, self._generation)}

    def _superseded(self, fault):
        """Whether a borrower already replaced the session that produced ``fault``."""
        with request_lock(self._state_lock, provider=self._requested_providers[0], availability_wait=False):
            return self.execution_identity is not None and not self._produced(fault)

    def _retire(self, fault):
        """Release the session that produced ``fault``; the next use builds another."""
        with request_lock(self._state_lock, provider=self._requested_providers[0], availability_wait=False):
            if self._rebuild_required or not self._produced(fault):
                return  # already retired, or a borrower replaced it
            self._rebuild_required = True
            _release_remote_state(self._worker, 'release_session', 'session_id', self._release_state)

    def _replace_remote(self, fault):
        self._retire(fault)
        return self._build()

    def _run_checked(self, output_names, feeds):
        with self._admission('run_session') as ticket, request_lock(
            self._state_lock, provider=self._requested_providers[0],
        ):
            if not self._finalizer.alive:
                raise ValueError('accelerator session is closed')
            if self._rebuild_required:
                raise _SessionRetired
            result, _generation = self._run_remote(output_names, feeds, ticket=ticket)
        if (not isinstance(result, dict) or set(result) != {'outputs', 'native_seconds'}
                or not isinstance(result['outputs'], list)
                or not isinstance(result['native_seconds'], float)
                or not math.isfinite(result['native_seconds']) or result['native_seconds'] < 0):
            raise AcceleratorWorkerError("Accelerator worker returned invalid session output")
        self._timing.seconds = result['native_seconds']
        return result['outputs']

    @property
    def last_run_seconds(self) -> float | None:
        return getattr(self._timing, 'seconds', None)

    def _run_remote(self, output_names, feeds, *, ticket=None) -> tuple[Any, int]:
        return self._worker.request(
            "run_session",
            {
                "session_id": self._session_id,
                "output_names": output_names,
                "feeds": feeds,
                "final_batch": final_inference_batch(),
            },
            timeout_sec=self._operation_timeout_sec,
            start=False,
            generation=self._generation,
            provider=self._requested_providers[0],
            model=self._model_path,
            **({'ticket': ticket} if ticket is not None else {}),
        )

    def close(self) -> None:
        # Cleanup cannot inherit a caller deadline or wait on native work.
        # The finalizer atomically takes the release identity; construction
        # checks it under that same lock before publishing a replacement.
        # Already-dispatched work retains admission until native completion.
        self._finalizer()


def create_resident_session(
    model_path: str | Path,
    *,
    providers: list[str],
    intra_op_threads: int | None = None,
    log_severity_level: int | None = None,
    disable_cpu_fallback: bool = False,
    operation_timeout_sec: float = NATIVE_OPERATION_SECONDS,
    geometry=None,
):
    """Isolate GPU sessions; the worker admits allocations using the registered geometry."""
    if intra_op_threads is not None and (
        isinstance(intra_op_threads, bool) or not isinstance(intra_op_threads, int) or intra_op_threads < 1
    ):
        raise ValueError('thread count must be a positive integer or null')
    if providers and providers[0] in GPU_PROVIDERS:
        return AcceleratorSession(
            model_path,
            providers=providers,
            intra_op_threads=intra_op_threads,
            log_severity_level=log_severity_level,
            disable_cpu_fallback=disable_cpu_fallback,
            operation_timeout_sec=operation_timeout_sec,
            geometry=geometry,
        )

    import onnxruntime as ort

    from daecore.inference.batch_geometry import PAD_MULTIPLE, SessionGeometry
    from daecore.inference.memory_budget import ModelMemory
    from daecore.inference.providers import (
        provider_entries,
        resident_session_options,
    )
    from daecore.inference.sessions.locked_session import LockedSession

    options = resident_session_options(
        log_severity_level=log_severity_level, intra_op_threads=intra_op_threads,
    )
    if disable_cpu_fallback:
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    with execution.MODEL_SCHEDULER.hold(provider=providers[0] if providers else 'unknown', operation='session construction'):
        memory = ModelMemory(providers[0] if providers else 'unknown', model_path)
        plan = SessionGeometry(geometry, None) if geometry is not None else None
        with memory.construction(workspace_bytes=geometry.batch_bytes(1, PAD_MULTIPLE) if geometry else 0):
            session = ort.InferenceSession(
                str(model_path),
                sess_options=options,
                providers=provider_entries(providers),
            )
            _bind_session_provider(session, providers)
        return LockedSession(session, memory=memory, plan=plan)


def device_capacity(provider: str, model_path: Path):
    """The serving worker's capacity for a model it does not hold, and the
    model's learned construction cost there.

    Like a session's ``device_memory``, this reads the executor's device,
    never the caller's DXGI budget or CUDA runtime, and starts no worker.
    Returns ``(Capacity, estimate_bytes)``, or ``None`` when the request has
    no measurement allowance left or the reply is malformed; worker and
    admission failures propagate to the caller.
    """
    from daecore.inference.memory_budget import Capacity

    budget = request_budget()
    if budget is not None and budget.wait_remaining <= 0:
        return None
    result, _generation = _worker_for(provider).request(
        'device_capacity', {'provider': provider, 'model_path': str(model_path)},
        timeout_sec=NATIVE_OPERATION_SECONDS, start=False, provider=provider,
    )
    try:
        estimate = result['estimate_bytes']
        if estimate is not None and (type(estimate) is not int or estimate < 0):
            return None
        return Capacity(**result['capacity']), estimate
    except (KeyError, TypeError, ValueError):
        return None


def reset_accelerator_worker_for_tests() -> None:
    _GPU_WORKER.shutdown()


atexit.register(_GPU_WORKER.shutdown)

__all__ = [
    "AcceleratorSession",
    "AcceleratorWorkerCrashed",
    "AcceleratorWorkerError",
    "construction_admitted",
    "create_resident_session",
    "device_capacity",
    "recovery_snapshot",
    "reset_accelerator_worker_for_tests",
]
