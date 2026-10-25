"""Crash-contained accelerator model sessions.

Accelerators use native execution providers. An access violation bypasses Python
exception handling, so running it inside the daemon can tear down the MCP
connection mid-call. This module keeps one spawn-based child process as the
only owner of serving GPU sessions. Requests use a private socket connection;
native failure closes that connection and becomes a normal Python exception in the
daemon, where the existing role circuit breaker can degrade safely.

CPU stays in-process. The worker is not a second daemon, owns no
authority, persists no content, and exits with its parent.
"""
from __future__ import annotations

import atexit
import logging
import math
import socket
import threading
import time
import uuid
import weakref
from collections import deque
from contextlib import nullcontext
from contextvars import Context
from dataclasses import asdict, dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from queue import Empty, SimpleQueue
from typing import Any

from daecore import exception_text, read_posture
from daecore._exclusive_lock import ExecutionQueueLockError
from daecore.inference.execution import (
    GPU_PROVIDERS,
    MODEL_SCHEDULER,
    NATIVE_OPERATION_SECONDS,
    QUEUE_FAULT_RETRY_SECONDS,
    AcceleratorError,
    RequestBudget,
    final_inference_batch,
    inference_batch,
    is_capacity_refusal,
    report_queue_cleanup_fault,
    request_budget,
    request_lock,
    request_scope,
    wait_for_availability,
)
from daecore.subprocesses import windowless_spawn_context

_PROTOCOL_SCHEMA = 9
# Best-effort readings: bounded by, and charged to, the request's availability
# allowance rather than its operation deadline.
_MEMORY_PROBES = frozenset({'session_memory', 'device_capacity'})
_START_TIMEOUT_SEC = 20.0
_RELEASE_TIMEOUT_SEC = 2.0
_SHUTDOWN_TIMEOUT_SEC = 2.0
_LOG = logging.getLogger(__name__)


class AcceleratorWorkerError(AcceleratorError):
    """The isolated worker could not complete its operation."""

    def __init__(self, detail: str, *, provider: str = 'GPU', operation: str = 'worker',
                 code: str = 'gpu_worker_failed', fault_kind: str = 'retryable'):
        super().__init__(code, provider=provider, operation=operation, detail=detail, fault_kind=fault_kind)


class AcceleratorWorkerCrashed(AcceleratorWorkerError):
    """The worker process exited before returning an operation result."""

    def __init__(self, *, exit_code: int | None, operation: str) -> None:
        self.exit_code = exit_code
        self.operation = operation
        detail = "unknown" if exit_code is None else str(exit_code)
        super().__init__(
            f"Accelerator worker exited during {operation} (exit code {detail})",
            operation=operation,
        )


def needs_session_rebuild(exc: BaseException, provider: str) -> bool:
    """Worker loss invalidates proxies; Vulkan OOM also rebuilds sessions."""
    if provider not in GPU_PROVIDERS:
        return False
    if isinstance(exc, AcceleratorWorkerCrashed):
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


@dataclass
class _Release:
    operation: str
    payload: dict
    generation: int
    quiet: bool
    fault: dict | None = None
    retry_at: float = 0.0

    def failed(self, error):
        report = self.fault is None and not self.quiet
        self.fault = error.to_payload()
        self.retry_at = time.monotonic() + QUEUE_FAULT_RETRY_SECONDS
        if report:
            report_queue_cleanup_fault(error)


class _Call:
    """One admitted operation; caller expiry never cancels its native owner."""

    def __init__(self, operation, payload, *, maximum, start, generation, provider, deadline, ticket,
                 quiet=False):
        self.operation = operation
        self.payload = payload
        self.maximum = maximum
        self.start = start
        self.generation = generation
        self.provider = provider
        self.deadline = deadline
        self.ticket = ticket
        # Keep only the diagnostic policy, never a frozen view's model owners.
        self.quiet = quiet or read_posture.active()
        self.budget = request_budget()
        self.admission = (None if self.budget is None else
                          {'deadline': self.budget.deadline, 'wait_remaining': self.budget.wait_remaining})
        self.admission_wait = 0.
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.abandoned = False
        self.result = None
        self.error = None

    def expired(self):
        with self.lock:
            return self.abandoned or (self.deadline is not None and time.perf_counter() >= self.deadline)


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
        log_severity_level=severity, intra_op_threads=threads, providers=providers,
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
        connection.send({"schema": _PROTOCOL_SCHEMA, "kind": "ready"})
        while True:
            try:
                message = connection.recv()
            except (EOFError, OSError):
                return
            request_id = message.get("request_id") if isinstance(message, dict) else None
            native_scope = None
            admission = None
            wait_remaining = 0.
            try:
                if not isinstance(message, dict) or message.get('schema') != _PROTOCOL_SCHEMA:
                    raise ValueError('Accelerator worker request has an unsupported schema')
                message = dict(message)
                ticket = message.pop('ticket', None)
                quiet = message.pop('quiet', False)
                if type(quiet) is not bool:
                    raise ValueError('invalid native execution diagnostic policy')
                if 'admission' not in message:
                    raise ValueError('Accelerator worker request is missing admission limits')
                limits = message.pop('admission')
                if limits is not None:
                    if (not isinstance(limits, dict) or set(limits) != {'deadline', 'wait_remaining'}
                            or not _valid_seconds(limits['wait_remaining'])
                            or (limits['deadline'] is not None and not _valid_seconds(limits['deadline']))):
                        raise ValueError('Accelerator worker request has invalid admission limits')
                    admission = RequestBudget(**limits)
                    wait_remaining = admission.wait_remaining
                # Admission and footprint publication belong inside the lease
                # held by this executor, never its dispatching parent.
                cleanup = message.get('operation') == 'release_session'
                with MODEL_SCHEDULER.execute(ticket, cleanup=cleanup, budget=admission, quiet=quiet,
                                             background_timeout=None if cleanup else NATIVE_OPERATION_SECONDS) as native_scope, \
                        request_scope(admission):
                    result = _handle_worker_request(message, sessions=sessions)
            except Exception as exc:  # noqa: BLE001 - remote boundary returns typed failure
                from daecore.inference.sessions.provider_faults import classify_fault

                response = {
                    "schema": _PROTOCOL_SCHEMA,
                    "request_id": request_id,
                    "ok": False,
                    "error_type": exception_text.type_name(exc),
                    "detail": (exc.detail if isinstance(exc, AcceleratorError) else str(exc))[:2000],
                    "fault_kind": classify_fault(exc),
                    "code": exc.code if isinstance(exc, AcceleratorError) else None,
                    "operation": exc.operation if isinstance(exc, AcceleratorError) else None,
                }
                if isinstance(exc, ExecutionQueueLockError):
                    response.update(code=exc.code, queue_fault=exc.to_payload())
            else:
                response = {
                    "schema": _PROTOCOL_SCHEMA,
                    "request_id": request_id,
                    "ok": True,
                    "result": result,
                }
            try:
                response['memory_decisions'] = native_scope.memory_decisions if native_scope is not None else []
                response['admission_wait'] = 0. if admission is None else wait_remaining - admission.wait_remaining
                connection.send(response)
            except (EOFError, OSError):
                return  # the parent has retired this connection
    finally:
        try:
            if sessions:
                with MODEL_SCHEDULER.hold(operation='worker shutdown', background_timeout=None):
                    sessions.clear()
        finally:
            connection.close()


def _valid_seconds(value):
    try:
        return type(value) in {int, float} and math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _handle_worker_request(
    message: Any,
    *,
    sessions: dict[str, Any],
) -> Any:
    if not isinstance(message, dict) or message.get("schema") != _PROTOCOL_SCHEMA:
        raise ValueError("Accelerator worker request has an unsupported schema")
    request_id = message.get("request_id")
    if isinstance(request_id, bool) or not isinstance(request_id, int):
        raise ValueError("Accelerator worker request id must be an integer")
    operation = message.get("operation")

    if operation == "create_session":
        required = {
            "schema",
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
            session = ort.InferenceSession(
                str(model_path),
                **session_arguments(providers, options=_build_session_options(message["options"], providers),
                                    cuda_memory_limit_bytes=plan.memory_limit_bytes() if plan else None),
            )
            _bind_session_provider(session, providers)
        if plan is not None:
            plan.session_started()
        metadata = _session_metadata(session)
        sessions[session_id] = _Resident(LockedSession(session, memory=memory, plan=plan), providers[0], plan)
        return metadata

    if operation == "run_session":
        required = {
            "schema",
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
        with inference_batch(final=message['final_batch']):
            outputs = resident.session.run(output_names, feeds)
        return {'outputs': outputs, 'native_seconds': resident.session.last_run_seconds}

    if operation == "session_memory":
        required = {"schema", "request_id", "operation", "session_id"}
        if set(message) != required:
            raise ValueError("Accelerator session-memory request has unexpected fields")
        if str(message["session_id"]) not in sessions:
            raise RuntimeError("Accelerator session is no longer available")
        reading = sessions[str(message['session_id'])].session.device_memory()
        return None if reading is None else asdict(reading)

    if operation == "device_capacity":
        required = {"schema", "request_id", "operation", "provider", "model_path"}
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

    if operation == "release_session":
        required = {"schema", "request_id", "operation", "session_id"}
        if set(message) != required:
            raise ValueError("Accelerator release-session request has unexpected fields")
        resident = sessions.pop(str(message["session_id"]), None)
        if resident is not None:
            resident.session.close()
        return None

    raise ValueError(f"unknown Accelerator worker operation: {operation!r}")


def _worker_bootstrap(connection, reserve_mb: int, worker_main) -> None:
    from daecore.inference.memory_budget import pin_gpu_reserve_mb

    pin_gpu_reserve_mb(reserve_mb)
    worker_main(connection)


class _WorkerClient:
    def __init__(
        self,
        *,
        worker_main=_worker_main,
        start_timeout_sec: float = _START_TIMEOUT_SEC,
    ) -> None:
        self._worker_main = worker_main
        self._start_timeout_sec = float(start_timeout_sec)
        self._lock = threading.RLock()
        self._process = None
        self._connection = None
        self._request_id = 0
        self._generation = 0
        self._quarantined = False
        self._release_lock = threading.Lock()
        self._releases = deque()
        self._release_worker = None
        self._released = threading.Event()
        self._released.set()
        self._io_lock = threading.Lock()
        self._calls = SimpleQueue()
        self._io_thread = None
        self._io_quiet = False
        self._closing = False

    @property
    def generation(self) -> int:
        # Read-only identity, replaced atomically by the I/O owner. Observing
        # it must not wait for an unrelated native call to finish.
        return self._generation

    def generation_is_live(self, generation: int) -> bool:
        """Observe retirement without an IPC wait or a new native operation."""
        process = self._process
        return (generation == self._generation and not self._quarantined
                and process is not None and process.is_alive())

    def _start_locked(self, *, deadline: float) -> None:
        if self._closing:
            raise AcceleratorWorkerError('The accelerator worker is shutting down.')
        if self._process is not None and self._process.is_alive():
            if self._quarantined:
                raise AcceleratorWorkerError('The retired worker has not exited; another worker cannot start yet.')
            return
        self._discard_locked(terminate=False)
        self._quarantined = False
        context = windowless_spawn_context()
        # A connected socket has no outstanding overlapped write buffer when
        # its peer exits. That makes deadline cancellation safe even during a
        # large send, including subsequent garbage collection on Windows.
        parent_socket, child_socket = socket.socketpair()
        parent, child = Connection(parent_socket.detach()), Connection(child_socket.detach())
        from daecore.inference.memory_budget import gpu_reserve_mb

        process = context.Process(
            target=_worker_bootstrap,
            args=(child, gpu_reserve_mb(), self._worker_main),
            name="daecore-accelerator-worker",
            daemon=True,
        )
        try:
            process.start()
        except (OSError, RuntimeError) as exc:
            parent.close()
            child.close()
            raise AcceleratorWorkerError(
                f"Accelerator worker could not start: {exc}"
            ) from exc
        child.close()
        self._process = process
        self._connection = parent
        if self._closing:
            self._discard_locked(terminate=True, wait_seconds=.1)
            raise AcceleratorWorkerError('The accelerator worker shut down during startup.')
        startup_wait = max(0., min(self._start_timeout_sec, deadline - time.perf_counter()))
        if not parent.poll(startup_wait):
            self._discard_locked(terminate=True, wait_seconds=.1)
            raise AcceleratorWorkerError("Accelerator worker did not become ready", code='gpu_execution_timeout',
                                         operation='worker startup')
        try:
            ready = parent.recv()
        except (EOFError, OSError) as exc:
            exit_code = self._exit_code_locked()
            self._discard_locked(terminate=True)
            raise AcceleratorWorkerCrashed(
                exit_code=exit_code,
                operation="startup",
            ) from exc
        if ready != {"schema": _PROTOCOL_SCHEMA, "kind": "ready"}:
            self._discard_locked(terminate=True)
            raise AcceleratorWorkerError("Accelerator worker returned an invalid ready frame")
        self._generation += 1

    def _exit_code_locked(self) -> int | None:
        process = self._process
        if process is None:
            return None
        process.join(timeout=0.2)
        return process.exitcode

    def _discard_locked(self, *, terminate: bool, wait_seconds: float = 2.0) -> None:
        connection = self._connection
        process = self._process
        self._connection = None
        if connection is not None:
            try:
                connection.close()
            except OSError:
                pass
        if process is None:
            return
        if terminate and process.is_alive():
            try:
                process.terminate()
            except OSError:
                pass  # the OS may finish the process after is_alive()
        process.join(timeout=wait_seconds)
        if terminate and process.is_alive():
            try:
                process.kill()
            except OSError:
                pass
            process.join(timeout=wait_seconds)
        # Retain ownership until the OS confirms exit; do not start another
        # worker while the retired one could still hold device allocations.
        self._quarantined = process.is_alive()
        if not self._quarantined:
            self._process = None

    def request(
        self,
        operation: str,
        payload: dict[str, Any],
        *,
        timeout_sec: float | None,
        start: bool,
        generation: int | None = None,
        provider: str = 'GPU',
        ticket=None,
        quiet=False,
    ) -> tuple[Any, int]:
        if operation == 'create_session':
            # A closed session's release may outlive the previous request.
            # Complete it before allocating its replacement, without holding
            # the gate that the cleanup consumer needs to make progress.
            try:
                with self._release_lock:
                    self._start_releases_locked()
            except AcceleratorError:
                self._raise_release_fault()
                raise
            self._raise_release_fault()
            try:
                wait_for_availability(self._released.wait, provider=provider, operation='session release')
            except AcceleratorError:
                self._raise_release_fault()
                raise
        with nullcontext(ticket) if ticket is not None else MODEL_SCHEDULER.dispatch(
            provider=provider, operation=operation,
            background_timeout=None if operation == 'release_session' else NATIVE_OPERATION_SECONDS,
            quiet=quiet,
        ) as lease:
            maximum = timeout_sec or NATIVE_OPERATION_SECONDS
            budget = request_budget()
            seconds = budget.operation_seconds(float('inf')) if budget is not None else float('inf')
            availability_limited = (operation in _MEMORY_PROBES and budget is not None
                                    and budget.wait_remaining < seconds)
            if availability_limited:
                seconds = budget.wait_remaining
            if seconds <= 0:
                code = 'gpu_availability_timeout' if availability_limited else 'gpu_request_deadline'
                raise AcceleratorError(code, provider=provider, operation=operation)
            started = time.perf_counter()
            deadline = started + seconds if math.isfinite(seconds) else None
            call = _Call(operation, payload, maximum=maximum, start=start, generation=generation,
                         provider=provider, deadline=deadline, ticket=lease.identity, quiet=quiet)
            lease.retain()
            try:
                with self._io_lock:
                    if self._closing:
                        raise AcceleratorWorkerError('The accelerator worker is shutting down.')
                    if self._io_thread is None or not self._io_thread.is_alive():
                        self._io_quiet = call.quiet
                        thread = threading.Thread(target=Context().run, args=(self._serve_calls,),
                                                  name='daecore-accelerator-io', daemon=True)
                        thread.start()
                        self._io_thread = thread
                    self._calls.put((call, lease))
            except BaseException:
                lease.release()
                raise
            try:
                call.done.wait(max(0., deadline - time.perf_counter()) if deadline is not None else None)
            except BaseException:
                with call.lock:
                    call.abandoned = True
                    completed = call.result if call.done.is_set() and call.error is None else None
                if operation == 'create_session' and completed is not None:
                    self.release('release_session', {'session_id': payload['session_id']},
                                 generation=completed[1], quiet=call.quiet)
                raise
            finally:
                if operation in _MEMORY_PROBES and budget is not None:
                    # A probe its availability wait ran out on has spent all of
                    # it, even when the platform ends the wait slightly early.
                    budget.wait_remaining = (
                        0. if availability_limited and not call.done.is_set()
                        else max(0., budget.wait_remaining - (time.perf_counter() - started)))
            with call.lock:
                if not call.done.is_set():
                    call.abandoned = True
                    code = 'gpu_availability_timeout' if availability_limited else 'gpu_request_deadline'
                    raise AcceleratorError(code, provider=provider, operation=operation)
                if budget is not None and operation not in _MEMORY_PROBES:
                    budget.wait_remaining = max(0., budget.wait_remaining - call.admission_wait)
                    if budget.batch_waits:
                        budget.batch_waits[-1]['wait_ms'] += call.admission_wait * 1000
                if call.error is not None:
                    raise call.error
                return call.result

    def _serve_calls(self):
        try:
            self._drain_calls()
        except BaseException as exc:  # noqa: BLE001 - the dispatcher recovers and answers waiting callers
            self._dispatch_failure(exc, quiet=self._io_quiet)
        finally:
            # Never leave queued callers waiting on a dead dispatcher. The
            # gate normally admits one call; shutdown may also leave a sentinel.
            with self._io_lock:
                self._io_thread = None
                while True:
                    try:
                        entry = self._calls.get_nowait()
                    except Empty:
                        break
                    if entry is not None:
                        call, lease = entry
                        with call.lock:
                            call.error = AcceleratorWorkerError('The GPU dispatcher stopped.', operation=call.operation)
                            lease.release()
                            call.done.set()

    def _dispatch_failure(self, exc, *, operation='dispatch', generation=None, quiet=False):
        with self._lock:
            if generation is None or generation == self._generation:
                self._discard_locked(terminate=True)
        try:
            if not quiet:
                _LOG.exception('GPU dispatcher recovered from an unexpected failure')
        except Exception:  # noqa: BLE001 - a broken logging handler cannot disable dispatch
            pass
        return AcceleratorWorkerError(f'GPU dispatch failed ({exception_text.error_kind(exc)}).', operation=operation)

    def _drain_calls(self):
        while (entry := self._calls.get()) is not None:
            call, lease = entry
            self._io_quiet = call.quiet
            try:
                try:
                    with self._lock:
                        result = self._execute_locked(call)
                except BaseException as exc:  # noqa: BLE001 - the call's failure is delivered to its caller
                    result, error = None, exc
                else:
                    error = None
                with call.lock:
                    abandoned = call.abandoned
                    if not abandoned:
                        call.result, call.error = result, error
                        lease.release()
                        lease = None
                        call.done.set()
                if abandoned:
                    if error is not None:
                        if not call.quiet and (not isinstance(error, AcceleratorError) or not error.temporary):
                            _LOG.warning('Detached GPU %s failed: %s',
                                         call.operation, exception_text.diagnostic_text(error))
                    elif call.operation == 'create_session':
                        # No proxy received this new allocation. Release it
                        # before giving up admission; preserve other models.
                        cleanup = _Call('release_session', {'session_id': call.payload['session_id']},
                                        maximum=_RELEASE_TIMEOUT_SEC, start=False, generation=result[1],
                                        provider=call.provider, deadline=None, ticket=call.ticket, quiet=call.quiet)
                        try:
                            with self._lock:
                                self._execute_locked(cleanup)
                        except ExecutionQueueLockError as exc:
                            self.release('release_session', cleanup.payload, generation=result[1],
                                         quiet=call.quiet, fault=exc)
                        except Exception:  # noqa: BLE001 - a failed release is logged; dispatch continues
                            if not call.quiet:
                                _LOG.exception('Could not release an abandoned GPU session')
            except BaseException as exc:  # noqa: BLE001 - the caller is answered and dispatch stays usable
                # Protocol completion, cleanup and observers are fallible too.
                # Retire uncertain native state, answer the caller, and keep
                # dispatch usable for its next independent request.
                error = self._dispatch_failure(exc, operation=call.operation, quiet=call.quiet)
                with call.lock:
                    call.error = error
                    if lease is not None:
                        lease.release()
                        lease = None
                    call.done.set()
            finally:
                if lease is not None:
                    lease.release()
            del entry, call, result, error

    def _execute_locked(self, call):
        operation, provider = call.operation, call.provider
        if call.expired():
            raise AcceleratorError('gpu_request_deadline', provider=provider, operation=operation)
        if call.start:
            self._start_locked(deadline=time.perf_counter() + self._start_timeout_sec)
        if call.expired():
            # Startup can outlive its caller, but unstarted model work
            # cannot. The ready empty worker remains useful to others.
            raise AcceleratorError('gpu_request_deadline', provider=provider, operation=operation)
        process = self._process
        connection = self._connection
        if call.generation is not None and call.generation != self._generation:
            raise AcceleratorWorkerCrashed(
                exit_code=None,
                operation=operation,
            )
        if process is None or connection is None or not process.is_alive():
            exit_code = self._exit_code_locked()
            self._discard_locked(terminate=False)
            raise AcceleratorWorkerCrashed(
                exit_code=exit_code,
                operation=operation,
            )
        self._request_id += 1
        request_id = self._request_id
        message = {
            "schema": _PROTOCOL_SCHEMA,
            "request_id": request_id,
            "operation": operation,
            "ticket": call.ticket,
            "admission": call.admission,
            "quiet": call.quiet,
            **call.payload,
        }
        # The watchdog covers send and receive, not just poll: a worker
        # stuck before reading can fill the pipe and block a large send.
        watchdog_lock = threading.Lock()
        finished = False
        expired = False

        def expire():
            nonlocal expired
            with watchdog_lock:
                if finished:
                    return
                expired = True
                try:
                    process.terminate()
                except OSError:
                    pass

        deadline = time.perf_counter() + call.maximum
        timer = threading.Timer(call.maximum, expire)
        timer.daemon = True
        timer.start()
        response = None
        failure = None
        try:
            connection.send(message)
            if connection.poll(max(0., deadline - time.perf_counter())):
                response = connection.recv()
            else:
                expire()
        except (EOFError, OSError) as exc:
            failure = exc
        finally:
            with watchdog_lock:
                finished = True
            timer.cancel()
        if expired:
            self._discard_locked(terminate=True, wait_seconds=.1)
            raise AcceleratorWorkerError('The worker was retired; retry after GPU availability recovers.',
                                         code='gpu_execution_timeout', provider=provider, operation=operation)
        if failure is not None:
            exit_code = self._exit_code_locked()
            self._discard_locked(terminate=True)
            raise AcceleratorWorkerCrashed(
                exit_code=exit_code,
                operation=operation,
            ) from failure
        if not isinstance(response, dict) or (
            response.get("schema") != _PROTOCOL_SCHEMA
            or response.get("request_id") != request_id
            or set(response).difference({
                "schema",
                "request_id",
                "ok",
                "result",
                "error_type",
                "detail",
                "fault_kind",
                "code",
                "operation",
                "memory_decisions",
                "admission_wait",
                "queue_fault",
            })
        ):
            self._discard_locked(terminate=True)
            raise AcceleratorWorkerError(
                f"Accelerator worker returned an invalid {operation} response"
            )
        spent = response.get('admission_wait')
        allowance = 0. if call.admission is None else call.admission['wait_remaining']
        if not _valid_seconds(spent) or spent > allowance:
            self._discard_locked(terminate=True)
            raise AcceleratorWorkerError('Accelerator worker returned invalid admission wait')
        call.admission_wait = spent
        observations = response.get('memory_decisions', [])
        if not isinstance(observations, list) or not all(isinstance(row, dict) for row in observations):
            self._discard_locked(terminate=True)
            raise AcceleratorWorkerError('Accelerator worker returned invalid memory observations')
        if call.budget is not None:
            call.budget.memory_decisions.extend(observations)
        if (response.get('fault_kind') == 'queue' or 'queue_fault' in response
                or response.get('code') == ExecutionQueueLockError.code):
            try:
                if (response.get('ok') is not False or response.get('fault_kind') != 'queue'
                        or response.get('code') != ExecutionQueueLockError.code):
                    raise ValueError('inconsistent execution queue fault')
                fault = ExecutionQueueLockError.from_payload(response.get('queue_fault'))
            except ValueError as exc:
                self._discard_locked(terminate=True)
                raise AcceleratorWorkerError('Accelerator worker returned an invalid queue fault') from exc
            raise fault
        if response.get("ok") is not True:
            error_type = str(response.get("error_type") or "RuntimeError")
            detail = str(response.get("detail") or "")
            kind = str(response.get('fault_kind') or 'retryable')
            if kind == 'input':
                raise ValueError(f'{error_type}: {detail}')
            code = response.get('code')
            if code is None:
                code = 'gpu_allocation_failed' if kind == 'capacity' else 'gpu_provider_failed'
                detail = f'{error_type}: {detail}'
            raise AcceleratorWorkerError(detail, provider=provider,
                                         operation=response.get('operation') or operation, code=code, fault_kind=kind)
        return response.get("result"), self._generation

    def release(
        self,
        operation: str,
        payload: dict[str, Any],
        *,
        generation: int,
        quiet: bool | None = None,
        fault: ExecutionQueueLockError | None = None,
    ) -> None:
        # A finalizer may run after its request deadline. Preserve the release
        # obligation, and give it background admission without blocking that
        # response. One consumer drains all session releases for this client.
        task = _Release(operation, payload, generation, read_posture.active() if quiet is None else quiet)
        if fault is not None:
            task.failed(fault)
        with self._release_lock:
            self._releases.append(task)
            self._released.clear()
            try:
                self._start_releases_locked()
            except AcceleratorError:
                if fault is None:
                    raise
                # The queue fault already owns this retained obligation. A
                # missing cleanup thread must not retire its healthy worker.

    def _raise_release_fault(self):
        with self._release_lock:
            fault = next((task.fault for task in self._releases if task.fault is not None), None)
        if fault is not None:
            raise ExecutionQueueLockError.from_payload(fault)

    def _start_releases_locked(self):
        if self._releases and (self._release_worker is None or not self._release_worker.is_alive()):
            thread = threading.Thread(target=Context().run, args=(self._drain_releases,),
                                      name='daecore-model-release', daemon=True)
            self._release_worker = thread
            try:
                thread.start()
            except RuntimeError as exc:
                self._release_worker = None
                raise AcceleratorWorkerError('Session cleanup could not start; its obligation remains queued.',
                                             operation='session release') from exc

    def _drain_releases(self):
        while True:
            with self._release_lock:
                if not self._releases:
                    self._release_worker = None
                    self._released.set()
                    return
                task = self._releases[0]
            remaining = task.retry_at - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
                continue
            try:
                self.request(task.operation, task.payload, timeout_sec=_RELEASE_TIMEOUT_SEC,
                             start=False, generation=task.generation, quiet=task.quiet)
            except ExecutionQueueLockError as exc:
                task.failed(exc)
                continue
            except AcceleratorError:
                # A stale generation has no surviving allocation to release;
                # an unresponsive release retires the whole worker instead.
                pass
            except BaseException as exc:  # noqa: BLE001 - only the generation owning this release is retired
                # A failed cleanup controller cannot strand every future
                # allocation. Retire only the generation owning this release.
                self._dispatch_failure(exc, operation=task.operation, generation=task.generation, quiet=task.quiet)
            with self._release_lock:
                if self._releases and self._releases[0] is task:
                    self._releases.popleft()

    def shutdown(self) -> None:
        with self._io_lock:
            if self._closing:
                return
            self._closing = True
            thread = self._io_thread
            if thread is not None:
                self._calls.put(None)
        # Process shutdown, unlike caller expiry, ends native ownership. Kill
        # first so a blocked send/receive can unwind before the bounded join.
        process = self._process
        if process is not None and process.is_alive():
            try:
                process.terminate()
            except OSError:
                pass
        if thread is not None:
            thread.join(timeout=_SHUTDOWN_TIMEOUT_SEC)
            if thread.is_alive():
                # Keep quarantine and reject replacement work. The I/O owner
                # still owns its locks and any process finishing startup.
                _LOG.error('GPU dispatcher did not stop within the shutdown deadline')
                return
        with self._lock:
            with self._release_lock:
                self._releases.clear()
                self._released.set()
            self._discard_locked(terminate=True)
        with self._io_lock:
            self._io_thread = None
            self._closing = False


_CLIENT = _WorkerClient()


def _request_with_one_crash_retry(
    operation: str,
    payload: dict[str, Any],
    *,
    timeout_sec: float | None,
    provider: str,
) -> tuple[Any, int]:
    try:
        return _CLIENT.request(
            operation,
            payload,
            timeout_sec=timeout_sec,
            start=True,
            provider=provider,
        )
    except AcceleratorWorkerCrashed:
        return _CLIENT.request(
            operation,
            payload,
            timeout_sec=timeout_sec,
            start=True,
            provider=provider,
        )


def _release_remote_state(
    operation: str,
    identity_key: str,
    state: dict[str, Any],
) -> None:
    with state['lock']:
        identity = state.pop("identity", None)
        generation = state.pop("generation", None)
    if not isinstance(identity, str) or not isinstance(generation, int):
        return
    _CLIENT.release(
        operation,
        {identity_key: identity},
        generation=generation,
    )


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
        retry_on_crash: bool = True,
        operation_timeout_sec: float = NATIVE_OPERATION_SECONDS,
        geometry=None,
    ) -> None:
        self._model_path = str(Path(model_path).resolve())
        self._requested_providers = list(providers)
        self._intra_op_threads = intra_op_threads
        self._log_severity_level = log_severity_level
        self._disable_cpu_fallback = bool(disable_cpu_fallback)
        self._retry_on_crash = bool(retry_on_crash)
        self._operation_timeout_sec = float(operation_timeout_sec)
        self._geometry = geometry
        self._timing = threading.local()
        if not math.isfinite(self._operation_timeout_sec) or self._operation_timeout_sec <= 0:
            raise ValueError("Accelerator operation timeout must be finite and positive")
        self._state_lock = threading.RLock()
        self._release_state: dict[str, Any] = {'lock': threading.Lock()}
        self._finalizer = weakref.finalize(
            self,
            _release_remote_state,
            "release_session",
            "session_id",
            self._release_state,
        )
        # The client shutdown releases the entire child at interpreter exit;
        # individual finalizers must not start cleanup threads during atexit.
        self._finalizer.atexit = False
        self._create_remote()

    def _create_remote(self) -> None:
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
        if self._retry_on_crash:
            result, generation = _request_with_one_crash_retry(
                "create_session",
                payload,
                timeout_sec=self._operation_timeout_sec,
                provider=self._requested_providers[0],
            )
        else:
            result, generation = _CLIENT.request(
                "create_session",
                payload,
                timeout_sec=self._operation_timeout_sec,
                start=True,
                provider=self._requested_providers[0],
            )
        # Own the allocation before interpreting its reply. Closure and reply
        # publication share only this short lock, never a native call's wait.
        with self._release_state['lock']:
            if not self._finalizer.alive:
                _CLIENT.release('release_session', {'session_id': session_id}, generation=generation)
                raise ValueError('accelerator session was closed during construction')
            self._release_state.update({'identity': session_id, 'generation': generation})
        try:
            if not isinstance(result, dict) or set(result) != {
                'providers', 'provider_options', 'inputs', 'outputs',
            }:
                raise ValueError('unexpected fields')
            providers = tuple(str(value) for value in result['providers'])
            options = {name: dict(value) for name, value in result['provider_options'].items()}
            inputs = tuple(_NodeArg(**value) for value in result['inputs'])
            outputs = tuple(_NodeArg(**value) for value in result['outputs'])
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            self.close()
            raise AcceleratorWorkerError('Accelerator worker returned invalid session metadata') from exc
        with self._release_state['lock']:
            if not self._finalizer.alive:
                raise ValueError('accelerator session was closed during construction')
            self._session_id, self._generation = session_id, generation
            self._providers, self._provider_options = providers, options
            self._inputs, self._outputs = inputs, outputs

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
        if not self._finalizer.alive or not _CLIENT.generation_is_live(self._generation):
            return None
        return self._session_id, self._generation

    def _admission(self, operation):
        # Managed roles own replacement outside this proxy. Register their
        # batches before the shared proxy lock, so a queued watcher cannot hide
        # an interactive borrower. The child still holds the native OS lease.
        return (MODEL_SCHEDULER.dispatch(provider=self._requested_providers[0], operation=operation)
                if not self._retry_on_crash else nullcontext(None))

    def device_memory(self):
        """Read the serving worker's budget, never the caller's DXGI usage.

        Like local probes this is best-effort. A dead worker is still
        surfaced by run(), where the role's one recovery policy owns it.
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
                result, _generation = _CLIENT.request(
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
        with self._admission('run_session') as ticket, request_lock(
            self._state_lock, provider=self._requested_providers[0],
        ):
            if not self._finalizer.alive:
                raise ValueError('accelerator session is closed')
            try:
                result, _generation = self._run_remote(output_names, feeds, ticket=ticket)
            except AcceleratorWorkerCrashed:
                if not self._retry_on_crash:
                    raise
                self._create_remote()
                result, _generation = self._run_remote(output_names, feeds)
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
        return _CLIENT.request(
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
    retry_on_crash: bool = True,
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
            retry_on_crash=retry_on_crash,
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
        log_severity_level=log_severity_level, intra_op_threads=intra_op_threads, providers=providers,
    )
    if disable_cpu_fallback:
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    with MODEL_SCHEDULER.hold(provider=providers[0] if providers else 'unknown', operation='session construction'):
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
    result, _generation = _CLIENT.request(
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
    _CLIENT.shutdown()


atexit.register(_CLIENT.shutdown)

__all__ = [
    "AcceleratorSession",
    "AcceleratorWorkerCrashed",
    "AcceleratorWorkerError",
    "create_resident_session",
    "device_capacity",
    "reset_accelerator_worker_for_tests",
]
