"""Child process ownership, native watchdogs and socket response validation."""
from __future__ import annotations

import math
import socket
import threading
import time
import uuid
from dataclasses import replace
from multiprocessing.connection import Connection

from daecore._exclusive_lock import ExecutionQueueLockError
from daecore.inference.execution import record_background_hold
from daecore.inference.failures import AcceleratorError
from daecore.relay_support.processes import CPU_WORKER, GPU_WORKER
from daecore.subprocesses import windowless_spawn_context

from ._worker_protocol import (
    ModelWorkerCrashed,
    ModelWorkerError,
    _valid_seconds,
)

# What counts as using a worker. Reading its memory or releasing a session does not.
_MODEL_WORK = frozenset({'create_session', 'run_session'})


def _worker_bootstrap(connection, reserve_mb: int, worker_main) -> None:
    from daecore.inference.memory_budget import pin_gpu_reserve_mb

    pin_gpu_reserve_mb(reserve_mb)
    worker_main(connection)


class _WorkerTransport:
    """Own one child generation and its bounded socket exchanges."""

    def __init__(self, worker_main, start_timeout_sec, provider):
        self._worker_main = worker_main
        # Names this worker's domain in the failures it reports itself.
        self.provider = provider
        self._start_timeout_sec = float(start_timeout_sec)
        self._lock = threading.RLock()
        self._process = None
        self._connection = None
        self._request_id = 0
        self._generation = 0
        self._quarantined = False
        self._instance = uuid.uuid4().hex
        self._used_at = time.monotonic()
        self.unloaded_generation = 0  # the last one stopped for lack of use, 0 before any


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


    def unused_seconds(self) -> float | None:
        """How long a running worker has built and run no model, or None without one. Waits for no lock."""
        process = self._process
        return time.monotonic() - self._used_at if process is not None and process.is_alive() else None


    def _start_locked(self, *, deadline: float) -> None:
        if self._closing:
            raise ModelWorkerError('The model worker is shutting down.')
        if self._process is not None and self._process.is_alive():
            if self._quarantined:
                raise ModelWorkerError('The retired worker has not exited; another worker cannot start yet.')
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
            name=GPU_WORKER if self.provider == 'GPU' else CPU_WORKER,
            daemon=True,
        )
        try:
            process.start()
        except (OSError, RuntimeError) as exc:
            parent.close()
            child.close()
            raise ModelWorkerError(
                f"Model worker could not start: {exc}"
            ) from exc
        child.close()
        self._process = process
        self._connection = parent
        if self._closing:
            self._discard_locked(terminate=True, wait_seconds=.1)
            raise ModelWorkerError('The model worker shut down during startup.')
        startup_wait = max(0., min(self._start_timeout_sec, deadline - time.perf_counter()))
        if not parent.poll(startup_wait):
            self._discard_locked(terminate=True, wait_seconds=.1)
            raise ModelWorkerError("Model worker did not become ready", code='gpu_execution_timeout',
                                         operation='worker startup')
        try:
            ready = parent.recv()
        except (EOFError, OSError) as exc:
            exit_code = self._exit_code_locked()
            self._discard_locked(terminate=True)
            raise ModelWorkerCrashed(
                exit_code=exit_code,
                operation="startup",
            ) from exc
        if ready != {"kind": "ready"}:
            self._discard_locked(terminate=True)
            raise ModelWorkerError("Model worker returned an invalid ready frame")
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


    def _connection_for(self, call):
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
            raise ModelWorkerCrashed(
                exit_code=None,
                operation=operation,
            )
        if process is None or connection is None or not process.is_alive():
            exit_code = self._exit_code_locked()
            self._discard_locked(terminate=False)
            raise ModelWorkerCrashed(
                exit_code=exit_code,
                operation=operation,
            )
        return process, connection

    def _exchange_locked(self, call, process, connection, message):
        operation, provider = call.operation, call.provider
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
            raise ModelWorkerError('The worker was stopped.',
                                         code='gpu_execution_timeout', provider=provider, operation=operation)
        if failure is not None:
            exit_code = self._exit_code_locked()
            self._discard_locked(terminate=True)
            raise ModelWorkerCrashed(
                exit_code=exit_code,
                operation=operation,
            ) from failure
        return response

    def _validate_response(self, response, request_id, call):
        operation = call.operation
        if not isinstance(response, dict) or (
            response.get("request_id") != request_id
            or set(response).difference({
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
                "admission_seconds",
                "hold_seconds",
                "queue_fault",
                "provider",
                "evidence",
            })
        ):
            self._discard_locked(terminate=True)
            raise ModelWorkerError(
                f"Model worker returned an invalid {operation} response"
            )
        spent, waited = response.get('admission_wait'), response.get('admission_seconds')
        allowance = 0. if call.admission is None else call.admission['wait_remaining']
        if not _valid_seconds(spent) or spent > allowance or not _valid_seconds(waited):
            self._discard_locked(terminate=True)
            raise ModelWorkerError('Model worker returned invalid admission wait')
        held = response.get('hold_seconds')
        if 'hold_seconds' not in response or (held is not None and not _valid_seconds(held)):
            self._discard_locked(terminate=True)
            raise ModelWorkerError('Model worker returned invalid execution duration')
        call.admission_wait, call.admission_seconds = spent, waited
        observations = response.get('memory_decisions', [])
        if not isinstance(observations, list) or not all(isinstance(row, dict) for row in observations):
            self._discard_locked(terminate=True)
            raise ModelWorkerError('Model worker returned invalid memory observations')
        if call.budget is not None:
            call.budget.memory_decisions.extend(observations)

    def _raise_queue_fault(self, response):
        if (response.get('fault_kind') == 'queue' or 'queue_fault' in response
                or response.get('code') == ExecutionQueueLockError.code):
            try:
                if (response.get('ok') is not False or response.get('fault_kind') != 'queue'
                        or response.get('code') != ExecutionQueueLockError.code):
                    raise ValueError('inconsistent execution queue fault')
                fault = ExecutionQueueLockError.from_payload(response.get('queue_fault'))
            except ValueError as exc:
                self._discard_locked(terminate=True)
                raise ModelWorkerError('Model worker returned an invalid queue fault') from exc
            raise fault

    def _reported_failure(self, response, call):
        """The model failure the worker reported, if any; a malformed one fences it."""
        if response.get("ok") is True:
            return None
        try:
            return ModelWorkerError.from_payload({key: response.get(key) for key in
                ('code', 'provider', 'operation', 'detail', 'fault_kind', 'evidence')})
        except ValueError as exc:
            self._discard_locked(terminate=True)
            raise ModelWorkerError('Model worker returned an invalid model failure',
                                         provider=call.provider, operation=call.operation) from exc

    def _observed_failure(self, fault, call, *, fenced=False):
        if fault.evidence.attempt_id is None:
            generation = self._generation if call.generation is None else call.generation
            fault = fault.copy(provider=call.provider if fault.provider == 'GPU' else fault.provider,
                evidence=replace(fault.evidence,
                    attempt_id=f'{self._instance}:{generation}:{call.attempt_id}', worker_generation=generation,
                    session_id=call.payload.get('session_id', fault.evidence.session_id)))
        if fault.evidence.worker_generation != self._generation:
            return fault  # stale proxies join recovery; they cannot retire its replacement
        fault = self.recovery.observe_failure(fault, model=call.model, frozen=call.frozen)
        if fault.worker_invalid and not fenced:
            # Fence before publication, including abandoned calls. Replacement
            # cannot overlap a context whose process exit is still uncertain.
            self._discard_locked(terminate=True, wait_seconds=.1)
        return fault

    def _execute_locked(self, call):
        operation = call.operation
        if operation == 'release_session' and (call.generation or math.inf) <= self.unloaded_generation:
            return None, call.generation  # the session ended with its worker
        if operation in _MODEL_WORK:
            self._used_at = time.monotonic()
        message = {
            "operation": operation,
            "ticket": call.ticket,
            "admission": call.admission,
            "quiet": call.quiet,
            "execution_provider": call.provider,
            **call.payload,
        }
        held, outcome = None, 'error'
        try:
            try:
                process, connection = self._connection_for(call)
                self._request_id += 1
                request_id = self._request_id
                message['request_id'] = request_id
                response = self._exchange_locked(call, process, connection, message)
                self._validate_response(response, request_id, call)
                held = response['hold_seconds']
                self._raise_queue_fault(response)
                reported = self._reported_failure(response, call)
            except AcceleratorError as fault:
                # These failures already fenced their worker, or had none.
                observed = self._observed_failure(fault, call, fenced=True)
                if observed is fault:
                    raise
                raise observed from fault
            if reported is not None:
                fault = self._observed_failure(reported, call)
                if fault.fault_kind == 'input':
                    # The caller's input error stays one, after any worker
                    # scope its diagnosis proved unsafe is fenced.
                    raise ValueError(f"{response.get('error_type') or 'RuntimeError'}: {fault.detail}")
                raise fault
            if operation == 'run_session':
                self.recovery.observe_success(self._generation, call.payload.get('session_id'), model=call.model)
            outcome = 'completed'
            return response.get("result"), self._generation
        finally:
            if operation in _MODEL_WORK:
                self._used_at = time.monotonic()
            if call.budget is None and not call.quiet:
                record_background_hold(call.provider, operation, held, outcome=outcome, batch=call.batch_hold)
