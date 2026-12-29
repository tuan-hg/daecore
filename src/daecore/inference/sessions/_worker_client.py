"""Caller admission, detached native completion and queued session releases."""
from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from contextlib import nullcontext
from contextvars import Context
from queue import Empty, SimpleQueue
from typing import Any

from daecore import exception_text, read_posture
from daecore._exclusive_lock import ExecutionQueueLockError
from daecore.inference import execution
from daecore.inference.execution import (
    NATIVE_OPERATION_SECONDS,
    request_budget,
    wait_for_availability,
)
from daecore.inference.failures import AcceleratorError

from ._recovery import WorkerRecovery
from ._worker_protocol import (
    ModelWorkerError,
    _Call,
    _Release,
)
from ._worker_transport import _WorkerTransport

# Best-effort readings: bounded by, and charged to, the request's availability
# allowance rather than its operation deadline.
_MEMORY_PROBES = frozenset({'session_memory'})


_START_TIMEOUT_SEC = 20.0


_RELEASE_TIMEOUT_SEC = 2.0


_SHUTDOWN_TIMEOUT_SEC = 2.0


_LOG = logging.getLogger('daecore.inference.sessions.model_worker')


class _WorkerClient(_WorkerTransport):
    def __init__(
        self,
        *,
        worker_main,
        provider: str = 'GPU',
        start_timeout_sec: float = _START_TIMEOUT_SEC,
        clock=time.monotonic,
    ) -> None:
        super().__init__(worker_main, start_timeout_sec, provider)
        self.recovery = WorkerRecovery(self, clock)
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


    def request(
        self,
        operation: str,
        payload: dict[str, Any],
        *,
        timeout_sec: float | None,
        start: bool,
        generation: int | None = None,
        provider: str | None = None,
        ticket=None,
        quiet=False,
        model=None,
    ) -> tuple[Any, int]:
        provider = self.provider if provider is None else provider
        if operation == 'create_session' and ticket is None:
            self.prepare_construction(provider, model)
        with nullcontext(ticket) if ticket is not None else execution.MODEL_SCHEDULER.dispatch(
            provider=provider, operation=operation,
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
                raise execution.request_failure(AcceleratorError(code, provider=provider, operation=operation))
            started = time.perf_counter()
            deadline = started + seconds if math.isfinite(seconds) else None
            call = _Call(operation, payload, maximum=maximum, start=start, generation=generation,
                         provider=provider, deadline=deadline, ticket=lease.identity, quiet=quiet, model=model)
            self._submit_call(call, lease)
            return self._wait_for_call(call, budget, availability_limited, started)

    def prepare_construction(self, provider, model):
        """Admit a new session of ``model``: recovery waits first, then queued releases.

        A caller bringing its own model ticket to create_session calls this
        before taking it. The release cleanup needs a ticket of its own.
        """
        self.recovery.admit_construction(model)
        self._await_releases(provider)

    def _await_releases(self, provider):
        # A prior release must finish before replacement allocation.
        # Do not hold the cleanup consumer gate while waiting.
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

    def _submit_call(self, call, lease):
        lease.retain()
        try:
            with self._io_lock:
                if self._closing:
                    raise ModelWorkerError('The model worker is shutting down.')
                if self._io_thread is None or not self._io_thread.is_alive():
                    self._io_quiet = call.quiet
                    thread = threading.Thread(target=Context().run, args=(self._serve_calls,),
                                              name='daecore-model-io', daemon=True)
                    thread.start()
                    self._io_thread = thread
                self._calls.put((call, lease))
        except BaseException:
            lease.release()
            raise

    def _wait_for_call(self, call, budget, availability_limited, started):
        operation, payload, deadline = call.operation, call.payload, call.deadline
        provider = call.provider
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
                raise execution.request_failure(AcceleratorError(code, provider=provider, operation=operation))
            if budget is not None and operation not in _MEMORY_PROBES:
                from daecore.stage_timings import current_timings

                timings = current_timings()
                if timings is not None:
                    timings.add_elapsed('model_queue_wait', call.admission_seconds)
                budget.wait_remaining = max(0., budget.wait_remaining - call.admission_wait)
                if budget.batch_waits:
                    budget.batch_waits[-1]['wait_ms'] += call.admission_seconds * 1000
            if call.error is not None:
                raise execution.request_failure(call.error)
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
                            call.error = ModelWorkerError('The model worker dispatcher stopped.',
                                                                provider=call.provider, operation=call.operation)
                            lease.release()
                            call.done.set()

    def _dispatch_failure(self, exc, *, operation='dispatch', generation=None, quiet=False):
        with self._lock:
            if generation is None or generation == self._generation:
                self._discard_locked(terminate=True)
        try:
            if not quiet:
                _LOG.exception('Model worker dispatcher recovered from an unexpected failure')
        except Exception:  # noqa: BLE001 - a broken logging handler cannot disable dispatch
            pass
        return ModelWorkerError(f'Model worker dispatch failed ({exception_text.error_kind(exc)}).',
                                      provider=self.provider, operation=operation)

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
                    self._dispose_abandoned(call, result, error)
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


    def _dispose_abandoned(self, call, result, error):
        if error is not None:
            if not call.quiet and (not isinstance(error, AcceleratorError) or not error.temporary):
                _LOG.warning('Detached model work %s failed: %s',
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
                    _LOG.exception('Could not release an abandoned model session')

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
                raise ModelWorkerError('Session cleanup could not start; its obligation remains queued.',
                                             provider=self.provider, operation='session release') from exc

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

    def unload_unused(self, idle_seconds: float) -> bool:
        """Stop the worker if it has run no model for ``idle_seconds``; the next use of a session starts it again.

        Only its exit returns the memory: after closing the sessions alone, most of it stays in the process. Recovery
        hears nothing of a stop on purpose. False when another model is running or waiting.
        """
        try:
            with execution.MODEL_SCHEDULER.dispatch(provider=self.provider, operation='idle unload', background_timeout=0.), \
                    self._lock:
                unused = self.unused_seconds()
                if self._closing or unused is None or unused < idle_seconds:
                    return False
                self.unloaded_generation = self._generation
                self._discard_locked(terminate=True)
                return True
        except AcceleratorError:
            return False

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
                _LOG.error('Model worker dispatcher did not stop within the shutdown deadline')
                return
        with self._lock:
            with self._release_lock:
                self._releases.clear()
                self._released.set()
            self._discard_locked(terminate=True)
        with self._io_lock:
            self._io_thread = None
            self._closing = False
