"""Request budgets and user-wide admission for every native model batch.

The request owns one allowance for availability waits and checks. Started
native work has its own hard deadline and can outlive the caller's wait.
"""
from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from contextvars import Context, ContextVar
from dataclasses import dataclass, field
from queue import Empty, SimpleQueue

from daecore import read_posture
from daecore._exclusive_lock import ExecutionQueueLockError
from daecore.inference.failures import AcceleratorError, accelerator_failure
from daecore.relay_support.diagnostics import stderr_note
from daecore.request_deadline import RequestDeadlineExceeded, current_deadline, read_budget
from daecore.stage_timings import stage

AVAILABILITY_WAIT_SECONDS = 2.0
# One step of waiting for a one-row memory shortage to clear before admission
# measures again; the request's availability allowance bounds the steps.
MEMORY_RETRY_SECONDS = 0.25
NATIVE_OPERATION_SECONDS = 30.0
RESPONSE_RESERVE_SECONDS = 0.5
QUEUE_FAULT_RETRY_SECONDS = 1.0
GPU_PROVIDERS = frozenset({'CUDAExecutionProvider', 'WebGpuExecutionProvider'})



def report_queue_cleanup_fault(error):
    """Diagnostics cannot replace the body or abandon its retained cleanup."""
    import logging

    try:
        logging.getLogger(__name__).error('Deferred model queue cleanup failed: %s', error)
    except Exception:  # noqa: BLE001 - cleanup still owns the fault when its logger is broken
        stderr_note(f'daecore: deferred model queue cleanup failed ({error}).', bounded=True)


class RecoveryAllowance:
    """The one inline model-owner replacement a caller's request may spend.

    A request's nested steps share it, whichever model or step needs it.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.used = False

    def claim(self) -> bool:
        with self._lock:
            if self.used:
                return False
            self.used = True
            return True


@dataclass
class RequestBudget:
    deadline: float | None
    wait_remaining: float = AVAILABILITY_WAIT_SECONDS
    failures: list[AcceleratorError] = field(default_factory=list)
    batch_waits: list[dict] = field(default_factory=list)
    memory_decisions: list[dict] = field(default_factory=list)
    recovery: RecoveryAllowance = field(default_factory=RecoveryAllowance, repr=False)

    def operation_seconds(self, maximum: float) -> float:
        if self.deadline is None:
            return maximum
        return max(0., min(maximum, self.deadline - time.perf_counter() - RESPONSE_RESERVE_SECONDS))


_REQUEST: ContextVar[RequestBudget | None] = ContextVar('inference_request', default=None)
_FINAL_BATCH: ContextVar[bool] = ContextVar('inference_final_batch', default=True)
_BATCH_HOLD: ContextVar[object | None] = ContextVar('inference_batch_hold', default=None)
_WAIT_POLICY: ContextVar[str] = ContextVar('inference_wait_policy', default='allowance')
WAIT_POLICIES = frozenset({'allowance', 'required', 'never'})


@contextmanager
def inference_batch(*, final: bool, plan=None, rows=None, tokens=None):
    """Mark the final batch and bind its background hold to the owning geometry."""
    if type(final) is not bool:
        raise ValueError('final batch marker must be a boolean')
    token = _FINAL_BATCH.set(final)
    batch = (plan, rows, tokens) if plan is not None and request_budget() is None else None
    observation = _BATCH_HOLD.set(batch)
    try:
        yield
    finally:
        _BATCH_HOLD.reset(observation)
        _FINAL_BATCH.reset(token)


def final_inference_batch() -> bool:
    """Unmarked direct session calls are complete single-batch operations."""
    return _FINAL_BATCH.get()


@contextmanager
def inference_wait(policy: str):
    """How long model admissions in this scope may wait inside an agent's request.

    'allowance' shares the request's availability allowance. 'required' work, which
    a complete response needs (the query embedding, reranking and the duplicate
    check), may wait through the execution budget; its waiting still spends the allowance, so 'allowance'
    work after it gets only what is left. 'never' takes a free turn or none. A dispatched call carries its policy to the executor; work outside
    an agent's request keeps its own limits.
    """
    if policy not in WAIT_POLICIES:
        raise ValueError(f'unknown inference wait policy: {policy!r}')
    token = _WAIT_POLICY.set(policy)
    try:
        yield
    finally:
        _WAIT_POLICY.reset(token)


def inference_wait_policy() -> str:
    """This scope's wait policy, which a dispatched call carries to its executor."""
    return _WAIT_POLICY.get()


def _allowance_seconds(budget: RequestBudget) -> float:
    # Counted from an admission's first contention; 'never' has none.
    if _WAIT_POLICY.get() == 'never':
        return 0.
    return max(0., min(budget.wait_remaining, NATIVE_OPERATION_SECONDS))


def _required_until(budget: RequestBudget) -> float | None:
    """When 'required' work stops waiting: one fixed time, wherever its wait begins."""
    if _WAIT_POLICY.get() != 'required':
        return None
    if budget.deadline is None:
        return time.perf_counter() + NATIVE_OPERATION_SECONDS
    return budget.deadline - RESPONSE_RESERVE_SECONDS


@contextmanager
def bounded_step(seconds: float):
    """Work that gives up after ``seconds``, inside a call whose own deadline may come later: its model
    waits, model calls and reads end at whichever comes first. Yields when that is, on the performance clock.

    The one step allowed a shorter clock than its call is remember's look-up of related memories, optional
    work that runs after the save.
    """
    outer = _REQUEST.get()
    end = time.perf_counter() + seconds
    if outer is not None and outer.deadline is not None:
        end = min(end, outer.deadline - RESPONSE_RESERVE_SECONDS)
    step = RequestBudget(end + RESPONSE_RESERVE_SECONDS)
    if outer is not None:
        step.recovery = outer.recovery
    token = _REQUEST.set(step)
    try:
        with read_budget(within=end - time.perf_counter()):
            yield end
    except RequestDeadlineExceeded:
        # A model wait that outlasts the step reports the call's deadline. While the call still has
        # time, only the step's own clock ran out; the call's expiry goes on to the tool boundary.
        if (deadline := current_deadline()) is None or deadline.remaining() <= 0:
            raise
        raise TimeoutError('the step ran out of its allowance') from None
    finally:
        _REQUEST.reset(token)


@contextmanager
def inference_request(*, deadline: float | None):
    existing = _REQUEST.get()
    if existing is not None:
        yield existing
        return
    budget = RequestBudget(deadline)
    token = _REQUEST.set(budget)
    try:
        yield budget
    finally:
        _REQUEST.reset(token)
        if budget.batch_waits:
            import json

            from daecore.observability.profile_io import profile_write

            payload = {
                'queue_ms': sum(row['wait_ms'] for row in budget.batch_waits),
                'batches': budget.batch_waits,
            }
            if budget.memory_decisions:
                payload['memory'] = budget.memory_decisions
            profile_write('daecore profile: model_queue ' + json.dumps(payload, separators=(',', ':')))


def request_budget() -> RequestBudget | None:
    return _REQUEST.get()


def current_batch_hold():
    """Capture the batch binding before dispatching to the worker I/O thread."""
    return _BATCH_HOLD.get()


def record_background_hold(provider, operation, seconds, *, outcome, batch=None):
    """Publish one executor's measured hold through the shared observation owner."""
    from daecore.observability.rolling import record_background_model_hold

    record_background_model_hold(provider, operation, seconds, outcome=outcome)
    if batch is not None and outcome == 'completed' and operation in {'inference', 'run_session'}:
        plan, rows, tokens = batch
        plan.observe_hold(rows, tokens, seconds)


@contextmanager
def request_scope(budget: RequestBudget | None):
    """Serve a dispatched call under its caller's request budget, if it had one.

    The executing process can then tell an agent's request from background work.
    """
    if budget is None:
        yield
        return
    token = _REQUEST.set(budget)
    try:
        yield
    finally:
        _REQUEST.reset(token)


def record_failure(exc: BaseException, *, operation: str | None = None) -> None:
    """Record an abandoned provider path, including one served by a fallback.

    A successful smaller-batch retry on the same provider is not a degradation.
    """
    budget = _REQUEST.get()
    exc = accelerator_failure(exc)
    if budget is not None and exc is not None:
        if operation is not None:
            exc = exc.copy(operation=operation)
        if not any((row.code, row.provider, row.operation) == (exc.code, exc.provider, exc.operation)
                   for row in budget.failures):
            budget.failures.append(exc)


def operation_seconds(maximum: float = NATIVE_OPERATION_SECONDS) -> float:
    budget = _REQUEST.get()
    return budget.operation_seconds(maximum) if budget is not None else maximum


def _wait_limit(*, availability=True) -> tuple[float, bool]:
    """Capture both the duration and which budget bound the timed wait.

    A platform may return just before the clock reaches a timed wait's end.
    Its selected limiting budget, rather than a later clock sample, owns the
    refusal. Read the operation budget once so that comparison cannot race.
    """
    budget = _REQUEST.get()
    if budget is None:
        return NATIVE_OPERATION_SECONDS, False
    operation = budget.operation_seconds(float('inf'))
    if not availability:
        return operation, True
    seconds = _allowance_seconds(budget)
    if (until := _required_until(budget)) is not None:
        seconds = max(seconds, until - time.perf_counter())
        if budget.deadline is not None:
            seconds = max(seconds, operation)
    return min(seconds, operation, NATIVE_OPERATION_SECONDS), operation <= min(seconds, NATIVE_OPERATION_SECONDS)


def _spend_wait(started: float, allowance: float | None = None) -> None:
    """Charge one wait to the request. A wait that ran out spent its whole
    allowance, even when the platform ended it slightly early."""
    budget = _REQUEST.get()
    if budget is not None:
        spent = max(time.perf_counter() - started, allowance or 0.)
        budget.wait_remaining = max(0., budget.wait_remaining - spent)


_DECLINING: ContextVar[bool] = ContextVar('inference_declining', default=False)


@contextmanager
def declining():
    """Model work in this scope that runs out of time declines instead of ending the call.

    For optional work, such as reranking, whose caller keeps the order it
    already has: a wait that reaches the call's execution deadline raises the
    caller-limit error, never the request's deadline result, while the reply
    reserve is still ahead. Once the call's own deadline has passed, the call
    ends as it would anywhere else.
    """
    token = _DECLINING.set(True)
    try:
        yield
    finally:
        _DECLINING.reset(token)


def request_failure(error: BaseException) -> BaseException:
    """Keep caller expiry out of model-outage fallbacks, including worker replies.

    Isolated executors have an inference budget but no bound request deadline;
    they keep their serializable accelerator error. The caller translates it
    after transport, under its own deadline and lifecycle ownership. Inside
    :func:`declining` it stays that error while the call still has time.
    """
    if isinstance(error, AcceleratorError) and error.code == 'gpu_request_deadline':
        deadline = current_deadline()
        if deadline is not None and not (_DECLINING.get() and deadline.remaining() > 0):
            return deadline.deadline_error()
    return error


def _wait_failure(*, provider: str, operation: str, deadline_limited=False) -> BaseException:
    code = 'gpu_request_deadline' if deadline_limited or operation_seconds() <= 0 else 'gpu_queue_timeout'
    return request_failure(AcceleratorError(code, provider=provider, operation=operation))


_LATEST_START: ContextVar[float | None] = ContextVar('inference_latest_start', default=None)


@contextmanager
def start_within(seconds: float):
    """Within this scope native work waits at most ``seconds`` for its turn, then declines.

    A pass that may decline, such as a fallback's, prices its remaining work
    against the request's time before each batch. A turn that comes later
    than that leaves too little to finish, so the pass stops as its caller's
    own limit instead of waiting into the request's deadline.
    """
    token = _LATEST_START.set(time.perf_counter() + max(0., seconds))
    try:
        yield
    finally:
        _LATEST_START.reset(token)


class _AdmissionWait:
    """One blocked interval, capped by the caller's fixed execution deadline."""

    def __init__(self, budget, background_timeout):
        self.budget = budget
        self.operation_deadline = None if budget is None or budget.deadline is None else budget.deadline - RESPONSE_RESERVE_SECONDS
        self.seconds = _allowance_seconds(budget) if budget is not None else background_timeout
        self.until = _required_until(budget) if budget is not None else None
        self.latest_start = _LATEST_START.get()
        self.started = None
        self.ran_out = False

    def on_wait(self):
        if self.started is None:
            self.started = time.perf_counter()

    def deadline(self):
        end = None if self.seconds is None else (self.started if self.started is not None else time.perf_counter()) + self.seconds
        if self.until is not None:
            # Required work waits until a fixed time, never less than its allowance.
            end = self.until if end is None else max(end, self.until)
        if self.operation_deadline is not None:
            end = self.operation_deadline if end is None else min(end, self.operation_deadline)
        if self.latest_start is not None:
            end = self.latest_start if end is None else min(end, self.latest_start)
        return end

    def control_deadline(self):
        # An unbounded queue wait does not authorize a stuck coordination lock.
        # Capture a fresh finite bound for each short metadata operation.
        return (time.perf_counter() + NATIVE_OPERATION_SECONDS
                if self.seconds is None and self.operation_deadline is None else self.deadline)

    def check(self):
        end = self.deadline()
        if ((self.operation_deadline is not None and time.perf_counter() >= self.operation_deadline)
                or (self.started is not None and end is not None and time.perf_counter() >= end)):
            raise TimeoutError('Native execution admission timed out')

    def pause(self):
        self.on_wait()
        self.check()
        end = self.deadline()
        time.sleep(.001 if end is None else max(0., min(.001, end - time.perf_counter())))

    def failure(self, *, provider, operation):
        expired = (self.operation_deadline is not None and
                   (self.deadline() == self.operation_deadline or time.perf_counter() >= self.operation_deadline))
        if not expired and self.latest_start is not None and time.perf_counter() >= self.latest_start:
            # Not through the request's deadline result: the pass declines, and
            # its caller keeps the order it already has.
            return AcceleratorError('gpu_request_deadline', provider=provider, operation=operation,
                                    detail='its turn came too late to finish in the time left')
        self.ran_out = not expired
        return request_failure(AcceleratorError('gpu_request_deadline' if expired else 'gpu_queue_timeout',
                                               provider=provider, operation=operation))

    def finish(self):
        spent = 0. if self.started is None else time.perf_counter() - self.started
        if self.budget is not None:
            # A wait that ran out spent its whole allowance, even when the
            # platform ended a timed wait slightly early.
            charged = max(spent, self.seconds) if self.ran_out else spent
            self.budget.wait_remaining = max(0., self.budget.wait_remaining - charged)
        return spent


def wait_for_availability(wait, *, provider: str, operation: str) -> None:
    """Wait for a dependency using the request's remaining availability allowance."""
    ready = wait(timeout=0)
    deadline_limited = False
    if not ready:
        seconds, deadline_limited = _wait_limit()
        started, ran_out = time.perf_counter(), False
        try:
            with stage('model_queue_wait'):
                ready = wait(timeout=seconds)
            ran_out = not ready
        finally:
            _spend_wait(started, seconds if ran_out else None)
    if operation_seconds() <= 0:
        raise request_failure(AcceleratorError('gpu_request_deadline', provider=provider, operation=operation))
    if not ready:
        raise _wait_failure(provider=provider, operation=operation, deadline_limited=deadline_limited)


def wait_for_memory() -> bool:
    """Wait one short step for a measured one-row memory shortage to clear.

    The step spends the request's availability allowance, never its whole
    execution budget: the plan permits a bounded wait at the smallest batch,
    not an open-ended one. False, without waiting, when the request has no
    allowance or time left, and for work outside a request, which keeps its
    own pacing; the caller then keeps its refusal.
    """
    budget = _REQUEST.get()
    if budget is None:
        return False
    step = min(MEMORY_RETRY_SECONDS, _allowance_seconds(budget), budget.operation_seconds(float('inf')))
    if step <= 0:
        return False
    started = time.perf_counter()
    try:
        # Timed as a model queue wait: it spends the same availability allowance.
        with stage('model_queue_wait'):
            time.sleep(step)
    finally:
        _spend_wait(started)
    return budget.operation_seconds(float('inf')) > 0


@contextmanager
def request_lock(lock, *, provider: str, availability_wait: bool = True):
    """Bound model contention; initialization dependencies use the execution deadline."""
    if _REQUEST.get() is None:
        with lock:
            yield
        return
    acquired, late = lock.acquire(blocking=False), False
    if not acquired:
        started, ran_out = time.perf_counter(), False
        try:
            seconds, deadline_limited = _wait_limit(availability=availability_wait)
            if (latest := _LATEST_START.get()) is not None and latest - started < seconds:
                # A pass that may decline waits for the lock no longer than its latest useful start.
                seconds, late = max(0., latest - started), True
            with stage('model_queue_wait'):
                acquired = lock.acquire() if seconds == float('inf') else lock.acquire(timeout=seconds)
            ran_out = not acquired
        finally:
            if availability_wait:
                _spend_wait(started, seconds if ran_out else None)
    if not acquired:
        if late and operation_seconds() > 0:
            raise AcceleratorError('gpu_request_deadline', provider=provider, operation='model admission',
                                   detail='its turn came too late to finish in the time left')
        raise _wait_failure(provider=provider, operation='model admission', deadline_limited=deadline_limited)
    try:
        if operation_seconds() <= 0:
            raise request_failure(AcceleratorError('gpu_request_deadline', provider=provider, operation='model admission'))
        yield
    finally:
        lock.release()


class _DispatchTicket:
    """The caller and I/O owner share cancellation, never the native OS handle."""

    def __init__(self, state, identity, complete, *, quiet=False):
        self.state, self.identity = state, identity
        self._complete = complete
        self._lock = threading.Lock()
        self._references = 1
        self._quiet = quiet or read_posture.active()

    def retain(self):
        with self._lock:
            if not self._references:
                raise RuntimeError('native dispatch has already ended')
            self._references += 1

    def release(self):
        with self._lock:
            self._references -= 1
            if self._references == 0:
                self._complete(self.state, self.identity, quiet=self._quiet)


@dataclass
class _Completion:
    state: object
    identity: str
    native: object = None
    quiet: bool = False
    ready_at: float = 0.0

    @property
    def key(self):
        return self.state, self.identity, self.native


@dataclass
class _NativeScope:
    pid: int
    thread: int
    active: bool = True
    hold_seconds: float | None = None
    memory_decisions: list[dict] = field(default_factory=list)


class ModelScheduler:
    """One user-wide FIFO queue per class, with strict interactive priority.

    Dispatchers register and wait BEFORE sending work to a native worker. The
    executor adopts that ticket and owns the actual OS lease. A parent exit or
    a caller deadline cannot unlock a child still inside native code.
    """

    def __init__(self):
        self._cleanup = SimpleQueue()
        self._scope = ContextVar('native_execution', default=None)
        self._state_lock = threading.Lock()
        self._cached = None
        self._completions = SimpleQueue()
        self._completion_lock = threading.Lock()
        self._completion_thread = None
        self._completion_runner = threading.Lock()
        self._completion_wake = threading.Event()
        self._pending_completions = {}
        self._fault_lock = threading.Lock()
        self._completion_faults = {}
        self._noted_faults = set()

    def _state(self, *, deadline=None, on_wait=None):
        from daecore.inference._execution_state import ExecutionState, thread_lock
        from daecore.lifecycle_gate import lifecycle_control_dir

        # Environment changes are test isolation boundaries. Production keeps
        # one namespace across homes; only the platform user control root picks it.
        key = (os.getpid(), *(os.environ.get(name) for name in (
            'LOCALAPPDATA', 'XDG_RUNTIME_DIR', 'XDG_STATE_HOME', 'HOME', 'USERPROFILE',
            'DAECORE_HOME',
        )))
        with thread_lock(self._state_lock, deadline=deadline, on_wait=on_wait):
            if self._cached is None or self._cached[0] != key:
                self._cached = (key, ExecutionState(lifecycle_control_dir(), deadline=deadline, on_wait=on_wait))
            return self._cached[1]

    def _completion_fault(self, state):
        with self._fault_lock:
            return max((fault for key, fault in self._completion_faults.items() if key[0] is state),
                       key=lambda fault: fault[3], default=None)

    def _raise_completion_fault(self, state):
        if (fault := self._completion_fault(state)) is not None:
            lock, number, winerror, _ready = fault
            raise ExecutionQueueLockError(lock, number, winerror)

    def _retain_fault(self, item, error):
        item.ready_at = time.monotonic() + QUEUE_FAULT_RETRY_SECONDS
        with self._fault_lock:
            # Keep facts, never a traceback that can retain a model batch.
            self._completion_faults[item.key] = (error.lock, error.errno, error.winerror, item.ready_at)
            report = not item.quiet and item.state not in self._noted_faults
            if report:
                self._noted_faults.add(item.state)
        if report:
            report_queue_cleanup_fault(error)

    def _complete(self, state, identity, *, native=None, quiet=False):
        item = _Completion(state, identity, native, quiet or read_posture.active())
        if (fault := self._completion_fault(state)) is not None:
            item.ready_at = fault[3]
        else:
            try:
                if state.complete(identity, native=native, deadline=time.perf_counter()) is not False:
                    return
            except ExecutionQueueLockError as exc:
                if native is not None and native.closed:
                    raise
                self._retain_fault(item, exc)
        self._completions.put(item)
        self._completion_wake.set()
        self._start_completions(quiet=item.quiet)

    def _start_completions(self, *, quiet=False):
        # A resource shortage can prevent thread creation. Keep the pending
        # cancellation and retry on the next ordinary admission. A current
        # starter or departing worker takes responsibility if this lock is busy.
        if ((self._completions.empty() and not self._pending_completions)
                or not self._completion_lock.acquire(blocking=False)):
            return
        try:
            if self._completion_thread is None and not self._completion_runner.locked():
                thread = threading.Thread(target=Context().run, args=(self._finish_completions,),
                                          name='daecore-model-queue-cleanup', daemon=True)
                self._completion_thread = thread
                try:
                    thread.start()
                except RuntimeError as exc:
                    # No thread could be created: the work stays queued for the
                    # next admission, and the dispatch keeps its own outcome,
                    # even when this note cannot be written.
                    self._completion_thread = None
                    if not quiet:
                        stderr_note(f'daecore: model queue cleanup waits for the next admission ({exc}).')
                except BaseException:
                    self._completion_thread = None
                    raise
        finally:
            self._completion_lock.release()

    def _finish_completions(self):
        if not self._completion_runner.acquire(blocking=False):
            return
        try:
            while True:
                self._completion_wake.clear()
                with self._completion_lock:
                    try:
                        item = self._completions.get_nowait()
                    except Empty:
                        item = None
                    while item is not None:
                        self._pending_completions.setdefault(item.key, item)
                        if self._completions.empty():
                            break
                        try:
                            item = self._completions.get_nowait()
                        except Empty:
                            break
                    if not self._pending_completions:
                        self._completion_thread = None
                        break
                # Finish native ownership before trying to withdraw its dispatcher.
                for key, item in sorted(tuple(self._pending_completions.items()),
                                        key=lambda pair: pair[1].native is None):
                    fault = self._completion_fault(item.state)
                    if fault is not None:
                        item.ready_at = max(item.ready_at, fault[3])
                    if item.ready_at > time.monotonic():
                        continue
                    try:
                        kwargs = {'native': item.native} if item.native is not None else {}
                        if item.state.complete(item.identity, **kwargs) is False:
                            item.ready_at = time.monotonic() + QUEUE_FAULT_RETRY_SECONDS
                            continue
                    except ExecutionQueueLockError as exc:
                        self._retain_fault(item, exc)
                        continue
                    except Exception as exc:  # noqa: BLE001 - a failed release is reported, never retried as acquisition
                        if not item.quiet:
                            report_queue_cleanup_fault(exc)
                    del self._pending_completions[key]
                    with self._fault_lock:
                        self._completion_faults.pop(key, None)
                        if not any(other[0] is item.state for other in self._completion_faults):
                            self._noted_faults.discard(item.state)
                if self._pending_completions:
                    delay = max(0., min(item.ready_at for item in self._pending_completions.values())
                                - time.monotonic())
                    self._completion_wake.wait(delay)
        finally:
            self._completion_runner.release()
        # An enqueue can race the final empty check while its producer cannot
        # take the mutex. Recheck after releasing it so that work has an owner.
        # A producer can have queued a frozen read after the empty check.
        # The new worker applies each ticket's own policy when it drains it.
        self._start_completions(quiet=True)

    def snapshot(self):
        """Content-free queue diagnostics, pruning only demonstrably dead owners."""
        return self._state().snapshot()

    def _owns_native(self):
        scope = self._scope.get()
        return (scope is not None and scope.active and scope.pid == os.getpid()
                and scope.thread == threading.get_ident())

    def record_memory(self, decision):
        """Collect admission evidence without an extra log append per batch."""
        if self._owns_native():
            self._scope.get().memory_decisions.append(decision)
        budget = request_budget()
        if budget is not None:
            budget.memory_decisions.append(decision)

    def defer_cleanup(self, callback):
        """Finalizers must never acquire locks; drain their resources during work."""
        self._cleanup.put(callback)

    def _drain_cleanup(self):
        while True:
            try:
                callback = self._cleanup.get_nowait()
            except Empty:
                return
            callback()

    @contextmanager
    def dispatch(self, *, provider='GPU', operation='inference',
                 background_timeout=None, quiet=False):
        if self._owns_native():
            raise RuntimeError('cannot dispatch a worker while holding native execution')
        budget = request_budget()
        wait = _AdmissionWait(budget, background_timeout)
        started = time.perf_counter()
        ticket = None
        admitted = False
        try:
            with stage('model_queue_wait'):
                try:
                    self._start_completions(quiet=quiet)
                    wait.check()
                    state = self._state(deadline=wait.control_deadline(), on_wait=wait.on_wait)
                    self._raise_completion_fault(state)
                    identity = state.register(interactive=budget is not None, deadline=wait.operation_deadline,
                                              wait_deadline=wait.control_deadline(), on_wait=wait.on_wait)
                    ticket = _DispatchTicket(state, identity, self._complete, quiet=quiet)
                    while True:
                        wait.check()
                        if state.select(ticket.identity, deadline=wait.control_deadline(), on_wait=wait.on_wait):
                            wait.check()
                            admitted = True
                            break
                        wait.pause()
                except TimeoutError as exc:
                    raise wait.failure(provider=provider, operation=operation) from exc
                finally:
                    wait_seconds = time.perf_counter() - started
                    wait.finish()
                    if budget is not None:
                        budget.batch_waits.append({'provider': provider, 'operation': operation,
                                                   'wait_ms': wait_seconds * 1000, 'admitted': admitted})
            yield ticket
        finally:
            if ticket is not None:
                ticket.release()

    @contextmanager
    def execute(self, identity, *, cleanup=False, budget=None, quiet=False,
                background_timeout=NATIVE_OPERATION_SECONDS, provider='GPU'):
        """Executor-only boundary for admission, native work, and memory publication."""
        if not isinstance(identity, str) or not identity:
            raise ValueError('native execution requires a dispatch ticket')
        if self._owns_native():
            raise RuntimeError('a native executor cannot adopt another dispatch')
        budget = request_budget() if budget is None else budget
        wait = _AdmissionWait(budget, background_timeout)
        with stage('model_queue_wait'):
            try:
                wait.check()
                state = self._state(deadline=wait.control_deadline(), on_wait=wait.on_wait)
                self._raise_completion_fault(state)
                while True:
                    wait.check()
                    native = state.claim(identity, cleanup=cleanup, deadline=wait.control_deadline(), on_wait=wait.on_wait)
                    if native is not None:
                        break
                    wait.pause()
            except TimeoutError as exc:
                raise wait.failure(provider=provider, operation='native dispatch') from exc
            finally:
                spent = wait.finish()
                if budget is not None and budget.batch_waits:
                    budget.batch_waits[-1]['wait_ms'] += spent * 1000
        scope = _NativeScope(os.getpid(), threading.get_ident())
        token = self._scope.set(scope)
        held_at = time.perf_counter()
        try:
            self._drain_cleanup()
            yield scope
        finally:
            try:
                self._drain_cleanup()
            finally:
                scope.active = False
                self._scope.reset(token)
                self._complete(state, identity, native=native, quiet=quiet)
                # Both successful completion and a closed lease are required:
                # close marks itself closed before the OS unlock can fail.
                scope.hold_seconds = time.perf_counter() - held_at if native.closed else None

    @contextmanager
    def hold(self, *, provider='GPU', operation='inference',
             background_timeout=None):
        if self._owns_native():
            yield  # A worker's LockedSession stays inside its adopted batch.
            return
        with self.dispatch(provider=provider, operation=operation,
                           background_timeout=background_timeout) as ticket:
            scope = None
            outcome = 'error'
            try:
                with self.execute(ticket.identity, background_timeout=background_timeout,
                                  provider=provider) as scope:
                    yield
                outcome = 'completed'
            finally:
                if request_budget() is None and scope is not None:
                    record_background_hold(provider, operation, scope.hold_seconds, outcome=outcome,
                                           batch=current_batch_hold())


MODEL_SCHEDULER = ModelScheduler()
