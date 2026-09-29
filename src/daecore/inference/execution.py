"""Request budgets and fair admission at the shared accelerator boundary.

The request owns one allowance for availability waits and checks. Started
native work has its own hard deadline and can outlive the caller's wait.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

AVAILABILITY_WAIT_SECONDS = 2.0
NATIVE_OPERATION_SECONDS = 30.0
RESPONSE_RESERVE_SECONDS = 0.5
_INTERACTIVE_BURST = 4
GPU_PROVIDERS = frozenset({'CUDAExecutionProvider', 'DmlExecutionProvider', 'WebGpuExecutionProvider'})
TEMPORARY_ACCELERATOR_CODES = frozenset({
    'gpu_memory_insufficient', 'gpu_capacity_unknown', 'gpu_allocation_failed',
    'gpu_queue_timeout', 'gpu_request_deadline', 'gpu_availability_timeout',
    'gpu_cooling',
})

_MESSAGES = {
    'gpu_capacity_unknown': 'GPU memory could not be measured; this batch needs conservative replanning.',
    'gpu_memory_insufficient': 'Available GPU memory is below the estimated requirement for this batch.',
    'gpu_allocation_failed': 'The GPU refused the memory allocation.',
    'gpu_queue_timeout': 'GPU work could not start within the request\'s availability-wait budget.',
    'gpu_cooling': 'GPU work is briefly suspended after an availability failure.',
    'gpu_request_deadline': 'The request deadline left insufficient time to complete GPU work.',
    'gpu_availability_timeout': 'The GPU availability check exceeded the request\'s remaining check allowance.',
    'gpu_execution_timeout': 'The GPU worker did not complete the operation within its execution deadline.',
    'gpu_worker_failed': 'The GPU worker became unavailable.',
    'gpu_provider_failed': 'The GPU provider could not execute the operation.',
}


class AcceleratorError(RuntimeError):
    """An observed accelerator failure; never inferred from a generic timeout."""

    def __init__(self, code: str, *, provider: str = 'GPU', operation: str = 'inference',
                 detail: str = '', fault_kind: str = 'retryable'):
        self.code = code
        self.provider = provider
        self.operation = operation
        self.fault_kind = 'capacity' if self.capacity_refused else fault_kind
        self.detail = detail
        message = f'{_MESSAGES[code]} Provider: {provider}; operation: {operation}.'
        if detail:
            message += f' {detail}'
        message += f' {self.recovery}'
        super().__init__(message)

    @property
    def recovery(self) -> str:
        if self.code == 'gpu_request_deadline':
            return 'Retry the request. This deadline expiry does not establish a GPU provider fault.'
        if self.code == 'gpu_capacity_unknown':
            return 'Retry with one row while GPU memory measurements are unavailable.'
        if self.code in {'gpu_memory_insufficient', 'gpu_allocation_failed'}:
            return 'Free GPU memory or wait for GPU work to finish, then retry.'
        if self.code in {'gpu_queue_timeout', 'gpu_availability_timeout', 'gpu_cooling'}:
            return 'Retry shortly; GPU work is queued.'
        return 'Retry when GPU availability recovers. Check health if the failure persists.'

    @property
    def temporary(self) -> bool:
        return self.code in TEMPORARY_ACCELERATOR_CODES

    @property
    def capacity_refused(self) -> bool:
        return self.code in {'gpu_memory_insufficient', 'gpu_allocation_failed'}

    @property
    def preflight_refusal(self) -> bool:
        """Admission stopped the batch before any native allocation was attempted."""
        return self.code in {'gpu_memory_insufficient', 'gpu_capacity_unknown'}

    @property
    def user_message(self) -> str:
        """Actionable cause without protocol operation or provider internals."""
        return f'{_MESSAGES[self.code]} {self.recovery}'

    @classmethod
    def _from_state(cls, state):
        result = cls.__new__(cls)
        AcceleratorError.__init__(result, state['code'], provider=state['provider'],
                                  operation=state['operation'], detail=state['detail'],
                                  fault_kind=state['fault_kind'])
        result.__dict__.update(state)
        return result

    def __reduce__(self):
        return type(self)._from_state, (dict(self.__dict__),)


def accelerator_message(code: str) -> str | None:
    """Shared agent-facing cause and recovery for a known accelerator code."""
    return AcceleratorError(code).user_message if code in _MESSAGES else None


@dataclass
class RequestBudget:
    deadline: float | None
    wait_remaining: float = AVAILABILITY_WAIT_SECONDS
    failures: list[AcceleratorError] = field(default_factory=list)

    def operation_seconds(self, maximum: float) -> float:
        if self.deadline is None:
            return maximum
        return max(0., min(maximum, self.deadline - time.perf_counter() - RESPONSE_RESERVE_SECONDS))


_REQUEST: ContextVar[RequestBudget | None] = ContextVar('inference_request', default=None)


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


def request_budget() -> RequestBudget | None:
    return _REQUEST.get()


def record_failure(exc: BaseException, *, operation: str | None = None) -> None:
    """Record an abandoned provider path, including one served by a fallback.

    A successful smaller-batch retry on the same provider is not a degradation.
    """
    budget = _REQUEST.get()
    exc = accelerator_failure(exc)
    if budget is not None and exc is not None:
        if operation is not None:
            exc = AcceleratorError(exc.code, provider=exc.provider, operation=operation,
                                   detail=f'{exc.operation}: {exc.detail}', fault_kind=exc.fault_kind)
        if not any((row.code, row.provider, row.operation) == (exc.code, exc.provider, exc.operation)
                   for row in budget.failures):
            budget.failures.append(exc)


def accelerator_failure(exc: BaseException) -> AcceleratorError | None:
    """Preserve a typed native cause through existing role-level wrappers."""
    seen = set()
    while id(exc) not in seen:
        if isinstance(exc, AcceleratorError):
            return exc
        seen.add(id(exc))
        if exc.__cause__ is None:
            return None
        exc = exc.__cause__
    return None


def operation_seconds(maximum: float = NATIVE_OPERATION_SECONDS) -> float:
    budget = _REQUEST.get()
    return budget.operation_seconds(maximum) if budget is not None else maximum


def _wait_seconds() -> float:
    budget = _REQUEST.get()
    if budget is None:
        return NATIVE_OPERATION_SECONDS
    return max(0., min(budget.wait_remaining, budget.operation_seconds(NATIVE_OPERATION_SECONDS)))


def _spend_wait(started: float) -> None:
    budget = _REQUEST.get()
    if budget is not None:
        budget.wait_remaining = max(0., budget.wait_remaining - (time.perf_counter() - started))


def _wait_failure(*, provider: str, operation: str) -> AcceleratorError:
    code = 'gpu_request_deadline' if operation_seconds() <= 0 else 'gpu_queue_timeout'
    return AcceleratorError(code, provider=provider, operation=operation)


def wait_for_availability(wait, *, provider: str, operation: str) -> None:
    """Wait for a dependency using the request's remaining availability allowance."""
    ready = wait(timeout=0)
    if not ready:
        started = time.perf_counter()
        try:
            ready = wait(timeout=_wait_seconds())
        finally:
            _spend_wait(started)
    if operation_seconds() <= 0:
        raise AcceleratorError('gpu_request_deadline', provider=provider, operation=operation)
    if not ready:
        raise AcceleratorError('gpu_queue_timeout', provider=provider, operation=operation)


@contextmanager
def request_lock(lock, *, provider: str, availability_wait: bool = True):
    """Bound GPU contention; initialization dependencies use the execution deadline."""
    if (provider not in GPU_PROVIDERS and provider != 'GPU') or _REQUEST.get() is None:
        with lock:
            yield
        return
    acquired = lock.acquire(blocking=False)
    if not acquired:
        started = time.perf_counter()
        try:
            seconds = _wait_seconds() if availability_wait else operation_seconds(float('inf'))
            acquired = lock.acquire() if seconds == float('inf') else lock.acquire(timeout=seconds)
        finally:
            if availability_wait:
                _spend_wait(started)
    if not acquired:
        raise _wait_failure(provider=provider, operation='model admission')
    try:
        if operation_seconds() <= 0:
            raise AcceleratorError('gpu_request_deadline', provider=provider, operation='model admission')
        yield
    finally:
        lock.release()


class _GateLease:
    def __init__(self, gate):
        self.gate = gate
        self.thread = threading.get_ident()
        self.references = 1
        self.pending = 0

    def retain(self):
        """Keep admission until a dispatched native call completes."""
        with self.gate._condition:
            if self.gate._owner is not self:
                raise RuntimeError('accelerator admission has already ended')
            self.references += 1
            self.pending += 1

    def release_native(self):
        with self.gate._condition:
            self.pending -= 1
            self.release()

    def release(self):
        with self.gate._condition:
            self.references -= 1
            if self.references == 0:
                self.gate._owner = None
                self.gate._condition.notify_all()


class AcceleratorGate:
    """FIFO within each class; at most four interactive operations before a waiting background one.

    Reentry belongs to a lexical scope, not a reusable thread identity. A
    native call can retain its lease after that scope stops waiting, without
    admitting the caller's next request alongside unfinished work.
    """

    def __init__(self):
        self._condition = threading.Condition()
        self._interactive = deque()
        self._background = deque()
        self._owner = None
        self._scope = ContextVar('accelerator_admission', default=None)
        self._burst = 0

    @contextmanager
    def hold(self, *, provider: str = 'GPU', operation: str = 'inference',
             background_timeout: float | None = NATIVE_OPERATION_SECONDS):
        thread = threading.get_ident()
        ticket = object()
        interactive = _REQUEST.get() is not None
        queue = self._interactive if interactive else self._background
        with self._condition:
            lease = self._scope.get()
            if lease is not None and self._owner is lease and lease.thread == thread:
                if lease.pending:
                    raise _wait_failure(provider=provider, operation=operation)
                lease.references += 1
            else:
                queue.append(ticket)
                started = time.perf_counter()
                # Finalizer cleanup keeps its FIFO position until admission;
                # repeatedly expiring and rejoining could starve it. This
                # never extends an interactive request's availability budget.
                seconds = _wait_seconds() if interactive else background_timeout
                deadline = None if seconds is None else started + seconds
                waited = False
                try:
                    while True:
                        if waited and deadline is not None and time.perf_counter() >= deadline:
                            raise _wait_failure(provider=provider, operation=operation)
                        preferred = (self._interactive if self._interactive
                                     and (not self._background or self._burst < _INTERACTIVE_BURST)
                                     else self._background)
                        if self._owner is None and preferred and preferred[0] is ticket:
                            if operation_seconds() <= 0:
                                raise AcceleratorError('gpu_request_deadline', provider=provider, operation=operation)
                            queue.popleft()
                            lease = _GateLease(self)
                            self._owner = lease
                            self._burst = min(self._burst + 1, _INTERACTIVE_BURST) if interactive else 0
                            break
                        remaining = None if deadline is None else deadline - time.perf_counter()
                        if remaining is not None and remaining <= 0:
                            raise _wait_failure(provider=provider, operation=operation)
                        waited = True
                        self._condition.wait(remaining)
                finally:
                    if waited:
                        _spend_wait(started)
                    if ticket in queue:
                        queue.remove(ticket)
                        self._condition.notify_all()
        token = self._scope.set(lease)
        try:
            yield lease
        finally:
            self._scope.reset(token)
            lease.release()


ACCELERATOR_GATE = AcceleratorGate()
