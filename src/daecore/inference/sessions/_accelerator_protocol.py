"""Request lifetime, typed failures and paired-worker message validation."""
from __future__ import annotations

import math
import threading
import time
import uuid
from dataclasses import dataclass

from daecore import exception_text, read_posture
from daecore._exclusive_lock import ExecutionQueueLockError
from daecore.inference.execution import (
    QUEUE_FAULT_RETRY_SECONDS,
    WAIT_POLICIES,
    RequestBudget,
    current_batch_hold,
    inference_wait_policy,
    report_queue_cleanup_fault,
    request_budget,
)
from daecore.inference.failures import AcceleratorError, FailureEvidence, native_failure


class AcceleratorWorkerError(AcceleratorError):
    """The isolated worker could not complete its operation."""

    def __init__(self, detail: str, *, provider: str = 'GPU', operation: str = 'worker',
                 code: str = 'gpu_worker_failed', fault_kind: str = 'retryable', evidence=None):
        super().__init__(code, provider=provider, operation=operation, detail=detail, fault_kind=fault_kind, evidence=evidence)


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
                 quiet=False, model=None):
        self.operation = operation
        self.attempt_id = uuid.uuid4().hex
        self.payload = payload
        self.maximum = maximum
        self.start = start
        self.generation = generation
        self.provider = provider
        self.deadline = deadline
        self.ticket = ticket
        # The model whose session this call builds or runs; probes and
        # releases name none, so their failures never open its recovery.
        self.model = model
        # Keep only the posture and diagnostic policy, never a frozen view's
        # model owners. The dispatcher thread cannot see the caller's context.
        self.frozen = read_posture.active()
        self.quiet = quiet or self.frozen
        self.budget = request_budget()
        self.batch_hold = current_batch_hold()
        # The executor applies the caller's wait policy to its own admission.
        self.admission = (None if self.budget is None else
                          {'deadline': self.budget.deadline, 'wait_remaining': self.budget.wait_remaining,
                           'wait_policy': inference_wait_policy()})
        self.admission_wait = self.admission_seconds = 0.
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.abandoned = False
        self.result = None
        self.error = None

    def expired(self):
        with self.lock:
            return self.abandoned or (self.deadline is not None and time.perf_counter() >= self.deadline)


def _valid_seconds(value):
    try:
        return type(value) in {int, float} and math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _decode_worker_admission(message):
    admission, wait_policy = None, 'allowance'
    if not isinstance(message, dict):
        raise ValueError('Accelerator worker request must be an object')
    message = dict(message)
    ticket = message.pop('ticket', None)
    quiet = message.pop('quiet', False)
    if type(quiet) is not bool:
        raise ValueError('invalid native execution diagnostic policy')
    if 'admission' not in message:
        raise ValueError('Accelerator worker request is missing admission limits')
    limits = message.pop('admission')
    if limits is not None:
        if (not isinstance(limits, dict) or set(limits) != {'deadline', 'wait_remaining', 'wait_policy'}
                or not _valid_seconds(limits['wait_remaining'])
                or (limits['deadline'] is not None and not _valid_seconds(limits['deadline']))
                or not isinstance(limits['wait_policy'], str) or limits['wait_policy'] not in WAIT_POLICIES):
            raise ValueError('Accelerator worker request has invalid admission limits')
        admission = RequestBudget(limits['deadline'], limits['wait_remaining'])
        wait_policy = limits['wait_policy']
    return message, ticket, quiet, admission, wait_policy


def _worker_failure(request_id, exc, *, provider='GPU', operation='inference'):
    response = {'request_id': request_id, 'ok': False, 'error_type': exception_text.type_name(exc)}
    if isinstance(exc, ExecutionQueueLockError):
        response.update(code=exc.code, fault_kind='queue', detail=str(exc)[:2000], queue_fault=exc.to_payload())
    else:
        stage = {'create_session': 'construction', 'run_session': 'execution', 'session_memory': 'memory',
                 'device_capacity': 'memory', 'release_session': 'release'}.get(operation, 'unknown')
        response.update(native_failure(exc, provider=provider, operation=operation,
                                       evidence=FailureEvidence(stage=stage)).to_payload())
    return response
