"""Model execution failures, shared classification and operator guidance.

Failure identity is independent of request admission, model roles and native
process ownership. Those consumers decide recovery using this one contract.
"""
from __future__ import annotations

from daecore import exception_text
from daecore._exclusive_lock import ExecutionQueueLockError
from daecore.inference.hardware import CPU_PROVIDER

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


# CPU sessions raise these shared codes too. Their memory is the host's, so
# their cause and recovery name memory and model work, never the GPU.
_CPU_TEXT = {
    'gpu_capacity_unknown': (
        'Memory could not be measured; this batch needs conservative replanning.',
        'Retry with one row while memory measurements are unavailable.'),
    'gpu_memory_insufficient': (
        'Available memory is below the estimated requirement for this batch.',
        'Retry shortly, once other work releases memory; if it persists, the operator frees memory.'),
    'gpu_allocation_failed': (
        'The system refused the memory allocation.',
        'Retry shortly, once other work releases memory; if it persists, the operator frees memory.'),
    'gpu_queue_timeout': (
        'Model work could not start within the request\'s availability-wait budget.',
        'Retry shortly; model work is queued.'),
    'gpu_request_deadline': (
        'The request deadline left insufficient time to complete model work.',
        'Retry the request. This deadline expiry does not establish a provider fault.'),
    'gpu_provider_failed': (
        'The CPU provider could not execute the operation.',
        'Retry the request. Check health if the failure persists.'),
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
        message = f'{self.cause} Provider: {provider}; operation: {operation}.'
        if detail:
            message += f' {detail}'
        message += f' {self.recovery}'
        super().__init__(message)

    @property
    def cause(self) -> str:
        cpu = _CPU_TEXT.get(self.code) if self.provider == CPU_PROVIDER else None
        return _MESSAGES[self.code] if cpu is None else cpu[0]

    @property
    def recovery(self) -> str:
        cpu = _CPU_TEXT.get(self.code) if self.provider == CPU_PROVIDER else None
        if cpu is not None:
            return cpu[1]
        if self.code == 'gpu_request_deadline':
            return 'Retry the request. This deadline expiry does not establish a GPU provider fault.'
        if self.code == 'gpu_capacity_unknown':
            return 'Retry with one row while GPU memory measurements are unavailable.'
        if self.code in {'gpu_memory_insufficient', 'gpu_allocation_failed'}:
            return 'Retry shortly, once other GPU work finishes; if it persists, the operator frees GPU memory.'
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
        return f'{self.cause} {self.recovery}'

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


_OUT_OF_MEMORY_MARKERS = (
    'out of memory',
    'not enough memory resources',
    '8007000e',
    'e_outofmemory',
    'failed to allocate memory',
    'cudaerrormemoryallocation',
    'cuda_error_out_of_memory',
    'cudnn_status_alloc_failed',
    'cublas_status_alloc_failed',
    'bad allocation',
    'vk_error_out_of_device_memory',
    'vk_error_out_of_host_memory',
)


def is_capacity_refusal(exc: BaseException) -> bool:
    """Whether allocation or admission refused this batch's memory demand."""
    if isinstance(exc, AcceleratorError):
        return exc.capacity_refused
    text = str(exc).casefold()
    return any(marker in text for marker in _OUT_OF_MEMORY_MARKERS)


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


CAPACITY = 'capacity'


RETRYABLE = 'retryable'


NON_RETRYABLE = 'non_retryable'


INPUT = 'input'


QUEUE = 'queue'


_INPUT_TYPE_NAMES = frozenset({'InvalidArgument', 'ValueError', 'TypeError', 'KeyError'})


_NON_RETRYABLE_TYPE_NAMES = frozenset({
    'NotImplemented', 'InvalidGraph', 'InvalidProtobuf', 'NoSuchFile', 'ModelLoadError',
    'NoModel', 'EngineError',
})


_NON_RETRYABLE_MARKERS = (
    'not implemented',
    'could not find an implementation',
    'invalid graph',
    'invalid model',
    'unsupported model',
    'no such file',
)


_RETRYABLE_MARKERS = (
    'cuda', 'cudnn', 'cublas', 'device', 'dxgi', 'driver', 'hung', 'removed',
    'reset', 'worker', 'pipe', 'timed out', 'timeout', 'ep_fail', 'provider',
)


def classify_fault(exc: BaseException) -> str:
    """The fault kind of ``exc`` (see the module docstring)."""
    if isinstance(exc, ExecutionQueueLockError):
        return QUEUE
    if isinstance(exc, AcceleratorError):
        return exc.fault_kind
    if is_capacity_refusal(exc):
        return CAPACITY
    name = exception_text.type_name(exc)
    text = str(exc).casefold()
    if name in _INPUT_TYPE_NAMES:
        return INPUT
    if name in _NON_RETRYABLE_TYPE_NAMES or any(marker in text for marker in _NON_RETRYABLE_MARKERS):
        return NON_RETRYABLE
    if isinstance(exc, OSError) or name == 'EPFail':
        return RETRYABLE
    if any(marker in text for marker in _RETRYABLE_MARKERS):
        return RETRYABLE
    # An unrecognised runtime failure is treated as a provider fault: the
    # policy retries once and falls through, which is the safe reading of a
    # session that stopped answering.
    return RETRYABLE
