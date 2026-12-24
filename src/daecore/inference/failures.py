"""Model execution failures, shared classification and operator guidance.

Failure identity is independent of request admission, model roles and native
process ownership. Those consumers decide recovery using this one contract.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, replace

from daecore import exception_text
from daecore._exclusive_lock import ExecutionQueueLockError
from daecore.inference.hardware import CPU_PROVIDER, CUDA_PROVIDER

CAPACITY = 'capacity'
RETRYABLE = 'retryable'
NON_RETRYABLE = 'non_retryable'
INPUT = 'input'
QUEUE = 'queue'
CONTEXT_FATAL = 'context_fatal'

# CUDA 12 runtime statuses whose documented recovery requires process exit.
# https://docs.nvidia.com/cuda/archive/12.0.0/cuda-runtime-api/group__CUDART__TYPES.html
CUDA_CONTEXT_FATAL_CODES = frozenset({700, 702, 710, 714, 715, 716, 717, 718, 719})
_CUDA_STATUS = re.compile(r'\bcuda (?:failure|error)\s*[:=]?\s*(\d+)\b', re.IGNORECASE)
_CUDA_NAMES = {
    'cudaErrorIllegalAddress': 700, 'CUDA_ERROR_ILLEGAL_ADDRESS': 700,
    'cudaErrorLaunchTimeout': 702, 'CUDA_ERROR_LAUNCH_TIMEOUT': 702,
    'cudaErrorAssert': 710, 'CUDA_ERROR_ASSERT': 710,
    'cudaErrorHardwareStackError': 714, 'cudaErrorIllegalInstruction': 715,
    'cudaErrorMisalignedAddress': 716, 'cudaErrorInvalidAddressSpace': 717,
    'cudaErrorInvalidPc': 718, 'cudaErrorLaunchFailure': 719,
    'cudaErrorMemoryAllocation': 2, 'CUDA_ERROR_OUT_OF_MEMORY': 2,
}
_WEBGPU_DEVICE_LOSS = re.compile(r'\b(VK_ERROR_DEVICE_LOST|WGPUDeviceLost|MTLCommandBufferErrorDeviceRemoved)\b')
_METAL_STATUS = re.compile(r'\bMTLCommandBufferErrorDomain\b[^\n]{0,80}?\b(?:Code|code)\s*=\s*(-?\d{1,10})\b')


def _text(value, limit=2000):
    return ' '.join(''.join(c if c.isprintable() or c.isspace() else '?' for c in value).split())[:limit]


@dataclass(frozen=True)
class FailureEvidence:
    """Content-free native identity and memory facts; missing evidence stays null."""

    stage: str = 'unknown'
    scope: str = 'session'
    native_api: str | None = None
    native_code: int | None = None
    diagnostic_api: str | None = None
    diagnostic_code: int | None = None
    attempt_id: str | None = None
    worker_generation: int | None = None
    session_id: str | None = None
    model_identity: str | None = None
    observed_at_ns: int | None = None
    sources: tuple[str, ...] = ()
    available_bytes: int | None = None
    required_bytes: int | None = None
    rows: int | None = None
    tokens: int | None = None
    arena_limit_bytes: int | None = None
    recovery: str = 'not_attempted'

    def __post_init__(self):
        if (self.stage not in {'unknown', 'construction', 'memory', 'admission', 'execution', 'release'}
                or self.scope not in {'request', 'session', 'worker'}
                or self.recovery not in {'not_attempted', 'waiting', 'session_replaced', 'worker_replaced',
                                        'recovered', 'unresolved'}):
            raise ValueError('invalid model failure state')
        for field in ('native_code', 'diagnostic_code'):
            if getattr(self, field) is not None and type(getattr(self, field)) is not int:
                raise ValueError(f'invalid model failure {field}')
        for field in ('worker_generation', 'observed_at_ns', 'available_bytes',
                      'required_bytes', 'rows', 'tokens', 'arena_limit_bytes'):
            value = getattr(self, field)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f'invalid model failure {field}')
        for field in ('native_api', 'diagnostic_api', 'attempt_id', 'session_id', 'model_identity'):
            value = getattr(self, field)
            if value is not None and (not isinstance(value, str) or not value or len(value) > 256 or _text(value) != value):
                raise ValueError(f'invalid model failure {field}')
        if (not isinstance(self.sources, tuple) or len(self.sources) > 16
                or any(not isinstance(s, str) or not s or len(s) > 128 or _text(s) != s for s in self.sources)):
            raise ValueError('invalid model failure sources')

    @classmethod
    def from_payload(cls, payload):
        if not isinstance(payload, dict) or set(payload) != set(cls.__dataclass_fields__):
            raise ValueError('invalid model failure evidence fields')
        if not isinstance(payload['sources'], list):
            raise ValueError('invalid model failure sources')
        try:
            return cls(**dict(payload, sources=tuple(payload['sources'])))
        except TypeError as exc:
            raise ValueError('invalid model failure evidence') from exc

    def payload(self):
        return dict(asdict(self), sources=list(self.sources))

    @staticmethod
    def bounded_sources(values):
        """Observation labels as evidence keeps them: printable, bounded and at most 16."""
        labels = (_text(str(value), 128).rstrip() for value in values)
        return tuple(label for label in labels if label)[:16]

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
    'gpu_context_failed': 'The GPU worker reported a fatal device-context error.',
    'gpu_worker_suspect': 'The GPU worker repeatedly failed despite recovery or sufficient measured memory.',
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
    'gpu_availability_timeout': (
        'The memory check exceeded the request\'s remaining check allowance.',
        'Retry shortly; model work is queued.'),
    'gpu_cooling': (
        'Model work is briefly suspended after an availability failure.',
        'Retry shortly; model work is queued.'),
    'gpu_provider_failed': (
        'The CPU provider could not execute the operation.',
        'Retry the request. Check health if the failure persists.'),
    'gpu_worker_failed': ('The model worker became unavailable.', 'Retry the request. Check health if it persists.'),
    'gpu_execution_timeout': ('The model worker exceeded its execution deadline.',
                              'Retry the request. Check health if it persists.'),
    'gpu_worker_suspect': ('The model worker repeatedly failed despite recovery or sufficient measured memory.',
                           'Retry the request. Check health if it persists.'),
}


class AcceleratorError(RuntimeError):
    """An observed accelerator failure; never inferred from a generic timeout."""

    def __init__(self, code: str, *, provider: str = 'GPU', operation: str = 'inference',
                 detail: str = '', fault_kind: str = 'retryable', evidence: FailureEvidence | None = None):
        if code not in _MESSAGES or fault_kind not in {CAPACITY, RETRYABLE, NON_RETRYABLE, INPUT, QUEUE, CONTEXT_FATAL}:
            raise ValueError('unknown model failure code or kind')
        if not all(isinstance(v, str) for v in (provider, operation, detail)) or not provider or not operation:
            raise ValueError('invalid model failure text')
        self.code = code
        self.provider = provider
        self.operation = operation
        self.fault_kind = CONTEXT_FATAL if code == 'gpu_context_failed' else (
            CAPACITY if code in {'gpu_memory_insufficient', 'gpu_allocation_failed'} else fault_kind)
        scope = ('worker' if code in {'gpu_context_failed', 'gpu_worker_failed', 'gpu_execution_timeout', 'gpu_worker_suspect'}
                 else 'request' if self.temporary else 'session')
        self.evidence = evidence or FailureEvidence(scope=scope)
        if not isinstance(self.evidence, FailureEvidence):
            raise ValueError('invalid model failure evidence')
        self.detail = _text(detail)
        message = f'{self.cause} Provider: {provider}; operation: {operation}.'
        if self.detail:
            message += f' {self.detail}'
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
        return self.code in TEMPORARY_ACCELERATOR_CODES and self.fault_kind != CONTEXT_FATAL

    @property
    def capacity_refused(self) -> bool:
        return self.fault_kind == CAPACITY

    @property
    def worker_invalid(self) -> bool:
        return self.evidence.scope == 'worker' and not self.temporary

    @property
    def recoverable(self) -> bool:
        """A native fault a fresh session or worker may clear; not pressure, input or configuration."""
        return self.fault_kind in {RETRYABLE, CONTEXT_FATAL} and not self.temporary

    @property
    def worker_owned(self) -> bool:
        """A recoverable fault reported through a worker, whose recovery owner paces its retries."""
        return self.recoverable and self.evidence.worker_generation is not None

    @property
    def caller_limit(self) -> bool:
        """The caller's own time ran out; nothing failed in the model or for other callers."""
        return self.code in CALLER_LIMIT_CODES

    def copy(self, *, operation=None, evidence=None, provider=None):
        state = dict(self.__dict__)
        if operation is not None:
            state['operation'] = operation
        if evidence is not None:
            state['evidence'] = evidence
        if provider is not None:
            state['provider'] = provider
        return type(self)._from_state(state)

    def to_payload(self):
        return {key: getattr(self, key) for key in ('code', 'provider', 'operation', 'detail', 'fault_kind')} | {
            'evidence': self.evidence.payload()}

    @classmethod
    def from_payload(cls, payload):
        if not isinstance(payload, dict) or set(payload) != {'code', 'provider', 'operation', 'detail', 'fault_kind', 'evidence'}:
            raise ValueError('invalid model failure fields')
        if any(not isinstance(payload[key], str) or not payload[key] or len(payload[key]) > 256
               for key in ('code', 'provider', 'operation', 'fault_kind')):
            raise ValueError('invalid model failure identity')
        if not isinstance(payload['detail'], str) or len(payload['detail']) > 2000:
            raise ValueError('invalid model failure detail')
        evidence = FailureEvidence.from_payload(payload['evidence'])
        result = cls._from_state(dict(payload, evidence=evidence))
        if result.fault_kind != payload['fault_kind']:
            raise ValueError('inconsistent model failure kind')
        if result.fault_kind == CONTEXT_FATAL and (result.code != 'gpu_context_failed' or evidence.scope != 'worker'):
            raise ValueError('inconsistent fatal model failure')
        return result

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
                                  fault_kind=state['fault_kind'], evidence=state['evidence'])
        # Subclasses may carry additional immutable context such as an exit code.
        result.__dict__.update({k: v for k, v in state.items() if k not in result.__dict__})
        return result

    def __reduce__(self):
        return type(self)._from_state, (dict(self.__dict__),)


# Limits of the caller's request, or a shared queue: an alternative route
# waits on the same queue and budget, so none of these lets one serve instead.
CALLER_LIMIT_CODES = frozenset({'gpu_request_deadline', 'gpu_queue_timeout', 'gpu_availability_timeout'})


def primary_unavailable(exc: BaseException) -> bool:
    """Whether the primary route cannot serve now, after its own bounded recovery.

    True for a lost or fenced worker, a native provider fault the recovery
    owner did not clear or is still waiting out, and a minimum-size allocation
    refusal: a role's planner shrinks a batch before such a fault reaches it.
    False for an input, graph, configuration or coordination fault, caller
    expiry, a queue wait, missing memory telemetry, and any untyped error.
    """
    fault = accelerator_failure(exc)
    return (fault is not None and not fault.caller_limit and fault.code != 'gpu_capacity_unknown'
            and fault.fault_kind in {CAPACITY, RETRYABLE, CONTEXT_FATAL})


def accelerator_message(code: str, provider: str = 'GPU') -> str | None:
    """Shared agent-facing cause and recovery for a known model failure code on ``provider``."""
    return AcceleratorError(code, provider=provider).user_message if code in _MESSAGES else None


_OUT_OF_MEMORY_MARKERS = (
    'out of memory',
    'not enough memory resources',
    '8007000e',
    'e_outofmemory',
    'failed to allocate memory',
    # ONNX Runtime's pool has reached the limit that Daecore gave it.
    'is smaller than requested bytes of',
    'cudaerrormemoryallocation',
    'cuda_error_out_of_memory',
    'cudnn_status_alloc_failed',
    'cublas_status_alloc_failed',
    'bad allocation',
    'vk_error_out_of_device_memory',
    'vk_error_out_of_host_memory',
    'mtlcommandbuffererroroutofmemory',
)


def is_capacity_refusal(exc: BaseException) -> bool:
    """Whether allocation or admission refused this batch's memory demand."""
    if isinstance(exc, AcceleratorError):
        return exc.capacity_refused
    return classify_fault(exc) == CAPACITY


def memory_kind(exc: AcceleratorError) -> str:
    """Whose memory a model failure is about, in plain words."""
    from daecore.inference.hardware import CPU_PROVIDER

    return 'memory' if exc.provider == CPU_PROVIDER else 'GPU memory'


def memory_refusal(exc: BaseException) -> tuple[str, str] | None:
    """A refusal for memory in plain words, or ``None`` for any other failure.

    Returns what the model needs against what is free, and the change that
    clears it. The error's own text names providers and operations, which
    serve logs and agents. Sizes are worded here in whole MiB because setup's
    model check may not import the terminal: an update reuses a model check
    only while the code the check imports is unchanged.
    """
    if not (isinstance(exc, AcceleratorError) and exc.capacity_refused):
        return None
    kind = memory_kind(exc)
    need, free = exc.evidence.required_bytes, exc.evidence.available_bytes
    figures = f': needs {need >> 20:,} MiB, {free >> 20:,} MiB free' if need and free is not None else ''
    return f'not enough free {kind}{figures}', f'close other programs that use {kind}'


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


_INPUT_TYPE_NAMES = frozenset({'InvalidArgument', 'ValueError', 'TypeError', 'KeyError'})


_NON_RETRYABLE_TYPE_NAMES = frozenset({
    'NotImplemented', 'InvalidGraph', 'InvalidProtobuf', 'NoSuchFile', 'ModelLoadError',
    'NoModel', 'EngineError',
    # A model file missing from its staged bundle needs repair: no worker
    # replacement or alternative route can supply it.
    'FileNotFoundError',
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
    name = exception_text.type_name(exc)
    text = str(exc).casefold()
    if name in _INPUT_TYPE_NAMES:
        return INPUT
    if name in _NON_RETRYABLE_TYPE_NAMES or any(marker in text for marker in _NON_RETRYABLE_MARKERS):
        return NON_RETRYABLE
    if _cuda_code(str(exc)) in CUDA_CONTEXT_FATAL_CODES:
        return CONTEXT_FATAL
    if _WEBGPU_DEVICE_LOSS.search(str(exc)) or _metal_code(str(exc)) == 11:
        return CONTEXT_FATAL
    if any(marker in text for marker in _OUT_OF_MEMORY_MARKERS) or _cuda_code(str(exc)) == 2:
        return CAPACITY
    if _metal_code(str(exc)) == 8:
        return CAPACITY
    if isinstance(exc, OSError) or name == 'EPFail':
        return RETRYABLE
    if any(marker in text for marker in _RETRYABLE_MARKERS):
        return RETRYABLE
    # An unrecognised runtime failure is treated as a provider fault: the
    # policy retries once and falls through, which is the safe reading of a
    # session that stopped answering.
    return RETRYABLE


def _cuda_code(text):
    match = _CUDA_STATUS.search(text)
    if match:
        return int(match[1])
    return next((value for name, value in _CUDA_NAMES.items() if re.search(r'\b' + name + r'\b', text)), None)


def _metal_code(text):
    match = _METAL_STATUS.search(text)
    return int(match[1]) if match else None


def cuda_failure(code: int, api: str, *, operation='memory observation') -> AcceleratorError:
    """Preserve an actual runtime status; unrecognised statuses are not pressure."""
    fatal = code in CUDA_CONTEXT_FATAL_CODES
    return AcceleratorError('gpu_context_failed' if fatal else 'gpu_allocation_failed' if code == 2 else 'gpu_provider_failed',
                            provider=CUDA_PROVIDER, operation=operation,
                            detail=f'{api} returned CUDA status {code}.',
                            evidence=FailureEvidence(native_api=api, native_code=code,
                                                     stage='memory', scope='worker' if fatal else 'session'))


def native_failure(exc: BaseException, *, provider: str, operation: str,
                   evidence: FailureEvidence | None = None) -> AcceleratorError:
    """Normalize a native failure once, preserving a typed cause and its facts."""
    if (typed := accelerator_failure(exc)) is not None:
        return typed
    kind = classify_fault(exc)
    code = ('gpu_context_failed' if kind == CONTEXT_FATAL else
            'gpu_allocation_failed' if kind == CAPACITY else 'gpu_provider_failed')
    evidence = evidence or FailureEvidence()
    status = _cuda_code(str(exc)) if provider == CUDA_PROVIDER else None
    if status is not None:
        evidence = replace(evidence, native_api='cuda', native_code=status)
    elif 'VK_ERROR_DEVICE_LOST' in str(exc):
        evidence = replace(evidence, native_api='vulkan', native_code=-4)
    elif (status := _metal_code(str(exc))) is not None:
        evidence = replace(evidence, native_api='MTLCommandBufferErrorDomain', native_code=status)
    elif (match := _WEBGPU_DEVICE_LOSS.search(str(exc))) is not None:
        evidence = replace(evidence, native_api=match[1])
    evidence = replace(evidence, scope='worker' if kind == CONTEXT_FATAL else 'request' if kind == INPUT else evidence.scope)
    return AcceleratorError(code, provider=provider, operation=operation, detail=str(exc),
                            fault_kind=kind, evidence=evidence)


def diagnosed_failure(first: AcceleratorError, diagnostic: AcceleratorError) -> AcceleratorError:
    """Keep the operation's cause while retaining later native containment evidence."""
    if first.worker_invalid:
        return first
    evidence = first.evidence
    if evidence.native_code is None:
        evidence = replace(evidence, native_api=diagnostic.evidence.native_api, native_code=diagnostic.evidence.native_code)
    else:
        evidence = replace(evidence, diagnostic_api=diagnostic.evidence.native_api,
                           diagnostic_code=diagnostic.evidence.native_code)
    evidence = replace(evidence, scope='worker' if diagnostic.worker_invalid else evidence.scope)
    # A bad input/graph remains a refusal even if subsequent observation proves
    # its native owner unsafe. The transport still fences that worker scope.
    preserve = first.fault_kind in {INPUT, NON_RETRYABLE, QUEUE}
    return AcceleratorError(first.code if preserve else diagnostic.code, provider=first.provider,
                            operation=first.operation, detail=first.detail, evidence=evidence,
                            fault_kind=first.fault_kind if preserve else diagnostic.fault_kind)
