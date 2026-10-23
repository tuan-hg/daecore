"""What kind of failure an accelerated session just raised.

The retry and fallback policy of a model role is decided by the fault's
kind, never by the operator name that raised it:

- ``capacity`` — the device refused an allocation; the batch geometry
  shrinks and retries, and no provider incident is counted;
- ``retryable`` — the provider runtime faulted (a crashed worker, a CUDA or
  Vulkan device error, a broken pipe); the whole batch is retried once on
  a rebuilt session, then falls through the qualified provider order and
  counts one incident;
- ``non_retryable`` — the provider cannot execute this graph at all (an
  unimplemented operator, an invalid graph); the role falls through at once
  and counts one incident;
- ``input`` — the request itself is wrong (invalid argument, a validator
  refusal); it propagates untouched and counts nothing.
- ``queue`` - execution coordination could not acquire a lock; it propagates
  untouched, without provider recovery or incident accounting.

Cancellation and interrupts are ``BaseException`` and never reach here.
"""
from __future__ import annotations

from daecore import exception_text
from daecore._exclusive_lock import ExecutionQueueLockError
from daecore.inference.execution import is_capacity_refusal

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
    from daecore.inference.execution import AcceleratorError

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


__all__ = ['CAPACITY', 'INPUT', 'NON_RETRYABLE', 'QUEUE', 'RETRYABLE', 'classify_fault']
