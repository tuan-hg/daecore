"""Native causes stay distinct once sorted and across process boundaries."""
import os
import pickle
import time

import pytest

from daecore.inference import execution, failures
from daecore.inference.failures import (
    CUDA_CONTEXT_FATAL_CODES,
    AcceleratorError,
    FailureEvidence,
    classify_fault,
    cuda_failure,
    native_failure,
)
from daecore.inference.sessions import model_worker as worker
from daecore.inference.sessions import worker_process

CUDA = 'CUDAExecutionProvider'
# A CPU worker can report every model failure code except a device-context
# loss, which only an accelerator reports, and the reranker's cooling pause,
# which no CPU route serves yet.
_NOT_FROM_CPU = {'gpu_context_failed'}


# Faults a fresh route can help with: the primary failed its own bounded recovery.
_ROUTE_FAULTS = {'gpu_allocation_failed', 'gpu_memory_insufficient', 'gpu_cooling', 'gpu_execution_timeout',
                 'gpu_worker_failed', 'gpu_provider_failed', 'gpu_context_failed', 'gpu_worker_suspect'}


@pytest.mark.parametrize('code', sorted(failures._MESSAGES))
def test_only_a_route_fault_lets_an_alternative_serve(code):
    assert failures.primary_unavailable(AcceleratorError(code)) is (code in _ROUTE_FAULTS)
    # A typed cause wrapped by a role adapter is judged the same way.
    wrapped = RuntimeError('role adapter')
    wrapped.__cause__ = AcceleratorError(code)
    assert failures.primary_unavailable(wrapped) is (code in _ROUTE_FAULTS)


def test_untyped_and_non_route_failures_never_let_an_alternative_serve():
    from daecore._exclusive_lock import ExecutionQueueLockError
    from daecore.inference.model.registry import ModelStagingInProgress
    from daecore.inference.sequence_budget import QueryWindowExceeded

    for exc in (ModelStagingInProgress('staging'), QueryWindowExceeded(model='embedder', tokens=9, limit=5),
                ExecutionQueueLockError('control', 13, 5), RuntimeError('untyped'),
                AcceleratorError('gpu_provider_failed', fault_kind='input'),
                AcceleratorError('gpu_provider_failed', fault_kind='non_retryable')):
        assert not failures.primary_unavailable(exc), exc


@pytest.mark.parametrize('code', sorted(set(failures._MESSAGES) - _NOT_FROM_CPU))
def test_every_failure_a_cpu_worker_reports_is_worded_for_cpu_work(code):
    assert 'GPU' not in AcceleratorError(code, provider='CPUExecutionProvider').user_message


@pytest.mark.parametrize('error, kind', [
    (RuntimeError('Not enough memory resources are available'), 'capacity'),
    (type('InvalidArgument', (Exception,), {})('shape'), 'input'),
    (type('NotImplemented', (Exception,), {})('op'), 'non_retryable'),
    (RuntimeError('Could not find an implementation for MatMulInteger'), 'non_retryable'),
    (RuntimeError('CUDNN failure 4: CUDNN_STATUS_INTERNAL_ERROR'), 'retryable'),
    (type('ModelWorkerCrashed', (RuntimeError,), {})('exited'), 'retryable'),
    (BrokenPipeError('pipe'), 'retryable'),
    (RuntimeError('something odd'), 'retryable'),
    (RuntimeError('CUDA failure 700: illegal address; failed to allocate memory'), 'context_fatal'),
    (RuntimeError('CUDA failure 2: out of memory'), 'capacity'),
    (ValueError('invalid caller input: out of memory'), 'input'),
    (RuntimeError('invalid graph: failed to allocate memory'), 'non_retryable'),
    (RuntimeError('VK_ERROR_DEVICE_LOST: out of memory'), 'context_fatal'),
    (RuntimeError('VK_ERROR_OUT_OF_DEVICE_MEMORY'), 'capacity'),
    (RuntimeError('MTLCommandBufferErrorDomain Code=11 device removed'), 'context_fatal'),
    (RuntimeError('MTLCommandBufferErrorDomain Code=8 allocation refused'), 'capacity'),
])
def test_causal_classification_precedes_allocation_words(error, kind):
    assert classify_fault(error) == kind


def test_a_missing_model_file_is_repaired_not_recovered_or_routed_around():
    from daecore.inference.failures import primary_unavailable

    fault = native_failure(FileNotFoundError('Model is missing: C:/models/model.onnx'),
                           provider='CUDAExecutionProvider', operation='create_session')
    assert fault.fault_kind == 'non_retryable'
    assert not fault.recoverable and not primary_unavailable(fault)


def test_vulkan_signed_native_status_survives_transport():
    fault = native_failure(RuntimeError('VK_ERROR_DEVICE_LOST'),
                           provider='WebGpuExecutionProvider', operation='execution')
    restored = AcceleratorError.from_payload(fault.to_payload())
    assert restored.evidence.native_code == -4
    assert restored.evidence.native_api == 'vulkan' and restored.worker_invalid


@pytest.mark.parametrize('status', sorted(CUDA_CONTEXT_FATAL_CODES))
def test_documented_cuda_context_failures_keep_status_through_every_copy(status):
    fault = cuda_failure(status, 'cudaMemGetInfo')
    fault = fault.copy(evidence=FailureEvidence(stage='memory', scope='worker', native_api='cudaMemGetInfo',
        native_code=status, attempt_id='parent:1:2', worker_generation=1, session_id='session',
        model_identity='model', sources=('cudart',), available_bytes=8192, required_bytes=8192,
        observed_at_ns=1234, rows=1, tokens=32, arena_limit_bytes=16384))
    original = fault.to_payload()
    for transported in (AcceleratorError.from_payload(original), pickle.loads(pickle.dumps(fault)), fault.copy()):
        assert transported.to_payload() == original
        assert transported.worker_invalid and not transported.temporary and not transported.capacity_refused
    with execution.inference_request(deadline=None) as budget:
        execution.record_failure(fault, operation='query embedding')
    assert budget.failures[0].evidence == fault.evidence
    assert budget.failures[0].operation == 'query embedding'


@pytest.mark.parametrize('field, value', [('native_code', True), ('worker_generation', -1),
    ('available_bytes', float('nan')), ('required_bytes', -1), ('rows', 1.5),
    ('scope', 'device_reset'), ('sources', 'cudart'), ('attempt_id', 'bad\x00id')])
def test_failure_payload_rejects_invalid_evidence(field, value):
    payload = cuda_failure(700, 'cudaMemGetInfo').to_payload()
    payload['evidence'][field] = value
    with pytest.raises(ValueError):
        AcceleratorError.from_payload(payload)


def test_cpu_probe_round_trip_keeps_provider_cause_and_numeric_evidence():
    from daecore.inference.probe import run_python_probe

    script = """
from daecore.inference.failures import FailureEvidence
raise AcceleratorError('gpu_allocation_failed', provider='CPUExecutionProvider', operation='CPU ranking',
    evidence=FailureEvidence(stage='execution', native_api='allocator', native_code=12, rows=1))
"""
    with pytest.raises(AcceleratorError) as caught:
        run_python_probe(script)
    assert caught.value.provider == 'CPUExecutionProvider'
    assert caught.value.operation == 'CPU ranking'
    assert caught.value.evidence.native_code == 12
    assert 'GPU' not in caught.value.user_message


def test_opaque_allocation_diagnosis_keeps_first_cause_even_if_cleanup_fails(monkeypatch):
    import ctypes
    import traceback
    from types import SimpleNamespace
    from unittest.mock import Mock

    from daecore.inference.device_memory import (
        DeviceMemory,
        diagnose_allocation,
        reset_cache_for_tests,
    )
    from daecore.inference.memory_budget import MemoryBudget, ModelMemory

    reset_cache_for_tests()
    # The fake library stands in for ctypes.CDLL across the process. A device
    # reading another test left running can reach it, and so can a session
    # release an earlier test queued, which this test's scheduler hold runs.
    # Only the diagnosis must never ask for memory before it reads the status.
    diagnosis_reads = []

    def read_memory(*pointers):
        if any(frame.name == diagnose_allocation.__name__ for frame in traceback.extract_stack()):
            diagnosis_reads.append(pointers)
        raise AssertionError('status must be read first')

    library = SimpleNamespace(cudaPeekAtLastError=Mock(return_value=700), cudaMemGetInfo=read_memory)
    monkeypatch.setattr(ctypes, 'CDLL', lambda _name: library)
    observations = []
    def probe(provider):
        observations.append(provider)
        if len(observations) > 2:
            raise cuda_failure(999, 'cudaMemGetInfo')
        return DeviceMemory(provider, 'device', 1 << 30, 0, None, 0, ('injected',))

    memory = ModelMemory(CUDA, None, owner=MemoryBudget(probe=probe))
    original = RuntimeError('Failed to allocate memory for requested buffer of size 8448')
    try:
        with execution.MODEL_SCHEDULER.hold(), pytest.raises(AcceleratorError) as caught:
            with memory.batch(None, {}):
                raise original
        fault = caught.value
        assert fault.code == 'gpu_context_failed' and fault.evidence.native_code == 700
        assert fault.evidence.native_api == 'cudaPeekAtLastError'
        assert fault.detail == str(original) and fault.__cause__ is original
        assert fault.evidence.available_bytes == 1 << 30
        assert diagnosis_reads == []
    finally:
        reset_cache_for_tests()


@pytest.mark.parametrize('original', [RuntimeError('CUBLAS_STATUS_EXECUTION_FAILED'), ValueError('bad tensor shape'),
                                    RuntimeError('CUDA failure 700: illegal address')])
def test_fatal_final_observation_fences_context_without_erasing_operation_cause(original):
    from daecore.inference.device_memory import DeviceMemory
    from daecore.inference.memory_budget import MemoryBudget, ModelMemory

    observations = []
    def probe(provider):
        observations.append(provider)
        if len(observations) > 2:
            raise cuda_failure(700, 'cudaMemGetInfo')
        return DeviceMemory(provider, 'device', 1 << 30, 0, None, 0, ('injected',))

    memory = ModelMemory(CUDA, None, owner=MemoryBudget(probe=probe))
    with execution.MODEL_SCHEDULER.hold(), pytest.raises(AcceleratorError) as caught:
        with memory.batch(None, {}):
            raise original
    assert caught.value.worker_invalid
    assert caught.value.evidence.native_code == 700
    assert caught.value.detail == str(original)
    assert caught.value.fault_kind == ('input' if isinstance(original, ValueError) else 'context_fatal')
    assert caught.value.__cause__ is original
    assert caught.value.__cause__ is not caught.value


@pytest.mark.parametrize('message', [None, [], {'request_id': 1, 'execution_provider': []}])
def test_malformed_request_returns_input_refusal_without_killing_worker(message):
    from unittest.mock import Mock

    connection = Mock()
    connection.recv.side_effect = [message, EOFError()]
    worker_process.serve(connection)
    ready, refused = [call.args[0] for call in connection.send.call_args_list]
    assert ready == {'kind': 'ready'}
    assert refused['fault_kind'] == 'input' and refused['ok'] is False
    connection.close.assert_called_once()


def _native_failure_worker(connection):
    # Real worker admission, wire encoding and process ownership; replace only
    # the native operation, which cannot safely be faulted on a user's device.
    def dispatch(message, *, sessions):
        if message['operation'] == 'fatal_native':
            raise RuntimeError('CUDA failure 700: illegal memory access; expr=cudaMalloc(&p, bytes)')
        return {'pid': os.getpid()}
    worker_process.handle_request = dispatch
    worker_process.serve(connection)


def test_fatal_response_retires_generation_before_next_allocation():
    client = worker._WorkerClient(worker_main=_native_failure_worker)
    try:
        first, generation = client.request('marker', {}, timeout_sec=5, start=True, provider=CUDA)
        with pytest.raises(AcceleratorError) as caught:
            client.request('fatal_native', {}, timeout_sec=5, start=False, generation=generation, provider=CUDA)
        assert not client.generation_is_live(generation)
        second, replacement = client.request('marker', {}, timeout_sec=5, start=True, provider=CUDA)
        assert replacement > generation and first['pid'] != second['pid']
        assert caught.value.fault_kind == 'context_fatal'
    finally:
        client.shutdown()


@pytest.mark.parametrize('boundary', ['lock', 'release'])
def test_early_platform_wait_return_keeps_the_selected_deadline(boundary):
    class EarlyWait:
        def acquire(self, *, blocking=True, timeout=None):
            return False

        def wait(self, timeout=None):
            return False

    waiting = EarlyWait()
    with execution.inference_request(deadline=time.perf_counter() + .6):
        with pytest.raises(AcceleratorError) as caught:
            if boundary == 'lock':
                with execution.request_lock(waiting, provider=CUDA):
                    pytest.fail('the failed wait was admitted')
            else:
                execution.wait_for_availability(waiting.wait, provider=CUDA, operation='session release')
    assert caught.value.code == 'gpu_request_deadline'
