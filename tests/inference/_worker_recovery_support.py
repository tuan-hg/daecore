"""Real worker protocol with deterministic native-operation fault injection."""
import os
import threading
import time
from dataclasses import asdict

from daecore._exclusive_lock import ExecutionQueueLockError
from daecore.inference.failures import AcceleratorError, FailureEvidence
from daecore.inference.sessions import model_worker as worker
from tests._helpers.memory_capacity import capacity

CUDA = 'CUDAExecutionProvider'


class OwnedLock:
    """A re-entrant lock that knows its owner, so a test can check lock order."""

    def __init__(self):
        self._lock = threading.RLock()
        self._owner, self._depth = None, 0

    def acquire(self, blocking=True, timeout=-1):
        if not self._lock.acquire(blocking, timeout):
            return False
        self._owner, self._depth = threading.get_ident(), self._depth + 1
        return True

    def release(self):
        self._depth -= 1
        if not self._depth:
            self._owner = None
        self._lock.release()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *_exc):
        self.release()

    def held(self):
        return self._owner == threading.get_ident()


def faulting_worker(connection, first_pid, counts, mode, metadata=None, create_entered=None, create_release=None,
                    starts=None, fail_runs=(), fail_creates=(), refuse_creates=()):
    """``fail_runs`` and ``fail_creates`` name the run and construction
    ordinals, counted across worker generations, that fail with a native
    provider fault; ``refuse_creates`` those whose construction allocation is
    refused although admission measured ample memory."""
    import numpy as np

    with first_pid.get_lock():
        if not first_pid.value:
            first_pid.value = os.getpid()
    ordinal = None
    if starts is not None:
        with starts.get_lock():
            starts.value += 1
            ordinal = starts.value
    first_session = []

    def native(message, *, sessions):
        operation = message['operation']
        if operation == 'create_session':
            with counts.get_lock():
                counts[0] += 1
                builds = counts[0]
            if builds in fail_creates:
                raise RuntimeError('CUDA failure 209: no kernel image is available for execution on the device')
            if builds in refuse_creates:
                raise AcceleratorError('gpu_allocation_failed', provider=message['providers'][0],
                    operation='construction', detail='Failed to allocate memory for requested buffer of size 8448',
                    evidence=FailureEvidence(stage='construction', observed_at_ns=time.perf_counter_ns(),
                        sources=('injected-admission',), available_bytes=1 << 30, required_bytes=8448))
            sessions[message['session_id']] = message['providers'][0]
            if builds == 1:
                first_session.append(message['session_id'])
            if mode == 'release_fault' and builds > 1:
                assert counts[3] >= 2, 'replacement allocation preceded confirmed release'
            if mode == 'rebuild_fatal' and builds == 2:
                raise RuntimeError('CUDA failure 700: illegal address during reconstruction')
            if builds == 2 and create_entered is not None:
                create_entered.set()
                assert create_release.wait(10)
            if metadata is not None:
                return metadata
            output = 'changed' if mode == 'changed_interface' and builds > 1 else 'output'
            implementation = {}
            if mode == 'changed_scorer' and builds == 1:
                from daecore.inference.cuda_scorer import SCORER

                implementation['scorer'] = SCORER
            return {'providers': message['providers'], 'provider_options': {},
                    **implementation,
                    'inputs': [{'name': 'input_ids', 'shape': [None, 32], 'type': 'tensor(int64)'}],
                    'outputs': [{'name': output, 'shape': [None], 'type': 'tensor(float)'}]}
        if operation == 'release_session':
            if mode == 'release_fault':
                with counts.get_lock():
                    counts[3] += 1
                    releases = counts[3]
                if releases == 1:
                    raise ExecutionQueueLockError('control', 13, 5)
            sessions.pop(message['session_id'], None)
            return None
        if operation == 'session_memory':
            return asdict(capacity(1 << 30, provider=sessions[message['session_id']]))
        if operation == 'resident_count':
            return len(sessions)
        assert operation == 'run_session'
        assert message['session_id'] in sessions
        with counts.get_lock():
            counts[1] += 1
            calls = counts[1]
            if len(counts) > 2:
                counts[2] += int(message['final_batch'])
        provider = sessions[message['session_id']]
        poisoned = os.getpid() == first_pid.value
        if mode == 'always_crash' or poisoned and mode == 'crash':
            os._exit(37)
        if (mode in {'rebuild_fatal', 'release_fault', 'provider', 'changed_interface', 'changed_scorer'} and calls == 1
                or calls in fail_runs or mode == 'broken_session' and message['session_id'] in first_session):
            raise RuntimeError('CUBLAS_STATUS_EXECUTION_FAILED')
        if mode == 'always_fatal' or poisoned and mode == 'fatal' or mode == 'fatal_twice' and ordinal <= 2:
            raise RuntimeError('CUDA failure 700: an illegal memory access was encountered'
                               if provider == CUDA else 'VK_ERROR_DEVICE_LOST')
        if poisoned and (mode == 'opaque' or mode in {'transient', 'webgpu_oom'} and calls == 1
                         or mode == 'webgpu_twice' and calls <= 2):
            rows, tokens = message['feeds']['input_ids'].shape
            raise AcceleratorError('gpu_allocation_failed', provider=provider, operation='execution',
                detail='Failed to allocate memory for requested buffer of size 8448',
                evidence=FailureEvidence(stage='execution', observed_at_ns=time.perf_counter_ns(),
                    sources=('injected-admission',), available_bytes=1 << 30, required_bytes=8448 * rows,
                    rows=rows, tokens=tokens))
        return {'outputs': [np.asarray(message['feeds']['input_ids'])[:, 0]], 'native_seconds': .001}

    worker._handle_worker_request = native
    worker._worker_main(connection)
