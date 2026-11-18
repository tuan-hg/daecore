"""Serving callers recover native owners through the real process boundary."""
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from multiprocessing import get_context
from types import SimpleNamespace

import pytest

from daecore._exclusive_lock import ExecutionQueueLockError
from daecore.inference import execution
from daecore.inference.failures import AcceleratorError
from daecore.inference.sessions import accelerator_worker as worker
from tests.inference._worker_recovery_support import OwnedLock, faulting_worker

CUDA = 'CUDAExecutionProvider'
CPU = 'CPUExecutionProvider'


@pytest.mark.parametrize('mode, replaced', [('fatal', True), ('provider', False)])
def test_background_recovery_never_waits_for_admission_under_the_session_lock(monkeypatch, tmp_path, mode,
                                                                              replaced):
    """The scheduler admits one model call at a time, and that holder next takes
    the session lock. Recovery holding the lock while it waits for admission, or
    for a queued release (which needs admission too), would deadlock them; a
    background caller has no deadline to break it."""
    import numpy as np

    ctx = get_context('spawn')
    first_pid, counts = ctx.Value('i', 0), ctx.Array('i', [0, 0])
    client = worker._WorkerClient(worker_main=partial(faulting_worker, first_pid=first_pid, counts=counts, mode=mode))
    monkeypatch.setattr(worker, '_GPU_WORKER', client)
    session = worker.AcceleratorSession(tmp_path / 'model.onnx', providers=[CUDA])
    session._state_lock = state = OwnedLock()
    violations, ticketed, observed = [], set(), []
    dispatch, await_releases = execution.MODEL_SCHEDULER.dispatch, client._await_releases
    observe = client.recovery.observe_failure

    @contextmanager
    def admitted(*args, **kwargs):
        if state.held():
            violations.append(f"{kwargs.get('operation')} admission under the session lock")
        with dispatch(*args, **kwargs) as ticket:
            ticketed.add(threading.get_ident())
            try:
                yield ticket
            finally:
                ticketed.discard(threading.get_ident())

    def awaited(provider):
        if state.held() or threading.get_ident() in ticketed:
            violations.append('release wait under the session lock or a ticket')
        return await_releases(provider)

    def counted(fault, **kwargs):
        observed.append(fault.evidence.attempt_id)
        return observe(fault, **kwargs)

    monkeypatch.setattr(execution.MODEL_SCHEDULER, 'dispatch', admitted)
    monkeypatch.setattr(client, '_await_releases', awaited)
    monkeypatch.setattr(client.recovery, 'observe_failure', counted)
    try:
        output = session.run(None, {'input_ids': np.ones((1, 32), dtype=np.int64)})
        np.testing.assert_array_equal(output[0], [1])
        assert violations == []
        assert len(observed) == len(set(observed)), 'each native failure is observed once'
        assert counts[0] == 2 and (client.generation == 2) is replaced
        history = client.recovery.snapshot()['history']
        # Cleanup of the fenced worker cannot replace the first cause.
        assert [event['action'] for event in history] == ['failed', 'recovering', 'recovered']
        assert history[0]['code'] == ('gpu_context_failed' if replaced else 'gpu_provider_failed')
    finally:
        session.close()
        client.shutdown()


def test_a_borrower_failing_on_the_same_broken_session_joins_its_recovery(monkeypatch, tmp_path):
    import numpy as np

    ctx = get_context('spawn')
    first_pid, counts = ctx.Value('i', 0), ctx.Array('i', [0, 0])
    client = worker._WorkerClient(worker_main=partial(faulting_worker, first_pid=first_pid, counts=counts,
                                                     mode='broken_session'))
    monkeypatch.setattr(worker, '_GPU_WORKER', client)
    session = worker.AcceleratorSession(tmp_path / 'model.onnx', providers=[CUDA])
    feeds = {'input_ids': np.ones((1, 32), dtype=np.int64)}
    outputs, errors, failures, replacements = {}, {}, [], []
    second_failed = threading.Event()
    observe, replace = client.recovery.observe_failure, session._replace_remote

    def borrow(name):
        try:
            with execution.inference_request(deadline=time.perf_counter() + 20), execution.inference_wait('required'):
                outputs[name] = session.run(None, feeds)[0]
        except BaseException as exc:  # noqa: BLE001 - asserted below
            errors[name] = exc

    second = threading.Thread(target=borrow, args=('second',), daemon=True)

    def observed(fault, **kwargs):
        failures.append(fault.evidence.attempt_id)
        result = observe(fault, **kwargs)
        if len(set(failures)) == 2:
            second_failed.set()
        return result

    def replace_after_a_second_failure(fault):
        # The first borrower owns recovery. Before the replacement exists, a
        # second borrower fails on the same broken session.
        replacements.append(fault)
        if len(replacements) == 1:
            second.start()
            assert second_failed.wait(10)
        return replace(fault)

    monkeypatch.setattr(client.recovery, 'observe_failure', observed)
    session._replace_remote = replace_after_a_second_failure
    try:
        borrow('first')
        second.join(20)
        assert not second.is_alive() and errors == {}
        for value in outputs.values():
            np.testing.assert_array_equal(value, [1])
        assert client.generation == 1, 'the same session failing twice is not evidence against the worker'
        assert counts[0] == 2
        status = client.recovery.snapshot()
        assert status['attempts'] == 1 and status['state'] == 'ready'
    finally:
        session.close()
        client.shutdown()


def test_vulkan_refusals_rebuild_the_session_without_spending_recovery(monkeypatch, tmp_path):
    """Vulkan can leave an allocation-refused session unusable. Rebuilding it is
    part of shrinking the batch, not recovery from a fault."""
    import numpy as np

    ctx = get_context('spawn')
    first_pid, counts = ctx.Value('i', 0), ctx.Array('i', [0, 0])
    client = worker._WorkerClient(worker_main=partial(faulting_worker, first_pid=first_pid, counts=counts,
                                                     mode='webgpu_twice'))
    monkeypatch.setattr(worker, '_GPU_WORKER', client)
    session = worker.AcceleratorSession(tmp_path / 'model.onnx', providers=['WebGpuExecutionProvider'])
    try:
        with execution.inference_request(deadline=time.perf_counter() + 10) as budget, \
                execution.inference_wait('required'):
            for rows in (4, 2):
                with pytest.raises(AcceleratorError) as refused:
                    session.run(None, {'input_ids': np.ones((rows, 32), dtype=np.int64)})
                assert refused.value.capacity_refused
            output = session.run(None, {'input_ids': np.ones((1, 32), dtype=np.int64)})
        np.testing.assert_array_equal(output[0], [1])
        assert not budget.recovery.used
        assert counts[0] == 3, 'each refusal rebuilds the session before the smaller batch'
        assert client.generation == 1
        status = client.recovery.snapshot()
        assert (status['attempts'], status['failed_recoveries'], status['state']) == (0, 0, 'ready')
    finally:
        session.close()
        client.shutdown()


def test_back_to_back_one_row_refusals_carry_fresh_readings_and_escalate():
    """Escalation compares two independent attempts, so each must carry its own
    reading from the real budget owner; a reused reading would never escalate.

    DirectML keeps the refusal as admission recorded it: CUDA's allocation
    diagnosis, which has its own tests, would read the local runtime."""
    import numpy as np

    from daecore.inference.batch_geometry import RealizationGeometry, SessionGeometry
    from daecore.inference.memory_budget import MemoryBudget, ModelMemory
    from daecore.inference.sessions._recovery import WorkerRecovery, adequate_minimum
    from daecore.inference.sessions.locked_session import LockedSession
    from tests.inference.test_memory_budget import reading

    provider = 'DmlExecutionProvider'
    plan = SessionGeometry(RealizationGeometry(max_tokens=128, floor_rows=1, max_rows=4, bytes_per_row_token=64,
                                               reference_ms_per_row=1), None)
    tracker = ModelMemory(provider, None, owner=MemoryBudget(probe=lambda provider: reading(provider=provider)))

    class Native:
        def get_providers(self):
            return [provider]

        def run(self, *_args, **_kwargs):
            raise RuntimeError('Failed to allocate memory for requested buffer of size 8448')

    session = LockedSession(Native(), memory=tracker, plan=plan)
    faults = []
    try:
        for _attempt in range(2):
            with pytest.raises(AcceleratorError) as refused:
                session.run(None, {'input_ids': np.ones((1, 32), dtype=np.int64)})
            faults.append(refused.value)
    finally:
        session.close()
    assert all(adequate_minimum(fault) for fault in faults)
    assert faults[0].evidence.observed_at_ns < faults[1].evidence.observed_at_ns
    # The transport adds worker, session and attempt identity before the owner sees them.
    recovery = WorkerRecovery(SimpleNamespace(generation=1, generation_is_live=lambda generation: generation == 1),
                              clock=lambda: 0.)
    observed = [recovery.observe_failure(fault.copy(evidence=replace(
        fault.evidence, worker_generation=1, session_id='session', attempt_id=f'attempt-{index}')), model='model')
        for index, fault in enumerate(faults)]
    assert [fault.code for fault in observed] == ['gpu_allocation_failed', 'gpu_worker_suspect']


def test_query_embedding_recovers_within_its_request_through_the_worker(monkeypatch, tmp_path):
    """A worker refusing even one-row allocations with ample memory is replaced,
    and the same request still gets every query vector."""
    import numpy as np

    from daecore.inference.model.registry import EMBED_MODEL_SPECS
    from daecore.inference.roles import embedding

    ctx = get_context('spawn')
    first_pid, counts = ctx.Value('i', 0), ctx.Array('i', [0, 0])
    client = worker._WorkerClient(worker_main=partial(faulting_worker, first_pid=first_pid, counts=counts, mode='opaque'))
    monkeypatch.setattr(worker, '_GPU_WORKER', client)

    class Encoder:
        """The release encoder's contract over a real worker session."""

        def __init__(self, spec, *, geometry, providers, threads, specific_model_path):
            self.model = worker.AcceleratorSession(tmp_path / 'embedder.onnx', providers=[providers[0]])

        def tokenize(self, texts, **_kwargs):
            return [SimpleNamespace(attention_mask=[1] * 8) for _ in texts]

        def embed(self, texts, *, batch_size, parallel, input_role):
            ids = np.asarray([[index + 1] * 8 for index in range(len(texts))], dtype=np.int64)
            return iter(self.model.run(None, {'input_ids': ids})[0])

    monkeypatch.setattr(embedding, '_RoleEncoder', Encoder)
    view = embedding.ManagedTextEmbedding(next(iter(EMBED_MODEL_SPECS.values())),
                                          providers=[CUDA, 'CPUExecutionProvider'], threads=1,
                                          specific_model_path=str(tmp_path))
    try:
        with execution.inference_request(deadline=time.perf_counter() + 10), execution.inference_wait('required'):
            vectors = list(view.embed(['alpha', 'beta', 'gamma'], input_role='query'))
        assert len(vectors) == 3
        assert client.generation == 2 and client.recovery.snapshot()['state'] == 'ready'
    finally:
        view.close()
        client.shutdown()


@pytest.mark.parametrize('mode, replaced', [('fatal', True), ('opaque', True), ('transient', False)])
def test_unpublished_inference_recovers_once_without_unnecessary_worker_replacement(monkeypatch, tmp_path, mode, replaced):
    import numpy as np

    ctx = get_context('spawn')
    first_pid, counts = ctx.Value('i', 0), ctx.Array('i', [0, 0])
    client = worker._WorkerClient(worker_main=partial(faulting_worker, first_pid=first_pid, counts=counts, mode=mode))
    monkeypatch.setattr(worker, '_GPU_WORKER', client)
    session = None
    try:
        with execution.inference_request(deadline=time.perf_counter() + 10), execution.inference_wait('required'):
            session = worker.AcceleratorSession(tmp_path / 'model.onnx', providers=[CUDA])
            generation = client.generation
            output = session.run(None, {'input_ids': np.ones((1, 32), dtype=np.int64)})
        np.testing.assert_array_equal(output[0], [1])
        assert (client.generation > generation) is replaced
        assert counts[0] == (2 if replaced else 1)
        assert counts[1] == (3 if mode == 'opaque' else 2)
    finally:
        if session is not None:
            session.close()
        client.shutdown()


def test_failed_recovery_uses_demand_backoff_and_one_replacement_per_request(monkeypatch, tmp_path):
    import numpy as np

    now = [1000.]
    ctx = get_context('spawn')
    first_pid, counts = ctx.Value('i', 0), ctx.Array('i', [0, 0])
    client = worker._WorkerClient(worker_main=partial(faulting_worker, first_pid=first_pid, counts=counts,
                                                     mode='always_fatal'), clock=lambda: now[0])
    monkeypatch.setattr(worker, '_GPU_WORKER', client)
    sessions = []
    try:
        for expected in (2., 5., 15., 60., 60.):
            before = client.generation
            with execution.inference_request(deadline=time.perf_counter() + 10), execution.inference_wait('required'):
                session = worker.AcceleratorSession(tmp_path / 'model.onnx', providers=[CUDA])
                sessions.append(session)
                with pytest.raises(AcceleratorError):
                    session.run(None, {'input_ids': np.ones((1, 32), dtype=np.int64)})
            status = client.recovery.snapshot()
            assert status['retry_after_seconds'] == expected
            # First demand starts the initial owner and its replacement. Each
            # later demand is already a recovery, so it starts just one owner.
            assert client.generation - before == (2 if expected == 2. else 1)
            attempts, generation = status['attempts'], client.generation
            with execution.inference_request(deadline=time.perf_counter() + 10), pytest.raises(AcceleratorError):
                worker.AcceleratorSession(tmp_path / 'model.onnx', providers=[CUDA])
            assert client.generation == generation
            assert client.recovery.snapshot()['attempts'] == attempts
            now[0] += expected
    finally:
        for session in sessions:
            session.close()
        client.shutdown()


def test_stale_sibling_joins_replacement_without_retiring_the_new_worker(monkeypatch, tmp_path):
    import numpy as np

    ctx = get_context('spawn')
    first_pid, counts = ctx.Value('i', 0), ctx.Array('i', [0, 0])
    client = worker._WorkerClient(worker_main=partial(faulting_worker, first_pid=first_pid, counts=counts, mode='fatal'))
    monkeypatch.setattr(worker, '_GPU_WORKER', client)
    sessions = []
    try:
        for name in ('query', 'ranking'):
            sessions.append(worker.AcceleratorSession(tmp_path / (name + '.onnx'), providers=[CUDA]))
        for session in sessions:
            with execution.inference_request(deadline=time.perf_counter() + 10), execution.inference_wait('required'):
                result = session.run(None, {'input_ids': np.ones((1, 32), dtype=np.int64)})
                np.testing.assert_array_equal(result[0], [1])
        assert client.generation == 2
        assert counts[:] == [4, 3]
    finally:
        for session in sessions:
            session.close()
        client.shutdown()


def test_interrupted_session_release_stays_owned_before_replacement(monkeypatch, tmp_path):
    import numpy as np

    ctx = get_context('spawn')
    first_pid, counts = ctx.Value('i', 0), ctx.Array('i', [0, 0, 0, 0])
    client = worker._WorkerClient(worker_main=partial(faulting_worker, first_pid=first_pid, counts=counts,
                                                     mode='release_fault'))
    monkeypatch.setattr(worker, '_GPU_WORKER', client)
    session = worker.AcceleratorSession(tmp_path / 'model.onnx', providers=[CUDA])
    feeds = {'input_ids': np.ones((1, 32), dtype=np.int64)}
    try:
        with execution.inference_request(deadline=time.perf_counter() + 10), execution.inference_wait('required'):
            try:
                result = session.run(None, feeds)
            except ExecutionQueueLockError:
                assert session.execution_identity is None
                result = None
        assert client._released.wait(3)
        if result is None:
            with execution.inference_request(deadline=time.perf_counter() + 10), execution.inference_wait('required'):
                result = session.run(None, feeds)
        np.testing.assert_array_equal(result[0], [1])
        assert client.generation == 1, 'coordination failure must not restart a healthy worker'
        assert counts[0] == 2 and counts[3] == 2
    finally:
        session.close()
        client.shutdown()


def test_concurrent_callers_share_one_worker_replacement(monkeypatch, tmp_path):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np

    ctx = get_context('spawn')
    first_pid, counts = ctx.Value('i', 0), ctx.Array('i', [0, 0])
    client = worker._WorkerClient(worker_main=partial(faulting_worker, first_pid=first_pid, counts=counts, mode='fatal'))
    monkeypatch.setattr(worker, '_GPU_WORKER', client)
    sessions = [worker.AcceleratorSession(tmp_path / f'model-{i}.onnx', providers=[CUDA]) for i in range(2)]
    ready = threading.Barrier(2)

    def run(session):
        with execution.inference_request(deadline=time.perf_counter() + 10) as budget, execution.inference_wait('required'):
            ready.wait(3)
            output = session.run(None, {'input_ids': np.ones((1, 32), dtype=np.int64)})
            assert budget.recovery.used
            return output[0]

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            outputs = list(pool.map(run, sessions))
        for output in outputs:
            np.testing.assert_array_equal(output, [1])
        assert counts[:] == [4, 3]
        assert client.generation == 2
        assert client.recovery.snapshot()['attempts'] == 1
        assert client.recovery.snapshot()['state'] == 'ready'
    finally:
        for session in sessions:
            session.close()
        client.shutdown()


def _scripted_client(monkeypatch, *, mode='scripted', clock=None, provider=CUDA, **script):
    """A scripted worker standing in for the one that runs ``provider`` sessions."""
    ctx = get_context('spawn')
    first_pid, counts = ctx.Value('i', 0), ctx.Array('i', [0, 0])
    client = worker._WorkerClient(
        worker_main=partial(faulting_worker, first_pid=first_pid, counts=counts, mode=mode, **script),
        provider=provider, **({} if clock is None else {'clock': clock}))
    monkeypatch.setattr(worker, '_CPU_WORKER' if provider == CPU else '_GPU_WORKER', client)
    return client, counts


@contextmanager
def _request():
    with execution.inference_request(deadline=time.perf_counter() + 10) as budget, \
            execution.inference_wait('required'):
        yield budget


def _one_row():
    import numpy as np

    return {'input_ids': np.ones((1, 32), dtype=np.int64)}


def _actions(client):
    return [(event['action'], event.get('code')) for event in client.recovery.snapshot()['history']]


@pytest.mark.parametrize('provider', [CUDA, CPU])
@pytest.mark.parametrize('served_between', [True, False])
def test_a_models_unrecovered_fault_implicates_the_worker_only_until_it_serves(monkeypatch, tmp_path,
                                                                                served_between, provider):
    """A fault its request could not recover stands until its own model serves
    again. Only a second model failing before any success implicates the
    shared worker; after that success it is one more model's own fault. The
    CPU worker's models share it under the same rules."""
    client, _counts = _scripted_client(monkeypatch, fail_runs=(1, 4) if served_between else (1, 2),
                                       provider=provider)
    first = worker.AcceleratorSession(tmp_path / 'first.onnx', providers=[provider])
    second = worker.AcceleratorSession(tmp_path / 'second.onnx', providers=[provider])
    try:
        with _request() as budget:
            assert budget.recovery.claim()  # this request already replaced another owner
            with pytest.raises(AcceleratorError):
                first.run(None, _one_row())
        if served_between:
            for _ in range(2):
                with _request():
                    first.run(None, _one_row())
            assert client.recovery.snapshot()['state'] == 'ready'
        with _request():
            assert second.run(None, _one_row())[0].tolist() == [1]
        if served_between:
            assert client.generation == 1 and first.execution_identity is not None
        else:
            assert client.generation == 2
            assert ('failed', 'gpu_worker_suspect') in _actions(client)
    finally:
        first.close()
        second.close()
        client.shutdown()


@pytest.mark.parametrize('provider', [CUDA, CPU])
def test_one_models_failing_construction_never_retires_a_worker_serving_another(monkeypatch, tmp_path, provider):
    """A model that never served in this worker failing again on a fresh
    session is that model's problem: the shared worker keeps serving the
    other model, and only the failing model waits before trying again. On the
    CPU worker, a failing classifier leaves the query embedder serving."""
    now = [1000.]
    client, counts = _scripted_client(monkeypatch, clock=lambda: now[0], fail_creates=(2, 3), provider=provider)
    serving = worker.AcceleratorSession(tmp_path / 'serving.onnx', providers=[provider])
    try:
        with _request():
            serving.run(None, _one_row())
        with _request(), pytest.raises(AcceleratorError) as refused:
            worker.AcceleratorSession(tmp_path / 'broken.onnx', providers=[provider])
        assert (refused.value.code, refused.value.evidence.recovery) == ('gpu_provider_failed', 'unresolved')
        assert client.generation == 1 and serving.execution_identity is not None
        with _request():
            serving.run(None, _one_row())
        creates = counts[0]
        with _request(), pytest.raises(AcceleratorError) as waiting:
            worker.AcceleratorSession(tmp_path / 'broken.onnx', providers=[provider])
        assert waiting.value.evidence.recovery == 'waiting' and counts[0] == creates
        status = client.recovery.snapshot()
        assert (status['state'], status['failed_recoveries']) == ('ready', 0)
    finally:
        serving.close()
        client.shutdown()


@pytest.mark.parametrize('spent', [False, True])
def test_another_models_construction_never_inherits_an_unrecovered_fault(monkeypatch, tmp_path, spent):
    client, counts = _scripted_client(monkeypatch, mode='broken_session')
    broken = worker.AcceleratorSession(tmp_path / 'broken.onnx', providers=[CUDA])
    other = None
    try:
        with _request() as budget:
            assert budget.recovery.claim()
            with pytest.raises(AcceleratorError):
                broken.run(None, _one_row())
        with _request() as budget:
            if spent:
                assert budget.recovery.claim()
            other = worker.AcceleratorSession(tmp_path / 'other.onnx', providers=[CUDA])
            assert other.run(None, _one_row())[0].tolist() == [1]
            assert budget.recovery.used is spent
        assert counts[0] == 2 and client.recovery.snapshot()['attempts'] == 0
    finally:
        if other is not None:
            other.close()
        broken.close()
        client.shutdown()


def test_a_vulkan_one_row_refusal_retries_on_a_fresh_session_without_recovery(monkeypatch, tmp_path):
    """Vulkan can leave an allocation-refused session unusable, so the one
    independent one-row attempt runs on a fresh session. Succeeding there is
    a normal result, not a recovery."""
    client, counts = _scripted_client(monkeypatch, mode='webgpu_oom')
    session = worker.AcceleratorSession(tmp_path / 'model.onnx', providers=['WebGpuExecutionProvider'])
    try:
        with _request() as budget:
            assert session.run(None, _one_row())[0].tolist() == [1]
            assert not budget.recovery.used
        assert counts[:] == [2, 2] and client.generation == 1
        assert client.recovery.snapshot()['attempts'] == 0
    finally:
        session.close()
        client.shutdown()


def test_one_failed_replacement_advances_the_wait_once_and_keeps_its_first_cause(monkeypatch, tmp_path):
    """A second borrower failing on the replacement and the owner's own retry
    failing are one failed episode, whose cause is still the first fault."""
    now = [1000.]
    client, _counts = _scripted_client(monkeypatch, mode='always_fatal', clock=lambda: now[0])
    session = worker.AcceleratorSession(tmp_path / 'shared.onnx', providers=[CUDA])
    errors, observed, sibling_failed = {}, [], threading.Event()
    observe, run_current = client.recovery.observe_failure, session._run_current

    def counted(fault, **kwargs):
        result = observe(fault, **kwargs)
        observed.append(fault.evidence.attempt_id)
        if len(set(observed)) == 2:
            sibling_failed.set()
        return result

    def borrow(name):
        try:
            with _request():
                session.run(None, _one_row())
        except AcceleratorError as exc:
            errors[name] = exc

    sibling = threading.Thread(target=borrow, args=('sibling',), daemon=True)

    def retry_after_the_sibling(output_names, feeds, *, build):
        if getattr(build, '__func__', None) is worker.AcceleratorSession._build and not sibling.is_alive() \
                and 'sibling' not in errors:
            sibling.start()  # a second borrower of this proxy runs on the replacement first
            assert sibling_failed.wait(10)
        return run_current(output_names, feeds, build=build)

    monkeypatch.setattr(client.recovery, 'observe_failure', counted)
    session._run_current = retry_after_the_sibling
    try:
        borrow('owner')
        sibling.join(10)
        assert not sibling.is_alive()
        status = client.recovery.snapshot()
        assert (status['failed_recoveries'], status['retry_after_seconds']) == (1, 2.)
        assert status['failure']['code'] == 'gpu_context_failed'
        assert errors['owner'].evidence.recovery == 'unresolved'
        assert errors['sibling'].evidence.recovery == 'waiting'
    finally:
        session.close()
        client.shutdown()


def test_constructions_refused_with_ample_memory_replace_the_worker_then_wait(monkeypatch, tmp_path):
    """A worker refusing construction although admission measured ample memory
    is not reused for every demand: a second independent refusal replaces it,
    and later demand waits before building again.

    The refusals are injected after admission; on CUDA the worker's own
    allocation diagnosis runs first and may already prove a fatal status."""
    now = [1000.]
    client, counts = _scripted_client(monkeypatch, clock=lambda: now[0], fail_runs=(1,),
                                      refuse_creates=tuple(range(2, 50)))
    session = worker.AcceleratorSession(tmp_path / 'model.onnx', providers=[CUDA])
    try:
        for _ in range(2):
            with _request(), pytest.raises(AcceleratorError):
                session.run(None, _one_row())
        status = client.recovery.snapshot()
        assert status['failure']['code'] == 'gpu_worker_suspect'
        assert (status['failed_recoveries'], status['retry_after_seconds']) == (1, 2.)
        assert not client.generation_is_live(1)
        creates = counts[0]
        with _request(), pytest.raises(AcceleratorError) as waiting:
            session.run(None, _one_row())
        assert waiting.value.evidence.recovery == 'waiting' and counts[0] == creates
    finally:
        session.close()
        client.shutdown()


def test_an_unrecovered_fault_keeps_no_caller_batch_alive(monkeypatch, tmp_path):
    """Recovery keeps the facts of a fault, never the raised exception, whose
    traceback would hold the caller's frames and model batch."""
    import gc
    import weakref

    client, _counts = _scripted_client(monkeypatch, fail_runs=(1,))
    session = worker.AcceleratorSession(tmp_path / 'model.onnx', providers=[CUDA])
    try:
        feeds = _one_row()
        batch = weakref.ref(feeds['input_ids'])
        with _request() as budget:
            assert budget.recovery.claim()
            with pytest.raises(AcceleratorError):
                session.run(None, feeds)
        del feeds
        gc.collect()
        assert batch() is None
        assert client.recovery.snapshot()['history'][0]['code'] == 'gpu_provider_failed'
    finally:
        session.close()
        client.shutdown()


def test_a_frozen_read_never_turns_suspicion_into_a_worker_replacement(monkeypatch, tmp_path):
    """A replacement waits for an ordinary read, so a frozen read keeps only
    necessary fatal containment: repeated refusals there fence nothing."""
    from daecore import read_posture

    client, _counts = _scripted_client(monkeypatch, mode='opaque')
    session = worker.AcceleratorSession(tmp_path / 'model.onnx', providers=[CUDA])
    try:
        with read_posture.bind(object()), _request(), pytest.raises(AcceleratorError) as refused:
            session.run(None, _one_row())
        assert refused.value.capacity_refused
        assert client.generation_is_live(1) and session.execution_identity is not None
        with _request():
            assert session.run(None, _one_row())[0].tolist() == [1]
        assert client.generation == 2
    finally:
        session.close()
        client.shutdown()


def test_a_model_that_served_failing_on_a_fresh_session_replaces_its_worker(monkeypatch, tmp_path):
    """A model already serving in this worker failing again after its session
    was replaced implicates the worker, which the next demand replaces once
    its wait ends."""
    now = [1000.]
    client, _counts = _scripted_client(monkeypatch, clock=lambda: now[0], fail_runs=(2, 3))
    session = worker.AcceleratorSession(tmp_path / 'model.onnx', providers=[CUDA])
    try:
        with _request():
            session.run(None, _one_row())
        with _request(), pytest.raises(AcceleratorError) as failed:
            session.run(None, _one_row())
        assert failed.value.code == 'gpu_worker_suspect' and not client.generation_is_live(1)
        assert client.recovery.snapshot()['retry_after_seconds'] == 2.
        now[0] += 2.
        with _request():
            assert session.run(None, _one_row())[0].tolist() == [1]
        assert client.generation == 2 and client.recovery.snapshot()['state'] == 'ready'
    finally:
        session.close()
        client.shutdown()


def test_a_replacement_exposing_a_different_model_interface_is_refused(monkeypatch, tmp_path):
    """A replacement rebuilds the same file, so the interface its role checked
    when the session was first built must still hold."""
    client, _counts = _scripted_client(monkeypatch, mode='changed_interface')
    session = worker.AcceleratorSession(tmp_path / 'model.onnx', providers=[CUDA])
    try:
        with _request(), pytest.raises(AcceleratorError) as refused:
            session.run(None, _one_row())
        assert refused.value.fault_kind == 'non_retryable'
        assert 'interface changed' in str(refused.value)
        assert session.execution_identity is None
    finally:
        session.close()
        client.shutdown()


def test_a_fresh_session_failing_where_nothing_has_served_replaces_the_worker(monkeypatch, tmp_path):
    """With no model shown to work in this worker, a fresh session failing
    too is evidence against the worker, which the next demand replaces."""
    now = [1000.]
    client, _counts = _scripted_client(monkeypatch, clock=lambda: now[0], fail_runs=(1, 2))
    session = worker.AcceleratorSession(tmp_path / 'model.onnx', providers=[CUDA])
    try:
        with _request(), pytest.raises(AcceleratorError) as failed:
            session.run(None, _one_row())
        assert failed.value.code == 'gpu_worker_suspect' and not client.generation_is_live(1)
        now[0] += 2.
        with _request():
            assert session.run(None, _one_row())[0].tolist() == [1]
        assert client.generation == 2
    finally:
        session.close()
        client.shutdown()


def test_a_models_recovery_while_its_worker_is_fenced_is_the_workers_attempt(monkeypatch, tmp_path):
    """A caller whose own fault predates the worker's fencing replaces the
    worker, so that replacement failing still makes later demand wait."""
    import contextvars

    now = [1000.]
    client, _counts = _scripted_client(monkeypatch, clock=lambda: now[0], fail_runs=(1, 2, 3))
    first = worker.AcceleratorSession(tmp_path / 'first.onnx', providers=[CUDA])
    second = worker.AcceleratorSession(tmp_path / 'second.onnx', providers=[CUDA])
    attempt, fenced, started = client.recovery.attempt, [], []

    def second_fails():
        with _request() as budget:
            assert budget.recovery.claim()  # its request already replaced another owner
            with pytest.raises(AcceleratorError) as second_fault:
                second.run(None, _one_row())
        fenced.append(second_fault.value.code)

    def after_the_second_model_fails(fault, *args, **kwargs):
        if not started:
            started.append(True)  # the second model's own attempt passes straight through
            # Another request's model fails before this caller takes the
            # recovery gate; its fault corroborates this one and fences the worker.
            contextvars.Context().run(second_fails)
        return attempt(fault, *args, **kwargs)

    monkeypatch.setattr(client.recovery, 'attempt', after_the_second_model_fails)
    try:
        with _request(), pytest.raises(AcceleratorError) as failed:
            first.run(None, _one_row())
        assert fenced == ['gpu_worker_suspect']
        assert failed.value.evidence.recovery == 'unresolved' and client.generation == 2
        status = client.recovery.snapshot()
        assert (status['failed_recoveries'], status['retry_after_seconds']) == (1, 2.)
        with _request(), pytest.raises(AcceleratorError) as waiting:
            first.run(None, _one_row())
        assert waiting.value.evidence.recovery == 'waiting'
    finally:
        first.close()
        second.close()
        client.shutdown()


def test_a_frozen_vulkan_read_reruns_one_row_on_the_session_it_holds(monkeypatch, tmp_path):
    """A frozen read cannot build a session, so after a Vulkan one-row refusal
    its independent attempt reuses the session instead of retiring it."""
    from daecore import read_posture

    client, counts = _scripted_client(monkeypatch, mode='webgpu_oom')
    session = worker.AcceleratorSession(tmp_path / 'model.onnx', providers=['WebGpuExecutionProvider'])
    try:
        with read_posture.bind(object()), _request():
            assert session.run(None, _one_row())[0].tolist() == [1]
        assert counts[:] == [1, 2] and session.execution_identity is not None
    finally:
        session.close()
        client.shutdown()


def test_construction_refusals_count_against_the_worker_once_the_model_cost_is_measured(tmp_path):
    """A first construction can only judge room against the model's staged
    size, which can understate its device cost. A refusal is evidence against
    the worker only after an earlier construction measured that cost."""
    from daecore.inference.memory_budget import MemoryBudget, ModelMemory
    from daecore.inference.sessions._recovery import adequate_minimum
    from tests.inference.test_memory_budget import reading

    provider = 'DmlExecutionProvider'
    model = tmp_path / 'model.onnx'
    model.write_bytes(b'\0' * 4096)
    owner = MemoryBudget(probe=lambda provider: reading(provider=provider, total=1 << 30, used=1 << 20, own=1 << 16))

    def refused():
        with pytest.raises(AcceleratorError) as caught, \
                ModelMemory(provider, model, owner=owner).construction(workspace_bytes=8448):
            raise RuntimeError('Failed to allocate memory for requested buffer of size 8448')
        return caught.value

    first = refused()
    assert first.capacity_refused and first.evidence.required_bytes is None
    assert not adequate_minimum(first)
    with ModelMemory(provider, model, owner=owner).construction(workspace_bytes=8448):
        pass
    assert adequate_minimum(refused())
