"""Resource planning must preserve the rerank window and its exact ordering."""
import contextlib
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from daecore.inference.batch_geometry import RealizationGeometry, SessionGeometry
from daecore.inference.roles import lora_reranker as module
from tests._helpers.memory_capacity import capacity
from tests._helpers.rerank_staging import build_pair_tokenizer
from tests.inference._batch_support import warm_background_holds


@pytest.fixture
def reranker(monkeypatch):
    model = module.LoraOnnxReranker.__new__(module.LoraOnnxReranker)
    model.sequence_profile = None
    model.pad_multiple_of_four = False
    model.length_sort = True
    model.batch_size = 16
    model._batch_lock = threading.Lock()
    model._provider = 'CUDAExecutionProvider'
    model.realization = None
    model.weights_path = None
    model._budget_observed_at = float('-inf')
    model.input_names = {'input_ids', 'attention_mask'}
    model._pad_id, model._pad_type_id = 0, 0
    model._geometry = SessionGeometry(RealizationGeometry(
        max_tokens=128, floor_rows=1, max_rows=4, bytes_per_row_token=1024, reference_ms_per_row=1,
    ), None)
    model.calls = []
    model.ceiling = 4
    model.used = 0
    model.fault_at = None
    model._geometry.session_started()
    warm_background_holds(model._geometry)

    class Encoding:
        def __init__(self, number):
            self.ids = [number] * number
            self.attention_mask = [1] * number

    model.tokenizer = SimpleNamespace(encode_batch=lambda pairs: [Encoding(int(text)) for _, text in pairs])

    def run(_names, feeds):
        model.calls.append(feeds['input_ids'].shape)
        if model.fault_at == len(model.calls):
            raise ValueError('bad model output')
        if len(feeds['input_ids']) > model.ceiling:
            raise RuntimeError('CUDA out of memory')
        return [np.asarray(feeds['input_ids'][:, 0], dtype=np.float32)]

    model.session = SimpleNamespace(execution_identity='test-native-session', run=run, device_memory=lambda **_kw: capacity(
        (7 << 30) - model.used, provider=model._provider))
    return model


def test_oom_replans_pending_pairs_and_preserves_shorter_shapes(reranker):
    reranker.ceiling = 2
    assert list(reranker.rerank('query', ['1', '2', '3', '4'])) == [1., 2., 3., 4.]
    assert reranker.calls == [(4, 4), (2, 4), (2, 2)]
    assert reranker._geometry.overflow_events == 1


@pytest.mark.parametrize('with_types', [False, True])
def test_batch_padding_keeps_the_tokenizer_inputs_without_copying_metadata(reranker, tmp_path, monkeypatch, with_types):
    import copy

    from tokenizers import Encoding, Tokenizer

    tokenizer = Tokenizer.from_file(str(build_pair_tokenizer(tmp_path / 'tokenizer.json')))
    reranker.tokenizer = tokenizer
    reranker._geometry = None
    reranker.length_sort = False
    reranker._pad_id, reranker._pad_type_id = 9, 3
    if with_types:
        reranker.input_names.add('token_type_ids')
    passages = ['hello', 'hello hello hello hello', '']
    pairs = tokenizer.encode_batch([('hello', text) for text in passages])
    width = max(len(pair.ids) for pair in pairs)
    for pair in pairs:
        pair.pad(width, pad_id=9, pad_type_id=3)
    expected = {'input_ids': [pair.ids for pair in pairs],
                'attention_mask': [pair.attention_mask for pair in pairs]}
    if with_types:
        expected['token_type_ids'] = [pair.type_ids for pair in pairs]

    copied = []
    original = copy.deepcopy

    def trace(value, *args, **kwargs):
        if isinstance(value, Encoding):
            copied.append(value)
        return original(value, *args, **kwargs)

    def check_inputs(_outputs, feeds):
        assert feeds.keys() == expected.keys()
        for name, rows in expected.items():
            assert feeds[name].dtype == np.int64 and feeds[name].flags.c_contiguous
            np.testing.assert_array_equal(feeds[name], rows)
        return [np.arange(len(passages), dtype=np.float32)]

    monkeypatch.setattr(copy, 'deepcopy', trace)
    monkeypatch.setattr(reranker.session, 'run', check_inputs)
    assert list(reranker.rerank('hello', passages)) == [0., 1., 2.]
    assert not copied


def test_metal_padding_preserves_content_and_accounts_for_the_actual_width(reranker, monkeypatch):
    reranker.pad_multiple_of_four = True
    observed, planned = [], []
    run = reranker.session.run
    batch = module.inference_batch

    def capture(names, feeds):
        observed.append({key: value.copy() for key, value in feeds.items()})
        return run(names, feeds)

    def plan(**kwargs):
        planned.append(kwargs['tokens'])
        return batch(**kwargs)

    monkeypatch.setattr(reranker.session, 'run', capture)
    monkeypatch.setattr(module, 'inference_batch', plan)
    assert list(reranker.rerank('query', ['4', '3', '32'], batch_size=1)) == [4., 3., 32.]
    assert reranker.calls == [(1, 33), (1, 5), (1, 3)]
    assert planned[0] >= 33  # A 32-token plan would undercount the padded row.
    for feeds, length in zip(observed, (32, 4, 3), strict=True):
        mask = feeds['attention_mask'][0]
        assert int(mask.sum()) == length
        assert feeds['input_ids'][0][mask.astype(bool)].tolist() == [length] * length
        if length % 4 == 0:
            assert mask[-1] == 0 and feeds['input_ids'][0][-1] == 0


def _slow_pass(reranker, monkeypatch, *, stop_scope):
    """Two 4-row batches that each take a second against a 4 ms reference, with 1.5 s to spare."""
    from daecore.inference.execution import inference_request

    run = reranker.session.run

    def slow(names, feeds):
        time.sleep(1.0)
        return run(names, feeds)

    monkeypatch.setattr(reranker.session, 'run', slow)
    with inference_request(deadline=time.perf_counter() + 0.5 + 1.5):
        with module.stop_unless_finishing() if stop_scope else contextlib.nullcontext():
            return list(reranker.rerank('query', ['100'] * 8))


def test_a_pass_that_may_decline_stops_before_a_batch_it_cannot_finish(reranker, monkeypatch):
    """The first batch fits the reference with time to spare; at the pace it then shows, the second
    would overrun the request, so the pass stops before it, as a caller limit, publishing nothing."""
    from daecore.inference.failures import AcceleratorError

    with pytest.raises(AcceleratorError) as stopped:
        _slow_pass(reranker, monkeypatch, stop_scope=True)
    assert stopped.value.code == 'gpu_request_deadline' and stopped.value.caller_limit
    assert len(reranker.calls) == 1


@pytest.mark.parametrize('stop_scope', [True, False])
def test_a_pass_that_may_decline_stops_when_its_turn_comes_too_late(reranker, monkeypatch, stop_scope):
    """Priced at a second of work with three left, the batch may wait two seconds for its turn; another
    model holds the queue longer, so a pass that may decline stops then, as a caller limit, while a
    configured route waits its turn."""
    from daecore.inference.execution import ModelScheduler, inference_request, inference_wait
    from daecore.inference.failures import AcceleratorError
    from tests._helpers.model_queue import busy_model_queue

    reranker._geometry = SessionGeometry(RealizationGeometry(
        max_tokens=128, floor_rows=1, max_rows=4, bytes_per_row_token=1024, reference_ms_per_row=250,
    ), None)
    reranker._geometry.session_started()
    warm_background_holds(reranker._geometry)
    gate, run = ModelScheduler(), reranker.session.run

    def queued(names, feeds):
        with gate.hold(provider='CPUExecutionProvider'):
            return run(names, feeds)

    monkeypatch.setattr(reranker.session, 'run', queued)
    with busy_model_queue(gate, release_after_queued=None if stop_scope else 2.5) as release, \
            inference_request(deadline=time.perf_counter() + 0.5 + 3), inference_wait('required'):
        started = time.perf_counter()
        with module.stop_unless_finishing() if stop_scope else contextlib.nullcontext():
            if stop_scope:
                with pytest.raises(AcceleratorError) as stopped:
                    list(reranker.rerank('query', ['128'] * 4))
                assert stopped.value.code == 'gpu_request_deadline' and stopped.value.caller_limit
                assert time.perf_counter() - started < 2.6 and not release.is_set()
                assert reranker.calls == []
            else:
                assert list(reranker.rerank('query', ['128'] * 4)) == [128.0] * 4


def test_a_pass_outside_that_scope_is_never_stopped_early(reranker, monkeypatch):
    """Outside the scope, as for work outside an agent's call, the request's ordinary deadline handling
    applies: nothing stops the pass early."""
    assert _slow_pass(reranker, monkeypatch, stop_scope=False) == [100.0] * 8
    assert len(reranker.calls) == 2


def _priced(reranker, monkeypatch, *, left: float):
    """Each 128-token row costs a quarter second at the reference; a clock that moves only when a batch runs,
    by a second, and ``left`` seconds of the call when the pass starts."""
    reranker._geometry = SessionGeometry(RealizationGeometry(
        max_tokens=128, floor_rows=1, max_rows=4, bytes_per_row_token=1024, reference_ms_per_row=250,
    ), None)
    reranker._geometry.session_started()
    warm_background_holds(reranker._geometry)
    now = [0.0]
    run = reranker.session.run

    def slow(names, feeds):
        now[0] += 1.0
        return run(names, feeds)

    monkeypatch.setattr(reranker.session, 'run', slow)
    monkeypatch.setattr(time, 'perf_counter', lambda: now[0])
    monkeypatch.setattr(module, 'operation_seconds', lambda maximum=float('inf'): left - now[0])


@pytest.mark.parametrize(('pace', 'scored'), [(2.0, True), (4.0, False)])
def test_a_pass_is_priced_before_its_first_batch_at_the_pace_it_is_given(reranker, monkeypatch, pace, scored):
    """Four rows cost a second at the reference and three seconds are left: at twice the reference the pass
    runs, and at four times it stops before its first batch, having scored nothing."""
    _priced(reranker, monkeypatch, left=3.0)
    reranker.batch_size = 4
    with module.stop_unless_finishing(pace):
        if scored:
            assert list(reranker.rerank('query', ['128'] * 4)) == [128.0] * 4
            return
        with pytest.raises(module.RerankStopped) as stopped:
            list(reranker.rerank('query', ['128'] * 4))
    assert (stopped.value.scores, stopped.value.pace, reranker.calls) == ([None] * 4, 4.0, [])
    assert stopped.value.code == 'gpu_request_deadline' and stopped.value.caller_limit


def test_a_pass_that_stops_partway_hands_back_what_it_scored_and_the_pace_it_kept(reranker, monkeypatch):
    """One-row batches that each take a second, about four times the reference. With 2.5 seconds left the
    first batch runs at the reference's price; at the pace it showed, the other three would overrun the call."""
    _priced(reranker, monkeypatch, left=2.5)
    with module.stop_unless_finishing(), pytest.raises(module.RerankStopped) as stopped:
        list(reranker.rerank('query', ['128'] * 4, batch_size=1))
    assert stopped.value.scores == [128.0, None, None, None] and len(reranker.calls) == 1
    reference = reranker._geometry.geometry.expected_seconds(1, reranker.calls[0][1])
    assert stopped.value.pace == pytest.approx(1.0 / reference)


@pytest.mark.parametrize('measured', [True, False])
def test_a_pass_first_prices_at_the_pace_its_session_measured(reranker, monkeypatch, measured):
    """Four rows cost a second at the reference and 0.75 seconds are left. A session whose warm batches ran in
    half the reference's time runs the pass a device that fast can finish; one that has measured nothing prices
    at the reference and stops before its first batch."""
    _priced(reranker, monkeypatch, left=0.75)
    reranker.batch_size = 4
    if measured:
        for _ in range(2):  # The first run of a shape is never judged.
            reranker._geometry.observe_completed(4, 128, 0.5)
    with module.stop_unless_finishing():
        if measured:
            assert list(reranker.rerank('query', ['128'] * 4)) == [128.0] * 4
            return
        with pytest.raises(module.RerankStopped) as stopped:
            list(reranker.rerank('query', ['128'] * 4))
    assert stopped.value.scores == [None] * 4 and reranker.calls == []


def _called(seconds: float, operation: float):
    """A call with ``operation`` seconds of model time left and its own deadline ``seconds`` away."""
    from daecore.inference.execution import inference_request
    from daecore.request_deadline import RequestDeadline, bind_deadline

    now = time.perf_counter()
    stack = contextlib.ExitStack()
    stack.enter_context(bind_deadline(RequestDeadline(now, seconds)))
    stack.enter_context(inference_request(deadline=now + 0.5 + operation))
    return stack


def test_a_pass_that_may_decline_stops_when_another_calls_batch_holds_the_lock_too_long(reranker, monkeypatch):
    """Another call's batch holds the session's batch lock past the time this pass's pricing leaves. The pass
    stops, as a caller limit, instead of waiting out the call's time and ending the call."""
    from daecore.inference.execution import inference_wait

    reranker._geometry = SessionGeometry(RealizationGeometry(
        max_tokens=128, floor_rows=1, max_rows=4, bytes_per_row_token=1024, reference_ms_per_row=250,
    ), None)
    reranker._geometry.session_started()
    warm_background_holds(reranker._geometry)
    holding, release = threading.Event(), threading.Event()
    run = reranker.session.run

    def held(names, feeds):
        if threading.current_thread().name == 'other-call':
            holding.set()
            release.wait(timeout=60)
        return run(names, feeds)

    monkeypatch.setattr(reranker.session, 'run', held)
    other = threading.Thread(target=lambda: list(reranker.rerank('query', ['128'] * 4)), name='other-call')
    other.start()
    try:
        assert holding.wait(timeout=60)
        with _called(30.0, 1.5), inference_wait('required'), module.stop_unless_finishing():
            with pytest.raises(module.RerankStopped) as stopped:
                list(reranker.rerank('query', ['128'] * 4))
        assert stopped.value.scores == [None] * 4 and not release.is_set()
    finally:
        release.set()
        other.join(timeout=60)
    assert len(reranker.calls) == 1


def test_a_batch_whose_reply_outlasts_the_call_hands_back_what_the_pass_scored(reranker, monkeypatch):
    """A model worker's reply that has not come by the call's model deadline is a request expiry. Inside a
    pass that may decline it stops the pass with the scores it finished, while the call still has time to
    reply, instead of ending the call."""
    from daecore.inference.execution import request_failure
    from daecore.inference.failures import AcceleratorError

    run = reranker.session.run

    def late(names, feeds):
        if reranker.calls:
            raise request_failure(AcceleratorError('gpu_request_deadline', provider='CPUExecutionProvider',
                                                   operation='run_session'))
        return run(names, feeds)

    monkeypatch.setattr(reranker.session, 'run', late)
    with _called(30.0, 20.0), module.stop_unless_finishing(), pytest.raises(module.RerankStopped) as stopped:
        list(reranker.rerank('query', ['8'] * 8, batch_size=4))
    assert stopped.value.scores == [8.0] * 4 + [None] * 4


def test_background_reranking_learns_completed_holds_without_reordering(reranker, monkeypatch):
    from daecore.inference.execution import current_batch_hold, record_background_hold

    reranker._geometry.session_started()
    run = reranker.session.run

    def measured(*args, **kwargs):
        result = run(*args, **kwargs)
        record_background_hold(reranker._provider, 'inference', .01, outcome='completed',
                               batch=current_batch_hold())
        return result

    monkeypatch.setattr(reranker.session, 'run', measured)
    assert list(reranker.rerank('query', [str(i) for i in range(1, 9)])) == list(range(1, 9))
    assert [shape[0] for shape in reranker.calls] == [1, 2, 4, 1]


def test_final_batch_marker_follows_replanned_unpublished_pairs(reranker, monkeypatch):
    from daecore.inference.execution import final_inference_batch

    observed = []
    run = reranker.session.run

    def capture(names, feeds):
        observed.append(final_inference_batch())
        return run(names, feeds)

    monkeypatch.setattr(reranker.session, 'run', capture)
    reranker.ceiling = 2
    assert list(reranker.rerank('query', ['1', '2', '3', '4'])) == [1., 2., 3., 4.]
    assert observed == [True, False, True]
    assert final_inference_batch() is True


def test_memory_pressure_bounds_the_first_batch(reranker):
    reranker.used = 7 << 30
    assert list(reranker.rerank('query', ['1', '2', '3'])) == [1., 2., 3.]
    assert reranker.calls == [(1, 3), (1, 2), (1, 1)]


def test_a_one_row_shortage_that_clears_completes_the_original_request(reranker, monkeypatch):
    """Measured shortage refuses even one row; memory frees a moment later, and the same request ranks
    every pair instead of degrading."""
    from daecore.inference.execution import inference_request
    from daecore.inference.failures import AcceleratorError

    execute = reranker.session.run
    attempts = []

    def admit(names, feeds):
        attempts.append(len(feeds['input_ids']))
        if len(attempts) <= 2:
            raise AcceleratorError('gpu_memory_insufficient', provider='CPUExecutionProvider')
        return execute(names, feeds)

    monkeypatch.setattr(reranker.session, 'run', admit)
    with inference_request(deadline=time.perf_counter() + 10):
        assert list(reranker.rerank('query', ['5'])) == [5.]
    assert attempts == [1, 1, 1]


@pytest.mark.parametrize('code,expected', [('gpu_capacity_unknown', [4, 1, 1, 1, 1]),
                                         ('gpu_memory_insufficient', [4, 2, 2])])
def test_admission_pressure_limits_only_this_request(reranker, monkeypatch, code, expected):
    from daecore.inference.failures import AcceleratorError

    execute = reranker.session.run
    attempts = []

    def admit(names, feeds):
        attempts.append(len(feeds['input_ids']))
        if len(attempts) == 1:
            raise AcceleratorError(code)
        return execute(names, feeds)

    monkeypatch.setattr(reranker.session, 'run', admit)
    assert list(reranker.rerank('query', ['1', '2', '3', '4'])) == [1., 2., 3., 4.]
    assert attempts == expected
    assert reranker._geometry.overflow_events == 0
    assert reranker._geometry.rows_for(32) == 4
    assert list(reranker.rerank('query', ['1', '2', '3'])) == [1., 2., 3.]
    assert attempts[-1] == 3


def test_a_later_failure_cannot_publish_a_partial_ranking(reranker):
    reranker.fault_at = 2
    values = reranker.rerank('query', ['1', '2', '3'], batch_size=2)
    with pytest.raises(ValueError, match='bad model output'):
        next(values)
    assert len(reranker.calls) == 2


def test_single_pair_memory_failure_is_visible(reranker):
    reranker.ceiling = 0
    with pytest.raises(RuntimeError, match='CUDA out of memory'):
        list(reranker.rerank('query', ['1']))
    assert reranker.calls == [(1, 1)]


def test_vulkan_plans_from_worker_memory_and_bounds_probe_frequency(reranker, monkeypatch):
    reranker._provider = 'WebGpuExecutionProvider'
    clock = [100.0]
    probes = []

    def worker_memory():
        probes.append('worker')
        return capacity(0 if len(probes) == 1 else 7 << 30, provider='WebGpuExecutionProvider', sources=('dxgi',))

    reranker.session.device_memory = worker_memory
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    assert list(reranker.rerank('query', ['1', '2', '3'])) == [1., 2., 3.]
    assert reranker.calls == [(1, 3), (1, 2), (1, 1)]
    assert probes == ['worker']
    clock[0] += 3
    reranker.calls.clear()
    assert list(reranker.rerank('query', ['1', '2', '3'])) == [1., 2., 3.]
    assert reranker.calls == [(3, 3)]
    assert probes == ['worker', 'worker']


def test_budget_source_follows_the_required_provider(tmp_path, monkeypatch):
    build_pair_tokenizer(tmp_path / 'tokenizer.json')
    memory = capacity(provider='WebGpuExecutionProvider', sources=('dxgi',))
    probes, providers = [], []

    def worker_memory():
        probes.append('worker')
        return memory

    def session(_path, **kwargs):
        providers.append(kwargs['providers'])
        return SimpleNamespace(get_inputs=lambda: [], device_memory=worker_memory, worker_served=True)

    monkeypatch.setattr(module, 'create_resident_session', session)
    model = module.LoraOnnxReranker(
        tmp_path, providers=['CPUExecutionProvider', 'WebGpuExecutionProvider'],
        required_provider='WebGpuExecutionProvider', include_cpu_control_provider=True,
        geometry=RealizationGeometry(max_tokens=512, floor_rows=1, max_rows=8, bytes_per_row_token=1024, reference_ms_per_row=1),
    )
    model._observe_budget()
    assert probes == ['worker']
    assert providers == [['WebGpuExecutionProvider', 'CPUExecutionProvider']]


@pytest.mark.parametrize('fault', ['fatal', 'webgpu_oom', 'always_fatal'])
def test_vulkan_recovery_preserves_the_complete_rerank_window(reranker, monkeypatch, tmp_path, fault):
    from functools import partial
    from multiprocessing import get_context

    from daecore.inference.execution import inference_request, inference_wait
    from daecore.inference.failures import AcceleratorError
    from daecore.inference.sessions import model_worker as worker
    from tests.inference._worker_recovery_support import faulting_worker

    context = get_context('spawn')
    counts, first_pid = context.Array('i', [0, 0]), context.Value('i', 0)
    client = worker._WorkerClient(worker_main=partial(faulting_worker, first_pid=first_pid, counts=counts, mode=fault))
    monkeypatch.setattr(worker, '_GPU_WORKER', client)
    reranker._provider = 'WebGpuExecutionProvider'
    reranker.session = worker.WorkerSession(tmp_path / 'reranker.onnx', providers=[reranker._provider])
    original = reranker.session.execution_identity
    shapes, run = [], reranker.session.run

    def recorded(names, feeds):
        shapes.append(feeds['input_ids'].shape)
        return run(names, feeds)

    monkeypatch.setattr(reranker.session, 'run', recorded)
    try:
        with inference_request(deadline=time.perf_counter() + 10), inference_wait('required'):
            values = reranker.rerank('query', ['1', '2', '3', '4'])
            if fault == 'always_fatal':
                with pytest.raises(AcceleratorError):
                    next(values)  # no partial head can escape
            else:
                assert list(values) == [1., 2., 3., 4.]
                assert reranker.session.execution_identity != original
        assert counts[0] == 2  # one owner replacement, including repeated faults
        assert client.generation == (1 if fault == 'webgpu_oom' else 2)
        if fault == 'webgpu_oom':
            # The refused batch halves the learned limit; every pair is then
            # scored once, in batches within it.
            assert reranker._geometry.rows_for(32) == 2
            assert shapes == [(4, 4), (1, 4), (2, 3), (1, 1)]
    finally:
        reranker.session.close()
        client.shutdown()


def _recall_through(lifetime):
    """Score as recall does: borrow the session, then report its outcome."""
    from daecore.inference.execution import inference_request, inference_wait

    with inference_request(deadline=time.perf_counter() + 10), inference_wait('required'), \
            lifetime.session() as (session, degradation):
        assert degradation is None, 'recall must reach the reranker itself'
        try:
            scores = list(session.rerank('query', ['1', '2', '3', '4']))
        except Exception as exc:  # noqa: BLE001 - recall keeps fusion order, as here
            return lifetime.failed(session, exc)
        lifetime.succeeded(session)
        return scores


def test_one_row_refusals_with_ample_memory_recover_within_the_recall(reranker, monkeypatch, tmp_path):
    """A worker refusing even one-row allocations while measured memory is
    ample is replaced, and the same recall still gets its complete rerank."""
    from functools import partial
    from multiprocessing import get_context

    from daecore.inference.profile import ModelRole
    from daecore.inference.role_health import ROLE_HEALTH
    from daecore.inference.sessions import model_worker as worker
    from tests._helpers.reranking import serving_reranker
    from tests.inference._worker_recovery_support import faulting_worker

    context = get_context('spawn')
    counts, first_pid = context.Array('i', [0, 0]), context.Value('i', 0)
    client = worker._WorkerClient(worker_main=partial(faulting_worker, first_pid=first_pid, counts=counts,
                                                     mode='opaque'))
    monkeypatch.setattr(worker, '_GPU_WORKER', client)
    reranker.session = worker.WorkerSession(tmp_path / 'reranker.onnx', providers=[reranker._provider])
    lifetime = serving_reranker(monkeypatch, reranker)
    try:
        assert _recall_through(lifetime) == [1., 2., 3., 4.]
        assert lifetime.status == 'warm' and lifetime.degradation is None
        assert client.generation == 2 and client.recovery.snapshot()['state'] == 'ready'
        # A recall that recovered within its deadline is a success to health, with no failure left behind.
        evidence = ROLE_HEALTH.evidence(ModelRole.RERANKING)
        assert evidence.success.provider == reranker.provider and evidence.failure_on(reranker.provider) is None
        # Named by the replacement worker session that served it.
        assert evidence.success.session == reranker.session.execution_identity and evidence.success.session[1] == 2
    finally:
        reranker.session.close()
        client.shutdown()


def test_a_recall_after_a_failed_recovery_retries_once_the_worker_wait_ends(reranker, monkeypatch, tmp_path):
    from functools import partial
    from multiprocessing import get_context

    from daecore.inference import profile as execution_profile
    from daecore.inference.profile import ModelRole
    from daecore.inference.sessions import model_worker as worker
    from tests._helpers.reranking import serving_reranker
    from tests.inference._worker_recovery_support import faulting_worker

    now = [1000.]
    context = get_context('spawn')
    counts, first_pid, starts = context.Array('i', [0, 0]), context.Value('i', 0), context.Value('i', 0)
    client = worker._WorkerClient(worker_main=partial(faulting_worker, first_pid=first_pid, counts=counts,
                                                     mode='fatal_twice', starts=starts), clock=lambda: now[0])
    monkeypatch.setattr(worker, '_GPU_WORKER', client)
    reranker.session = worker.WorkerSession(tmp_path / 'reranker.onnx', providers=[reranker._provider])
    lifetime = serving_reranker(monkeypatch, reranker)
    try:
        # The replacement worker fails too: this recall keeps fusion order.
        assert _recall_through(lifetime).code == 'gpu_context_failed'
        status = client.recovery.snapshot()
        assert (status['attempts'], status['failed_recoveries'], status['retry_after_seconds']) == (1, 1, 2.)
        # Within the worker's first wait, no rebuild is attempted.
        assert _recall_through(lifetime).code == 'gpu_context_failed'
        assert client.generation == 2 and client.recovery.snapshot()['attempts'] == 1
        # Health names the failing route until real inference there succeeds.
        from daecore.inference.role_health import ROLE_HEALTH

        assert ROLE_HEALTH.evidence(ModelRole.RERANKING).failure_on(reranker.provider).code == 'gpu_context_failed'
        now[0] += 2.
        # No role cooldown remains on top of the worker's own wait.
        assert _recall_through(lifetime) == [1., 2., 3., 4.]
        assert lifetime.status == 'warm' and client.generation == 3
        assert execution_profile.breaker_snapshot(ModelRole.RERANKING).state == 'closed'
        evidence = ROLE_HEALTH.evidence(ModelRole.RERANKING)
        assert evidence.success.provider == reranker.provider and evidence.failure_on(reranker.provider) is None
    finally:
        reranker.session.close()
        client.shutdown()


def test_frozen_reranking_never_reloads_a_failed_worker(reranker, monkeypatch, tmp_path):
    from functools import partial
    from multiprocessing import get_context

    from daecore import read_posture
    from daecore.inference.failures import AcceleratorError
    from daecore.inference.sessions import model_worker as worker
    from tests.inference._worker_recovery_support import faulting_worker

    context = get_context('spawn')
    counts, first_pid = context.Array('i', [0, 0]), context.Value('i', 0)
    client = worker._WorkerClient(worker_main=partial(faulting_worker, first_pid=first_pid, counts=counts, mode='fatal'))
    monkeypatch.setattr(worker, '_GPU_WORKER', client)
    reranker._provider = 'WebGpuExecutionProvider'
    reranker.session = worker.WorkerSession(tmp_path / 'reranker.onnx', providers=[reranker._provider])
    try:
        with read_posture.bind(object()), pytest.raises(AcceleratorError):
            list(reranker.rerank('query', ['1', '2', '3', '4']))
        assert counts[0] == 1
        assert not client.generation_is_live(1)
        assert list(reranker.rerank('query', ['1', '2', '3', '4'])) == [1., 2., 3., 4.]
        assert client.generation == 2 and counts[0] == 2
    finally:
        reranker.session.close()
        client.shutdown()


@pytest.mark.parametrize('pressure_returns', [False, True], ids=['proven', 'refused'])
def test_a_lowered_ceiling_trials_its_growth_in_a_later_call(reranker, monkeypatch, pressure_returns):
    from daecore.inference import batch_geometry

    monkeypatch.setattr(batch_geometry, 'REGROWTH_SUCCESSES', 1)
    monkeypatch.setattr(batch_geometry, 'REGROWTH_INTERVAL_SECONDS', 0.)

    def sizes():
        reranker.calls.clear()
        assert list(reranker.rerank('query', ['1'] * 8)) == [1.] * 8
        return [rows for rows, _width in reranker.calls]

    reranker.ceiling = 2
    assert sizes() == [4, 2, 2, 2, 2]
    assert list(reranker._geometry.snapshot()['ceiling_trials'].values()) == [2]
    reranker.ceiling = 2 if pressure_returns else 4
    if pressure_returns:
        assert sizes() == [4, 2, 2, 2, 2]
        assert reranker._geometry.snapshot()['ceiling_trials'] == {}
        reranker.ceiling = 4
        assert sizes() == [2, 2, 2, 2], 'a failed trial waits before the next'
    else:
        assert sizes() == [4, 4]
        assert reranker._geometry.snapshot()['ceiling_trials'] == {}, 'the grown size was proven'
