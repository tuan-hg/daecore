"""Memory-planned embedding preserves input order and bounded work."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from daecore.inference.model.registry import EMBED_MODEL_SPECS, RealizationGeometry
from daecore.inference.roles import embedding
from daecore.inference.sequence_budget import QueryWindowExceeded
from daecore.inference.sessions.model_worker import ModelWorkerCrashed
from tests._helpers.memory_capacity import capacity
from tests.inference._batch_support import warm_background_holds


@pytest.fixture(params=['WebGpuExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider'])
def planned(monkeypatch, request):
    class Encoder:
        calls = []
        reads = 0
        rebuilds = 0
        closed = 0
        fail_over = None
        crashes = 0
        fault = None
        memory_used = 0

        def __init__(self, *_args, **_kwargs):
            self.model = self

        def get_providers(self):
            return [request.param]

        def device_memory(self, **_kwargs):
            self.reads += 1
            return capacity((7 << 30) - self.memory_used, provider=request.param)

        def tokenize(self, texts, **_kwargs):
            return [SimpleNamespace(attention_mask=[1] * (int(text) % 100 + 1)) for text in texts]

        def embed(self, texts, *, batch_size, **_kwargs):
            self.calls.append(tuple(texts))
            if self.fault is not None:
                raise self.fault
            if self.crashes:
                self.crashes -= 1
                raise ModelWorkerCrashed(exit_code=97, operation='run_session')
            if self.fail_over is not None and len(texts) > self.fail_over:
                raise RuntimeError('out of memory')
            return iter(int(text) for text in texts)

        def close(self):
            self.closed += 1

        def load_onnx_model(self):
            self.rebuilds += 1

    monkeypatch.setattr(embedding, '_RoleEncoder', Encoder)
    spec = replace(next(iter(EMBED_MODEL_SPECS.values())), batch_geometry=((request.param, RealizationGeometry(
        max_tokens=1024, floor_rows=1, max_rows=4,
        bytes_per_row_token=160 << 10, reference_ms_per_row=80,
    )),))
    result = embedding.ManagedTextEmbedding(spec, providers=[request.param], threads=1, specific_model_path='fixture')
    warm_background_holds(result._geometry)
    return result


def test_background_embedding_learns_completed_holds_and_restores_all_outputs(planned, monkeypatch):
    from daecore.inference.execution import current_batch_hold, record_background_hold

    planned._geometry.session_started()
    embed = planned.model.embed

    def measured(*args, **kwargs):
        values = list(embed(*args, **kwargs))
        record_background_hold(planned._provider, 'inference', .01, outcome='completed',
                               batch=current_batch_hold())
        return iter(values)

    monkeypatch.setattr(planned.model, 'embed', measured)
    assert list(planned.embed([str(i) for i in range(8)])) == list(range(8))
    assert [len(call) for call in planned.model.calls] == [1, 2, 1, 4]
    assert planned._geometry.snapshot()['background_hold_samples'] == 4


@pytest.mark.parametrize('planned', ['CPUExecutionProvider'], indirect=True)
def test_the_release_model_never_pads_a_passage_on_the_cpu(planned):
    released = embedding.ManagedTextEmbedding(next(iter(EMBED_MODEL_SPECS.values())), threads=1,
                                              providers=['CPUExecutionProvider'], specific_model_path='fixture')
    assert list(released.embed(['1', '90', '2'])) == [1, 90, 2]
    assert released.model.calls == [('1',), ('90',), ('2',)]


def test_planned_embedding_is_bounded_and_restores_input_order(planned):
    consumed = []

    def texts():
        for value in range(25):
            consumed.append(value)
            yield str(value)

    result = planned.embed(texts(), batch_size=64)
    assert next(result) == 0
    assert len(consumed) == 4
    assert list(result) == list(range(1, 25))
    assert planned.model.calls[0] == ('3', '2', '1', '0')
    assert max(map(len, planned.model.calls)) == 4
    assert planned.model.reads == 1


def test_each_bounded_window_releases_only_on_its_last_successful_batch(planned, monkeypatch):
    from daecore.inference.execution import final_inference_batch

    observed = []
    embed = planned.model.embed

    def capture(*args, **kwargs):
        observed.append(final_inference_batch())
        yield from embed(*args, **kwargs)

    monkeypatch.setattr(planned.model, 'embed', capture)
    planned.model.fail_over = 2
    values = planned.embed((str(i) for i in range(6)), batch_size=4)
    assert next(values) == 0
    # This planner receives a refused batch from the native owner. Session
    # replacement is covered at the process boundary; it adds no role retry.
    assert observed == [True, False, True]
    assert final_inference_batch() is True
    assert list(values) == [1, 2, 3, 4, 5]
    assert observed[-1] is True


def test_oom_replans_smaller_batches_without_duplicate_rows_or_role_rebuilds(planned):
    planned.model.fail_over = 2
    assert list(planned.embed(['1', '2', '3', '4', '5', '6'])) == [1, 2, 3, 4, 5, 6]
    assert planned.model.rebuilds == planned.model.closed == 0
    assert len(planned.model.calls[0]) == 4
    assert all(len(call) <= 2 for call in planned.model.calls[1:])


def test_single_row_failure_propagates_and_never_emits_partial_window(planned):
    planned.model.fail_over = 0
    values = planned.embed(['1', '2'], batch_size=2)
    # The cause, then what to do: GPU and CPU word their retry differently.
    with pytest.raises(embedding.AcceleratorError, match='(?i)out of memory.*retry') as caught:
        next(values)
    assert (caught.value.code, caught.value.provider) == ('gpu_allocation_failed', planned._provider)
    assert planned.model.rebuilds == 0


def test_provider_requires_measured_batch_geometry():
    spec = replace(next(iter(EMBED_MODEL_SPECS.values())), batch_geometry=())
    with pytest.raises(ValueError, match='qualified batch geometry'):
        embedding.ManagedTextEmbedding(spec, providers=['WebGpuExecutionProvider'], threads=1, specific_model_path='absent')


@pytest.mark.parametrize('planned', ['WebGpuExecutionProvider'], indirect=True)
def test_unresolved_worker_fault_does_not_start_a_second_role_recovery(planned):
    planned.model.crashes = 1
    with pytest.raises(ModelWorkerCrashed):
        list(planned.embed(['1', '2', '3']))
    assert planned.model.rebuilds == 0
    assert len(planned.model.calls) == 1


def test_foreign_error_is_not_retried(planned):
    planned.model.fault = ValueError('tokenizer failed')
    with pytest.raises(ValueError, match='tokenizer failed'):
        list(planned.embed(['1', '2']))
    assert planned.model.rebuilds == 0
    assert len(planned.model.calls) == 1


def test_queue_fault_does_not_retry_when_another_call_changed_the_generation(planned, monkeypatch):
    from daecore._exclusive_lock import ExecutionQueueLockError

    attempts = []
    fault = ExecutionQueueLockError('control', 13, 5)

    def fail(*_args, **_kwargs):
        attempts.append(True)
        planned.model.execution_identity = object()
        raise fault

    monkeypatch.setattr(planned.model, 'embed', fail)
    with pytest.raises(ExecutionQueueLockError) as caught:
        list(planned.embed(['1', '2']))
    assert caught.value is fault
    assert attempts == [True]
    assert planned.model.rebuilds == 0


@pytest.mark.parametrize('planned', ['WebGpuExecutionProvider', 'CUDAExecutionProvider'], indirect=True)
@pytest.mark.parametrize('code,expected', [('gpu_capacity_unknown', [4, 1, 1, 1, 1]),
                                         ('gpu_memory_insufficient', [4, 2, 2])])
def test_admission_pressure_limits_the_request_without_retraining_shared_geometry(planned, monkeypatch, code, expected):
    execute = planned.model.embed
    attempts = []

    def admit(texts, **kwargs):
        attempts.append(len(texts))
        if len(attempts) == 1:
            raise embedding.AcceleratorError(code)
        return execute(texts, **kwargs)

    monkeypatch.setattr(planned.model, 'embed', admit)
    assert list(planned.embed(['1', '2', '3', '4'])) == [1, 2, 3, 4]
    assert attempts == expected
    assert planned._geometry.overflow_events == 0
    assert planned._geometry.rows_for(32) == 4
    assert planned.model.rebuilds == 0
    attempts.clear()
    monkeypatch.setattr(planned.model, 'embed', execute)
    assert list(planned.embed(['1', '2', '3', '4'])) == [1, 2, 3, 4]
    assert len(planned.model.calls[-1]) == 4


def test_real_allocation_failure_learns_only_the_affected_length_bucket(planned, monkeypatch):
    execute = planned.model.embed
    attempts = []

    def admit(texts, **kwargs):
        attempts.append(list(texts))
        if texts[0] == '99' and len(texts) > 2:
            raise RuntimeError('out of memory')
        return execute(texts, **kwargs)

    monkeypatch.setattr(planned.model, 'embed', admit)
    assert list(planned.embed(['99'] * 4 + ['1', '2', '3', '4'])) == [99] * 4 + [1, 2, 3, 4]
    assert [len(batch) for batch in attempts] == [4, 2, 2, 4]
    assert planned._geometry.snapshot()['learned_ceilings'] == {128: 2}


def test_live_pressure_reduces_the_next_window_before_allocating(planned):
    assert list(planned.embed(['1', '2', '3', '4'])) == [1, 2, 3, 4]
    planned.model.memory_used = 7 << 30
    planned._budget_observed_at = 0
    assert list(planned.embed(['5', '6', '7', '8'])) == [5, 6, 7, 8]
    assert [len(batch) for batch in planned.model.calls] == [4, 1, 1, 1, 1]


def test_rebuild_publishes_only_fully_configured_tokenizers(monkeypatch, tmp_path):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from tokenizers import Tokenizer, models, pre_tokenizers

    def tokenizer():
        result = Tokenizer(models.WordLevel({'[UNK]': 0, 'word': 1}, unk_token='[UNK]'))
        result.pre_tokenizer = pre_tokenizers.Whitespace()
        return result

    ready, finish = threading.Event(), threading.Event()
    replacement = tokenizer()
    replacement.save(str(tmp_path / 'tokenizer.json'))

    class PublishingTokenizer:
        def enable_truncation(self, **kwargs):
            ready.set()
            assert finish.wait(2)
            replacement.enable_truncation(**kwargs)

        def __getattr__(self, name):
            return getattr(replacement, name)

    encoder = object.__new__(embedding._RoleEncoder)
    encoder.input_spec = SimpleNamespace(max_seq_len=8, query_max_seq_len=4, document_prefix='', query_prefix='')
    encoder._geometry = None
    encoder.tokenizer = tokenizer()
    encoder.tokenizer.enable_truncation(max_length=8)
    monkeypatch.setattr(embedding, 'load_tokenizer', lambda **kw: (PublishingTokenizer(), {}))
    monkeypatch.setattr(embedding, 'LockedSession', lambda session: session)
    monkeypatch.setattr('daecore.inference.sessions.model_worker.create_resident_session', lambda *a, **kw: object())
    with ThreadPoolExecutor(max_workers=1) as pool:
        rebuilt = pool.submit(encoder._load_onnx_model, tmp_path, 'model.onnx', 1, ['CUDAExecutionProvider'])
        try:
            assert ready.wait(1)
            assert len(encoder.tokenize(['word ' * 100])[0].ids) == 8
        finally:
            finish.set()
        rebuilt.result(timeout=2)
    assert len(encoder.tokenize(['word word'], input_role='query')[0].ids) == 2
    with pytest.raises(QueryWindowExceeded):
        encoder.tokenize(['word ' * 100], input_role='query')


@pytest.mark.parametrize('planned', ['CPUExecutionProvider'], indirect=True)
def test_a_view_credits_its_work_to_the_role_it_serves(planned):
    """The duplicate check embeds a saved passage on the query view; that proves
    the query route, never the corpus route. A view serving no placement role,
    such as admission, proves nothing."""
    from daecore.inference.profile import ModelRole
    from daecore.inference.role_health import ROLE_HEALTH

    def view(role):
        return embedding.ManagedTextEmbedding(planned.input_spec, providers=['CPUExecutionProvider'], threads=1,
                                              specific_model_path='fixture', share_with=planned, role=role)

    assert list(view(None).embed(['1'], input_role='passage')) == [1]
    assert ROLE_HEALTH.evidence(ModelRole.CORPUS_EMBEDDING).success is None
    assert list(view(ModelRole.QUERY_EMBEDDING).embed(['2'], input_role='passage')) == [2]
    success = ROLE_HEALTH.evidence(ModelRole.QUERY_EMBEDDING).success
    assert success.provider == 'CPUExecutionProvider'
    assert success.realization == 'fp32-cpu'
    assert ROLE_HEALTH.evidence(ModelRole.CORPUS_EMBEDDING).success is None


@pytest.mark.parametrize('planned', ['CUDAExecutionProvider'], indirect=True)
def test_a_session_running_off_its_requested_lead_names_no_realization(planned, monkeypatch):
    """A CUDA view whose session reports another lead ran no build registered
    under the CUDA name, so health names none rather than the one it asked for."""
    from daecore.inference.profile import ModelRole
    from daecore.inference.role_health import ROLE_HEALTH

    view = embedding.ManagedTextEmbedding(planned.input_spec, providers=['CUDAExecutionProvider'], threads=1,
                                          specific_model_path='fixture', share_with=planned,
                                          role=ModelRole.QUERY_EMBEDDING)
    assert list(view.embed(['2'], input_role='passage')) == [2]
    assert ROLE_HEALTH.evidence(ModelRole.QUERY_EMBEDDING).success.realization == 'fp32-cuda'
    monkeypatch.setattr(planned.model, 'get_providers', lambda: ['CPUExecutionProvider'])
    assert list(view.embed(['3'], input_role='passage')) == [3]
    success = ROLE_HEALTH.evidence(ModelRole.QUERY_EMBEDDING).success
    assert (success.provider, success.realization) == ('CUDAExecutionProvider', None)


@pytest.mark.parametrize('pressure_returns', [False, True], ids=['proven', 'refused'])
def test_a_lowered_ceiling_trials_its_growth_in_a_later_call(planned, monkeypatch, pressure_returns):
    from daecore.inference import batch_geometry

    monkeypatch.setattr(batch_geometry, 'REGROWTH_SUCCESSES', 1)
    monkeypatch.setattr(batch_geometry, 'REGROWTH_INTERVAL_SECONDS', 0.)
    texts = [str(number) for number in range(1, 9)]

    def sizes():
        planned.model.calls.clear()
        assert list(planned.embed(texts)) == list(range(1, 9))
        return [len(call) for call in planned.model.calls]

    planned.model.fail_over = 2
    assert sizes() == [4, 2, 2, 2, 2]
    # Judged completions opened a trial, but not within the call that lowered the bucket.
    assert list(planned._geometry.snapshot()['ceiling_trials'].values()) == [2]
    planned.model.fail_over = 2 if pressure_returns else None
    if pressure_returns:
        assert sizes() == [4, 2, 2, 2, 2]
        assert planned._geometry.snapshot()['ceiling_trials'] == {}
        planned.model.fail_over = None
        assert sizes() == [2, 2, 2, 2], 'a failed trial waits before the next'
    else:
        assert sizes() == [4, 4]
        assert planned._geometry.snapshot()['ceiling_trials'] == {}, 'the grown size was proven'
