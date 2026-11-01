"""Resource planning must preserve the rerank window and its exact ordering."""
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
    model._budget_observed_at = float('-inf')
    model.input_names = {'input_ids', 'attention_mask'}
    model._pad_id, model._pad_type_id, model._pad_token = 0, 0, '[PAD]'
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

        def pad(self, length, **_kwargs):
            self.ids.extend([0] * (length - len(self.ids)))
            self.attention_mask.extend([0] * (length - len(self.attention_mask)))

    model.tokenizer = SimpleNamespace(encode_batch=lambda pairs: [Encoding(int(text)) for _, text in pairs])

    def run(_names, feeds):
        model.calls.append(feeds['input_ids'].shape)
        if model.fault_at == len(model.calls):
            raise ValueError('bad model output')
        if len(feeds['input_ids']) > model.ceiling:
            raise RuntimeError('CUDA out of memory')
        return [np.asarray(feeds['input_ids'][:, 0], dtype=np.float32)]

    model.session = SimpleNamespace(run=run, device_memory=lambda **_kw: capacity(
        (7 << 30) - model.used, provider=model._provider))
    return model


def test_oom_replans_pending_pairs_and_preserves_shorter_shapes(reranker):
    reranker.ceiling = 2
    assert list(reranker.rerank('query', ['1', '2', '3', '4'])) == [1., 2., 3., 4.]
    assert reranker.calls == [(4, 4), (2, 4), (2, 2)]
    assert reranker._geometry.overflow_events == 1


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


@pytest.mark.parametrize('code,expected', [('gpu_capacity_unknown', [4, 1, 1, 1, 1]),
                                         ('gpu_memory_insufficient', [4, 2, 2])])
def test_admission_pressure_limits_only_this_request(reranker, monkeypatch, code, expected):
    from daecore.inference.execution import AcceleratorError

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
        return SimpleNamespace(get_inputs=lambda: [], device_memory=worker_memory, isolated_accelerator=True)

    monkeypatch.setattr(module, 'create_resident_session', session)
    model = module.LoraOnnxReranker(
        tmp_path, providers=['CPUExecutionProvider', 'WebGpuExecutionProvider'],
        required_provider='WebGpuExecutionProvider', include_cpu_control_provider=True,
        geometry=RealizationGeometry(max_tokens=512, floor_rows=1, max_rows=8, bytes_per_row_token=1024, reference_ms_per_row=1),
    )
    model._observe_budget()
    assert probes == ['worker']
    assert providers == [['WebGpuExecutionProvider', 'CPUExecutionProvider']]


@pytest.mark.parametrize('fault', ['crash', 'allocation', 'repeated-crash'])
def test_vulkan_rebuilds_once_before_retrying_unpublished_pairs(reranker, monkeypatch, fault):
    from daecore.inference.sessions.accelerator_worker import AcceleratorWorkerCrashed

    reranker._provider = 'WebGpuExecutionProvider'
    reranker._providers = ['WebGpuExecutionProvider', 'CPUExecutionProvider']
    reranker.weights_path = 'qualified.onnx'
    reranker.required_provider = 'WebGpuExecutionProvider'
    reranker.include_cpu_control_provider = True
    closed = []
    created = []
    run = reranker.session.run
    def memory(**_kwargs):
        return capacity(provider='WebGpuExecutionProvider', sources=('dxgi',))

    def fail(_names, _feeds):
        if fault != 'allocation':
            raise AcceleratorWorkerCrashed(exit_code=99, operation='run_session')
        raise RuntimeError('VULKAN E_OUTOFMEMORY')

    def replacement(_path, **kwargs):
        created.append(kwargs)
        # A rebuilt worker session reports its own device memory, never the local GPU probe.
        return SimpleNamespace(run=fail if fault == 'repeated-crash' else run, device_memory=memory,
                               isolated_accelerator=True,
                               get_providers=lambda: reranker._providers,
                               get_inputs=lambda: [SimpleNamespace(name=n) for n in reranker.input_names])

    reranker.session = SimpleNamespace(run=fail, device_memory=memory,
                                      close=lambda: closed.append(True))
    monkeypatch.setattr(module, 'create_resident_session', replacement)
    values = reranker.rerank('query', ['1', '2', '3', '4'])
    if fault == 'repeated-crash':
        with pytest.raises(AcceleratorWorkerCrashed):
            next(values)
        assert reranker.calls == []
    else:
        assert list(values) == [1., 2., 3., 4.]
        # A replacement has no completed hold measurements yet, so each pair is a batch.
        assert reranker.calls == [(1, 4), (1, 3), (1, 2), (1, 1)]
        assert reranker._geometry.rows_for(32) == (4 if fault == 'crash' else 2)
    assert len(created) == len(closed) == 1
    assert created[0]['retry_on_crash'] is False


def test_frozen_reranking_never_reloads_a_crashed_worker(reranker, monkeypatch):
    from daecore import read_posture
    from daecore.inference.sessions.accelerator_worker import AcceleratorWorkerCrashed

    reranker._provider = 'WebGpuExecutionProvider'
    reranker._providers = ['WebGpuExecutionProvider', 'CPUExecutionProvider']
    reranker.weights_path = 'qualified.onnx'
    reranker.required_provider = 'WebGpuExecutionProvider'
    reranker.include_cpu_control_provider = True
    reloads = []

    def fail(_names, _feeds):
        raise AcceleratorWorkerCrashed(exit_code=99, operation='run_session')

    def reload(*_args, **_kwargs):
        reloads.append(True)
        return SimpleNamespace(run=lambda *_a: [[1., 2., 3., 4.]],
                               device_memory=lambda: capacity(provider='WebGpuExecutionProvider'),
                               get_providers=lambda: reranker._providers,
                               get_inputs=lambda: [SimpleNamespace(name=n) for n in reranker.input_names])

    monkeypatch.setattr(module, 'create_resident_session', reload)
    reranker.session = SimpleNamespace(run=fail, close=lambda: None,
                                      device_memory=lambda: capacity(provider='WebGpuExecutionProvider'))
    with read_posture.bind(object()), pytest.raises(AcceleratorWorkerCrashed):
        list(reranker.rerank('query', ['1', '2', '3', '4']))
    assert reloads == []
