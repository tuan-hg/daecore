"""Resource planning must preserve the rerank window and its exact ordering."""
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from daecore.inference.batch_geometry import RealizationGeometry, SessionGeometry
from daecore.inference.device_memory import DeviceMemory
from daecore.inference.roles import lora_reranker as module
from tests._helpers.rerank_staging import build_pair_tokenizer


@pytest.fixture
def reranker(monkeypatch):
    model = module.LoraOnnxReranker.__new__(module.LoraOnnxReranker)
    model.sequence_profile = None
    model.length_sort = True
    model.batch_size = 16
    model._batch_lock = threading.Lock()
    model._provider = 'CUDAExecutionProvider'
    model._budget_observed_at = float('-inf')
    model.input_names = {'input_ids', 'attention_mask'}
    model._pad_id, model._pad_type_id, model._pad_token = 0, 0, '[PAD]'
    model._geometry = SessionGeometry(RealizationGeometry(
        max_tokens=128, floor_rows=1, max_rows=4,
        session_bytes=1 << 20, bytes_per_row_token=1024, reference_ms_per_row=1,
    ), None)
    model.calls = []
    model.ceiling = 4
    model.used = 0
    model.fault_at = None
    model._geometry.session_started()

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

    model.session = SimpleNamespace(run=run, device_memory=lambda **_kw: module.device_memory(model._provider))
    monkeypatch.setattr(module, 'device_memory', lambda *_args: DeviceMemory(
        model._provider, 'fixture', 8 << 30, None, 7 << 30, model.used, ('fixture',),
    ))
    return model


def test_oom_replans_pending_pairs_and_preserves_shorter_shapes(reranker):
    reranker.ceiling = 2
    assert list(reranker.rerank('query', ['1', '2', '3', '4'])) == [1., 2., 3., 4.]
    assert reranker.calls == [(4, 4), (2, 4), (2, 2)]
    assert reranker._geometry.overflow_events == 1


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
        return DeviceMemory('WebGpuExecutionProvider', 'worker', 8 << 30, None,
                            7 << 30, 7 << 30 if len(probes) == 1 else 0, ('dxgi',))

    def parent_memory(*_args):
        pytest.fail('the parent process does not own Vulkan allocations')

    reranker.session.device_memory = worker_memory
    monkeypatch.setattr(module, 'device_memory', parent_memory)
    monkeypatch.setattr(module._time, 'monotonic', lambda: clock[0])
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
    memory = DeviceMemory('WebGpuExecutionProvider', 'worker', 8 << 30, None, 7 << 30, 0, ('dxgi',))
    probes, providers = [], []

    def worker_memory():
        probes.append('worker')
        return memory

    def session(_path, **kwargs):
        providers.append(kwargs['providers'])
        return SimpleNamespace(get_inputs=lambda: [], device_memory=worker_memory)

    monkeypatch.setattr(module, 'create_resident_session', session)
    monkeypatch.setattr(module, 'device_memory', lambda *_args: pytest.fail('Vulkan memory belongs to its worker'))
    model = module.LoraOnnxReranker(
        tmp_path, providers=['CPUExecutionProvider', 'WebGpuExecutionProvider'],
        required_provider='WebGpuExecutionProvider', include_cpu_control_provider=True,
        geometry=RealizationGeometry(max_tokens=512, floor_rows=1, max_rows=8,
                                     session_bytes=64 << 20, bytes_per_row_token=1024, reference_ms_per_row=1),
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
        return DeviceMemory('WebGpuExecutionProvider', 'worker', 8 << 30, None, 7 << 30, 0, ('dxgi',))

    def fail(_names, _feeds):
        if fault != 'allocation':
            raise AcceleratorWorkerCrashed(exit_code=99, operation='run_session')
        raise RuntimeError('VULKAN E_OUTOFMEMORY')

    def replacement(_path, **kwargs):
        created.append(kwargs)
        return SimpleNamespace(run=fail if fault == 'repeated-crash' else run, device_memory=memory,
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
        assert reranker.calls == ([(4, 4)] if fault == 'crash' else [(2, 4), (2, 2)])
    assert len(created) == len(closed) == 1
    assert created[0]['retry_on_crash'] is False
