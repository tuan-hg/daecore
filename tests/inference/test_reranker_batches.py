"""Resource planning must preserve the rerank window and its exact ordering."""
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from daecore.inference import lora_reranker as module
from daecore.inference.batch_geometry import RealizationGeometry, SessionGeometry
from daecore.inference.device_memory import DeviceMemory


@pytest.fixture
def reranker(monkeypatch):
    model = module.LoraOnnxReranker.__new__(module.LoraOnnxReranker)
    model.sequence_profile = None
    model.length_sort = True
    model.batch_size = 16
    model._batch_lock = threading.Lock()
    model._provider = 'CUDAExecutionProvider'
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

    model.session = SimpleNamespace(run=run)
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
