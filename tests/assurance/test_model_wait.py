"""Doctor's model test is repeated only while it is refused for now, and never longer than the model step waits."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore.assurance_runtime.model_wait import wait_until_models_run
from daecore.inference.model_preparation import MemoryWait
from tests.inference.test_model_prepare import _Clock, _memory_refusal


@pytest.mark.parametrize('ends, waited', [
    pytest.param([None], 5.0, id='the-models-run'),
    pytest.param([_memory_refusal(), _memory_refusal(), None], 15.0, id='they-run-later'),
    pytest.param([TimeoutError('model probe exceeded its execution deadline')], 5.0, id='another-fault'),
    pytest.param([_memory_refusal()] * 100, MemoryWait().seconds, id='refused-to-the-end'),
])
def test_waiting_for_the_models_to_run_ends_with_the_refusals_or_with_the_wait(
    tmp_path, monkeypatch, ends, waited,
):
    from daecore.inference import placement

    config = SimpleNamespace(embedder_model='daecore/embeddinggemma-300m-memory-ft-v2',
                             reranker_model='daecore/ettin-150m-memory-reranker-ft-v1')
    graph, clock, ends = tmp_path / 'model.onnx', _Clock(), list(ends)
    graph.touch()

    def probe(path, _providers):
        assert path == graph
        if (end := ends.pop(0)) is not None:
            raise end

    monkeypatch.setattr(placement, 'placement_failure', probe)
    monkeypatch.setattr('daecore.inference.model.registry.staged_embed_onnx_path', lambda _model: graph)
    monkeypatch.setattr('daecore.inference.model_status.reranker_status', lambda _config: SimpleNamespace(location=None))
    for route in ('embedder_providers', 'query_path_providers', 'rerank_providers'):
        monkeypatch.setattr(f'daecore.inference.providers.{route}', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr('daecore.inference.model_preparation.MemoryWait', lambda: clock.wait(MemoryWait().seconds))

    wait_until_models_run(config)
    assert clock.now == waited
