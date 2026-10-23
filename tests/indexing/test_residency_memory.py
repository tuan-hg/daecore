"""Build planning consumes the same measured or artifact-derived capacity owner."""
from types import SimpleNamespace

import pytest

from daecore.inference.hardware import CPU_PROVIDER, CUDA_PROVIDER
from daecore.inference.model.registry import EMBED_MODEL_SPECS
from daecore.retrieval.build import residency as build_residency
from daecore.retrieval.build.residency import capture_build_memory
from tests._helpers.memory_capacity import capacity


@pytest.mark.parametrize('measured', [None, 1000])
def test_capture_uses_manifest_external_tensors_until_an_executor_reports(monkeypatch, measured):
    def forbidden(*args, **kwargs):
        raise AssertionError("classifier provider resolved")
    monkeypatch.setattr("daecore.inference.providers.bulk_classifier_providers", forbidden)
    observed, estimates = [], []
    def observe(provider):
        observed.append(provider)
        return capacity(8 << 30, provider=provider, adapter='same-device')
    def estimate(provider, artifact, *, adapter, fallback):
        estimates.append((provider, artifact, adapter, fallback))
        return measured if measured is not None else fallback
    monkeypatch.setattr(build_residency, 'MEMORY_BUDGET', SimpleNamespace(observe=observe, estimate=estimate))
    spec = next(iter(EMBED_MODEL_SPECS.values()))
    result = capture_build_memory(spec.model_id, embedder_providers=[CUDA_PROVIDER])
    assert observed == [CPU_PROVIDER, CUDA_PROVIDER]
    graph_bytes = sum(item.local_bytes for item in spec.artifacts if item.local_path in ('model.onnx', 'model.onnx.data'))
    assert result.device_embedder.resident == (graph_bytes if measured is None else 1000)
    assert result.host_embedder.resident == result.device_embedder.resident
    assert result.device_embedder.workspace == dict(spec.batch_geometry)[CUDA_PROVIDER].batch_bytes(1, spec.max_seq_len)
    assert all(adapter == 'same-device' for _provider, _artifact, adapter, _fallback in estimates)
    assert all(fallback > 0 for _provider, _artifact, _adapter, fallback in estimates)


def test_cpu_build_prices_only_the_embedder(monkeypatch):
    observed = []
    def observe(provider):
        observed.append(provider)
        return capacity(8 << 30, provider=provider)
    monkeypatch.setattr(build_residency, 'MEMORY_BUDGET', SimpleNamespace(
        observe=observe, estimate=lambda *args, **kwargs: 1000))
    result = capture_build_memory(next(iter(EMBED_MODEL_SPECS)), embedder_providers=[CPU_PROVIDER])
    assert observed == [CPU_PROVIDER]
    assert result.device is None
    assert result.device_embedder.resident == 0
    assert result.host_embedder.resident == 1000
    assert result.embedder_target == 'cpu'
