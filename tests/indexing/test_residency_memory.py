"""Build planning consumes the same measured or artifact-derived capacity owner."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from daecore.inference.hardware import CPU_PROVIDER, CUDA_PROVIDER, VULKAN_PROVIDER
from daecore.inference.model.registry import EMBED_MODEL_SPECS
from daecore.inference.residency import BuildClass, ResidencyMode, decide
from daecore.retrieval.build import residency as build_residency
from daecore.retrieval.build.residency import capture_build_memory
from tests._helpers.memory_capacity import capacity


@pytest.mark.parametrize('measured', [None, 1000])
def test_capture_uses_manifest_external_tensors_until_an_executor_reports(monkeypatch, measured):
    observed, estimates = [], []
    def observe(provider):
        observed.append(provider)
        return capacity(8 << 30, provider=provider, adapter='same-device')
    def estimate(provider, artifact, *, adapter, fallback):
        estimates.append((provider, artifact, adapter, fallback))
        return measured if measured is not None else fallback
    monkeypatch.setattr(build_residency, 'MEMORY_BUDGET', SimpleNamespace(observe=observe, estimate=estimate))
    monkeypatch.setattr('daecore.inference.providers.bulk_classifier_providers', lambda: [CUDA_PROVIDER])
    spec = next(iter(EMBED_MODEL_SPECS.values()))
    result = capture_build_memory(spec.model_id, embedder_providers=[CUDA_PROVIDER])
    assert observed == [CPU_PROVIDER, CUDA_PROVIDER]
    graph_bytes = sum(item.local_bytes for item in spec.artifacts if item.local_path in ('model.onnx', 'model.onnx.data'))
    assert result.device_embedder.resident == (graph_bytes if measured is None else 1000)
    assert result.host_embedder.resident == result.device_embedder.resident
    assert result.device_embedder.workspace == dict(spec.batch_geometry)[CUDA_PROVIDER].batch_bytes(1, spec.max_seq_len)
    assert all(adapter == 'same-device' for _provider, _artifact, adapter, _fallback in estimates)
    assert all(fallback > 0 for _provider, _artifact, _adapter, fallback in estimates)


def test_unconfirmed_classifier_adapter_cannot_prove_coresidency(monkeypatch):
    def observe(provider):
        return capacity(8 << 30, provider=provider, adapter=provider)
    monkeypatch.setattr(build_residency, 'MEMORY_BUDGET', SimpleNamespace(
        observe=observe, estimate=lambda *args, **kwargs: 1000))
    monkeypatch.setattr('daecore.inference.providers.bulk_classifier_providers', lambda: [VULKAN_PROVIDER])
    result = capture_build_memory(next(iter(EMBED_MODEL_SPECS)), embedder_providers=[CUDA_PROVIDER])
    assert not result.device.known and result.device.attribution == 'unconfirmed-build-adapter'
    decision = decide(BuildClass.FULL, result)
    assert decision.mode is ResidencyMode.SEQUENTIAL and decision.batch_cap == 1


def test_cpu_embedder_still_prices_an_accelerated_classifier(monkeypatch):
    observed = []
    def observe(provider):
        observed.append(provider)
        return capacity(8 << 30, provider=provider)
    monkeypatch.setattr(build_residency, 'MEMORY_BUDGET', SimpleNamespace(
        observe=observe, estimate=lambda *args, **kwargs: 1000))
    monkeypatch.setattr('daecore.inference.providers.bulk_classifier_providers', lambda: [CUDA_PROVIDER])
    result = capture_build_memory(next(iter(EMBED_MODEL_SPECS)), embedder_providers=[CPU_PROVIDER])
    assert observed == [CPU_PROVIDER, CUDA_PROVIDER]
    assert result.device_embedder.resident == 0 and result.device_classifier.resident == 1000
    assert result.embedder_target == 'cpu'
    short = replace(result, device=capacity(0))
    assert decide(BuildClass.FULL, short).mode is ResidencyMode.OFFLINE_REQUIRED
