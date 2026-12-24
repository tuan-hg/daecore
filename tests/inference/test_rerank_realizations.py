"""Provider selection shares artifacts while preserving each execution identity."""
from __future__ import annotations

import dataclasses
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.inference.hardware import (
    ONNX_RUNTIME_BASE_REQUIREMENT,
    ONNX_RUNTIME_VERSION,
    WEBGPU_RUNTIME_REQUIREMENT,
)
from daecore.inference.model.assets import ArtifactFile
from daecore.inference.roles import lora_reranker as reranker
from daecore.inference.sequence_budget import tokenizer_identity_fingerprints
from tests._helpers.rerank_staging import build_pair_tokenizer
from tests._helpers.simulated_host import simulate_host


@pytest.fixture
def shared_bundle(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("DAECORE_MODELS_HOME", raising=False)
    monkeypatch.delenv("DAECORE_MODELS_READ_ONLY", raising=False)
    primary = next(iter(reranker.RERANK_BUNDLE_SPECS.values()))
    cuda = primary.realizations[0]
    vulkan = dataclasses.replace(
        cuda, onnx_file="model.vulkan.onnx", precision="fp32",
        required_provider="WebGpuExecutionProvider",
        runtime_requirement=ONNX_RUNTIME_BASE_REQUIREMENT,
        plugin_requirement=WEBGPU_RUNTIME_REQUIREMENT,
        geometry=dataclasses.replace(cuda.geometry, max_rows=8),
    )
    tokenizer = build_pair_tokenizer(tmp_path / "tokenizer.json")
    content_sha, template_sha = tokenizer_identity_fingerprints(tokenizer)
    files = {
        "model.onnx": b"cuda graph", "model.vulkan.onnx": b"vulkan graph",
        "model.onnx.data": b"one shared weight file", "tokenizer.json": tokenizer.read_bytes(),
    }
    spec = dataclasses.replace(
        primary, revision="f" * 40, realizations=(cuda, vulkan),
        artifacts=tuple(ArtifactFile(name, name, hashlib.sha256(data).hexdigest(), len(data))
                        for name, data in files.items()),
        content_tokenizer_sha256=content_sha, pair_template_sha256=template_sha,
    )
    monkeypatch.setitem(reranker.RERANK_BUNDLE_SPECS, primary.bundle_id, spec)
    return spec, files


def test_provider_change_reuses_one_download_and_ownership_bundle(shared_bundle, monkeypatch):
    simulate_host(monkeypatch, 'linux')
    import threading

    from daecore.inference.model import staging
    from daecore.inference.model_preparation import RolePrepareOutcome
    from daecore.inference.model_progress import model_preparation_observer
    from daecore.inference.model_status import reranker_status

    spec, files = shared_bundle
    downloads, sessions, owned = [], [], []

    def download(_repo, filename, *, local_dir, **_kwargs):
        path = Path(local_dir) / filename
        path.write_bytes(files[filename])
        downloads.append(filename)
        return str(path)

    def construct(**kwargs):
        sessions.append(kwargs)
        return SimpleNamespace(session=SimpleNamespace(get_providers=lambda: kwargs["providers"]))

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    monkeypatch.setattr(reranker, "LoraOnnxReranker", construct)
    monkeypatch.setattr("daecore.inference.model.cache.record_runtime_bundle", lambda bundle, **_kw: owned.append(bundle))
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(__version__=ONNX_RUNTIME_VERSION))
    results = [reranker.make_reranker(providers=[item.required_provider, "CPUExecutionProvider"])
               for item in spec.realizations]

    assert sorted(downloads) == sorted(files)
    assert owned == [spec.managed_bundle(), spec.managed_bundle()]
    assert sessions[0]["onnx_dir"] == sessions[1]["onnx_dir"] == spec.managed_bundle().dir()
    assert [session["weights_name"] for session in sessions] == ["model.onnx", "model.vulkan.onnx"]
    assert [session["geometry"].max_rows for session in sessions] == [16, 8]
    assert results[0].model_manifest_sha256 == results[1].model_manifest_sha256
    assert results[0].ranking_contract_sha256 == results[1].ranking_contract_sha256
    assert results[0].serving_realization_sha256 != results[1].serving_realization_sha256
    for result, realization in zip(results, spec.realizations, strict=True):
        assert result.serving_realization_sha256 == spec.serving_identity(realization)["sha256"]
        assert result.realization == realization.realization

    monkeypatch.setattr("daecore.inference.providers.rerank_providers", lambda: ["WebGpuExecutionProvider", "CPUExecutionProvider"])
    config = SimpleNamespace(reranker_model=spec.bundle_id)
    status = reranker_status(config)
    assert status.ready and status.realization == "vulkan-fp32"
    progress_paths = []
    progress_seen = threading.Event()

    def progress(path):
        progress_paths.append(path)
        progress_seen.set()
        return 0

    monkeypatch.setattr(staging, 'bundle_staging_bytes', progress)
    with model_preparation_observer(config, rerun='daecore update')('reranker', 'ready') as report:
        assert progress_seen.wait(3), 'reranker staging progress did not run'
        report(RolePrepareOutcome('reranker', 'ready', 'ready'))
    assert progress_paths and set(progress_paths) == {spec.managed_bundle().dir()}


def test_selection_follows_provider_order_and_refuses_cpu(shared_bundle, monkeypatch):
    simulate_host(monkeypatch, 'linux')
    spec, _ = shared_bundle
    for ordered in (spec.realizations, tuple(reversed(spec.realizations))):
        providers = [item.required_provider for item in ordered]
        assert reranker.select_serving_realization(spec, providers) is ordered[0]
    with pytest.raises(reranker.RerankerProviderUnavailable):
        reranker.select_serving_realization(spec, ["CPUExecutionProvider"])


def test_ambiguous_or_unbound_realizations_are_refused_before_staging(shared_bundle, monkeypatch):
    simulate_host(monkeypatch, 'linux')
    spec, _ = shared_bundle
    with pytest.raises(ValueError, match="one realization per supported provider"):
        dataclasses.replace(spec, realizations=(spec.realizations[0], spec.realizations[0]))
    with pytest.raises(ValueError, match="one realization per supported provider"):
        dataclasses.replace(spec, realizations=())
    with pytest.raises(ValueError, match="does not belong"):
        spec.serving_identity(dataclasses.replace(spec.realizations[0], onnx_file="other.onnx"))

    broken = dataclasses.replace(spec, artifacts=tuple(a for a in spec.artifacts if a.local_path != "model.vulkan.onnx"))
    monkeypatch.setattr(reranker, "_stage_rerank_bundle", lambda *_a, **_kw: pytest.fail("must not stage an unbound graph"))
    monkeypatch.setitem(reranker.RERANK_BUNDLE_SPECS, broken.bundle_id, broken)
    with pytest.raises(ValueError, match="absent from the registered manifest"):
        reranker.make_reranker(model_id=broken.bundle_id, providers=["WebGpuExecutionProvider", "CPUExecutionProvider"])
