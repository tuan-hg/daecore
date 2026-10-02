"""Resumable-transfer preservation across partial reranker stages."""
from __future__ import annotations

import hashlib

import pytest

from daecore.inference.model import assets as ma
from daecore.inference.roles import lora_reranker as reranker
from daecore.inference.sequence_budget import tokenizer_identity_fingerprints
from tests._helpers.rerank_staging import _fixture_realization, build_pair_tokenizer, copy_download


@pytest.fixture
def model_home(monkeypatch, tmp_path):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("DAECORE_MODELS_HOME", raising=False)
    monkeypatch.delenv("DAECORE_MODELS_READ_ONLY", raising=False)
    return tmp_path / "home"


@pytest.mark.parametrize('transfer_name', ['model.onnx.incomplete', 'model.onnx'])
def test_tokenizer_only_stage_preserves_graph_transfer_state(
    model_home, monkeypatch, tmp_path, transfer_name,
) -> None:
    # An interrupted full stage may leave a partial or complete graph before
    # publication. The tokenizer-only stage owns neither and preserves both.
    source = build_pair_tokenizer(tmp_path / "source-tokenizer.json")
    content_sha256, template_sha256 = tokenizer_identity_fingerprints(source)
    tokenizer_bytes = source.read_bytes()
    model_id = "daecore/resume-preserve-test"
    spec = reranker.RerankBundleSpec(
        bundle_id=model_id,
        hf_repo="example/resume-preserve-test",
        realizations=(_fixture_realization("onnx/model.onnx"),),
        revision="2" * 40,
        artifacts=(
            ma.ArtifactFile("onnx/model.onnx", "model.onnx", "a" * 64, 100),
            ma.ArtifactFile(
                "tokenizer.json", "tokenizer.json",
                hashlib.sha256(tokenizer_bytes).hexdigest(), len(tokenizer_bytes),
            ),
        ),
        content_tokenizer_sha256=content_sha256,
        pair_template_sha256=template_sha256,
    )
    monkeypatch.setitem(reranker.RERANK_BUNDLE_SPECS, model_id, spec)
    staging = ma.bundle_staging_dir(spec.managed_bundle().dir())
    partial = staging / ".cache" / "huggingface" / "download" / transfer_name
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"x" * 200)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", copy_download(source))
    staged = reranker.stage_reranker_tokenizer(model_id)

    assert staged.read_bytes() == tokenizer_bytes
    assert partial.exists(), "the resumable partial must survive a tokenizer stage"
