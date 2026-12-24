from __future__ import annotations

import hashlib
import os
from pathlib import Path
from unittest import mock

import pytest

from daecore.inference.model import assets, stage_lock
from daecore.inference.roles import lora_reranker as reranker
from daecore.inference.roles import reranker_files
from daecore.inference.sequence_budget import (
    RerankSequenceProfile,
    tokenizer_identity_fingerprints,
)
from tests._helpers.rerank_staging import _fixture_realization, build_pair_tokenizer, copy_download


@pytest.mark.parametrize('long_temporary_name', [
    False,
    pytest.param(True, marks=pytest.mark.skipif(os.name != 'nt', reason='Windows download path boundary')),
])
def test_registered_reranker_can_stage_only_its_tokenizer(tmp_path, monkeypatch, long_temporary_name) -> None:
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("DAECORE_MODELS_HOME", raising=False)
    monkeypatch.delenv("DAECORE_MODELS_READ_ONLY", raising=False)
    source = build_pair_tokenizer(tmp_path / "source-tokenizer.json")
    content_sha256, template_sha256 = tokenizer_identity_fingerprints(source)
    tokenizer_bytes = source.read_bytes()
    model_id = "daecore/tokenizer-only-test"
    spec = reranker.RerankBundleSpec(
        bundle_id=model_id,
        hf_repo="example/tokenizer-only-test",
        realizations=(_fixture_realization("onnx/model.onnx"),),
        revision="1" * 40,
        artifacts=(
            assets.ArtifactFile("onnx/model.onnx", "model.onnx", "a" * 64, 100),
            assets.ArtifactFile(
                "tokenizer.json", "tokenizer.json",
                hashlib.sha256(tokenizer_bytes).hexdigest(), len(tokenizer_bytes),
            ),
        ),
        sequence_profile=RerankSequenceProfile(
            passage_total_tokens=512,
            query_content_tokens=64,
            single_template_tokens=2,
            pair_template_tokens=3,
            query_overflow_action="bypass",
        ),
        content_tokenizer_sha256=content_sha256,
        pair_template_sha256=template_sha256,
    )
    monkeypatch.setitem(reranker.RERANK_BUNDLE_SPECS, model_id, spec)
    destination = spec.managed_bundle().dir()

    def download(repo, filename, **kwargs):
        if not long_temporary_name:
            return copy_download(source)(repo, filename, **kwargs)
        staging = Path(kwargs['local_dir'])
        temporary = staging / ('x' * 180 + '.incomplete')
        assert len(str(temporary)) > 260
        temporary.write_bytes(tokenizer_bytes)
        target = staging / filename
        temporary.replace(target)
        return str(target)

    with mock.patch(
        "huggingface_hub.hf_hub_download", side_effect=download,
    ) as fetched:
        staged = reranker_files.stage_reranker_tokenizer(model_id)
        repeated = reranker_files.stage_reranker_tokenizer(model_id)

    assert staged == destination / "tokenizer.json"
    assert repeated == staged
    assert staged.read_bytes() == tokenizer_bytes
    # Tokenizer-only staging never claims the whole bundle is ready and never
    # destroys transfer state owned by a later full stage.
    assert not (destination / assets.BUNDLE_SENTINEL).exists()
    assert stage_lock.bundle_staging_dir(destination).exists()
    fetched.assert_called_once()
    # A later FULL stage skips the already-verified tokenizer artifact.
    assert assets.artifact_verified(destination, spec.artifacts[1])
