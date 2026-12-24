from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.inference import passage_geometry
from daecore.inference.model.registry import EMBED_MODEL_SPECS
from daecore.retrieval.build import identity as build_identity
from daecore.retrieval.build.identity import semantic_contract_for_build


def test_semantic_contract_hashes_model_and_tokenizer_bytes(tmp_path: Path) -> None:
    bundle = tmp_path / "embedder"
    bundle.mkdir()
    (bundle / "model.onnx").write_bytes(b"model-v1")
    tokenizer = bundle / "tokenizer.json"
    tokenizer.write_bytes(b"tokenizer-v1")
    config = SimpleNamespace(
        embedder_model="daecore/embeddinggemma-300m-memory-ft-v2",
    )

    first = semantic_contract_for_build(
        config,
        resolved_config_sha256="0" * 64,
        encrypted_index=True,
        passage_counter_sha256="9" * 64,
        passage_total_tokens=1024,
        embedder_bundle_path=bundle,
    )
    tokenizer.write_bytes(b"tokenizer-v2")
    second = semantic_contract_for_build(
        config,
        resolved_config_sha256="0" * 64,
        encrypted_index=True,
        passage_counter_sha256="9" * 64,
        passage_total_tokens=1024,
        embedder_bundle_path=bundle,
    )

    assert first.resolved_config_sha256 == "0" * 64
    assert first.encrypted_index is True
    assert first.embedder_artifacts[0].name == "model.onnx"
    assert first.tokenizer_artifacts[0].name == "tokenizer.json"
    assert first.sha256 != second.sha256


def test_the_registered_model_files_carry_the_identity_of_their_vectors(tmp_path, monkeypatch):
    model = "daecore/embeddinggemma-300m-memory-ft-v2"
    spec = EMBED_MODEL_SPECS[model]
    digests = {item.local_path: item.local_sha256 for item in spec.artifacts}
    for name in digests:
        (tmp_path / name).touch()
    monkeypatch.setattr(build_identity, "sha256_file", lambda path: digests[path.name])
    contract = semantic_contract_for_build(
        SimpleNamespace(embedder_model=model), resolved_config_sha256="0" * 64, encrypted_index=True,
        passage_counter_sha256="9" * 64, passage_total_tokens=1024, embedder_bundle_path=tmp_path,
    )
    stored = {item.name: item.sha256 for item in (*contract.embedder_artifacts, *contract.tokenizer_artifacts)}
    assert stored == digests | dict(spec.vectors_from.files) != digests


def test_semantic_contract_does_not_hash_arbitrary_source_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = tmp_path / "embedder"
    bundle.mkdir()
    (bundle / "model.onnx").write_bytes(b"model")
    config = SimpleNamespace(
        embedder_model="daecore/embeddinggemma-300m-memory-ft-v2",
    )
    original_digest = build_identity.sha256_file

    def _digest(version: str):
        def _for_path(path: Path) -> str:
            if path.suffix == ".py":
                return hashlib.sha256(version.encode("utf-8")).hexdigest()
            return original_digest(path)

        return _for_path

    monkeypatch.setattr(build_identity, "sha256_file", _digest("v1"))
    first = semantic_contract_for_build(
        config,
        resolved_config_sha256="0" * 64,
        encrypted_index=True,
        passage_counter_sha256="9" * 64,
        passage_total_tokens=1024,
        embedder_bundle_path=bundle,
    )
    monkeypatch.setattr(build_identity, "sha256_file", _digest("v2"))
    second = semantic_contract_for_build(
        config,
        resolved_config_sha256="0" * 64,
        encrypted_index=True,
        passage_counter_sha256="9" * 64,
        passage_total_tokens=1024,
        embedder_bundle_path=bundle,
    )

    assert first.sha256 == second.sha256


def test_stage_embedder_bundle_does_not_construct_inference_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.inference.model import registry as model_registry

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    monkeypatch.setattr(
        model_registry,
        "register_embed_model",
        lambda _model_id: str(bundle),
    )

    assert passage_geometry.stage_embedder_bundle("registered/model") == bundle
