from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from daecore.inference import passage_geometry
from daecore.inference.model import registry
from daecore.inference.roles import lora_reranker, reranker_files
from daecore.inference.sequence_budget import (
    RerankSequenceProfile,
    content_tokenizer_fingerprint,
)
from daecore.retrieval.build import identity as build_identity
from tests.indexing.build.test_contract import _semantic_contract


def test_chunk_geometry_fields_change_the_semantic_contract_digest() -> None:
    contract = _semantic_contract()

    assert replace(contract, chunking_contract_version=2).sha256 != contract.sha256
    assert replace(contract, passage_counter_sha256="a" * 64).sha256 != contract.sha256
    assert replace(contract, passage_total_tokens=512).sha256 != contract.sha256


def test_passage_geometry_enforces_registered_reranker_envelope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = tmp_path / "embedder"
    bundle.mkdir()
    tokenizer_path = bundle / "tokenizer.json"
    tokenizer = Tokenizer(
        WordLevel(
            vocab={"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "hello": 3},
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    tokenizer.save(str(tokenizer_path))
    profile = RerankSequenceProfile(
        passage_total_tokens=800,
        query_content_tokens=128,
        single_template_tokens=2,
        pair_template_tokens=3,
        query_overflow_action="bypass",
    )
    spec = SimpleNamespace(
        content_tokenizer_sha256=content_tokenizer_fingerprint(tokenizer_path),
        sequence_profile=profile,
        passage_geometry_identity=lambda: {"sha256": "a" * 64},
    )
    monkeypatch.setitem(lora_reranker.RERANK_BUNDLE_SPECS, "reranker-test", spec)
    config = SimpleNamespace(
        embedder_model="embedder-test",
        reranker_model="reranker-test",
    )

    geometry = passage_geometry.passage_geometry_for_config(
        config,
        embedder_bundle_path=bundle,
    )

    assert geometry.max_total_tokens == 800
    assert geometry.counter.count_each("hello") == {
        "reranker": 3,
        "retrieval": 3,
    }


def test_passage_geometry_keeps_unregistered_reranker_query_time_only(
    tmp_path: Path,
) -> None:
    bundle = tmp_path / "embedder"
    bundle.mkdir()
    tokenizer_path = bundle / "tokenizer.json"
    tokenizer = Tokenizer(
        WordLevel(vocab={"[UNK]": 0, "hello": 1}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(tokenizer_path))
    config = SimpleNamespace(
        embedder_model="embedder-test",
        reranker_model="jinaai/jina-reranker-v1-turbo-en",
    )

    geometry = passage_geometry.passage_geometry_for_config(
        config,
        embedder_bundle_path=bundle,
    )

    assert geometry.max_total_tokens == 1024
    assert geometry.counter.count_each("hello") == {"retrieval": 1}


def test_passage_geometry_counts_distinct_registered_reranker_tokenizer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = tmp_path / "embedder"
    bundle.mkdir()
    retrieval_path = bundle / "tokenizer.json"
    reranker_path = tmp_path / "reranker-tokenizer.json"
    retrieval = Tokenizer(
        WordLevel(vocab={"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "hello": 3}, unk_token="[UNK]")
    )
    reranker = Tokenizer(
        WordLevel(vocab={"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "world": 3}, unk_token="[UNK]")
    )
    for tokenizer, path in ((retrieval, retrieval_path), (reranker, reranker_path)):
        tokenizer.pre_tokenizer = Whitespace()
        tokenizer.post_processor = TemplateProcessing(
            single="[CLS] $A [SEP]",
            special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
        )
        tokenizer.save(str(path))
    profile = RerankSequenceProfile(
        passage_total_tokens=800,
        query_content_tokens=128,
        single_template_tokens=2,
        pair_template_tokens=3,
        query_overflow_action="bypass",
    )
    spec = SimpleNamespace(
        content_tokenizer_sha256=content_tokenizer_fingerprint(reranker_path),
        sequence_profile=profile,
        passage_geometry_identity=lambda: {"sha256": "a" * 64},
    )
    monkeypatch.setitem(lora_reranker.RERANK_BUNDLE_SPECS, "reranker-distinct", spec)
    monkeypatch.setattr(
        reranker_files,
        "stage_reranker_tokenizer",
        lambda _model_id: reranker_path,
    )
    config = SimpleNamespace(
        embedder_model="embedder-test",
        reranker_model="reranker-distinct",
    )

    first = passage_geometry.passage_geometry_for_config(
        config,
        embedder_bundle_path=bundle,
    )
    second = passage_geometry.passage_geometry_for_config(
        config,
        embedder_bundle_path=bundle,
    )

    assert first.counter.artifact_sha256["retrieval"] != first.counter.artifact_sha256[
        "reranker"
    ]
    assert first.counter is second.counter


def test_semantic_contract_binds_explicit_embedding_contract_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = tmp_path / "embedder"
    bundle.mkdir()
    (bundle / "model.onnx").write_bytes(b"model")
    config = SimpleNamespace(embedder_model="daecore/embeddinggemma-300m-memory-ft-v2")
    monkeypatch.setattr(registry, "EMBEDDING_CONTRACT_VERSION", 1)
    first = build_identity.semantic_contract_for_build(
        config,
        resolved_config_sha256="0" * 64,
        encrypted_index=True,
        passage_counter_sha256="9" * 64,
        passage_total_tokens=1024,
        embedder_bundle_path=bundle,
    )
    monkeypatch.setattr(registry, "EMBEDDING_CONTRACT_VERSION", 2)
    second = build_identity.semantic_contract_for_build(
        config,
        resolved_config_sha256="0" * 64,
        encrypted_index=True,
        passage_counter_sha256="9" * 64,
        passage_total_tokens=1024,
        embedder_bundle_path=bundle,
    )

    assert first.embedding_sha256 != second.embedding_sha256
    assert first.sha256 != second.sha256
