from __future__ import annotations

from dataclasses import replace

from daecore.config import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_RERANKER_MODEL,
    Config,
    FusionConfig,
)
from daecore.inference import lora_reranker


def test_registered_reranker_model_revision_does_not_change_index_identity(
    tmp_path,
    monkeypatch,
):
    config = Config(
        repo_root=tmp_path,
        config_path=None,
        index_path=tmp_path / "db",
        embedder_model=DEFAULT_EMBED_MODEL,
        reranker_model=DEFAULT_RERANKER_MODEL,
        fusion=FusionConfig(),
        sources=(),
    )
    spec = lora_reranker.RERANK_BUNDLE_SPECS[config.reranker_model]
    before = config.index_signature()

    monkeypatch.setitem(
        lora_reranker.RERANK_BUNDLE_SPECS,
        config.reranker_model,
        replace(spec, revision="f" * 40),
    )

    assert config.index_signature() == before


def test_registered_reranker_passage_envelope_changes_index_identity(tmp_path, monkeypatch):
    config = Config(
        repo_root=tmp_path,
        config_path=None,
        index_path=tmp_path / "db",
        embedder_model=DEFAULT_EMBED_MODEL,
        reranker_model=DEFAULT_RERANKER_MODEL,
        fusion=FusionConfig(),
        sources=(),
    )
    spec = lora_reranker.RERANK_BUNDLE_SPECS[config.reranker_model]
    before = config.index_signature()

    monkeypatch.setitem(
        lora_reranker.RERANK_BUNDLE_SPECS,
        config.reranker_model,
        replace(
            spec,
            sequence_profile=replace(
                spec.sequence_profile,
                passage_total_tokens=768,
            ),
        ),
    )

    assert config.index_signature() != before


def test_unregistered_rerankers_remain_query_only(tmp_path):
    first = Config(
        repo_root=tmp_path,
        config_path=None,
        index_path=tmp_path / "db",
        embedder_model=DEFAULT_EMBED_MODEL,
        reranker_model="custom/a",
        fusion=FusionConfig(),
        sources=(),
    )
    second = replace(first, reranker_model="custom/b")

    assert first.index_signature() == second.index_signature()
