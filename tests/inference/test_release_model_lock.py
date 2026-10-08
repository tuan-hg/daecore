"""One supported model stack: configuration, env, and runtime seams agree."""
from __future__ import annotations

import pytest

from daecore import envconf
from daecore.config import parse_authority_document
from daecore.inference.roles import classifier_artifacts, lora_reranker
from daecore.retrieval import embedders
from daecore.storage.index import model_policy
from tests._config_factory import load_test_config


def test_release_model_sets_are_exact_singletons() -> None:
    assert model_policy.ALLOWED_EMBEDDER_MODELS == frozenset({model_policy.DEFAULT_EMBED_MODEL})
    assert model_policy.ALLOWED_RERANKER_MODELS == frozenset({model_policy.DEFAULT_RERANKER_MODEL})


@pytest.mark.parametrize(
    'body',
    (
        '[embedder]\nmodel = "other/embedder"',
        '[embedder]\nlora_dir = "models/custom"',
        '[reranker]\nmodel = "other/reranker"',
        '[reranker]\nlora_dir = "models/custom"',
        '[induce]\nenabled = true',
    ),
)
def test_configuration_cannot_select_model_bytes(tmp_path, body) -> None:
    path = tmp_path / 'daecore.toml'
    path.write_text(
        f'schema_version = 1\n{body}\n'
        '[[sources]]\nname = "docs"\npath = "docs"\n',
        encoding='utf-8',
    )
    with pytest.raises(ValueError, match='release-fixed|induce'):
        load_test_config(path, repo_root=tmp_path)


@pytest.mark.parametrize(
    'table',
    (
        '[embedder]\nmodel = "daecore/embeddinggemma-300m-memory-ft-v2"',
        '[reranker]\nmodel = "daecore/ettin-150m-memory-reranker-ft-v1"',
    ),
)
def test_live_authority_rejects_even_inert_model_residue(table) -> None:
    with pytest.raises(ValueError, match='is retired'):
        parse_authority_document(
            f'schema_version = 2\n{table}\n'.encode(), source=None,
        )


def test_retired_model_escape_hatches_are_unregistered() -> None:
    retired = {
        'DAECORE_ALLOW_ARBITRARY_MODELS',
        'DAECORE_ALLOW_EMBEDDER_MISMATCH',
        'DAECORE_CLASSIFIER_DIR',
        'DAECORE_BUNDLE_CACHE',
        'DAECORE_BUNDLE_REGISTRY_OWNER',
        'DAECORE_BUNDLE_REGISTRY_REPO',
        'DAECORE_ALLOW_ARBITRARY_BUNDLES',
        'DAECORE_RERANK_GPU_THRESHOLD',
        'DAECORE_RERANK_STICKY_CPU_SECONDS',
        'DAECORE_RERANK_DECISION_CACHE_SEC',
    }
    assert retired.isdisjoint(envconf.REGISTRY)


def test_runtime_factories_refuse_unknown_ids_before_model_work(monkeypatch) -> None:
    monkeypatch.setattr(
        'daecore.inference.model.registry.register_embed_model',
        lambda _model: (_ for _ in ()).throw(AssertionError('registry reached')),
    )
    with pytest.raises(ValueError, match='release model'):
        embedders.make_embedder(
            providers=['CPUExecutionProvider'], model_id='other/embedder'
        )
    with pytest.raises(ValueError, match='release model'):
        lora_reranker.make_reranker(
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider'],
            model_id='other/reranker',
        )


def test_default_classifier_ignores_retired_ambient_override(
    monkeypatch, tmp_path,
) -> None:
    custom = tmp_path / 'custom-classifier'
    custom.mkdir()
    monkeypatch.setenv('DAECORE_CLASSIFIER_DIR', str(custom))
    monkeypatch.setattr(classifier_artifacts, 'classifier_bundle_ready', lambda: False)
    assert classifier_artifacts.resolve_model_dir() is None
