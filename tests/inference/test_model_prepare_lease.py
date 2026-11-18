"""Runtime leases cover every release realization a live process may serve."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore.inference import model_preparation as prepare_mod
from daecore.inference.model import assets
from daecore.inference.model import cache as cache_mod
from daecore.inference.model.cache import CacheCollectionReport
from daecore.inference.roles import classifier_artifacts, lora_reranker
from daecore.storage.index import model_policy

pytestmark = pytest.mark.usefixtures('configuration_authority')


def test_a_reused_model_check_leases_every_ready_bundle_or_none(monkeypatch) -> None:
    from daecore.classifier.installation import publish_installation

    publish_installation(True)
    config = SimpleNamespace(embedder_model='embedder', reranker_model='reranker')
    bundles = {name: SimpleNamespace(label=name) for name in ('embedder', 'reranker', 'classifier')}
    monkeypatch.setattr(
        "daecore.inference.model.registry.embed_bundle", lambda _model: bundles['embedder'],
    )
    monkeypatch.setattr(
        lora_reranker,
        "RERANK_BUNDLE_SPECS",
        {'reranker': SimpleNamespace(managed_bundle=lambda: bundles['reranker'])},
    )
    monkeypatch.setattr(
        classifier_artifacts,
        'CLASSIFIER_BUNDLE',
        SimpleNamespace(managed_bundle=lambda: bundles['classifier']),
    )
    ready = {'embedder', 'reranker', 'classifier'}
    leased = []

    def lease(requested, **_kwargs):
        if any(bundle.label not in ready for bundle in requested):
            raise RuntimeError('cannot lease an unverified model bundle')
        leased.append({bundle.label for bundle in requested})

    monkeypatch.setattr(cache_mod, "record_runtime_lease", lease)

    assert prepare_mod.lease_prepared_models(config) is True
    assert leased == [{'embedder', 'reranker', 'classifier'}]
    ready.discard('classifier')
    assert prepare_mod.lease_prepared_models(config) is False
    # A model without a managed bundle is always prepared in full.
    monkeypatch.setattr(lora_reranker, "RERANK_BUNDLE_SPECS", {})
    ready.add('classifier')
    assert prepare_mod.lease_prepared_models(config) is False
    assert len(leased) == 1


def test_prepare_leases_the_ready_release_reranker(monkeypatch) -> None:
    from daecore.classifier.installation import publish_installation

    publish_installation(True)
    config = SimpleNamespace(
        embedder_model=model_policy.DEFAULT_EMBED_MODEL,
        reranker_model=model_policy.DEFAULT_RERANKER_MODEL,
    )
    cuda_bundle = SimpleNamespace(label="cuda")
    classifier_bundle = SimpleNamespace(label="classifier")
    cuda = SimpleNamespace(
        managed_bundle=lambda: cuda_bundle,
    )
    monkeypatch.setattr(
        lora_reranker,
        "RERANK_BUNDLE_SPECS",
        {model_policy.DEFAULT_RERANKER_MODEL: cuda},
    )
    monkeypatch.setattr(prepare_mod, "prepare_embedder", lambda _model: None)
    monkeypatch.setattr(prepare_mod, "prepare_reranker", lambda _model: None)
    monkeypatch.setattr(prepare_mod, "prepare_classifier", lambda: None)
    monkeypatch.setattr(
        "daecore.inference.model.registry.embed_bundle", lambda _model: None,
    )
    monkeypatch.setattr(assets, "bundle_ready", lambda _bundle: True)
    monkeypatch.setattr(
        classifier_artifacts,
        'CLASSIFIER_BUNDLE',
        SimpleNamespace(managed_bundle=lambda: classifier_bundle),
    )
    leased = []
    monkeypatch.setattr(
        cache_mod,
        "record_runtime_lease",
        lambda bundles, **_kwargs: leased.extend(bundles),
    )
    report = CacheCollectionReport()

    result = prepare_mod.prepare_models(config, collect=lambda: report, require_mapping=lambda _reranker: None)

    assert result.state == prepare_mod.PREPARE_READY
    assert {bundle.label for bundle in leased} == {"cuda", "classifier"}
    assert result.cache is report, 'the caller-bound collection runs once ownership is recorded'
