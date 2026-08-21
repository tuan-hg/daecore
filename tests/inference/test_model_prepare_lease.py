"""Runtime leases cover every release realization a live process may serve."""
from __future__ import annotations

from types import SimpleNamespace

from daecore import storage
from daecore.inference import classifier, lora_reranker
from daecore.inference.model import assets
from daecore.inference.model import cache as cache_mod
from daecore.inference.model import prepare as prepare_mod
from daecore.inference.model.cache import CacheCollectionReport


def test_prepare_leases_all_ready_reranker_realizations(monkeypatch) -> None:
    config = SimpleNamespace(
        embedder_model=storage.DEFAULT_EMBED_MODEL,
        reranker_model=storage.DEFAULT_RERANKER_MODEL,
    )
    cuda_bundle = SimpleNamespace(label="cuda")
    dml_bundle = SimpleNamespace(label="dml")
    classifier_bundle = SimpleNamespace(label="classifier")
    cuda = SimpleNamespace(
        managed_bundle=lambda: cuda_bundle,
        serving_realizations=(SimpleNamespace(managed_bundle=lambda: dml_bundle),),
    )
    monkeypatch.setattr(
        lora_reranker,
        "RERANK_BUNDLE_SPECS",
        {storage.DEFAULT_RERANKER_MODEL: cuda},
    )
    monkeypatch.setattr(prepare_mod, "prepare_embedder", lambda _model: None)
    monkeypatch.setattr(prepare_mod, "prepare_reranker", lambda _model: None)
    monkeypatch.setattr(prepare_mod, "prepare_classifier", lambda: None)
    monkeypatch.setattr(
        "daecore.inference.model.registry.embed_bundle", lambda _model: None,
    )
    monkeypatch.setattr(assets, "bundle_ready", lambda _bundle: True)
    monkeypatch.setattr(
        classifier,
        "CLASSIFIER_BUNDLE",
        SimpleNamespace(managed_bundle=lambda: classifier_bundle),
    )
    leased = []
    monkeypatch.setattr(
        cache_mod,
        "record_runtime_lease",
        lambda bundles, **_kwargs: leased.extend(bundles),
    )
    monkeypatch.setattr(
        cache_mod, "collect_model_cache", lambda: CacheCollectionReport(),
    )

    result = prepare_mod.prepare_models(config)

    assert result.state == prepare_mod.PREPARE_READY
    assert {bundle.label for bundle in leased} == {"cuda", "dml", "classifier"}
