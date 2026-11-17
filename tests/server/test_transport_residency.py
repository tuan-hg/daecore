"""HTTP health reports which models are actually resident."""
from types import SimpleNamespace

import pytest

from daecore.server import lifecycle, model_residency
from tests._helpers.reranking import RerankerSession
from tests._helpers.serving_index import create_index


@pytest.mark.parametrize('installed', [False, True])
def test_health_distinguishes_open_resources_from_completed_recall_warmup(health, monkeypatch, configuration_authority, installed):
    from daecore.classifier.installation import publish_installation

    publish_installation(installed)
    from daecore.inference import profile, providers
    from daecore.inference.model import assets, registry
    from daecore.inference.roles import classifier, lora_reranker

    base, read = health
    create_index(base)
    serving = lifecycle.get_context()

    class Embedder:
        def embed(self, texts, **_kwargs):
            return [[0.0] * 768 for _ in texts]

    class Reranker(RerankerSession):
        def rerank(self, _query, passages, **_kwargs):
            return [0.5] * len(passages)

    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    monkeypatch.delenv('DAECORE_AUTO_REFRESH_ON_STALE', raising=False)
    monkeypatch.setattr(profile, 'active_profile', lambda *_a, **_k: profile.ActiveProfile(profile.FLOOR_PROFILE, 'record', None, None))
    monkeypatch.setattr(assets, 'bundle_ready', lambda _bundle: True)
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kwargs: Embedder())
    monkeypatch.setattr(model_residency, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(profile, 'placement', lambda _role: SimpleNamespace(served=True, detail='test profile', realization='fixture'))
    monkeypatch.setattr(providers, 'rerank_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(classifier, 'load_default', lambda **_kwargs: None)
    monkeypatch.setattr(lora_reranker, 'make_reranker', lambda **_kwargs: Reranker())
    def query_residency(snapshot):
        return {name: snapshot['model_residency'][name] for name in ('embedder', 'reranker', 'searcher')}

    assert query_residency(read()) == {'embedder': False, 'reranker': False, 'searcher': False}
    serving.searcher(allow_build=False)
    opened = read()
    assert query_residency(opened) == {
        'embedder': False, 'reranker': False, 'searcher': True,
    }
    serving.embed('opened model')
    opened = read()
    assert opened['model_residency']['embedder'] is True
    assert opened['model_residency']['reranker'] is False
    assert opened['models_warm'] is False
    serving.readiness.begin()
    assert serving.readiness.wait(5).ready
    warmed = read()
    assert warmed['models_warm'] is True
    assert query_residency(warmed) == {
        'embedder': True, 'reranker': True, 'searcher': True,
    }
    # Recall warm-up never loads the classifier; only the labeler holds it.
    if installed:
        assert warmed['model_residency']['classifier'] is False
    else:
        assert 'classifier' not in warmed['model_residency']
